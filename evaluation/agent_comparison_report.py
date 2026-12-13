"""校验完整配对记录并生成端到端性能表。"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
from statistics import mean, median

from evaluation.agent_comparison import ARMS, evaluate_difficulty_round, performance_table
from rcpp_core.planning_quality import METRIC_NAMES


NO_FEEDBACK = "rcpp-agents-no-feedback"
QUALITY_NAMES = {**METRIC_NAMES, "normalized_service_effectiveness": "Demand-weighted service effectiveness (normalized)"}


def collect_run(matrix, directory):
    from rcpp_core.task_usage import TaskUsage

    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    instruction = manifest["instruction"]
    task = next(task for task in matrix["tasks"] if task["pair_id"] == instruction["comparison_pair_id"])
    if (instruction.get("quality_inputs") != matrix["quality_inputs"] or
            instruction.get("planning_tasks") != task["scenarios"] or
            any(instruction.get(key) != value for key, value in matrix["budgets"].items())):
        raise ValueError("运行配置和任务清单不一致")
    result = manifest.get("result") or {}
    architecture = instruction.get("architecture", "rcpp-agents")
    arm = NO_FEEDBACK if architecture == "rcpp-agents" and not instruction["role_feedback"] else architecture
    terminal = manifest["status"]
    if terminal not in {"completed", "failed", "timed_out", "interrupted"}:
        raise ValueError(f"{manifest['run_id']} 尚无正式终态")
    outcomes = evaluate_difficulty_round(result, matrix, task)
    status = ("passed" if terminal == "completed" and all(not row["issues"] for row in outcomes.values()) else
              "failed" if terminal == "completed" else terminal)
    meter = TaskUsage.recover(directory / "task-usage.jsonl", instruction["max_model_calls"], instruction["max_tool_calls"])
    end = manifest.get("completed_at") or manifest["updated_at"]
    protocol = {key: instruction.get(key) for key in ("planning_model", "planning_provider", "planning_seed",
                "perception_batch_size", "planning_policy", "planning_policy_source", "planning_experience_version")}
    protocol["weight_source"] = manifest.get("weight_source")
    return {"pair_id": task["pair_id"], "arm": arm, "run_kind": "formal", "status": status, "protocol": protocol,
            "elapsed_s": (datetime.fromisoformat(end) - datetime.fromisoformat(manifest["started_at"])).total_seconds(),
            **meter.summary(), "scenarios": outcomes, "termination": manifest.get("error")}


def _first_target(row, scenarios, prefix=""):
    targets = row.get("targets", {})
    if row["status"] != "passed" or set(targets) != set(scenarios):
        return None
    last = max(targets.values(), key=lambda usage: (usage["model_calls"], usage["tool_calls"]))
    return last[prefix + "input_tokens"] + last[prefix + "output_tokens"]


def difficulty_report(matrix, results):
    by_key = {(row["pair_id"], row["arm"]): row for row in results}
    if len(by_key) != len(results):
        raise ValueError("同一任务和架构的记录重复")
    known = {task["pair_id"] for task in matrix["tasks"]}
    if any(pair not in known or arm not in (*ARMS, NO_FEEDBACK) for pair, arm in by_key):
        raise ValueError("结果包含未登记的任务或架构")
    report = {}
    for difficulty in ("standard", "complex"):
        tasks = [task for task in matrix["tasks"] if task["difficulty"] == difficulty]
        ids = [task["pair_id"] for task in tasks]
        primary = [row for row in results if row["pair_id"] in ids and row["arm"] in ARMS]
        performance = performance_table(ids, primary)
        pairs = {"end_to_end": [], "planning": []}
        quality, per_case = {}, {}
        for arm in ARMS:
            rows = [by_key[pair, arm] for pair in ids]
            performance[arm].update(planning_tokens=sum(row["planning_input_tokens"] + row["planning_output_tokens"] for row in rows),
                                    median_planning_s=median(row.get("planning_elapsed_s", 0) for row in rows),
                                    measured_targets=sum(_first_target(by_key[task["pair_id"], arm], task["scenarios"]) is not None
                                                         for task in tasks),
                                    scored_candidates=sum(item.get("optimization", {}).get("evaluations", 0)
                                                          for row in rows for item in row.get("scenarios", {}).values()),
                                    effective_role_advice=sum(bool(attempt.get("accepted") and attempt.get("used_role_advice"))
                                        for row in rows for item in row.get("scenarios", {}).values()
                                        for attempt in item.get("optimization", {}).get("trace", ())))
        for task in tasks:
            sid = task["pair_id"]
            left, right = (by_key[sid, arm] for arm in ARMS)
            if left.get("protocol") != right.get("protocol"):
                raise ValueError(f"{sid} 的两组运行模型或实验配置不一致")
            per_case.setdefault(task["base_task_id"], []).append(int(right["status"] == "passed") - int(left["status"] == "passed"))
            for metric, prefix in (("end_to_end", ""), ("planning", "planning_")):
                first, second = (_first_target(row, task["scenarios"], prefix) for row in (left, right))
                if first is not None and second is not None:
                    pairs[metric].append({"pair_id": sid, "base_task_id": task["base_task_id"],
                                          ARMS[0]: first, ARMS[1]: second, "delta": second - first})
            for scenario in task["scenarios"]:
                a, b = (row.get("scenarios", {}).get(scenario, {}).get("stages", []) for row in (left, right))
                for old, new in zip(a, b):
                    if old["cumulative_count"] != new["cumulative_count"]:
                        continue
                    key = f"{scenario}/{old['stage']}/{old['cumulative_count']}"
                    before = {**old["metrics"], "normalized_service_effectiveness": old["normalized_service_effectiveness"]}
                    after = {**new["metrics"], "normalized_service_effectiveness": new["normalized_service_effectiveness"]}
                    quality.setdefault(key, []).append({"pair_id": sid, ARMS[0]: before, ARMS[1]: after,
                                                       "delta": {name: after[name] - before[name] for name in QUALITY_NAMES
                                                                 if before[name] is not None and after[name] is not None}})
        ablation = [{"pair_id": pair, "with_feedback": by_key[pair, ARMS[1]], "without_feedback": by_key[pair, NO_FEEDBACK]}
                    for pair in ids if (pair, NO_FEEDBACK) in by_key]
        report[difficulty] = {"performance": performance, "tokens_to_target": pairs, "stage_quality": quality,
                              "pass_rate_difference": mean(mean(values) for values in per_case.values()),
                              "feedback_ablation": ablation, "runs": primary}
    report["pass_rate_difference_change"] = report["complex"]["pass_rate_difference"] - report["standard"]["pass_rate_difference"]
    return report


def print_difficulty_report(report):
    for difficulty, label in (("standard", "常规"), ("complex", "复杂")):
        group = report[difficulty]
        print(f"\n## {label}任务\n")
        print_performance(group["performance"], extra=("planning_tokens", "median_planning_s", "measured_targets", "scored_candidates", "effective_role_advice"))
        for metric, pairs in group["tokens_to_target"].items():
            if pairs:
                print(f"\n{metric} 首次达标 Token，双方均达标 {len(pairs)} 次，RCPP-Agents 减单 Agent 的差值中位数为 {median(row['delta'] for row in pairs):,.0f}。")
        print("\n| 情景／阶段／累计车位 | 指标 | 单 Agent | RCPP-Agents | 差值中位数 | 样本数 |")
        print("|---|---|---:|---:|---:|---:|")
        for key, rows in group["stage_quality"].items():
            for name, label in QUALITY_NAMES.items():
                paired = [row for row in rows if name in row["delta"]]
                if paired:
                    a, b, change = (median(row[field][name] for row in paired) for field in (*ARMS, "delta"))
                    print(f"| {key} | {label} | {a:.4g} | {b:.4g} | {change:.4g} | {len(paired)} |")
        if ablation := group["feedback_ablation"]:
            print(f"\n角色反馈对照 {len(ablation)} 次，启用时通过 {sum(row['with_feedback']['status'] == 'passed' for row in ablation)} 次，"
                  f"关闭时通过 {sum(row['without_feedback']['status'] == 'passed' for row in ablation)} 次。")
    print(f"\n复杂任务的架构通过率差值相对常规任务变化 {report['pass_rate_difference_change']:+.1%}。")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("matrix", type=Path, help="冻结的配对任务清单 JSON")
    parser.add_argument("results", type=Path, nargs="?", help="独立核验后的正式运行记录 JSON 数组")
    parser.add_argument("--run", type=Path, action="append", help="从正式运行目录独立验收并读取用量")
    parser.add_argument("--json-output", type=Path)
    args = parser.parse_args()
    matrix = json.loads(args.matrix.read_text(encoding="utf-8-sig"))
    if not args.results and not args.run:
        parser.error("须提供正式运行目录或已验收记录")
    results = json.loads(args.results.read_text(encoding="utf-8")) if args.results else [collect_run(matrix, path) for path in args.run]
    if matrix.get("design") == "p0-difficulty":
        report = difficulty_report(matrix, results)
        if args.json_output:
            args.json_output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print_difficulty_report(report)
        return
    print_performance(performance_table([task["pair_id"] for task in matrix["tasks"]], results))


def print_performance(rows, extra=()):
    print("| Performance | 单 Agent | RCPP-Agents |")
    print("|---|---:|---:|")
    metrics = (("运行次数", "runs", "d"), ("任务通过率", "task_success_rate", ".1%"),
               ("端到端耗时中位数（秒）", "median_elapsed_s", ".2f"),
               ("输入 token 总量", "input_tokens", ",d"), ("输出 token 总量", "output_tokens", ",d"),
               ("Token 总量", "total_tokens", ",d"), ("模型调用总次数", "model_calls", ",d"),
               ("工具调用总次数", "tool_calls", ",d"))
    optional = {"planning_tokens": "规划阶段 Token 总量", "measured_targets": "记录首次达标的运行数",
                "scored_candidates": "实际评分的候选布局数", "effective_role_advice": "已明确引用、执行并通过评分的角色建议数",
                "median_planning_s": "规划耗时中位数（秒）"}
    for label, field, spec in (*metrics, *((optional[key], key, ".2f" if key == "median_planning_s" else ",d") for key in extra)):
        values = [format(rows[arm][field], spec) for arm in ARMS]
        print(f"| {label} | {' | '.join(values)} |")


if __name__ == "__main__":
    main()
