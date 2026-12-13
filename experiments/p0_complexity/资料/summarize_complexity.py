"""按原评价器回放各期布局并输出情景、配对与原始指标数据。"""
import argparse
from collections import Counter
import csv
import gzip
import json
import math
from pathlib import Path
from statistics import mean, median

from complexity_design import ARMS, LEVELS, ROADS, SCENARIO, load_inputs, save, setup
from rcpp_core.planning_metrics import evaluate_plan, layout_key, validate_plan
from rcpp_core.planning_tasks import gap_cost, quality_gaps

LABEL = dict(zip(ARMS, ("单 Agent", "RCPP-Agents")))
METRICS = {"gravity_access": "重力可达性", "mean_substation_distance_km": "平均接网距离（公里）",
           "normalized_service_effectiveness": "标准化服务效能"}
OPERATIONS = {"weights": "调权", "replace": "同阶段换位", "swap": "跨阶段交换"}


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_run(context, case, spec, run, root, budget):
    """重算初始与最终缺口，逐波核对阶段约束及模型用量。"""
    uid = run["task"] + "-" + run["arm"]
    directory = root / "traces" / uid
    if (run["task"] != spec["id"] or run["road"] != spec["road"] or run["axis"] != spec["axis"]
            or len(run["waves"]) != len(spec["waves"])):
        raise ValueError(uid + " 任务或波次不对应")
    previous = None
    metrics = []
    decisions = []
    before_cost = after_cost = 0.0
    counters = Counter(advice=0, invalid_advice=0, applied_advice=0, accepted_advice=0,
                       duplicates=0, proposal_errors=0)
    for i, wave in enumerate(run["waves"]):
        _, _, con, start = setup(context, case, spec, i, previous)
        with gzip.open(directory / f"planning-{i+1}.json.gz", "rt", encoding="utf-8") as f:
            saved = json.load(f)
        if layout_key(start) != layout_key(saved["start"]) or saved["brief"]["质量要求"] != spec["targets"]:
            raise ValueError(uid + " 起点或目标与预设不一致")
        if ("施工前分区资料" in saved["brief"]) != spec["extra_evidence"]:
            raise ValueError(uid + " 分区信息与预设不一致")
        previous = saved["final"]
        validate_plan(con, previous)
        if set(sum(previous, [])) & set(sum(spec["waves"][:i+1], [])):
            raise ValueError(uid + " 包含退出车位")
        before, after = (evaluate_plan(con, plan, SCENARIO) for plan in (start, previous))
        initial = quality_gaps(before, spec["targets"])
        gaps = quality_gaps(after, spec["targets"])
        before_cost += gap_cost(initial)
        after_cost += gap_cost(gaps)
        if (wave["passed"] != (not gaps)
                or not math.isclose(gap_cost(gaps), wave["cost"], abs_tol=1e-10)
                or not math.isclose(gap_cost(initial), wave["start_cost"], abs_tol=1e-10)):
            raise ValueError(uid + " 重新评分与运行结果不一致")
        for target in spec["targets"]:
            stage, metric, value = target["stage"], target["metric"], target["value"]
            def score(evaluation):
                row = evaluation["stages"][stage-1]
                return row[metric] if metric == "normalized_service_effectiveness" else row["metrics"][metric]
            metrics.append([ROADS[spec["road"]], LEVELS[spec["axis"]], LABEL[run["arm"]], i+1, stage,
                            METRICS[metric], "≤" if metric == "mean_substation_distance_km" else "≥",
                            value, score(before), score(after), not quality_gaps(after, [target])])
        ledger = directory / f"usage-{i+1}.jsonl"
        calls = [json.loads(s) for s in ledger.read_text().splitlines()] if ledger.exists() else []
        finished = [x for x in calls if x.get("kind") == "model" and x.get("status") == "completed"]
        trace = saved["result"]["trace"]
        totals = {"calls": len(finished), "tokens": sum(c["input_tokens"] for c in finished),
                  "output_tokens": sum(c["output_tokens"] for c in finished),
                  "tool_calls": sum(c["kind"] == "tool" for c in calls),
                  "evaluations": sum(bool(t.get("evaluated")) for t in trace),
                  "accepted": sum(bool(t.get("accepted")) for t in trace)}
        if any(wave[k] != v for k, v in totals.items()) or any(totals[k] > wave["budget"][k] for k in budget):
            raise ValueError(uid + " 用量或评分次数与明细不符")
        counters.update(totals)
        for t in trace:
            if t.get("evaluated"):
                changes = {v["stage"]: v for v in t["layout_changes"]}
                per_phase = [len(changes[j]["added"]) if j in changes else 0 for j in (1, 2, 3)]
                added = {rid for v in changes.values() for rid in v["added"]}
                removed = {rid for v in changes.values() for rid in v["removed"]}
                decisions.append([ROADS[spec["road"]], LEVELS[spec["axis"]], LABEL[run["arm"]],
                                  i+1, t["attempt"], OPERATIONS[t["operator"]], int(t["accepted"]),
                                  *per_phase, len(added - removed), len(added & removed),
                                  int(bool(t.get("used_role_advice")))])
            advice = (t.get("collaboration") or {}).get("advice") or {}
            counters["advice"] += bool(advice)
            counters["invalid_advice"] += bool(advice.get("error"))
            counters["applied_advice"] += bool(t.get("used_role_advice"))
            counters["accepted_advice"] += bool(t.get("used_role_advice") and t["accepted"])
            counters["duplicates"] += t.get("duplicate_layout_proposals", 0)
            if t.get("error") and "AgentBudgetExceeded" not in t["error"]:
                counters["proposal_errors"] += 1
    reduction_ok = (math.isclose(run["gap_reduction"], 1 - after_cost / before_cost, abs_tol=1e-10)
                    if before_cost else run["gap_reduction"] is None)
    if (any(counters[k] > v for k, v in budget.items())
            or any(run[k] != counters[k] for k in totals)
            or run["total_tokens"] != counters["tokens"] + counters["output_tokens"]
            or not reduction_ok
            or run["final_passed"] != run["waves"][-1]["passed"]
            or run["passed"] != all(w["passed"] for w in run["waves"])):
        raise ValueError(uid + " 用量、缺口消减比例或通过判定不一致")
    return metrics, {k: v for k, v in counters.items() if k not in totals}, previous, decisions


def write_table(path, header, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def aggregate(pairs):
    outcomes = Counter((a["passed"], b["passed"]) for a, b in pairs)
    info = {"pairs": len(pairs), "both": outcomes[True, True], "neither": outcomes[False, False],
            "single_only": outcomes[True, False], "multi_only": outcomes[False, True]}
    for i, arm in enumerate(ARMS):
        group = [p[i] for p in pairs]
        costs = ["passed", "calls", "tool_calls", "tokens", "output_tokens", "total_tokens",
                 "evaluations", "accepted", "roles", "advice", "invalid_advice", "applied_advice",
                 "accepted_advice", "proposal_errors", "duplicates"]
        info[arm] = {k: sum(r.get(k, 0) for r in group) for k in costs}
        reductions = [r["gap_reduction"] for r in group if r["gap_reduction"] is not None]
        info[arm]["mean_gap_reduction"] = mean(reductions) if reductions else None
        info[arm]["median_seconds"] = median(r["elapsed_s"] for r in group)
    return info


def report(root, r3, dest, *, axes=tuple(LEVELS)):
    ctx, cases, _ = load_inputs(r3)
    design = load(root/"design.json")
    matrix = {(s["road"], s["axis"]): s for s in design["tasks"]}
    expected = {s["id"] + "-" + a for s in design["tasks"] for a in ARMS}
    observed = {p.stem for p in (root/"runs").glob("*.json")}
    if expected != observed or len(matrix) != len(axes)*len(ROADS):
        raise ValueError(f"当前有 {len(observed & expected)}/{len(expected)} 条和设计匹配的结果")
    pairs, details, metrics, comparisons, decisions = {}, [], [], [], []
    for road in ROADS:
        for axis in axes:
            spec = matrix[road, axis]
            group, layouts = [], []
            for arm in ARMS:
                result = load(root/"runs"/(spec["id"]+"-"+arm+".json"))
                if result["arm"] != arm or result["seed"] != design["seed"]:
                    raise ValueError(spec["id"] + " 架构或随机种子不一致")
                values, counts, layout, steps = check_run(ctx, cases[road], spec, result, root, design["budget"])
                metrics.extend(values)
                decisions.extend(steps)
                result.update(counts)
                group.append(result)
                layouts.append(layout)
                details.append([ROADS[road], LEVELS[axis], LABEL[arm], spec["order"].index(arm)+1,
                                int(result["passed"]), int(result["final_passed"]), result["gap_reduction"],
                                result["tokens"], result["output_tokens"], result["total_tokens"],
                                result["calls"], result["tool_calls"], result["evaluations"], result["accepted"],
                                result["roles"], result["applied_advice"], result["accepted_advice"],
                                round(result["elapsed_s"],3), " / ".join(w["stop"] for w in result["waves"])])
            pairs[road, axis] = group
            a, b = group
            diff = sum(len(set(x)-set(y)) for x, y in zip(*layouts))
            comparisons.append([ROADS[road], LEVELS[axis], int(a["passed"]), int(b["passed"]),
                                int(b["passed"])-int(a["passed"]), a["gap_reduction"], b["gap_reduction"],
                                a["total_tokens"], b["total_tokens"], b["total_tokens"]-a["total_tokens"], diff])
    summary = {"all": aggregate(list(pairs.values())),
               "levels": {axis: aggregate([pairs[r, axis] for r in ROADS]) for axis in axes},
               "roads": {r: aggregate([pairs[r, axis] for axis in axes]) for r in ROADS}}
    dest.mkdir(exist_ok=True, parents=True)
    save(dest/"汇总.json", summary)
    write_table(dest/"逐次结果.csv", ["道路","复杂度","架构","执行顺序","全程通过","末次通过","缺口消减比例",
        "输入Token","输出Token","总Token","模型调用","工具调用","已评分布局","接受次数","角色调用",
        "采纳建议次数","采纳并接受次数","规划秒数","停止原因"], details)
    write_table(dest/"配对结果.csv", ["道路","复杂度","单组通过","多组通过","通过差值（多减单）",
        "单组缺口消减比例","多组缺口消减比例","单组总Token","多组总Token","Token差值（多减单）","最终阶段分配差异车位数"], comparisons)
    write_table(dest/"评价明细.csv", ["道路","复杂度","架构","通知轮次","建设阶段","指标","方向","门槛",
                                    "共同规则补位后","规划后","达标"], metrics)
    write_table(dest/"决策操作.csv", ["道路","复杂度","架构","通知轮次","尝试序号","操作","已接受",
                                    "一期调入数","二期调入数","三期调入数","新引入车位数",
                                    "改变建设阶段的车位数","可追溯到角色建议"], decisions)
    print(json.dumps(summary["all"], ensure_ascii=False))
    return pairs


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("r3", type=Path)
    p.add_argument("batch", type=Path)
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    report(args.batch, args.r3, args.dest)
    report(args.batch/"matched", args.r3, args.dest/"空间补充", axes=("space",))
