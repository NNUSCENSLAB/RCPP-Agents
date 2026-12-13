"""在 R3 的冻结空间输入上运行单控制器和多角色规划搜索。"""
import argparse
from datetime import datetime, timezone
import gzip
import json
import os
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

from complexity_design import (ARMS, SCENARIO, available, evidence, load_inputs, save, setup)
from rcpp_core.agent_runtime import AgentBudgetExceeded
from rcpp_core.ahp_policy import cached_ahp_weights
from rcpp_core.planning_agent_adapter import _initialize_weights
from rcpp_core.planning_metrics import evaluate_plan, validate_plan
from rcpp_core.planning_model import LocalQwenPlanningModel
from rcpp_core.planning_search import optimize_plan
from rcpp_core.planning_tasks import quality_gaps, gap_cost
from rcpp_core.run_store import RunStore, StageCoordinator
from rcpp_core.single_agent import run_single
from rcpp_core.task_usage import TaskUsage, measured_task
from tools.llm_ahp_tool import LLMAHPTool


class StudyModel(LocalQwenPlanningModel):
    """两组所有实际模型请求均计入同一个单任务预算，角色咨询也在内。"""
    brief = ""

    def _prompt(self, messages, tools):
        if self.brief:
            first = messages[0]
            messages = [{**first, "content": first["content"] + "\n" + self.brief}, *messages[1:]]
        return super()._prompt(messages, tools)

    def complete(self, messages, tools):
        if self.brief and (len(self.calls) >= self.limits["calls"] or
                sum(n for n, _ in self.calls) + self.count_input_tokens(messages, tools) > self.limits["tokens"]):
            raise AgentBudgetExceeded("本次规划预算用尽")
        return super().complete(messages, tools)


def single_search(ctx, instruction, agent, weights, model):
    """以已有的规划上下文进入原单 Agent 的分阶段决策节点。"""
    phase = "PhasedDecisionMaking"
    run_id = instruction["run_id"]
    state = {"global_instruction": instruction, "scenario": SCENARIO,
             "planning_context": ctx.to_dict(), "scenario_mcda_weights": weights}
    with RunStore() as store:
        flow = StageCoordinator({phase: lambda s: {"plan": s["single_decision"]["combined_phased_strategy"]}},
                                {phase: None}, phase, store)
        store.bind(flow.namespace, run_id, {"stages": [phase]})
        store.save(flow.namespace, run_id, {"status": "running", "state": state, "next_step": phase,
                                           "pending_review": None, "events": []})
        runtime = SimpleNamespace(workflow=flow, _store=store, phased_decision_making_agent=agent,
                                  _memory_repository=None)
        interrupted = None
        try:
            run_single(runtime, run_id, state, model=model)
        except AgentBudgetExceeded:
            interrupted = "planning_budget_exhausted"
        except RuntimeError as exc:
            if "连续返回相同的无效规划结果" not in str(exc):
                raise
            interrupted = "stalled"
        snap = flow.snapshot(run_id)["state"]
        if "plan" in snap:
            result = snap["plan"]["optimization"]
        elif interrupted:
            current = snap.get("single_search", {})
            result = {"plan": current.get("best_plan"), "trace": current.get("trace", []),
                      "stop_reason": interrupted}
        else:
            raise ValueError("缺少单控制器规划结果")
        result["sessions"] = store.entries("agent", run_id)
        return result


def search(arm, ctx, task, model, budget, run_id, policy, seed):
    weights = cached_ahp_weights("scenario", SCENARIO)["weights"]
    agent = SimpleNamespace(llm_ahp_tool=LLMAHPTool())
    ins = {"run_id": run_id, "scenario": SCENARIO, "planning_method": "optimize",
           "planning_policy_source": "ahp", "planning_policy": policy, "planning_tasks": {SCENARIO: task},
           "planning_evaluations": budget["evaluations"], "planning_max_model_calls": budget["calls"],
           "planning_max_input_tokens": budget["tokens"], "max_model_calls": budget["calls"],
           "max_tool_calls": 80}
    if arm == ARMS[0]:
        return single_search(ctx, ins, agent, weights, model)
    bound, _ = _initialize_weights(agent, SCENARIO, weights, {}, ins, None,
                                   Path(os.environ["RCPP_RUN_ROOT"])/run_id/"initial.json", ctx)
    return optimize_plan(ctx, SCENARIO, bound, seed=seed, max_evaluations=budget["evaluations"],
                         max_model_calls=budget["calls"], max_input_tokens=budget["tokens"],
                         task=task, proposer=model, thread_id=run_id, role_feedback=True, limit_low_yield=True)


def measure(ctx, case, spec, arm, policy, design, model, root):
    uid = spec["id"] + "-" + arm
    output = root / "traces" / uid
    output.mkdir(exist_ok=True, parents=True)
    remaining = design["budget"].copy()
    waves, previous = [], None
    for i in range(len(spec["waves"])):
        run_id = f"{uid}-{i+1}"
        base, task, con, start = setup(ctx, case, spec, i, previous)
        targets = task["targets"]
        initial = evaluate_plan(con, start)
        gaps = quality_gaps(initial, targets)
        budget = {k: v // (len(spec["waves"])-i) for k, v in remaining.items()}
        data = {"质量要求": targets, "第一期锁定": True, "累计施工退出数": sum(map(len,spec["waves"][:i+1])),
                "可替换备选数": len(available(con, start)), "接网距离额外限制车位数": len(spec["blocked"])}
        if spec["extra_evidence"]:
            data["施工前分区资料"] = evidence(ctx)
        model.brief = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
        model.limits = budget
        model.calls.clear()
        ledger = output / f"usage-{i+1}.jsonl"
        meter = TaskUsage(ledger, budget["calls"], 80)
        t0 = perf_counter()
        if gaps:
            with measured_task(meter):
                result = search(arm, base, task, model, budget, run_id, policy, design["seed"])
        else:
            result = {"plan": start, "trace": [], "stop_reason": "initial_target_met"}
        elapsed = perf_counter() - t0
        previous = result["plan"] or start
        validate_plan(con, previous)
        if set().union(*map(set,spec["waves"][:i+1])).intersection(x for phase in previous for x in phase):
            raise ValueError("存在施工退出车位")
        final = evaluate_plan(con, previous)
        left = quality_gaps(final, targets)
        trace = result["trace"]
        evaluated = sum(bool(t.get("evaluated")) for t in trace)
        consumed = {"calls": len(model.calls), "tokens": sum(n for n, _ in model.calls), "evaluations": evaluated}
        if consumed["tokens"] != meter.input_tokens or consumed["calls"] != meter.model_calls:
            raise RuntimeError("模型用量与独立计量不一致")
        for k, v in consumed.items():
            if v > budget[k]:
                raise RuntimeError(f"{run_id} 的 {k} 超限")
            remaining[k] -= v
        rows = {"wave": i+1, "budget": budget, **consumed, "output_tokens": meter.output_tokens,
                "tool_calls": meter.tool_calls, "elapsed_s": round(elapsed,3),
                "accepted": sum(bool(t.get("accepted")) for t in trace),
                "roles": sum(t.get("usage", {}).get("role_model_calls", 0) for t in trace),
                "stop": result["stop_reason"], "start_gaps": gaps, "gaps": left,
                "start_cost": gap_cost(gaps), "cost": gap_cost(left), "passed": not left,
                "start_metrics": [s["metrics"] for s in initial["stages"]],
                "metrics": [s["metrics"] for s in final["stages"]]}
        waves.append(rows)
        with gzip.open(output / f"planning-{i+1}.json.gz", "wt", encoding="utf-8") as f:
            json.dump({"brief": data, "start": start, "result": result, "final": previous}, f,
                      allow_nan=False, ensure_ascii=False)
    summary = {"task": spec["id"], "axis": spec["axis"], "road": spec["road"], "arm": arm,
               "waves": waves, "passed": all(w["passed"] for w in waves), "final_passed": waves[-1]["passed"],
               "seed": design["seed"], "policy": policy["version"], "model": Path(model.model).name}
    for k in ["calls","tokens","output_tokens","tool_calls","elapsed_s","evaluations","accepted","roles"]:
        summary[k] = sum(w[k] for w in waves)
    summary["total_tokens"] = summary["tokens"] + summary["output_tokens"]
    summary["gap_reduction"] = 1 - sum(w["cost"] for w in waves)/sum(w["start_cost"] for w in waves) if any(w["start_cost"] for w in waves) else None
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("r3", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--model", required=True)
    p.add_argument("--worker", type=int, required=True)
    p.add_argument("--workers", type=int, required=True)
    args = p.parse_args()
    design = json.loads((args.output/"design.json").read_text(encoding="utf-8"))
    ctx, cases, policy = load_inputs(args.r3)
    os.environ.update(RCPP_RUN_ROOT=str(args.output / "weights"), RCPP_WEIGHT_SOURCE="cached")
    model = StudyModel(args.model)
    model.complete([{"role": "user", "content": "请回答数字1。"}], [])
    print("模型就绪", args.worker, datetime.now(timezone.utc), flush=True)
    for spec in design["tasks"][args.worker::args.workers]:
        for arm in spec["order"]:
            path = args.output / "runs" / (spec["id"] + "-" + arm + ".json")
            if path.exists():
                continue
            print("开始", spec["id"], arm, flush=True)
            summary = measure(ctx, cases[spec["road"]], spec, arm, policy, design, model, args.output)
            summary.update(worker=args.worker, finished=datetime.now(timezone.utc).isoformat())
            save(path, summary)
            print("完成", summary["task"], arm, summary["passed"], summary["calls"], summary["total_tokens"],
                  summary["evaluations"], summary["elapsed_s"], flush=True)
    print("分组完成", args.worker, flush=True)


if __name__ == "__main__":
    main()
