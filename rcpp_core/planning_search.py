"""有预算的布局搜索与开发、验证任务隔离的策略优化。"""
from __future__ import annotations
from rcpp_core.runtime_events import emit, changes

from dataclasses import dataclass, field, fields, replace
import json
import random
from pathlib import Path
from time import perf_counter
from types import MappingProxyType
from typing import Callable, Mapping, TypedDict

from rcpp_core.planning_metrics import (
    DIMENSIONS, FrozenPlanningContext, Plan, evaluate_plan, layout_key, metric_deltas, ranked_plan, validate_plan,
    validate_weights,
)
from rcpp_core.run_store import RunStore, StageCoordinator
from rcpp_core.agent_runtime import summarize_sessions
from rcpp_core.planning_experience import scenario_rules, stage_conditions
from rcpp_core.search_budget import low_yield_stop, proposal_limit
from rcpp_core.planning_tasks import gap_cost, prepare_search, quality_gaps, validate_targets

OPERATORS = ("weights", "swap", "replace")
MIN_PLAN_IMPROVEMENT = 1e-4
DEFAULT_PLANNING_INPUT_TOKENS = 262144


@dataclass(frozen=True)
class PlanningPolicy:
    version: str = "initial"
    parent_version: str = ""
    weights: tuple[tuple[float, ...], ...] = ((0.2,) * 5,) * 3
    operators: tuple[str, ...] = OPERATORS
    switch_after: int = 5
    stop_after: int = 10
    weight_step: float = 0.1
    guidance: str = "依据累计覆盖、分区未满足需求和接网代价，提出保持名额的局部改动。"
    hypothesis: str = "固定五维权重与三类局部操作"
    tool_guidance: dict[str, str] = field(default_factory=dict)
    scenarios: dict[str, dict] | None = None

    def __post_init__(self):
        object.__setattr__(self, "weights", validate_weights(self.weights))
        object.__setattr__(self, "operators", tuple(self.operators))
        if not self.version or not self.operators or not set(self.operators).issubset(OPERATORS):
            raise ValueError("策略版本或操作类型无效")
        if not 1 <= self.switch_after <= 5 or not self.switch_after < self.stop_after <= 10:
            raise ValueError("策略切换与停止阈值须位于实验预算内")
        if not 0 < self.weight_step <= 1:
            raise ValueError("权重步长须在0到1之间")
        allowed_tools = {"inspect_coverage", "inspect_demand", "inspect_grid", "adjust_weights", "swap_stages",
                         "list_replacement_options",
                         "replace_candidate", "consult_review", "consult_scenario", "evaluate_candidate", "finish_search"}
        if (not isinstance(self.tool_guidance, Mapping) or set(self.tool_guidance) - allowed_tools or
                any(not isinstance(value, str) for value in self.tool_guidance.values())):
            raise ValueError("工具指导须使用已注册的工具名称与文本说明")
        object.__setattr__(self, "tool_guidance", MappingProxyType(dict(self.tool_guidance)))
        if self.scenarios is not None:
            object.__setattr__(self, "scenarios", scenario_rules(self.scenarios))

    def to_dict(self):
        data = {item.name: getattr(self, item.name) for item in fields(self)}
        data["tool_guidance"] = dict(self.tool_guidance)
        if self.scenarios is None:
            del data["scenarios"]
        return json.loads(json.dumps(data))

    @classmethod
    def from_dict(cls, data):
        return cls(**data)


class SearchState(TypedDict, total=False):
    attempt: int
    evaluations: int
    evaluated_layouts: list[str]
    layout_diagnostics: list[dict] | None
    last_candidate_feedback: dict | None
    last_weight_feedback: dict | None
    best_plan: list
    best_weights: list
    best_result: dict
    baseline_result: dict
    stalled: int
    trace: list
    candidate: dict
    stop_reason: str
    identity: dict
    policy: dict


def _plan(value) -> Plan:
    return tuple(tuple(stage) for stage in value)


def _evaluation_count(state):
    if "evaluations" in state:
        return state["evaluations"]
    return sum(row["operator"] != "finish" and "utility" in row for row in state["trace"])


def diagnostic_summary(context, result):
    """反馈限定于当前任务已评价的信息。"""
    return {"utility": result["utility"], "stages": [
        {"stage": row["stage"], "score": row["score"],
         "metrics": {k: row["metrics"][k] for k in result["evaluation_weights"]},
         "unmet_kwh": {g: context.zone_demand_kwh[g] - e
                       for g, e in row.get("zone_served_kwh", row["metrics"].get("zone_served_kwh", {})).items()}}
        for row in result["stages"]]}


def layout_diagnostics(context, result):
    """只为当前布局保留各阶段的得分和主要需求缺口。"""
    stages = diagnostic_summary(context, result)["stages"]
    for stage in stages:
        unmet = stage.pop("unmet_kwh")
        largest = sorted(unmet, key=lambda zone: (-unmet[zone], zone))[:2]
        stage["largest_demand_gaps"] = [{"zone_id": zone, "unmet_kwh": unmet[zone]}
                                       for zone in largest if unmet[zone] > 0]
    return stages


def candidate_feedback(operator, current_weights, proposed_weights, before, after=None, *, status=None, targets=()):
    """用冻结评价器的结果形成下一轮所需的简短反馈。"""
    delta = None if after is None else after["utility"] - before["utility"]
    feedback = {"operator": operator, "status": status or (
        "accepted" if after["utility"] > before["utility"] + MIN_PLAN_IMPROVEMENT else "rejected"),
        "utility_delta": delta}
    if after is not None and targets:
        old_gaps, new_gaps = quality_gaps(before, targets), quality_gaps(after, targets)
        old_cost, new_cost = gap_cost(old_gaps), gap_cost(new_gaps)
        if new_cost != old_cost:
            feedback["status"] = "accepted" if new_cost < old_cost else "rejected"
        feedback.update(quality_gaps=new_gaps, target_met=not new_gaps)
    if operator == "weights":
        feedback["proposed_weights"] = [list(row) for row in proposed_weights]
        feedback["weight_changes"] = [
            {"stage": stage, "changes": {dimension: {"from": previous, "to": proposed}
                                        for dimension, previous, proposed in zip(DIMENSIONS, old, new)
                                        if previous != proposed}}
            for stage, (old, new) in enumerate(zip(current_weights, proposed_weights), start=1)
            if tuple(old) != tuple(new)
        ]
    if after is not None:
        feedback["stage_deltas"] = [
            {"stage": new["stage"], "score": new["score"] - old["score"],
             "metrics": metric_deltas(new, old, after["evaluation_weights"])}
            for old, new in zip(before["stages"], after["stages"])
        ]
    return feedback


def decision_evidence(parent, plan, before, after):
    """记录实际变更及同一评价器的逐阶段原始值。"""
    changes, metrics = [], []
    keys = ("dcr", "gravity_access", "demand_weighted_service_effectiveness", "mean_substation_distance_km",
            "normalized_service_effectiveness")
    for stage, (old, new) in enumerate(zip(parent, plan), 1):
        removed, added = sorted(set(old) - set(new)), sorted(set(new) - set(old))
        if removed or added:
            changes.append({"stage": stage, "removed": removed, "added": added})
        a, b = before["stages"][stage - 1], after["stages"][stage - 1]
        old_values = {key: a.get(key, a["metrics"].get(key)) for key in keys if key in a or key in a["metrics"]}
        new_values = {key: b.get(key, b["metrics"].get(key)) for key in old_values}
        metrics.append({"stage": stage, "before": old_values, "after": new_values,
                        "delta": {key: new_values[key] - old_values[key] if
                                  new_values[key] is not None and old_values[key] is not None else None
                                  for key in old_values}})
    return {"layout_changes": changes, "metric_changes": metrics}


def retained_changes(trace, plan):
    current = [set(stage) for stage in plan]
    return [{**row, "retained_in_final": bool(row.get("accepted") and row.get("layout_changes")
                                             and all(set(change["added"]) <= current[change["stage"] - 1]
                                                     and not set(change["removed"]) & current[change["stage"] - 1]
                                                     for change in row["layout_changes"]))}
            if "layout_changes" in row else row for row in trace]


def propose_move(context, policy, scenario, state, seed, proposer=None, *, store=None, session_id=None,
                 memory_scope=None, layout_session=None, remaining_calls=None, remaining_tokens=None):
    if proposer is not None and hasattr(proposer, "complete"):
        from rcpp_core.planning_tools import PlanningTools
        return PlanningTools(context, policy, scenario, state, proposer, store, session_id, memory_scope,
                             layout_session=layout_session, remaining_calls=remaining_calls,
                             remaining_tokens=remaining_tokens).run()
    rng = random.Random(seed * 100003 + state["attempt"])
    operator = policy.operators[(state["stalled"] // policy.switch_after + state["attempt"]) % len(policy.operators)]
    current = _plan(state["best_plan"])
    weights = tuple(tuple(row) for row in state["best_weights"])
    if proposer is not None:
        selected_ids = set(sum(current, ()))
        remaining = [c for c in context.candidates if c.rps_id not in selected_ids and c.rps_id not in context.excluded_ids]
        shortlist = sorted(remaining, key=lambda c: c.rps_id)[:24]
        proposal = proposer({"kind": "plan", "scenario": scenario, "operator": operator,
                             "policy": policy.to_dict(), "best_plan": current,
                             "current_weights": weights,
                             "last_candidate_feedback": state.get("last_candidate_feedback"),
                             "last_weight_feedback": state.get("last_weight_feedback"),
                             "replacement_candidates": [{"rps_id": c.rps_id, "zone_id": c.zone_id,
                                "coordinates": c.coordinates, "grid_distance_m": c.grid_distance_m,
                                "covered_poi_count": len(c.covered_pois)} for c in shortlist],
                             "diagnostics": diagnostic_summary(context, state["best_result"]),
                             "attempt": state["attempt"], "seed": seed})
        weights = validate_weights(proposal.get("weights", weights))
        if operator == "weights":
            plan = ranked_plan(context, weights)
        else:
            plan = _plan(proposal["plan"])
        # 局部操作只允许声明的交换或替换，防止扩大单次修改范围。
        if operator == "swap":
            before = [set(x) for x in current]
            after = [set(x) for x in plan]
            if set().union(*before) != set().union(*after) or sorted(len(a ^ b) for a, b in zip(before, after)) != [0, 2, 2]:
                raise ValueError("阶段交换须恰好交换两个不同阶段的泊位")
        if operator == "replace":
            changes = [len(set(a) ^ set(b)) for a, b in zip(current, plan)]
            if sorted(changes) != [0, 0, 2] or len(set(sum(current, ())) ^ set(sum(plan, ()))) != 2:
                raise ValueError("候选替换须在一个阶段替换一个泊位")
        return {"operator": operator, "plan": plan, "weights": weights,
                "reason": proposal.get("reason", "模型建议"), "usage": proposal.get("usage", {})}
    plan = [list(stage) for stage in current]
    if operator == "weights":
        rows = [list(row) for row in weights]
        t = rng.randrange(3)
        a, b = rng.sample(range(5), 2)
        change = min(rows[t][a], policy.weight_step)
        rows[t][a] -= change
        rows[t][b] += change
        weights = validate_weights(rows)
        plan = ranked_plan(context, weights)
    elif operator == "swap":
        active = [i for i in range(1 if context.locked_start else 0, 3) if plan[i]]
        if len(active) >= 2:
            a, b = rng.sample(active, 2)
            i, j = rng.randrange(len(plan[a])), rng.randrange(len(plan[b]))
            plan[a][i], plan[b][j] = plan[b][j], plan[a][i]
    else:
        selected = set(sum(current, ()))
        available = sorted(c.rps_id for c in context.candidates if c.rps_id not in selected and c.rps_id not in context.excluded_ids)
        active = [i for i in range(1 if context.locked_start else 0, 3) if plan[i]]
        if active and available:
            t = rng.choice(active)
            plan[t][rng.randrange(len(plan[t]))] = rng.choice(available)
    return {"operator": operator, "plan": plan, "weights": weights, "reason": "种子控制的参数与局部布局搜索", "usage": {}}


def optimize_plan(context: FrozenPlanningContext, scenario="balance_oriented", policy=None,
                  initial_plan=None, *, seed=42, max_evaluations=50,
                  checkpoint_path=None, thread_id="planning", proposer: Callable | None = None,
                  max_steps: int | None = None, memory_scope=None, max_model_calls=None, max_input_tokens=None,
                  task=None, role_feedback=True, scenario_evidence=(), limit_low_yield=False):
    """逐步提交候选和评价，续跑复用原策略、工具会话与最佳方案。"""
    policy = policy or PlanningPolicy()
    if not 1 <= max_evaluations <= 50:
        raise ValueError("候选评价预算须在1到50之间")
    if max_steps is not None and checkpoint_path is None:
        raise ValueError("分段执行须指定checkpoint_path")
    event, targets = {}, (task or {}).get("targets", [])
    if task:
        validate_targets(targets, context)
        context, initial, event = prepare_search(context, task, policy.weights)
    else:
        initial = _plan(initial_plan) if initial_plan is not None else ranked_plan(context, policy.weights)
    validate_plan(context, initial)
    baseline = evaluate_plan(context, initial, scenario)
    uses_tools = proposer is not None and hasattr(proposer, "complete")
    limit_search = bool(limit_low_yield and targets and role_feedback and uses_tools)
    adaptive = policy.scenarios is not None or bool(task)
    if adaptive:
        max_model_calls = max_evaluations * 8 if max_model_calls is None else max_model_calls
        max_input_tokens = DEFAULT_PLANNING_INPUT_TOKENS if max_input_tokens is None else max_input_tokens
        if min(max_model_calls, max_input_tokens) <= 0:
            raise ValueError("规划模型调用和输入 Token 上限须为正数")
    identity = {"context": context.to_dict(), "scenario": scenario, "seed": seed,
                "max_evaluations": max_evaluations, "policy": policy.to_dict(),
                "initial_plan": initial, "proposer": proposer is not None}
    identity.update(model=getattr(proposer, "model", None), provider=getattr(proposer, "provider", None))
    identity["prices"] = list(getattr(proposer, "prices", ()))
    if task:
        identity.update(task=task, role_feedback=role_feedback, scenario_evidence=scenario_evidence)
    if uses_tools:
        identity["agent_handoff_version"] = 8 if limit_search else 7
    if adaptive:
        identity.update(max_model_calls=max_model_calls, max_input_tokens=max_input_tokens)
    if memory_scope:
        identity["memory_scope"] = list(memory_scope)
    identity = json.loads(json.dumps(identity))
    started = perf_counter()

    store = RunStore(checkpoint_path or ":memory:")

    def propose(state):
        if targets and not quality_gaps(state["best_result"], targets):
            return {"candidate": {"operator": "finish", "finish": True, "stop_reason": "quality_target_met",
                                  "plan": state["best_plan"], "usage": {}}}
        session_id = f"{thread_id}/attempt-{state['attempt'] + 1:03d}"
        update = {}
        if uses_tools and state.get("layout_diagnostics") is None:
            update["layout_diagnostics"] = layout_diagnostics(context, state["best_result"])
        if adaptive and state.get("operation_conditions") is None:
            update["operation_conditions"] = [stage_conditions(context, state["best_plan"], state["best_result"],
                                                               scenario, stage, targets=targets) for stage in (1, 2, 3)]
        remaining = {}
        if adaptive and proposer:
            prior = [row.get("usage", {}) for row in state["trace"]]
            remaining = {"layout_session": f"{thread_id}/layout-{state['layout_revision']}",
                         "remaining_calls": max_model_calls - sum(r.get("model_calls", 1) for r in prior),
                         "remaining_tokens": max_input_tokens - sum(r.get("prompt_tokens", 0) for r in prior)}
        limited = False
        if limit_search:
            left = remaining["remaining_calls"]
            remaining["remaining_calls"] = proposal_limit(left, max_evaluations - state["evaluations"],
                                                          state["evaluations"])
            limited = remaining["remaining_calls"] < left
        try:
            candidate = propose_move(context, policy, scenario, {**state, **update}, seed, proposer,
                                     store=store, session_id=session_id, memory_scope=memory_scope, **remaining)
        except Exception as exc:
            candidate = {"error": f"{type(exc).__name__}: {exc}", "operator": "proposal_failed", "usage": {}}
        if uses_tools:
            sessions = store.entries("agent", session_id + "/")
            if limited:
                candidate["proposal_call_limit"] = remaining["remaining_calls"]
            candidate["usage"] = summarize_sessions(sessions)
            candidate["usage"]["role_model_calls"] = sum(
                len(s.get("calls", ())) for s in sessions if s.get("agent") in {"MultiScenarioEvaluation", "Review"})
            work = store.load("proposal", session_id) or {}
            candidate["weight_feedback"] = work.get("last_weight_feedback")
            candidate["ineffective_weights"] = len(work.get("ineffective_weights", ()))
            candidate["repeated_diagnostics"] = work.get("repeated_diagnostics", 0)
            candidate["duplicate_layout_proposals"] = work.get("duplicate_layout_proposals", 0)
            candidate["agent_trace"] = [{k: s.get(k) for k in ("session_id", "agent", "parent", "status", "events", "output")}
                                        for s in sessions]
            candidate["candidate_budget_exhausted"] = any(s.get("status") == "budget_exhausted"
                                                          and s.get("agent") == "PhasedDecisionMaking" for s in sessions)
            candidate["input_budget_exhausted"] = any(s.get("budget_reason") == "input_tokens" for s in sessions)
            candidate["collaboration"] = work.get("collaboration")
            if adaptive and candidate.get("error"):
                candidate["matched_experiences"] = work.get("matched_experiences", [])
        return {**update, "candidate": candidate}

    def evaluate(state):
        candidate = state["candidate"]
        attempt = state["attempt"] + 1
        evaluations = _evaluation_count(state)
        evaluated_layouts = state.get("evaluated_layouts", [])
        evaluated = False
        accepted = False
        feedback = None
        before = state["best_result"]["utility"]
        row = {"attempt": attempt, "operator": candidate["operator"], "usage": candidate.get("usage", {}),
               "parent_plan": state["best_plan"], "parent_utility": before,
               "policy_version": policy.version, "reason": candidate.get("reason", "")}
        if "agent_trace" in candidate:
            row["agent_trace"] = candidate["agent_trace"]
        if "proposal_call_limit" in candidate:
            row["proposal_call_limit"] = candidate["proposal_call_limit"]
        if candidate.get("agent_error"):
            row["agent_error"] = candidate["agent_error"]
        if candidate.get("collaboration"):
            row["collaboration"] = candidate["collaboration"]
        if adaptive:
            row.update(layout_revision=state["layout_revision"], conditions_before=state["operation_conditions"],
                       matched_experiences=candidate.get("matched_experiences", []),
                       used_experiences=candidate.get("used_experiences", []),
                       cited_experience=candidate.get("cited_experience"),
                       cited_advice=candidate.get("cited_advice"), used_role_advice=candidate.get("used_role_advice"),
                       repeated_diagnostics=candidate.get("repeated_diagnostics", 0),
                       duplicate_layout_proposals=candidate.get("duplicate_layout_proposals", 0),
                       ineffective_weights=candidate.get("ineffective_weights", 0),
                       candidate_budget_exhausted=candidate.get("candidate_budget_exhausted", False))
        update = {}
        try:
            if "error" in candidate:
                raise ValueError(candidate["error"])
            plan = _plan(candidate["plan"])
            emit("candidate.proposed", attempt=attempt, operator=candidate["operator"],
                 changes=changes(state["best_plan"], plan), weights=candidate.get("weights"))
            if candidate["operator"] == "finish":
                result = state["best_result"]
            else:
                key = layout_key(plan) if uses_tools or adaptive else None
                if key in evaluated_layouts:
                    if adaptive:
                        row["duplicate_layout_proposals"] += 1
                    raise ValueError("该分阶段布局已评价")
                result = candidate.get("evaluation") or evaluate_plan(context, plan, scenario)
                feedback = candidate_feedback(candidate["operator"], state["best_weights"], candidate["weights"],
                                              state["best_result"], result, targets=targets)
                evaluated = True
                evaluations += 1
                if key is not None:
                    evaluated_layouts = evaluated_layouts + [key]
                accepted = feedback["status"] == "accepted"
                row.update(decision_evidence(state["best_plan"], plan, state["best_result"], result))
            row.update(candidate_plan=plan, utility=result["utility"], delta=result["utility"] - before,
                       diagnostics=diagnostic_summary(context, result))
            if accepted:
                update.update(best_plan=plan, best_weights=candidate["weights"], best_result=result)
                if uses_tools:
                    update["layout_diagnostics"] = None
                if adaptive:
                    update.update(layout_revision=state["layout_revision"] + 1, operation_conditions=None)
        except (ValueError, KeyError, TypeError) as exc:
            row["error"] = str(exc)
        stalled = 0 if accepted else state["stalled"] + int(candidate["operator"] != "finish")
        weight_feedback = feedback if feedback and feedback["operator"] == "weights" else candidate.get("weight_feedback")
        if feedback:
            row["feedback"] = feedback
        if weight_feedback and weight_feedback != feedback:
            row["weight_feedback"] = weight_feedback
        row.update(accepted=accepted, evaluated=evaluated, evaluations=evaluations,
                   best_utility=update.get("best_result", state["best_result"])["utility"])
        budget_used = evaluations if uses_tools else attempt
        stop = "budget_exhausted" if budget_used >= max_evaluations else "no_effective_improvement" if stalled >= policy.stop_after else ""
        if candidate.get("finish"):
            remaining_gaps = quality_gaps(state["best_result"], targets)
            if (remaining_gaps and not stop and role_feedback and candidate.get("repair_possible")
                    and state.get("reviewed_revision") != state["layout_revision"] and not candidate.get("stop_reason")):
                update["reviewed_revision"] = state["layout_revision"]
                feedback = {"status": "review_required", "quality_gaps": remaining_gaps,
                            "operator": "finish", "utility_delta": None}
                row["feedback"] = feedback
            else:
                stop = candidate.get("stop_reason") or "agent_finished"
        if targets and role_feedback and uses_tools:
            from src.review_agent import ReviewAgent
            row["review"] = ReviewAgent.review_step(state["best_result"], update.get("best_result", state["best_result"]),
                                                   targets, row)
        if targets and not quality_gaps(update.get("best_result", state["best_result"]), targets):
            stop = "quality_target_met"
            from rcpp_core.task_usage import current_task_usage
            if meter := current_task_usage():
                meter.target_reached(scenario)
        if adaptive and proposer and not stop:
            used = [r.get("usage", {}) for r in (*state["trace"], row)]
            if (candidate.get("input_budget_exhausted") or sum(x.get("model_calls", 1) for x in used) >= max_model_calls
                    or sum(x.get("prompt_tokens", 0) for x in used) >= max_input_tokens):
                stop = "planning_budget_exhausted"
        if limit_search and not stop:
            stop = low_yield_stop(state["trace"], row)
        if "review" in row and stop and stop != "quality_target_met":
            row["review"]["next_action"] = "stop"
            row["review"]["stop_reason"] = stop
        return {**update, "attempt": attempt, "stalled": stalled, "trace": state["trace"] + [row], "stop_reason": stop,
                "evaluations": evaluations, "evaluated_layouts": evaluated_layouts,
                "last_candidate_feedback": feedback or state.get("last_candidate_feedback"),
                "last_weight_feedback": weight_feedback or state.get("last_weight_feedback")}

    initial_state = {"attempt": 0, "best_plan": initial, "best_weights": policy.weights,
                     "evaluations": 0, "evaluated_layouts": [layout_key(initial)] if uses_tools or adaptive else [],
                     "best_result": baseline, "baseline_result": baseline, "stalled": 0,
                     "trace": [], "stop_reason": "", "identity": {"thread_id": thread_id}, "policy": policy.to_dict()}
    if task:
        initial_state.update(quality_targets=targets, event=event, role_feedback=role_feedback,
                             max_evaluations=max_evaluations, scenario_evidence=list(scenario_evidence))
    if adaptive:
        initial_state.update(layout_revision=0, operation_conditions=None)
    coordinator = StageCoordinator({"Propose": propose, "Review": evaluate},
        {"Propose": "Review", "Review": lambda s: None if s["stop_reason"] else "Propose"},
        "Propose", store, namespace="planning", definition=identity)
    try:
        saved = coordinator.snapshot(thread_id)
        current = saved["state"] if saved else initial_state
        emit("plan.initialized", scenario=scenario, policy=policy.version, task=thread_id,
             budget=max_evaluations, attempts=current["attempt"], evaluations=current["evaluations"],
             plan=current["best_plan"], utility=current["best_result"]["utility"],
             weights=current["best_weights"], points={c.rps_id: c.coordinates for c in context.candidates})
        state = coordinator.run(thread_id, initial_state, max_steps=max_steps)["state"]
        emit("search.ended", reason=state.get("stop_reason") or "paused", attempts=state["attempt"],
             utility=state["best_result"]["utility"])
    finally:
        store.close()
    trace = json.loads(json.dumps(retained_changes(state["trace"], state["best_plan"])))
    usage = {key: sum(float(r.get("usage", {}).get(key, 0) or 0) for r in trace)
             for key in ("prompt_tokens", "completion_tokens", "cost_usd")}
    if any(r.get("usage", {}).get("cost_usd", 0) is None for r in trace):
        usage["cost_usd"] = None
    if adaptive:
        scored = _evaluation_count(state)
        usage.update(tool_calls=sum(r["usage"].get("tool_calls", 0) for r in trace),
                     input_tokens_per_scored_candidate=usage["prompt_tokens"] / scored if scored else None,
                     repeated_diagnostics=sum(r["repeated_diagnostics"] for r in trace),
                     duplicate_layout_proposals=sum(r.get("duplicate_layout_proposals", 0) for r in trace),
                     ineffective_weight_proposals=sum(r["ineffective_weights"] for r in trace),
                     role_model_calls=sum(r["usage"].get("role_model_calls", 0) for r in trace),
                     reused_role_advice=sum(bool((r.get("collaboration") or {}).get("reused")) for r in trace),
                     attempts_exhausted_before_scoring=sum(r["candidate_budget_exhausted"] and not r["evaluated"]
                                                           for r in trace),
                     accepted_role_advice=sum(bool(r.get("used_role_advice") and r["accepted"]) for r in trace))
    return {"plan": json.loads(json.dumps(state["best_plan"])), "weights": state["best_weights"],
            **({"task_event": event, "quality_targets": targets, "quality_gaps": quality_gaps(state["best_result"], targets),
                "initial_plan": initial} if task else {}),
            "initial_weights": state["policy"]["weights"], "policy_version": policy.version,
            "evaluation": state["best_result"], "baseline": state["baseline_result"],
            "delta_utility": state["best_result"]["utility"] - state["baseline_result"]["utility"],
            "attempts": state["attempt"], "evaluations": _evaluation_count(state), "stop_reason": state["stop_reason"] or "paused",
            "last_candidate_feedback": state.get("last_candidate_feedback"),
            "last_weight_feedback": state.get("last_weight_feedback"),
            "trace": trace, "usage": usage, "last_review": trace[-1].get("review") if trace else None,
            "model_calls": sum(r.get("usage", {}).get("model_calls", 0 if uses_tools else 1) for r in trace) if proposer else 0,
            "elapsed_ms": (perf_counter() - started) * 1000}


def replay_trace(trace, indices):
    """仅揭示历史已执行的候选，遵守父方案依赖。"""
    revealed = []
    known_plans = {json.dumps(trace[0]["parent_plan"], sort_keys=True)} if trace else set()
    for i in indices:
        if i < 0 or i >= len(trace) or i in revealed:
            raise ValueError("回放只能选择已记录且未揭示的尝试")
        row = trace[i]
        if json.dumps(row["parent_plan"], sort_keys=True) not in known_plans:
            raise ValueError("须先揭示父方案")
        revealed.append(i)
        if "candidate_plan" in row:
            known_plans.add(json.dumps(row["candidate_plan"], sort_keys=True))
    return [trace[i] for i in revealed]


def optimize_policy(development_tasks, validation_tasks, policy=None, *, seed=42, rounds=5,
                    max_evaluations=50, proposer=None, policy_proposer=None, state_path=None,
                    scenario_initial_weights=None, max_model_calls=None, max_input_tokens=None):
    """开发反馈产生策略，独立验证选优；测试任务不进入接口。"""
    if not development_tasks or not validation_tasks:
        raise ValueError("须分别提供开发任务和验证任务")
    if not 1 <= rounds <= 5:
        raise ValueError("策略搜索最多5轮")
    dev = set(development_tasks)
    val = set(validation_tasks)
    if dev & val:
        raise ValueError("开发任务和验证任务标识重叠")
    dev_zones = {g for c, _ in development_tasks.values() for g in c.zone_demand_kwh}
    val_zones = {g for c, _ in validation_tasks.values() for g in c.zone_demand_kwh}
    if dev_zones & val_zones:
        raise ValueError("开发任务和验证任务的OD分区重叠")
    if scenario_initial_weights is not None:
        from rcpp_core.planning_policy_evolution import optimize_scenarios

        return optimize_scenarios(development_tasks, validation_tasks, initial_weights=scenario_initial_weights,
                                  policy=policy, seed=seed, rounds=rounds, max_evaluations=max_evaluations,
                                  proposer=proposer, policy_proposer=policy_proposer, state_path=state_path,
                                  max_model_calls=max_evaluations * 8 if max_model_calls is None else max_model_calls,
                                  max_input_tokens=(DEFAULT_PLANNING_INPUT_TOKENS if max_input_tokens is None
                                                    else max_input_tokens))
    incumbent = policy or PlanningPolicy()
    initial_policy = incumbent
    path = Path(state_path) if state_path else None
    identity = {"development": {k: [c.to_dict(), s] for k, (c, s) in development_tasks.items()},
                "validation": {k: [c.to_dict(), s] for k, (c, s) in validation_tasks.items()},
                "seed": seed, "rounds": rounds, "budget": max_evaluations,
                "initial_policy": initial_policy.to_dict(), "llm": proposer is not None,
                "policy_llm": policy_proposer is not None}
    identity = json.loads(json.dumps(identity))
    history, stalls = [], 0
    if path and path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved["identity"] != identity:
            raise ValueError("策略续跑配置与原任务不一致")
        incumbent = PlanningPolicy.from_dict(saved["policy"])
        history, stalls = saved["history"], saved["stalls"]
    elif path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"identity": identity, "policy": incumbent.to_dict(), "history": [], "stalls": 0}, ensure_ascii=False), encoding="utf-8")

    def assess(candidate, tasks):
        runs = {}
        for name, (c, s) in tasks.items():
            cache = path.parent / (path.stem + "_tasks") / candidate.version / (name.replace("/", "_") + ".json") if path else None
            if cache and cache.exists():
                runs[name] = json.loads(cache.read_text(encoding="utf-8"))
                continue
            runs[name] = optimize_plan(c, s, candidate, seed=seed, max_evaluations=max_evaluations, proposer=proposer,
                                      checkpoint_path=cache.with_suffix(".sqlite") if cache else None, thread_id=name)
            if cache:
                cache.parent.mkdir(parents=True, exist_ok=True)
                temp = cache.with_suffix(".tmp")
                temp.write_text(json.dumps(runs[name], ensure_ascii=False), encoding="utf-8")
                temp.replace(cache)
        return sum(r["evaluation"]["utility"] for r in runs.values()) / len(runs), runs

    if history and stalls >= 2:
        return {"policy": incumbent.to_dict(), "history": history,
                "validation_score": history[-1]["validation_score"], "stop_reason": "validation_stalled"}
    validation_score = history[-1]["validation_score"] if history else assess(incumbent, validation_tasks)[0]
    for round_id in range(len(history), rounds):
        if stalls >= 2:
            break
        _, feedback = assess(incumbent, development_tasks)
        candidates = []
        for index in range(2):
            version = f"r{round_id + 1}-c{index + 1}"
            if version == initial_policy.version:
                version = f"next-{version}"
            try:
                if policy_proposer:
                    compact_feedback = {name: {
                        "diagnostics": diagnostic_summary(development_tasks[name][0], run["evaluation"]),
                        "delta_utility": run["delta_utility"],
                        "operator_gains": {op: [r.get("delta", 0) for r in run["trace"] if r["operator"] == op]
                                           for op in incumbent.operators},
                        "last_weight_feedback": run.get("last_weight_feedback"),
                        "stop_reason": run["stop_reason"]} for name, run in feedback.items()}
                    response = policy_proposer({"kind": "policy", "policy": incumbent.to_dict(),
                                                "development_feedback": compact_feedback, "history": history,
                                                "version": version})
                    allowed = {"weights", "operators", "switch_after", "stop_after", "weight_step", "guidance", "hypothesis", "tool_guidance"}
                    if set(response) - allowed:
                        raise ValueError("候选策略包含可改范围以外的字段")
                    text = (str(response.get("guidance", "")) + str(response.get("hypothesis", "")) +
                            json.dumps(response.get("tool_guidance", {}), ensure_ascii=False))
                    if any(c.rps_id in text for ctx, _ in development_tasks.values() for c in ctx.candidates):
                        raise ValueError("通用策略不得包含开发任务的泊位标识")
                    candidate = replace(incumbent, **response, version=version, parent_version=incumbent.version)
                else:
                    rng = random.Random(seed + round_id * 2 + index)
                    rows = [list(x) for x in incumbent.weights]
                    t = rng.randrange(3)
                    a, b = rng.sample(range(5), 2)
                    step = min(rows[t][a], incumbent.weight_step)
                    rows[t][a] -= step
                    rows[t][b] += step
                    # 用开发轨迹的操作边际收益安排下一版本的搜索优先次序。
                    gains = {op: [row.get("delta", 0) for run in feedback.values() for row in run["trace"] if row["operator"] == op]
                             for op in incumbent.operators}
                    order = tuple(sorted(gains, key=lambda op: (-sum(gains[op]) / max(1, len(gains[op])), op)))
                    if index:
                        order = tuple(reversed(order))
                    candidate = replace(incumbent, weights=tuple(tuple(x) for x in rows), operators=order,
                                        version=version, parent_version=incumbent.version,
                                        hypothesis="根据开发任务的操作收益调整顺序，并测试一次权重转移")
                emit("policy.proposed", version=version, parent=incumbent.version, round=round_id + 1,
                     operators=candidate.operators, weights=candidate.weights)
                dev_score, _ = assess(candidate, development_tasks)
                score, runs = assess(candidate, validation_tasks)
                usage = {k: (sum(r["usage"][k] for r in runs.values())
                             if all(r["usage"][k] is not None for r in runs.values()) else None)
                         for k in ("prompt_tokens", "completion_tokens", "cost_usd")}
                emit("policy.validated", version=version, development=dev_score, validation=score)
                candidates.append({"policy": candidate.to_dict(), "development_score": dev_score,
                                   "validation_score": score,
                                   "usage": usage})
            except Exception as exc:
                emit("policy.rejected", version=version, reason=type(exc).__name__)
                candidates.append({"version": version, "error": f"{type(exc).__name__}: {exc}"})
        valid = [c for c in candidates if "validation_score" in c]
        winner = max(valid, key=lambda c: c["validation_score"]) if valid else None
        accepted = bool(winner and winner["validation_score"] > validation_score + 1e-4)
        if accepted:
            incumbent = PlanningPolicy.from_dict(winner["policy"])
            validation_score = winner["validation_score"]
            stalls = 0
        else:
            stalls += 1
        emit("policy.selected", round=round_id + 1, version=incumbent.version, accepted=accepted,
             validation=validation_score)
        history.append({"round": round_id + 1, "candidates": candidates, "accepted": accepted,
                        "retained_version": incumbent.version, "validation_score": validation_score})
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps({"identity": identity, "policy": incumbent.to_dict(), "history": history, "stalls": stalls}, ensure_ascii=False), encoding="utf-8")
            tmp.replace(path)
    return {"policy": incumbent.to_dict(), "history": history, "validation_score": validation_score,
            "stop_reason": "validation_stalled" if stalls >= 2 else "round_budget_exhausted"}
