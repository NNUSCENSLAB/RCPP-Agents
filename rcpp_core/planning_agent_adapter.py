"""业务Agent与冻结布局优化的接口。"""
from dataclasses import replace
import json
import os

from configs.config import PlanningPhase
from rcpp_core.planning_metrics import DIMENSIONS, evaluate_plan, ranked_plan, validate_weights
from rcpp_core.planning_experience import initialize_scenario_policy
from rcpp_core.planning_search import PlanningPolicy, optimize_plan


def _phase_weights(rows):
    return {f"phase{t + 1}": dict(zip(DIMENSIONS, row)) for t, row in enumerate(validate_weights(rows))}


def _save_weights(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


def _initialize_weights(agent, scenario, scenario_weights, scenario_weighting, instruction, time_horizon, path,
                        context=None):
    """保存并复用当前任务的情景依据和三阶段初值。"""
    policy = PlanningPolicy.from_dict(instruction["planning_policy"])
    method = instruction.get("planning_policy_source", "ahp")
    definition = {"scenario": scenario, "scenario_mcda_weights": scenario_weights,
                  "scenario_weighting": scenario_weighting, "policy": policy.to_dict(),
                  "method": method, "time_horizon": time_horizon,
                  "weight_source": os.getenv("RCPP_WEIGHT_SOURCE", "cached")}
    definition = json.loads(json.dumps(definition))
    if path.exists():
        record = json.loads(path.read_text(encoding="utf-8"))
        if record["definition"] != definition:
            raise ValueError("权重初始化条件与当前运行记录不一致")
        rows = [record["phase_initial_weights"][f"phase{t + 1}"] for t in range(3)]
        if record.get("bound_search_policy") is not None:
            policy = PlanningPolicy.from_dict(record["bound_search_policy"])
        return replace(policy, weights=validate_weights(rows)), record

    phase_weighting = {}
    if method == "selected_policy" and policy.scenarios is None and not (
            context and context.quality_crs and instruction.get("planning_policy_provenance")):
        rows = policy.weights
    elif method in {"ahp", "selected_policy"}:
        rows = []
        for t, phase in enumerate(PlanningPhase):
            result = agent.llm_ahp_tool.run(kind="phase", scenario=scenario,
                scenario_weights=scenario_weights, time_horizon=time_horizon, phase=phase)
            phase_weighting[f"phase{t + 1}"] = {
                "weights": result["weights"], "pairwise_matrix": result.get("pairwise_matrix"),
                "consistency_ratio": result.get("consistency_ratio"),
                "reasoning": result.get("reasoning", ""), "source": result.get("source", "llm")}
            rows.append(result["weights"])
        policy = (PlanningPolicy(scenarios={}) if policy.scenarios is None and method == "selected_policy" else policy)
        policy = replace(policy, weights=validate_weights(rows))
    else:
        raise ValueError("初始权重来源须为ahp或selected_policy")
    ahp = validate_weights(rows)
    applications = []
    if context is not None and (policy.scenarios is not None or (method == "ahp" and context.quality_crs)):
        policy = replace(policy, scenarios=policy.scenarios or {})
        baseline = evaluate_plan(context, ranked_plan(context, ahp), scenario)
        policy, applications = initialize_scenario_policy(policy, context, scenario, ahp, baseline)
        rows = policy.weights
    record = {"definition": definition, "method": method,
              "scenario_mcda_weights": dict(scenario_weights), "scenario_weighting": scenario_weighting,
              "phase_initial_weights": _phase_weights(rows), "phase_weighting": phase_weighting}
    if policy.scenarios is not None:
        record.update(bound_search_policy=policy.to_dict(), phase_ahp_weights=_phase_weights(ahp),
                      weight_transfers=applications)
    _save_weights(path, record)
    return policy, record


def decision_result(context, search, scenario, year=2025, *, scenario_weights, weight_initialization=None):
    by_id = {c.rps_id: c for c in context.candidates}
    initial = _phase_weights(search["initial_weights"])
    final = _phase_weights(search["weights"])
    phases, scored = [], []
    for t, selected in enumerate(search["plan"]):
        phase = {"phase": f"phase{t + 1}", "selected_rps_ids": list(selected),
                 "selected_count": len(selected), "year": 2025 + t * 2,
                 "initial_weights": initial[f"phase{t + 1}"], "weights": final[f"phase{t + 1}"]}
        phases.append({"phase_tag": f"phase{t + 1}", "phased_strategy": phase,
                       "llm_ahp_phase": (weight_initialization or {}).get("phase_weighting", {}).get(f"phase{t + 1}")})
        for rid in selected:
            c = by_id[rid]
            score = sum(v * w for v, w in zip(c.features[t], search["weights"][t]))
            scored.append({"rps_id": rid, "coordinates": list(c.coordinates),
                           "overall_priority_score": score, "phase": f"phase{t + 1}"})
    return {"combined_phased_strategy": {
                "scenario": scenario, "phases": [p["phased_strategy"] for p in phases],
                "all_selected_rps_ids": sorted(r for rows in search["plan"] for r in rows),
                "quotas_per_phase": list(context.quotas), "instruction_year": year,
                "instruction_phase_tag": f"phase{min(3, max(1, (year - 2025) // 2 + 1))}",
                "policy_version": search["policy_version"], "optimization": search},
            "phase_round": phases, "scored_candidates_memory": scored,
            "scenario_mcda_weights": dict(scenario_weights),
            "phase_initial_weights": initial, "phase_final_weights": final,
            "weight_initialization": weight_initialization or {},
            "mcda_weights": dict(zip(DIMENSIONS, search["weights"][-1]))}


def run_optimized_decision(context, scenario, instruction, *, agent, scenario_weights,
                           scenario_weighting, time_horizon=None, memory_scope=None, review_round=0, prior_scenarios=None):
    from rcpp_core.execution_journal import run_directory
    from rcpp_core.planning_repair import scenario_evidence
    path = run_directory(instruction["run_id"]) / "planning_search.sqlite"
    if review_round:
        path = path.parent / f"review-{review_round + 1}" / path.name
    weights_path = path.with_name("planning_weights.json")
    policy, initialization = _initialize_weights(agent, scenario, scenario_weights, scenario_weighting,
                                                 instruction, time_horizon, weights_path, context)
    model = None
    if instruction.get("planning_execute"):
        from rcpp_core.planning_model import create_planning_model
        model = create_planning_model(instruction.get("planning_model"), instruction.get("planning_provider"),
                                     ledger_path=path.with_name("planning_model_calls.jsonl"))
    search = optimize_plan(context, scenario, policy, seed=int(instruction.get("planning_seed", 42)),
                           max_evaluations=int(instruction.get("planning_evaluations", 50)),
                           checkpoint_path=path, thread_id=instruction["run_id"], proposer=model,
                           memory_scope=memory_scope, max_model_calls=instruction.get("planning_max_model_calls"),
                           max_input_tokens=instruction.get("planning_max_input_tokens"),
                           task=(instruction.get("planning_tasks") or {}).get(scenario),
                           role_feedback=instruction.get("role_feedback", True),
                           scenario_evidence=scenario_evidence(prior_scenarios or {}))
    if model:
        search["usage_this_invocation"] = model.summary()
    initialization["phase_final_weights"] = _phase_weights(search["weights"])
    _save_weights(weights_path, initialization)
    return decision_result(context, search, scenario, int(instruction.get("year", 2025)),
                           scenario_weights=scenario_weights, weight_initialization=initialization)
