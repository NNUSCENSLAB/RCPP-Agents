"""按情景选择经同起点对照支持的规划策略。"""
from rcpp_core.runtime_events import emit
from collections import defaultdict
from dataclasses import replace
import json
from pathlib import Path
from statistics import mean

from rcpp_core.planning_experience import (
    PROTECTED_METRIC_TOLERANCE, ScenarioProposal, ScenarioRules, VerifiedExperience, experience_options,
    initialize_scenario_policy, stage_conditions,
)
from rcpp_core.planning_metrics import evaluate_plan, layout_key, metric_deltas, ranked_plan
from rcpp_core.planning_search import MIN_PLAN_IMPROVEMENT, PlanningPolicy, optimize_plan
from rcpp_core.planning_tasks import gap_cost, quality_gaps
from rcpp_core.planning_repair import action_history

PRIMARY_METRICS = {
    "equity_oriented": ("gravity_access",),
    "efficiency_oriented": ("dcr", "demand_weighted_service_effectiveness"),
    "balance_oriented": ("dcr", "gravity_access", "demand_weighted_service_effectiveness",
                         "mean_substation_distance_km"),
}
METRIC_TOLERANCE = PROTECTED_METRIC_TOLERANCE
MIN_TOKEN_SAVINGS = 0.10


def _save(path, value):
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
        temporary.replace(path)


def _pair_evidence(tasks, baseline_runs, experience, *, split):
    evidence = []
    for name, (context, scenario) in tasks.items():
        run = baseline_runs[name]
        plan, weights, baseline = run["plan"], run["weights"], run["evaluation"]
        targets = run.get("quality_targets", ())
        facts = stage_conditions(context, plan, baseline, scenario, experience.stage, targets=targets,
                                 metric=None if targets else experience.metric)
        options = experience_options(context, plan, weights, facts, experience, baseline=baseline)
        if not {experience.operation, experience.alternative}.issubset(options):
            continue
        stage = experience.stage - 1
        initial_key = layout_key(plan)
        if layout_key(options[experience.operation]) == initial_key:
            continue
        pair = {}
        for operator in (experience.operation, experience.alternative):
            choice = options[operator]
            pair[operator] = (baseline if layout_key(choice) == initial_key
                              else evaluate_plan(context, choice, scenario))
        first, second = pair[experience.operation], pair[experience.alternative]
        protected = [new["normalized_metrics"][key] - old["normalized_metrics"][key]
                     for new, old in zip(first["stages"][stage:], baseline["stages"][stage:])
                     for key in PRIMARY_METRICS[scenario] if key in new.get("normalized_metrics", {})]
        before_gaps = quality_gaps(baseline, targets)
        after_gaps = quality_gaps(first, targets)
        comparison_gaps = quality_gaps(second, targets)
        if (any(gap["stage"] != experience.stage and not any(
                all(old[key] == gap[key] for key in ("stage", "metric"))
                and (old["gap"] is None or (gap["gap"] is not None and gap["gap"] <= old["gap"]))
                for old in before_gaps) for gap in after_gaps)
                or (before_gaps and gap_cost(after_gaps) >= gap_cost(comparison_gaps))):
            return []
        evidence.append({"task": name, "split": split, "stage": experience.stage,
                         "score_version": baseline.get("score_version"),
                         "activity_basis": context.activity_basis,
                         "layout": plan, "weights": weights, "conditions": facts,
                         "operator_layouts": options, "quality_targets": list(targets),
                         "operator_deltas": {op: [
                             {**metric_deltas(row, ref, score["evaluation_weights"]),
                              **({"normalized_service_effectiveness": row["normalized_service_effectiveness"]
                                  - ref["normalized_service_effectiveness"]} if "normalized_service_effectiveness" in row else {})}
                             for row, ref in zip(score["stages"], baseline["stages"])] for op, score in pair.items()},
                         "search_cost": {"model_calls": run["model_calls"], "evaluations": run["evaluations"],
                                         "input_tokens": run["usage"]["prompt_tokens"]},
                         "quality_gaps": {"parent": before_gaps, "preferred": after_gaps,
                                          "alternative": comparison_gaps},
                         "target_zone": facts["target_zone"],
                         "operation": experience.operation, "alternative": experience.alternative,
                         "stage_score_advantage": first["stages"][stage]["score"] - second["stages"][stage]["score"],
                         "utility_advantage": first["utility"] - second["utility"],
                         "primary_metric_delta_floor": min(protected, default=0),
                         "candidate_evaluations": sum(layout_key(choice) != initial_key for choice in (
                             options[experience.operation], options[experience.alternative])),
                         "stage_metric_deltas": [metric_deltas(row, base, first["evaluation_weights"])
                                                 for row, base in zip(first["stages"], second["stages"])]})
    if not evidence or mean(e["stage_score_advantage"] for e in evidence) <= MIN_PLAN_IMPROVEMENT:
        return []
    if any(min(e["stage_score_advantage"], e["primary_metric_delta_floor"]) < -METRIC_TOLERANCE for e in evidence):
        return []
    return evidence


def _choice(incumbent, candidate, scenario, stages, max_calls=None, max_tokens=None):
    score = mean(r["evaluation"]["utility"] for r in candidate.values())
    baseline = mean(r["evaluation"]["utility"] for r in incumbent.values())
    tokens = sum(r["usage"]["prompt_tokens"] for r in candidate.values())
    old_tokens = sum(r["usage"]["prompt_tokens"] for r in incumbent.values())
    protected = []
    for name, run in candidate.items():
        if (max_calls is not None and run["model_calls"] > max_calls
                or max_tokens is not None and run["usage"]["prompt_tokens"] > max_tokens):
            return {"score": score, "input_tokens": tokens, "delta": score - baseline, "accepted": False,
                    "reason": "planning_budget"}
        for stage in stages:
            row = run["evaluation"]["stages"][stage - 1]
            previous = incumbent[name]["evaluation"]["stages"][stage - 1]
            for key in PRIMARY_METRICS[scenario]:
                if key in row.get("normalized_metrics", {}):
                    protected.append(row["normalized_metrics"][key] - previous["normalized_metrics"][key])
    delta = score - baseline
    quality = delta > MIN_PLAN_IMPROVEMENT
    efficient = (abs(delta) <= MIN_PLAN_IMPROVEMENT and old_tokens > 0
                 and tokens <= old_tokens * (1 - MIN_TOKEN_SAVINGS))
    reason = ("primary_metric_regression" if min(protected, default=0) < -METRIC_TOLERANCE else
              "quality" if quality else "efficiency" if efficient else "no_improvement")
    return {"score": score, "input_tokens": tokens, "delta": delta,
            "input_tokens_saved": old_tokens - tokens, "accepted": reason in {"quality", "efficiency"},
            "reason": reason}


def _development_feedback(run):
    trace = run["trace"]
    by_operation = defaultdict(list)
    for row in trace:
        by_operation[row["operator"]].append(row)
    selected = sorted({i for rows in by_operation.values() for i in (
        rows[0]["attempt"], rows[-1]["attempt"],
        max(rows, key=lambda row: row.get("delta", 0))["attempt"])})
    keys = ("layout_revision", "operator", "conditions_before", "delta", "feedback", "weight_feedback",
            "error", "usage", "evaluated", "matched_experiences", "used_experiences", "used_role_advice")
    examples = []
    for revision in dict.fromkeys(row.get("layout_revision") for row in trace):
        trials = action_history(trace, revision)
        if trials:
            examples.append({"layout_revision": revision, "trials": [
                {k: v for k, v in trial.items() if k not in {"removed", "added"}} for trial in trials]})
    return {"score": run["evaluation"]["utility"], "usage": run["usage"], "stop_reason": run["stop_reason"],
            "same_layout_examples": examples[-3:],
            "attempts": [{k: trace[i - 1][k] for k in keys if k in trace[i - 1]} for i in selected]}


def _policy_guidance(policy):
    summary = {}
    for scenario, rules in policy.scenarios.items():
        experiences = []
        for row in rules["experiences"]:
            experience = VerifiedExperience.model_validate(row)
            evidence = [item for item in experience.evidence if item.get("split") != "development"]
            experiences.append({**{k: v for k, v in row.items() if k != "evidence"},
                                "key": experience.key,
                                "support": len(evidence),
                                "stage_score_advantage": mean(e["stage_score_advantage"] for e in evidence)})
        summary[scenario] = {"transfers": rules["transfers"], "experiences": experiences}
    return summary


def optimize_scenarios(development_tasks, validation_tasks, *, initial_weights, policy, seed, rounds,
                       max_evaluations, proposer, policy_proposer, state_path, max_model_calls, max_input_tokens):
    initial = policy if policy and policy.scenarios is not None else PlanningPolicy(scenarios={})
    path = Path(state_path) if state_path else None
    names = sorted({s for _, s in validation_tasks.values()})
    if set(names) != {s for _, s in development_tasks.values()} or set(names) - set(initial_weights):
        raise ValueError("策略开发、验证及 AHP 初值须覆盖相同情景")
    by_scenario = {name: {task: item for task, item in validation_tasks.items() if item[1] == name} for name in names}
    # 为同起点的两项独立评分预留名额，所有验证搜索使用相同剩余预算。
    pair_budget = 2 if max_evaluations >= 3 else 0
    identity = {"initial": initial.to_dict(), "initial_weights": initial_weights, "seed": seed, "rounds": rounds,
                "model": getattr(proposer, "model", None), "provider": getattr(proposer, "provider", None),
                "policy_model": getattr(policy_proposer, "model", None), "budget": max_evaluations,
                "max_model_calls": max_model_calls, "max_input_tokens": max_input_tokens,
                "development": {k: (c.to_dict(), s) for k, (c, s) in development_tasks.items()},
                "validation": {k: (c.to_dict(), s) for k, (c, s) in validation_tasks.items()}}
    identity = json.loads(json.dumps(identity))
    saved = json.loads(path.read_text(encoding="utf-8")) if path and path.exists() else {}
    if saved and saved["identity"] != identity:
        raise ValueError("策略续跑配置与原任务不一致")
    current = PlanningPolicy.from_dict(saved["policy"]) if saved else initial
    history, stalls = saved.get("history", []), saved.get("stalls", 0)
    _save(path, {"identity": identity, "policy": current.to_dict(), "history": history, "stalls": stalls})

    def assess(candidate, tasks, budget, group):
        results = {}
        for name, (context, scenario) in tasks.items():
            cache = (path.parent / f"{path.stem}-scenarios" / group / candidate.version /
                     (name.replace("/", "_") + ".json")) if path else None
            if cache and cache.exists():
                results[name] = json.loads(cache.read_text(encoding="utf-8"))
                continue
            ahp = initial_weights[scenario]
            reference = evaluate_plan(context, ranked_plan(context, ahp), scenario)
            bound, transfers = initialize_scenario_policy(candidate, context, scenario, ahp, reference)
            if cache:
                cache.parent.mkdir(parents=True, exist_ok=True)
            result = optimize_plan(context, scenario, bound, seed=seed, max_evaluations=budget, proposer=proposer,
                                   checkpoint_path=cache.with_suffix(".sqlite") if cache else None, thread_id=name,
                                   max_model_calls=max_model_calls, max_input_tokens=max_input_tokens)
            result["weight_transfers"] = transfers
            results[name] = result
            _save(cache, result)
        return results

    validation_budget = max_evaluations - pair_budget
    if not policy_proposer:
        emit("policy.fixed", version=current.version, reason="using the fixed policy")
    for round_index in range(len(history), rounds if policy_proposer else 0):
        if stalls >= 2:
            break
        development = assess(current, development_tasks, max_evaluations, "development")
        baseline = assess(current, validation_tasks, validation_budget, "validation")
        request = {"kind": "scenario_policy", "scenarios": names, "policy": _policy_guidance(current),
                   "development_feedback": {name: {"scenario": development_tasks[name][1], **_development_feedback(run)}
                                            for name, run in development.items()},
                   "prior_selection": [row["decisions"] for row in history[-2:]],
                   "instruction": "比较同起点试评的分阶段效果，按目标指标、可换条件和反例提炼操作偏好。避免记录具体车位。",
                   "proposal_schema": ScenarioProposal.model_json_schema()}
        candidates = []
        for index in range(2):
            version = f"r{round_index + 1}-c{index + 1}"
            if version == initial.version:
                version = f"next-{version}"
            record_path = path.parent / f"{path.stem}-scenarios" / f"{version}.json" if path else None
            if record_path and record_path.exists():
                proposed = json.loads(record_path.read_text(encoding="utf-8"))
            else:
                try:
                    response = policy_proposer({**request, "version": version,
                                                "other_proposal": candidates[0] if candidates else {}})
                    proposed = response["scenarios"]
                    if set(proposed) - set(names):
                        raise ValueError("模型提议超出验证情景")
                    proposed = {name: ScenarioProposal.model_validate(data).model_dump(mode="json")
                                for name, data in proposed.items()}
                except (KeyError, TypeError, ValueError) as exc:
                    proposed = {"error": str(exc)}
                _save(record_path, proposed)
            candidates.append(proposed)
        decisions, winners = {}, {}
        for index, proposals in enumerate(candidates):
            version = f"r{round_index + 1}-c{index + 1}"
            if version == initial.version:
                version = f"next-{version}"
            if not proposals.keys() & by_scenario.keys():
                emit("policy.rejected", version=version, reason="no applicable scenario proposal")
            for scenario in sorted(proposals.keys() & by_scenario.keys()):
                proposal = ScenarioProposal.model_validate(proposals[scenario])
                tasks = by_scenario[scenario]
                before = {key: baseline[key] for key in tasks}
                prev = ScenarioRules.model_validate(current.scenarios.get(scenario, {}))
                experiences = {e.key: e for e in prev.experiences}
                experience = proposal.experience
                proof = _pair_evidence(tasks, before, experience, split="validation") if experience and pair_budget else []
                if proof:
                    source = {key: task for key, task in development_tasks.items() if task[1] == scenario}
                    origin = _pair_evidence(source, development, experience, split="development")
                    proof = [*proof, *origin] if origin else []
                if proof:
                    verified = VerifiedExperience(**experience.model_dump(), evidence=proof)
                    prior_key = proposal.revises_experience
                    if prior_key and (prior_key not in experiences or experiences[prior_key].stage != experience.stage):
                        emit("policy.rejected", version=version, scenario=scenario, reason="invalid experience revision")
                        decisions[f"{version}/{scenario}"] = {"accepted": False, "reason": "invalid_experience_revision"}
                        continue
                    if prior_key:
                        del experiences[prior_key]
                    experiences[verified.key] = verified
                transfers = prev.transfers if proposal.transfers is None else proposal.transfers
                revised = ScenarioRules(transfers=transfers, experiences=tuple(experiences.values()))
                if revised == prev:
                    emit("policy.rejected", version=version, scenario=scenario, reason="no verified rule change")
                    continue
                rules = revised.model_dump(mode="json")
                candidate = replace(current, version=version, parent_version=current.version,
                                    scenarios={**current.scenarios, scenario: rules})
                emit("policy.proposed", round=round_index + 1, version=version, parent=current.version,
                     scenario=scenario, operators=candidate.operators, transfers=rules.get("transfers"))
                observed = assess(candidate, tasks, validation_budget, "validation")
                changed = set(transfers).symmetric_difference(prev.transfers)
                transfer_used = bool(changed) and any(
                    row["initial_weights"] != before[name]["initial_weights"] for name, row in observed.items())
                experience_used = bool(proof) and any(verified.key in attempt["used_experiences"]
                                                      for row in observed.values() for attempt in row["trace"])
                target_stages = {t.stage for t in changed}
                if proof:
                    target_stages.add(experience.stage)
                decision = _choice(before, observed, scenario, target_stages or {1, 2, 3},
                                   max_model_calls, max_input_tokens)
                decision.update(transfer_used=transfer_used, experience_used=experience_used)
                if (changed and not transfer_used) or (proof and not experience_used):
                    decision.update(accepted=False, reason="strategy_change_not_used")
                emit("policy.validated", version=version, scenario=scenario, **decision)
                decisions[f"{version}/{scenario}"] = decision
                if decision["accepted"]:
                    rank = (decision["reason"] == "quality", decision["delta"], decision["input_tokens_saved"])
                    if scenario not in winners or rank > winners[scenario][0]:
                        winners[scenario] = (rank, rules, decision, version)
        if winners:
            retained = f"s{seed}-r{round_index + 1}"
            if retained == initial.version:
                retained = f"next-{retained}"
            current = replace(current, version=retained, parent_version=current.version,
                              scenarios={**current.scenarios, **{name: row[1] for name, row in winners.items()}})
        stalls = 0 if winners else stalls + 1
        emit("policy.selected", round=round_index + 1, version=current.version, accepted=bool(winners),
             winners={name: row[3] for name, row in winners.items()})
        history.append({"round": round_index + 1, "accepted": bool(winners),
                        "accepted_scenarios": {name: {**row[2], "candidate": row[3]} for name, row in winners.items()},
                        "retained_version": current.version, "decisions": decisions})
        _save(path, {"identity": identity, "policy": current.to_dict(), "history": history, "stalls": stalls})
    published = {}
    for row in history:
        published.update(row["accepted_scenarios"])
    return {"policy": current.to_dict(), "history": history, "scenario_validation": published,
            "validation_score": mean(row["score"] for row in published.values()) if published else None,
            "stop_reason": "validation_stalled" if stalls >= 2 else "round_budget_exhausted"}
