from dataclasses import replace
import json
from types import SimpleNamespace

import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import box

from evaluation.agent_comparison import make_difficulty_matrix, evaluate_difficulty_round
from evaluation.agent_comparison_report import difficulty_report
from rcpp_core.planning_demand import capacity_matched_energy, estimate_energy, freeze_activity
from rcpp_core.planning_metrics import SCENARIO_WEIGHTS, FrozenPlanningContext, evaluate_plan, validate_plan
from rcpp_core.planning_search import PlanningPolicy, optimize_plan
from rcpp_core.planning_tasks import prepare_search
from rcpp_core.planning_workflow import create_planning_coordinator
from rcpp_core.run_store import RunStore
from rcpp_core.single_agent import run_single
from rcpp_core.task_usage import TaskUsage, measured_task, model_call, usage_section
from test_agent_runtime import ScriptedModel, final_response, tool_response
from test_scenario_planning_policy import district


@pytest.mark.parametrize("id_column", ["rcpp_rps_id", "ID"])
def test_employment_matrix_bypasses_old_od_in_semantics_and_social_scoring(tmp_path, monkeypatch, id_column):
    from rcpp_core.planning_data import build_context, employment_scores
    from rcpp_core.planning_metrics import DIMENSIONS
    from rcpp_core.semantic_rules import extract_statistical_summary
    from tools.memory_construction_tool.semantic_inference_input_tool import generate_semantic_inference_from_spatialite

    coordinates = [(118.001, 32.005), (118.014, 32.005)]
    points = gpd.points_from_xy(*zip(*coordinates))
    rps = gpd.GeoDataFrame({"ID": ["first", "second"], "rcpp_rps_id": ["road:first", "road:second"],
                            "area": ["gulou"] * 2}, geometry=points, crs=4326)
    ids = tuple(rps[id_column])
    poi = gpd.GeoDataFrame({"name": ["grid"], "category": ["grid"]}, geometry=points[:1], crs=4326)
    zones = gpd.GeoDataFrame({"locations": ["x", "y"]}, crs=4326,
                             geometry=[box(118, 32, 118.01, 32.01), box(118.01, 32, 118.02, 32.01)])
    layers = {"rps": rps, "poi": poi, "review_poi": poi, "od_region": zones}
    reads = []

    def read(area, layer):
        assert area == "gulou" and layer != "od_flow"
        reads.append(layer)
        return layers[layer]

    monkeypatch.setattr("rcpp_core.postgis_spatial.configured", lambda: True)
    monkeypatch.setattr("rcpp_core.postgis_spatial.read_layer", read)
    quality = {"activity_basis": "employment", "activity_weights": {"x": 1., "y": 0.},
               "candidate_zones": dict(zip(ids, ("x", "y"))), "quality_crs": "EPSG:32650",
               "zone_centroids_m": {"x": (500000, 3500000), "y": (501000, 3500000)},
               "phase_quotas": [1, 1, 0], "substation_distances_km": dict.fromkeys(ids, .2),
               "distance_scale_km": .2}
    path = tmp_path / "semantic.json"
    assert generate_semantic_inference_from_spatialite(
        tmp_path, path, "gulou", employment_activity_scores=employment_scores(quality, ids)) == len(ids)
    assert reads == ["rps", "poi"]
    old_memory = {}
    for sample, score in zip(json.loads(path.read_text(encoding="utf-8")), (1., 0.)):
        source = extract_statistical_summary(sample["messages"][0]["content"])
        memory = json.loads(sample["messages"][1]["content"])
        assert "traffic_flow_stats" not in source
        assert memory["rule_facts"]["labels"]["commuting_flow"] == "unknown"
        assert "total_flow" not in memory["rule_facts"]["evidence"]
        assert memory["rule_facts"]["evidence"]["employment_activity_score"] == score
        old_memory[source["rps_id"]] = {"semantic_memory": {"commuting_flow": "Total: 1000000"}}
    candidates = [{"id": rid, "coordinates": point} for rid, point in zip(ids, coordinates)]
    context = build_context(candidates, old_memory, tmp_path, postgis_area="gulou", quality_inputs=quality)
    assert reads == ["rps", "poi", "od_region", "review_poi"]
    assert FrozenPlanningContext.from_dict(context.to_dict()).activity_basis == "employment"
    social = DIMENSIONS.index("social")
    assert [row.features[0][social] for row in context.candidates] == [1., 0.]
    assert dict(context.zone_demand_kwh) == {"x": 0., "y": 0.}


def test_matrix_uses_ahp_even_when_a_published_policy_is_configured(tmp_path, monkeypatch):
    from unittest.mock import MagicMock

    from rcpp_cli import app
    from rcpp_core.planning_policy_release import POLICY_ENV

    def unexpected(*_):
        pytest.fail("共同 AHP 初值的矩阵读取了外部策略")

    monkeypatch.setenv(POLICY_ENV, str(tmp_path / "external-policy.sqlite"))
    monkeypatch.setattr("rcpp_core.planning_policy_release.read_release", unexpected)
    monkeypatch.setattr("rcpp_core.runtime.RCPPAgents", MagicMock())
    monkeypatch.setattr(app, "RUN_ROOT", tmp_path)
    runtimes = []
    def run(_, instruction, __):
        runtimes.append(instruction)
        return {"status": "completed"}
    monkeypatch.setattr(app, "_run_planning_runtime", run)
    path = tmp_path / "matrix.json"
    path.write_text(json.dumps({"design": "p0-difficulty", "engine": {"planning_policy_source": "ahp"},
                               "quality_inputs": {"audit": {"area_proxy_zones": [], "missing_substation_distance_ids": []},
                                                  "phase_quotas": [1, 1, 1]},
                               "raw_candidates": [], "budgets": {},
                               "tasks": [{"pair_id": "test", "scenarios": {"equity_oriented": {}}}]}), encoding="utf8")
    args = app.build_parser().parse_args(["plan", "run", "--area", "gulou", "--comparison-matrix", str(path),
                                         "--comparison-task", "test", "--planning-method", "optimize", "--planning-execute"])
    assert app.command_plan_run(args) == 0
    assert runtimes[0]["planning_policy_source"] == "ahp"
    assert "scenarios" not in runtimes[0]["planning_policy"]


def test_clipped_work_end_and_energy_allocations_keep_zone_ids():
    regions = gpd.GeoDataFrame({"locations": ["a", "b", "outside"]}, crs=4326, geometry=[
        box(118, 32, 118.01, 32.01), box(118.01, 32, 118.02, 32.01), box(118.03, 32, 118.04, 32.01)])
    boundary = gpd.GeoDataFrame(crs=4326, geometry=[box(118, 32, 118.015, 32.01)])
    flows = pd.DataFrame({"origin_loc": ["a", "b", "outside"], "dest_loc": ["b", "a", "a"], "flow": [60, 30, 30]})
    frozen = freeze_activity(regions, flows, boundary, [{"rps_id": "in", "coordinates": (118.012, 32.005)},
        {"rps_id": "out", "coordinates": (118.018, 32.005)}], {"b": {"home": .4, "work": .25}})
    assert frozen["activity_weights"]["a"] == pytest.approx(60)
    assert frozen["activity_weights"]["b"] == 15
    assert frozen["candidate_zones"] == {"in": "b"}
    assert frozen["audit"]["outside_boundary_ids"] == ["out"]
    inputs = {key: {"value": value, "source": "测试数据", "year": 2026} for key, value in {
        "attendance": .5, "car_passenger_share": .8, "occupancy": 2, "ev_share": .5,
        "kwh_per_km": .2, "curb_home_share": .2, "curb_work_share": .3}.items()}
    demand = estimate_energy([("a", "b", 60), ("outside", "a", 30)], frozen["endpoint_shares"],
                             {("a", "b"): 20, ("outside", "a"): 40}, inputs)
    assert demand == pytest.approx({"a": 12, "b": 1.8})
    assert capacity_matched_energy({"a": 30., "b": 50., "c": 11.}, ["x", "y"],
                                   {"x": ["a", "b"], "y": ["a"]}, 40.) == {"a": 30., "b": 40., "c": 0.}


def task_fixture():
    base = district("p0")
    zones = dict.fromkeys(base.zone_demand_kwh, 0.)
    context = replace(base, zone_demand_kwh=zones,
                      activity_weights={"p0-home": 1., "p0-demand": 99.}, reference_low_access_zones=("p0-demand",))
    task = {"reference_plan": [["p0-home-0"], ["p0-demand-0"], ["p0-home-2"]],
            "targets": [{"stage": 2, "metric": "normalized_service_effectiveness", "value": .9}]}
    event = {"stage": 2, "reason": "施工情景", "withdrawn_ids": ["p0-demand-0", "p0-demand-1", "p0-demand-2"]}
    return context, task, event


def test_actually_executes_collaboration_and_uses_weighted_spatial_scoring(tmp_path):
    context, task, event = task_fixture()
    assert FrozenPlanningContext.from_dict(context.to_dict()).activity_weights == context.activity_weights
    scenario = "efficiency_oriented"
    assert "dcr" not in evaluate_plan(context, task["reference_plan"], scenario)["evaluation_weights"]
    complex_task = {**task, "event": event}
    constrained, start, _ = prepare_search(context, complex_task, PlanningPolicy().weights)
    with pytest.raises(ValueError, match="退出"):
        validate_plan(constrained, task["reference_plan"])
    with pytest.raises(ValueError, match="保留"):
        validate_plan(constrained, (("p0-home-3",), *start[1:]))

    def propose(messages, _):
        body = json.loads(messages[1]["content"])
        if "question" in body:
            assert not _
            return final_response(summary="扩张阶段应补足工作端的服务", suggested_operation="replace")
        if not body.get("role_advice"):
            return tool_response("finish_search", {})
        assert body["role_advice"]["role"] == "MultiScenarioEvaluation"
        assert body["role_advice"]["advice"]["suggested_operation"] == "replace"
        return tool_response("replace_candidate", {"stage": 2, "selected_id": start[1][0],
                                                   "candidate_id": "p0-demand-3", "reason": "恢复扩张阶段服务",
                                                   "role_advice_id": body["role_advice"]["advice"]["advice_id"]})

    model = ScriptedModel(propose)
    plan = optimize_plan(context, scenario, task=task, proposer=model, max_evaluations=2)
    assert plan["stop_reason"] == "quality_target_met" and not model.calls
    checkpoint = tmp_path / "plan.sqlite"
    ledger = tmp_path / "usage.jsonl"
    meter = TaskUsage(ledger, 10, 10)
    kwargs = dict(task=complex_task, proposer=model, checkpoint_path=checkpoint, max_evaluations=2)
    with measured_task(meter):
        assert optimize_plan(context, scenario, **kwargs, max_steps=1)["stop_reason"] == "paused"
        completed = optimize_plan(context, scenario, **kwargs)
    assert len(model.calls) == 2
    assert completed["trace"][0]["collaboration"]["advice"]["suggested_operation"] == "replace"
    assert completed["trace"][0]["accepted"] and completed["trace"][0]["feedback"]["stage_deltas"][1]["score"] > 0
    entry = completed["trace"][0]
    assert entry["used_role_advice"] == entry["collaboration"]["advice"]["advice_id"]
    assert entry["layout_changes"] == [{"stage": 2, "removed": [start[1][0]], "added": ["p0-demand-3"]}]
    assert entry["metric_changes"][1]["delta"]["normalized_service_effectiveness"] > 0
    assert entry["retained_in_final"] and completed["usage"]["role_model_calls"] == 1
    assert completed["plan"][:2] == [["p0-home-0"], ["p0-demand-3"]]
    assert not completed["quality_gaps"] and completed["stop_reason"] == "quality_target_met"
    assert TaskUsage.recover(ledger, 10, 10).targets.keys() == {scenario}
    ablated = ScriptedModel(propose)
    control = optimize_plan(context, scenario, task=complex_task, proposer=ablated, role_feedback=False, max_evaluations=2)
    assert len(ablated.calls) == 1 and control["plan"] != completed["plan"]
    assert control["quality_gaps"]


def test_early_submission_gets_bounded_review_repair():
    context, task, event = task_fixture()
    task = {**task, "event": event}
    decision_calls = []

    def respond(messages, _):
        body = json.loads(messages[1]["content"])
        if "question" in body:
            return final_response(summary="补足受影响分区", suggested_operation="replace")
        decision_calls.append(body)
        if len(decision_calls) == 1:
            return tool_response("finish_search", {})
        assert body["last_candidate_feedback"]["status"] == "review_required"
        assert body["role_advice"]["role"] == "Review"
        return tool_response("replace_candidate", {"stage": 2, "selected_id": "p0-home-1", "candidate_id": "p0-demand-3"})

    result = optimize_plan(context, "efficiency_oriented", task=task, proposer=ScriptedModel(respond), max_evaluations=2)
    assert result["trace"][0]["feedback"]["status"] == "review_required"
    assert result["trace"][1]["collaboration"]["role"] == "Review"
    assert result["stop_reason"] == "quality_target_met"
    assert result["trace"][1]["used_role_advice"] is None


def test_grid_repair_keeps_one_consultation_for_the_same_gap():
    context, task, event = task_fixture()
    task = {**task, "event": event, "targets": [
        {"stage": 2, "metric": "mean_substation_distance_km", "value": .55}]}
    context = replace(context, substation_distances_km={
        **context.substation_distances_km, "p0-home-1": .9, "p0-home-3": .75})
    queries = []

    def respond(messages, tools):
        body = json.loads(messages[1]["content"])
        queries.append(body)
        if "question" in body:
            return final_response(summary="换出接网距离较远的车位", suggested_operation="replace")
        advice = body.get("role_advice")
        return tool_response("replace_candidate", {"stage": 2, "selected_id": "p0-home-1" if advice else "p0-home-3",
            "candidate_id": "p0-home-3" if advice else "p0-demand-3",
            **({"role_advice_id": advice["advice"]["advice_id"]} if advice else {})})

    result = optimize_plan(context, "balance_oriented", task=task, proposer=ScriptedModel(respond),
                           max_evaluations=3)
    assert result["stop_reason"] == "quality_target_met"
    assert result["evaluations"] == 2 and len(queries) == 3
    assert result["usage"]["role_model_calls"] == result["usage"]["accepted_role_advice"] == 1
    assert not result["trace"][0]["retained_in_final"] and result["trace"][1]["retained_in_final"]


def test_single_controller_runs_shared_stages_once_and_repairs_all_scenarios(tmp_path, monkeypatch):
    context, task, event = task_fixture()
    context = replace(context, activity_basis="employment")
    scenarios = list(SCENARIO_WEIGHTS)
    from rcpp_core.planning_experience import VerifiedExperience

    experience = VerifiedExperience(stage=2, metric="normalized_service_effectiveness",
        conditions=("concentrated_gap", "target_replacement"), operation="replace", alternative="swap",
        reason="优先补足工作端服务", evidence=[{"task": "independent-validation",
            "stage_score_advantage": .05, "activity_basis": "employment", "score_version": "p0-quality-v2",
            "split": "validation"}])
    policy = PlanningPolicy(scenarios={"efficiency_oriented": {"experiences": [experience.model_dump()]}})
    weights = {"social": .2, "traffic": .2, "technical": .2, "economic": .2, "policy": .2}
    setup = {"global_instruction": {"run_id": "round", "scenarios": scenarios, "scenario": scenarios[0],
             "planning_method": "optimize", "planning_tasks": {s: {**task, "event": event} for s in scenarios}},
             "scenario": scenarios[0], "planning_context": context.to_dict()}
    monkeypatch.setenv("RCPP_RUN_ROOT", str(tmp_path))
    monkeypatch.setattr("rcpp_core.single_agent._initialize_weights", lambda *_: (policy, {}))
    from src.review_agent import ReviewAgent

    def review(state):
        result = ReviewAgent().evaluate_outcomes(state["phased_strategy"], [], evaluation_context=context,
                                                task=setup["global_instruction"]["planning_tasks"][state["scenario"]])
        return {"review_result": result, "workflow_status": "review_completed"}

    def respond(messages, tools):
        names = {row["function"]["name"] for row in tools}
        if "advance_stage" in names:
            return tool_response("advance_stage", {}, call_id=str(len(model.calls)))
        if "begin_search" in names:
            return tool_response("begin_search", {}, call_id=str(len(model.calls)))
        if "replace_candidate" in names:
            return tool_response("replace_candidate", {"stage": 2, "selected_id": "p0-home-1",
                                 "candidate_id": "p0-demand-3", "experience_id": experience.key},
                                 call_id=str(len(model.calls)))
        if "finish_search" in names:
            return tool_response("finish_search", {}, call_id=str(len(model.calls)))
        return final_response(reason="三个情景均已交付")

    model = ScriptedModel(respond)
    with RunStore() as store:
        nodes = {name: lambda _: {} for name in ("TaskOrchestration", "EnvironmentPerception", "SuitabilityAssessment",
                                                "MemoryUpdate", "HumanReview")}
        nodes.update(MultiScenarioEvaluation=lambda _: {"scenario_mcda_weights": weights}, Review=review,
                     PhasedDecisionMaking=lambda s: {"phased_strategy": s["single_decision"]["combined_phased_strategy"]})
        runtime = SimpleNamespace(workflow=create_planning_coordinator(nodes, store=store), _store=store,
                                  phased_decision_making_agent=object(), _memory_repository=None)
        snapshot = run_single(runtime, "round", setup, model=model)
    assert snapshot["status"] == "completed"
    assert [row["stage"] for row in snapshot["events"]].count("EnvironmentPerception") == 1
    results = snapshot["state"]["scenario_results"]
    assert set(results) == set(scenarios) and all(row["review_result"]["passed"] for row in results.values())
    for scenario, row in results.items():
        entry = row["phased_strategy"]["optimization"]["trace"][0]
        assert entry["used_experiences"] == ([experience.key] if scenario == "efficiency_oriented" else [])
        assert entry["layout_changes"][0]["added"] == ["p0-demand-3"]


def test_matrix_and_reports_use_independent_targets_and_all_attempts(tmp_path):
    context, task, event = task_fixture()
    quality = {k: getattr(context, k) for k in ("quality_crs", "zone_centroids_m", "substation_distances_km",
        "activity_weights", "distance_scale_km", "reference_low_access_zones")}
    quality.update(phase_quotas=context.quotas, candidate_zones={c.rps_id: c.zone_id for c in context.candidates})
    raw = [{"rps_id": c.rps_id} for c in context.candidates]
    complete = [["p0-home-0"], ["p0-demand-3"], ["p0-home-2"]]
    specs = {s: {**task, "targets": list(task["targets"]), "feasible_plans": {"standard": task["reference_plan"],
             "complex": complete}} for s in SCENARIO_WEIGHTS}
    specs["equity_oriented"]["targets"].append({"stage": 2, "metric": "gravity_access", "value": 0.})
    specs["balance_oriented"]["targets"].append({"stage": 2, "metric": "mean_substation_distance_km", "value": 1.})
    budget = dict(max_model_calls=5, max_tool_calls=10, planning_max_model_calls=4, planning_max_input_tokens=100,
                  planning_evaluations=3)
    matrix = make_difficulty_matrix(quality, raw, context, [{"id": "test", "event": event, "scenarios": specs}],
                                    repetitions=1, budgets=budget)
    assert len(matrix["tasks"]) == 2 and "feasible_plans" not in str(matrix["tasks"])
    first, second = matrix["tasks"]
    assert first["scenarios"]["balance_oriented"]["targets"] == second["scenarios"]["balance_oriented"]["targets"]
    result = {"stage_trace": [{"stage": phase} for phase in ("TaskOrchestration", "EnvironmentPerception", "SuitabilityAssessment")]
              + [{"stage": phase, "scenario": scenario} for scenario in specs
                 for phase in ("MultiScenarioEvaluation", "PhasedDecisionMaking", "Review")],
              "suitability_evaluations": [{"rps_id": row["rps_id"], "status": "suitable",
                  "rule_results": {r: {"status": "passed"} for r in ("PS-1", "SE-1", "GR-1", "TF-1", "RL-1")}}
                  for row in raw],
              "planning_context": context.to_dict(), "scenario_results": {
                  s: {"phased_strategy": {"scenario": s, "phases": [{"phase": f"phase{i}", "selected_rps_ids": ids}
                     for i, ids in enumerate(complete, 1)], "optimization": {"task_event": event}}} for s in specs}}
    checked = evaluate_difficulty_round(result, matrix, second)
    assert all(not row["issues"] for row in checked.values())
    ledger = tmp_path / "usage.jsonl"
    with measured_task(TaskUsage(ledger, 5, 10)) as meter:
        with model_call("scene", 35) as usage:
            usage["output_tokens"] = 5
        with usage_section("planning"), model_call("planner", 60) as usage:
            usage["output_tokens"] = 15
        for scenario in specs:
            meter.target_reached(scenario)
    usage = TaskUsage.recover(ledger, 5, 10).summary()
    assert usage["input_tokens"] == 95 and usage["planning_input_tokens"] == 60
    rows = [{**usage, "pair_id": entry["pair_id"], "run_kind": "formal", "elapsed_s": 1,
             "scenarios": checked, "arm": arm,
             "status": "timed_out" if entry == second and arm == "single-agent" else "passed"}
            for entry in matrix["tasks"] for arm in ("single-agent", "rcpp-agents")]
    report = difficulty_report(matrix, rows)
    assert report["pass_rate_difference_change"] == 1
    assert report["complex"]["performance"]["single-agent"]["total_tokens"] == 115
    assert not report["complex"]["tokens_to_target"]["planning"]
