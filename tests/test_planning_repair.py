"""车位证据、分阶段自主决策和评分反馈。"""
from dataclasses import replace
import json

import pytest

from rcpp_core.planning_metrics import evaluate_plan, layout_key
from rcpp_core.planning_quality import stall_contributions
from rcpp_core.planning_experience import VerifiedExperience
from rcpp_core.planning_policy_evolution import _development_feedback
from rcpp_core.planning_repair import access_profile, rank_replacements, scenario_evidence
from rcpp_core.planning_search import optimize_plan, PlanningPolicy
from rcpp_core.planning_tasks import prepare_search, quality_gaps
from rcpp_core.planning_tools import PlanningTools
from rcpp_core.run_store import RunStore
from test_agent_runtime import ScriptedModel, tool_response, final_response
from test_p0_revision import task_fixture
from test_scenario_planning_policy import district


def spatial_case():
    base = district("city")
    rows = tuple(replace(base.candidates[0], rps_id=str(i), coordinates=(118.75 + i * .001, 32.))
                 for i in range(32))
    context = replace(base, candidates=rows, fixed_quotas=(10, 12, 4),
                      reference_low_access_zones=("city-demand",),
                      substation_distances_km={c.rps_id: 1 + .02 * i for i, c in enumerate(rows)})
    plan = [[str(i) for i in range(a, b)] for a, b in [(0, 10), (10, 22), (22, 26)]]
    before = evaluate_plan(context, plan, "balance_oriented")
    targets = [{"stage": t, "metric": metric, "value": value} for t in [2, 3] for metric, value in
               [("gravity_access", 19.99), ("normalized_service_effectiveness", .2),
                ("mean_substation_distance_km", 2.)]]
    return context, plan, before, targets


def test_offline_experience_replay_matches_evaluator_including_21st_nearest():
    context, plan, before, targets = spatial_case()
    # 目标区没有候选，外区可服务目标区。移出前 20 个车位须计算顺位递补。
    assert not any(c.zone_id in context.low_access_zones for c in context.candidates)
    options, stats = rank_replacements(context, plan, before, targets, 2, plan[1], ["26", "27", "31"], limit=3)
    assert stats["pairs"] == 36 and stats["elapsed_ms"] >= 0
    assert len({item["candidate_id"] for item in options}) == 3
    assert options[0]["candidate_id"] == "31"
    assert options[0]["benefit_zone"] == "city-demand"
    assert access_profile(context, plan) == pytest.approx(
        [stage["normalized_metrics"]["gravity_access"] for stage in before["stages"]])
    for item in options:
        revised = [row.copy() for row in plan]
        revised[1][revised[1].index(item["selected_id"])] = item["candidate_id"]
        actual = evaluate_plan(context, revised, "balance_oriented")
        for margin, target in zip(item["estimated_margins"], targets, strict=True):
            phase = target["stage"] - 1
            key = target["metric"]
            def value(score):
                row = score["stages"][phase]
                return row[key] if key in row else row["metrics"][key]
            assert margin["delta"] == pytest.approx(value(actual) - value(before), abs=1e-8)
            sign = -1 if key == "mean_substation_distance_km" else 1
            assert margin["margin"] == pytest.approx(sign * (value(actual) - target["value"]), abs=1e-8)


def test_review_replans_without_repeating_a_scored_move_or_resetting_budget(tmp_path):
    context, task, event = task_fixture()
    task = {**task, "event": event}
    requests = []
    consultations = []
    def respond(messages, tools):
        body = json.loads(messages[1]["content"])
        if "question" in body:
            consultations.append(body)
            return final_response(summary="选择另一种替换", suggested_operation="replace")
        requests.append(body)
        if len(requests) == 1:
            return tool_response("finish_search", {})
        candidate = "p0-home-3" if len(requests) == 2 else "p0-demand-3"
        choice = body.get("role_advice", {}).get("advice", {})
        return tool_response("replace_candidate", {"stage": 2, "selected_id": "p0-home-1", "candidate_id": candidate,
                                                   "role_advice_id": choice.get("advice_id")})
    model = ScriptedModel(respond)
    kwargs = dict(task=task, proposer=model, max_evaluations=2, max_model_calls=6,
                  checkpoint_path=tmp_path / "repair.sqlite")
    partial = optimize_plan(context, "efficiency_oriented", **kwargs, max_steps=4)
    assert partial["stop_reason"] == "paused"
    result = optimize_plan(context, "efficiency_oriented", **kwargs)
    assert result["stop_reason"] == "quality_target_met"
    assert result["evaluations"] == 2 and result["model_calls"] == len(model.calls) == 6
    assert [q["role_advice"]["role"] for q in requests] == ["MultiScenarioEvaluation", "Review", "MultiScenarioEvaluation"]
    assert requests[0]["quality_gaps"][0]["direction"] == "increase"
    assert [req["evaluations_left"] for req in requests] == [2, 2, 1]
    assert requests[2]["review"]["next_action"] == "replan"
    assert requests[2]["trial_outcomes"][0]["added"] == ["p0-home-3"]
    assert consultations[2]["review"]["rejected_move"][0]["added"] == ["p0-home-3"]
    assert requests[2]["stages"][1]["stall_evidence"] == requests[0]["stages"][1]["stall_evidence"]
    assert result["last_review"]["next_action"] == "complete"
    assert "preselection" not in result
    assert result["trace"][-1]["used_role_advice"] and result["trace"][-1]["retained_in_final"]
    assert result["trace"][-1]["layout_changes"][0]["added"] == ["p0-demand-3"]
    evidence = scenario_evidence({"efficiency_oriented": {"phased_strategy": {"optimization": result}}})
    assert [row["accepted"] for row in evidence] == [False, True]
    assert all(row["scenario"] == "efficiency_oriented" for row in evidence)
    summary = _development_feedback(result)["same_layout_examples"]
    assert [trial["accepted"] for trial in summary[0]["trials"]] == [False, True]
    assert "p0-home" not in json.dumps(summary)


def test_combined_replacements_are_atomic_and_only_score_once():
    context, plan, before, targets = spatial_case()
    task = {"reference_plan": plan, "targets": targets}
    def respond(messages, tools):
        return tool_response("replace_candidate", {"stage": 2, "selected_id": "10", "candidate_id": "31",
                             "additional": {"selected_id": "11", "candidate_id": "30"}})
    result = optimize_plan(context, "balance_oriented", task=task, proposer=ScriptedModel(respond),
                           role_feedback=False, max_evaluations=1)
    assert result["evaluations"] == 1 and result["usage"]["role_model_calls"] == 0
    assert result["trace"][0]["layout_changes"] == [{"stage": 2, "removed": ["10", "11"], "added": ["30", "31"]}]
    assert result["plan"][0] == plan[0] and result["trace"][0]["accepted"]
    assert result["trace"][0]["metric_changes"][2]["delta"]["gravity_access"] > 0


def test_no_stale_role_instruction_when_same_gap_persists():
    context, plan, before, targets = spatial_case()
    # 此处故意选离目标区更远的车位，观察同一布局上的反馈。
    plan[1][-4:] = ["28", "29", "30", "31"]
    requests = []
    def respond(messages, tools):
        body = json.loads(messages[1]["content"])
        if "question" in body:
            return final_response(summary="换点", suggested_operation="replace", selected_id="31", candidate_id="21")
        requests.append(body)
        return tool_response("replace_candidate", {"stage": 2, "selected_id": str(32-len(requests)),
                                                    "candidate_id": "21"})
    result = optimize_plan(context, "balance_oriented", task={"reference_plan": plan, "targets": targets},
                           proposer=ScriptedModel(respond), max_evaluations=4)
    assert len(requests) == 4
    assert "role_advice" not in requests[3] and result["usage"]["reused_role_advice"] == 0
    assert [row["added"] for row in requests[2]["trial_outcomes"]] == [["21"], ["21"]]
    assert all(not row["accepted"] for row in result["trace"])
    assert result["usage"]["role_model_calls"] == 3
    assert result["usage"]["duplicate_layout_proposals"] == 0


def test_locked_stage_and_ineligible_or_already_scored_candidates():
    base, task, event = task_fixture()
    context, plan, _ = prepare_search(base, {**task, "event": event}, PlanningPolicy().weights)
    score = evaluate_plan(context, plan, "efficiency_oriented")
    targets = task["targets"]
    assert quality_gaps(score, targets)
    parent = {"best_plan": plan, "best_result": score, "best_weights": PlanningPolicy().weights,
              "quality_targets": targets, "evaluated_layouts": [layout_key(plan)], "trace": []}
    with RunStore() as store:
        tools = PlanningTools(context, PlanningPolicy(), "efficiency_oriented", parent, None, store, "one")
        locked = tools.list_replacement_options(1)
        assert locked["selected"] == locked["available"] == []
        facts = tools.list_replacement_options(2)
        assert {row["rps_id"] for row in facts["selected"]} == set(plan[1])
        available = {row["rps_id"] for row in facts["available"]}
        assert "p0-demand-3" in available
        assert available.isdisjoint(event["withdrawn_ids"])
        with pytest.raises(ValueError):
            tools.replace_candidate(2, plan[1][0], "p0-demand-3", additional={
                "selected_id": plan[1][0], "candidate_id": "p0-home-3"})
        assert not tools.work.get("candidate")


def test_external_stall_experience_retrieval_and_cross_scenario_risk():
    context, plan, _, targets = spatial_case()
    experience = VerifiedExperience(stage=2, conditions=("concentrated_gap",),
        excluded_conditions=("target_replacement",), metric="gravity_access", operation="replace",
        alternative="weights", reason="在相邻分区寻找能服务目标区的车位",
        weight_probe={"stage": 2, "source": "technical", "target": "social", "amount": .01},
        evidence=[{"task": "dev", "split": "development", "stage_score_advantage": .4},
                  {"task": "validation", "split": "validation", "stage_score_advantage": .02}])
    policy = PlanningPolicy(scenarios={"balance_oriented": {"experiences": [experience.model_dump()]}})
    observations = [{"scenario": "equity_oriented", "stage": stage, "metric": "gravity_access",
                     "operation": "replace", "accepted": False} for stage in (1, 2)]
    requests = []
    def respond(messages, tools):
        body = json.loads(messages[1]["content"])
        requests.append(body)
        assert "current_example" not in body["planning_experiences"][0]
        facts = body["stages"][1]["stall_evidence"]
        old = max(facts["selected"], key=lambda c: c["focus_distance_km"])
        new = min(facts["available"], key=lambda c: c["focus_distance_km"])
        return tool_response("replace_candidate", {"stage": 2, "selected_id": old["rps_id"],
                             "candidate_id": new["rps_id"], "experience_id": experience.key})
    result = optimize_plan(context, "balance_oriented", policy, task={"reference_plan": plan, "targets": targets},
                           scenario_evidence=observations, role_feedback=False, max_evaluations=1,
                           proposer=ScriptedModel(respond))
    assert requests[0]["other_scenario_outcomes"] == [observations[1]]
    assert requests[0]["planning_experiences"][0]["support"] == 1
    assert result["trace"][0]["used_experiences"] == [experience.key]
    assert result["trace"][0]["retained_in_final"]


def test_single_remaining_call_goes_to_decision_and_only_final_gap_excludes_swap():
    context, plan, _, _ = spatial_case()
    task = {"reference_plan": plan, "targets": [{"stage": 3, "metric": "gravity_access", "value": 20.}]}
    def respond(messages, tools):
        return tool_response("finish_search", {})
    model = ScriptedModel(respond)
    result = optimize_plan(context, "equity_oriented", task=task, proposer=model,
                           max_model_calls=1, max_evaluations=3)
    assert len(model.calls) == 1 and result["usage"]["role_model_calls"] == 0
    assert result["stop_reason"] == "planning_budget_exhausted"
    assert "swap_stages" not in [x["function"]["name"] for x in model.calls[0]["tools"]]
    assert result["quality_gaps"] and result["evaluations"] == 0


def test_swap_option_improves_second_stage_only_and_mismatched_advice_is_not_credited():
    context, plan, _, targets = spatial_case()
    requests = []
    def respond(messages, tools):
        task = json.loads(messages[1]["content"])
        requests.append(task)
        if "question" in task:
            return final_response(summary="优先调权", suggested_operation="weights")
        a, b = task["swappable_stages"]
        old = task["stages"][a - 1]["stall_evidence"]["selected"][0]["rps_id"]
        new = task["stages"][b - 1]["stall_evidence"]["selected"][1]["rps_id"]
        return tool_response("swap_stages", {"stage_a": a, "stage_b": b, "rps_a": old, "rps_b": new,
                             "role_advice_id": task["role_advice"]["advice"]["advice_id"]})
    result = optimize_plan(context, "balance_oriented", task={"reference_plan": plan, "targets": targets},
                           proposer=ScriptedModel(respond), max_evaluations=1)
    row = result["trace"][0]
    assert requests[0]["swappable_stages"] == requests[1]["swappable_stages"] == [2, 3]
    for request in requests:
        for key in ("swap_options", "replacement_options", "estimated_margins", "estimated_gap_reduction"):
            assert key not in json.dumps(request)
    assert row["accepted"] and row["cited_advice"] and not row["used_role_advice"]
    assert result["usage"]["accepted_role_advice"] == 0
    assert row["metric_changes"][1]["delta"]["gravity_access"] > 0
    assert row["metric_changes"][2]["delta"]["gravity_access"] == pytest.approx(0.)
    assert result["last_review"]["next_action"] == "stop"


def test_distance_upper_bound_has_explicit_decrease_direction():
    _, _, before, _ = spatial_case()
    gaps = quality_gaps(before, [{"stage": 2, "metric": "mean_substation_distance_km", "value": .1}])
    assert gaps[0]["direction"] == "decrease"
    assert gaps[0]["constraint"] == "actual <= value"


@pytest.mark.parametrize("tied", [False, True])
def test_individual_contributions_sum_to_current_stage_metrics(tied):
    context, plan, _, _ = spatial_case()
    if tied:
        context = replace(context, candidates=tuple(replace(c, coordinates=context.candidates[0].coordinates)
                                                    for c in context.candidates))
    evaluation = evaluate_plan(context, plan)
    for t, row in enumerate(evaluation["stages"], 1):
        current = stall_contributions(context, sum(plan[:t], []))
        for key in ("gravity_access", "demand_weighted_service_effectiveness"):
            assert sum(c[key] for c in current.values()) == pytest.approx(row["metrics"][key])
            if tied:
                assert len({c[key] for c in current.values()}) == 1


def test_stall_pages_show_facts_without_pair_ranking_or_scoring(monkeypatch):
    context, plan, before, targets = spatial_case()
    parent = {"best_plan": plan, "best_result": before, "best_weights": PlanningPolicy().weights,
              "quality_targets": targets, "evaluated_layouts": [layout_key(plan)], "trace": []}
    def unexpected(*args, **kwargs):
        pytest.fail("读取车位事实时不得预排车位对或评分")
    monkeypatch.setattr("rcpp_core.planning_experience.rank_replacements", unexpected)
    monkeypatch.setattr("rcpp_core.planning_tools.evaluate_plan", unexpected)
    with RunStore() as store:
        tools = PlanningTools(context, PlanningPolicy(), "balance_oriented", parent, None, store, "pages")
        first = tools.proposal_stages[1]["stall_evidence"]
        assert [c["rps_id"] for c in first["selected"]] == ["10", "11", "12"]
        assert [c["rps_id"] for c in first["available"]] == ["26", "27", "28"]
        assert first["focus_zone"] == "city-demand"
        assert "current_service" in first["selected"][0]
        assert "current_service" not in first["available"][0]
        assert first["available"][0]["focus_service_factor"] < first["available"][-1]["focus_service_factor"]
        second = tools.list_replacement_options(2, offset=first["next_offset"], limit=3)
        assert [c["rps_id"] for c in second["available"]] == ["29", "30", "31"]
        assert not tools.list_replacement_options(2, max_grid_distance_m=1100)["available"]
        radius = (first["available"][-1]["focus_distance_km"] + second["available"][0]["focus_distance_km"]) / 2
        cross_zone = tools.list_replacement_options(2, focus_zone="city-demand", max_focus_distance_km=radius)
        assert [row["rps_id"] for row in cross_zone["available"]] == ["29", "30", "31"]
        assert not tools.list_replacement_options(2, zone_id="city-demand")["available"]
        assert "candidate" not in tools.work
        result = tools.replace_candidate(2, first["selected"][1]["rps_id"], second["available"][2]["rps_id"])
        assert result["plan"][1][1] == "31"


def test_two_controllers_receive_the_same_evidence_and_decision_can_override_advice(monkeypatch):
    from types import SimpleNamespace
    from rcpp_core.single_agent import SingleTask

    context, plan, _, targets = spatial_case()
    task = {"reference_plan": plan, "targets": targets}
    policy = PlanningPolicy()
    constrained, initial, event = prepare_search(context, task, policy.weights)
    scenario = "balance_oriented"
    with RunStore() as store:
        runtime = SimpleNamespace(workflow=SimpleNamespace(snapshot=lambda _: {"state": {}}),
                                  _store=store, _memory_repository=None)
        controller = SingleTask(runtime, "single", initial={})
        controller.search = {"context": constrained, "policy": policy, "scenario": scenario,
                             "best_plan": initial, "best_weights": policy.weights, "quality_targets": targets,
                             "best_result": evaluate_plan(constrained, initial, scenario), "trace": [],
                             "event": event, "attempt": 0, "max_evaluations": 1, "round_prefix": "single"}
        monkeypatch.setattr("rcpp_core.runtime.planning_memory_scope", lambda *args: None)
        summary = controller.search_summary()
        page = controller.list_replacement_options(stage=2, offset=3, limit=3)

    def respond(messages, tools):
        body = json.loads(messages[1]["content"])
        if "question" in body:
            return final_response(summary="建议尝试另一车位", suggested_operation="replace",
                                  selected_id="10", candidate_id="26")
        assert body["stages"] == summary["stages"]
        assert body["swappable_stages"] == summary["swappable_stages"]
        if messages[-1]["role"] != "tool":
            return tool_response("list_replacement_options", {"stage": 2, "offset": 3, "limit": 3}, "page")
        assert json.loads(messages[-1]["content"]) == page
        return tool_response("replace_candidate", {"stage": 2, "selected_id": "10",
                             "candidate_id": page["available"][-1]["rps_id"],
                             "reason": "选择另一页中距目标分区较近的车位",
                             "role_advice_id": body["role_advice"]["advice"]["advice_id"]}, "edit")

    result = optimize_plan(context, scenario, policy, task=task, proposer=ScriptedModel(respond), max_evaluations=1)
    row = result["trace"][0]
    assert row["layout_changes"] == [{"stage": 2, "removed": ["10"], "added": ["31"]}]
    assert row["cited_advice"] and row["used_role_advice"] is None
    assert result["evaluations"] == 1
