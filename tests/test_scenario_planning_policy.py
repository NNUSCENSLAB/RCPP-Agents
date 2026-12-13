"""验证情景策略的权重转移、证据选优和搜索预算。"""
from dataclasses import replace
import json
from types import SimpleNamespace
from unittest.mock import patch

from pyproj import Transformer
import pytest

from evaluation.planning_experiment import run_experiment
from rcpp_core.planning_agent_adapter import run_optimized_decision
from rcpp_core.planning_experience import initialize_scenario_policy
from rcpp_core.planning_metrics import Candidate, DIMENSIONS, FrozenPlanningContext, evaluate_plan, ranked_plan
from rcpp_core.planning_policy_release import publish_release, read_release
from rcpp_core.planning_search import PlanningPolicy, optimize_plan, optimize_policy
from rcpp_core.planning_tools import PlanningTools
from rcpp_core.run_store import RunStore
from test_agent_runtime import ScriptedModel, final_response, tool_response


EFFICIENCY = "efficiency_oriented"
EQUITY = "equity_oriented"
BALANCE = "balance_oriented"
BASE = ((.05, .05, .8, .05, .05),) * 3
EQUITY_BASE = ((.1, .05, .75, .05, .05),) * 3


def district(prefix):
    centers = {f"{prefix}-home": (118.75, 32), f"{prefix}-demand": (118.79, 32)}
    rows = []
    for i, (zone, xy) in enumerate(centers.items()):
        for j in range(4):
            features = ((.1, .3, .9 - .01 * j, .3, .3) if i == 0 else
                        (.9, .3, .1 - .01 * j, .3, .3))
            rows.append(Candidate(f"{zone}-{j}", zone, (features,) * 3, 100, coordinates=xy))
    projection = Transformer.from_crs(4326, 32650, always_xy=True)
    return FrozenPlanningContext(tuple(rows), dict(zip(centers, (100, 4000))), ("poi",), fixed_quotas=(1, 1, 1),
                                 quality_crs="EPSG:32650",
                                 zone_centroids_m={z: projection.transform(*xy) for z, xy in centers.items()},
                                 substation_distances_km={c.rps_id: 0.5 for c in rows})


def test_phase_transfer_uses_current_scenario_ahp_and_preserves_earlier_deployment():
    context = district("target")
    transfer = {"stage": 2, "source": "technical", "target": "social", "amount": .6}
    policy = PlanningPolicy(scenarios={EFFICIENCY: {"transfers": [transfer]}})
    initial = ranked_plan(context, BASE)
    bound, records = initialize_scenario_policy(policy, context, EFFICIENCY, BASE,
                                                 evaluate_plan(context, initial, EFFICIENCY))
    layout = ranked_plan(context, bound.weights)
    assert layout[0] == initial[0]
    assert layout[1] != initial[1]
    assert records[0]["applied"]
    for other in (EQUITY, BALANCE):
        base = ranked_plan(context, EQUITY_BASE)
        untouched, applied = initialize_scenario_policy(policy, context, other, EQUITY_BASE,
                                                        evaluate_plan(context, base, other))
        assert untouched.weights == EQUITY_BASE
        assert applied == []


def test_business_entry_records_scoped_ahp_transfer_and_recovers(tmp_path, monkeypatch):
    context = district("business")
    policy = PlanningPolicy(scenarios={EFFICIENCY: {"transfers": [
        {"stage": 1, "source": "technical", "target": "social", "amount": .6},
    ]}})
    weights = dict(zip(DIMENSIONS, BASE[0]))
    calls = []

    def ahp(**request):
        calls.append(request)
        return {"weights": weights}

    monkeypatch.setenv("RCPP_RUN_ROOT", str(tmp_path))
    instruction = {"run_id": "scoped", "planning_policy": policy.to_dict(),
                   "planning_policy_source": "selected_policy", "planning_evaluations": 1}
    options = {"agent": SimpleNamespace(llm_ahp_tool=SimpleNamespace(run=ahp)),
               "scenario_weights": weights, "scenario_weighting": {}}
    first = run_optimized_decision(context, EFFICIENCY, instruction, **options)
    second = run_optimized_decision(context, EFFICIENCY, instruction, **options)
    assert len(calls) == 3
    record = first["weight_initialization"]
    assert record["phase_ahp_weights"]["phase1"] == weights
    assert record["weight_transfers"][0]["applied"]
    assert first["phase_initial_weights"] == second["phase_initial_weights"]


def test_model_experience_is_compared_from_same_layout_and_reaches_new_tasks(tmp_path):
    development, validation = district("development"), district("validation")
    proposal = {"stage": 1, "conditions": ["target_replacement", "weight_keeps_layout"],
                "operation": "replace", "alternative": "weights", "reason": "优先补目标分区的集中缺口",
                "weight_probe": {"stage": 1, "source": "technical", "target": "social", "amount": .01}}

    def respond(messages, tools):
        task = json.loads(messages[1]["content"])
        matches = task.get("planning_experiences", [])
        if not matches:
            return tool_response("finish_search", {})
        entry = matches[0]
        stage = entry["stage"]
        facts = task["stages"][stage - 1]["stall_evidence"]
        incoming = next(c["rps_id"] for c in facts["available"] if c["zone_id"] == entry["target_zone"])
        return tool_response("replace_candidate", {"stage": stage, "selected_id": facts["selected"][0]["rps_id"],
                             "candidate_id": incoming, "reason": entry["key"]})

    model = ScriptedModel(respond)
    proposals = []

    def learn(request):
        proposals.append(request)
        return {"scenarios": {EFFICIENCY: {"experience": proposal}}}

    options = {"rounds": 1, "max_evaluations": 3, "proposer": model, "policy_proposer": learn,
               "scenario_initial_weights": {EQUITY: EQUITY_BASE, EFFICIENCY: BASE},
               "state_path": tmp_path / "learning.json"}
    dev = {s: (development, s) for s in (EQUITY, EFFICIENCY)}
    val = {s: (validation, s) for s in (EQUITY, EFFICIENCY)}
    # Task identifiers are separate from scenario identifiers.
    result = optimize_policy({f"dev/{s}": v for s, v in dev.items()},
                             {f"val/{s}": v for s, v in val.items()}, **options)
    assert set(result["scenario_validation"]) == {EFFICIENCY}
    assert len(proposals) == 2
    evidence = result["policy"]["scenarios"][EFFICIENCY]["experiences"][0]["evidence"][0]
    assert evidence["task"] == f"val/{EFFICIENCY}"
    assert evidence["stage_score_advantage"] > 0
    library = tmp_path / "published.sqlite"
    published = publish_release(library, [(42, result)], experiment=tmp_path / "run", starting_release=None)
    assert published == read_release(library)
    learned = PlanningPolicy.from_dict(published["policy"])
    target = district("next")
    search = optimize_plan(target, EFFICIENCY, replace(learned, weights=BASE), proposer=model, max_evaluations=1)
    assert search["evaluations"] == 1
    assert search["trace"][0]["used_experiences"] == search["trace"][0]["matched_experiences"]
    assert search["trace"][0]["used_experiences"] and search["delta_utility"] > 0
    ignored = optimize_plan(target, EQUITY, replace(learned, weights=EQUITY_BASE), proposer=model, max_evaluations=1)
    assert ignored["trace"][0]["matched_experiences"] == []
    assert optimize_policy({f"dev/{s}": v for s, v in dev.items()},
                           {f"val/{s}": v for s, v in val.items()}, **options) == result
    assert len(proposals) == 2


def test_repeated_diagnostics_share_one_lookup_and_preserve_input_budget(tmp_path):
    context = district("lookup")
    calls = []
    original = PlanningTools.inspect_demand

    def inspect(self, stage):
        calls.append(stage)
        return original(self, stage)

    counter = iter(range(10))

    def respond(*_):
        i = next(counter)
        tool, args = ("inspect_demand", {"stage": 1}) if i % 2 == 0 else (
            "swap_stages", {"stage_a": 1, "stage_b": 1, "rps_a": "unknown", "rps_b": "unknown"})
        return tool_response(tool, args, call_id=str(i))

    with patch.object(PlanningTools, "inspect_demand", inspect):
        model = ScriptedModel(respond)
        search = optimize_plan(context, EFFICIENCY, PlanningPolicy(scenarios={}, weights=BASE),
                               proposer=model, checkpoint_path=tmp_path / "search.sqlite",
                               max_evaluations=3, max_input_tokens=20)
    assert calls == [1]
    assert search["model_calls"] == 2
    assert search["usage"]["prompt_tokens"] == 20
    assert search["stop_reason"] == "planning_budget_exhausted"
    assert search["evaluations"] == 0 and search["plan"] == [list(ids) for ids in ranked_plan(context, BASE)]


def test_rejected_candidates_keep_diagnostics_for_the_same_layout():
    context = district("retry")
    policy = PlanningPolicy(scenarios={}, weights=BASE)
    plan = ranked_plan(context, BASE)
    state = {"best_plan": plan, "best_weights": BASE, "best_result": evaluate_plan(context, plan, EFFICIENCY)}
    with RunStore() as store:
        def planner(attempt, layout):
            return PlanningTools(context, policy, EFFICIENCY, state, None, store, attempt, layout_session=layout)

        def diagnostic(tools, name):
            return tools._diagnostic_tool(next(t for t in tools.diagnostic_tools() if t.name == name))

        first = planner("attempt-1", "layout-0")
        report = diagnostic(first, "inspect_demand").invoke({"stage": 1})
        second = planner("attempt-2", "layout-0")
        assert diagnostic(second, "inspect_demand").invoke({"stage": 1}) == report
        assert store.load("proposal", "attempt-2")["repeated_diagnostics"] == 1
        with pytest.raises(ValueError, match="已有补查"):
            diagnostic(second, "inspect_grid").invoke({"stage": 1})
        assert diagnostic(planner("attempt-3", "layout-1"), "inspect_grid").invoke({"stage": 1})["stage"] == 1


def test_p0_experiment_freezes_same_ahp_and_reports_cost_for_both_arms(tmp_path):
    class IdleModel(ScriptedModel):
        def __call__(self, request):
            assert request["kind"] == "scenario_policy"
            return {"scenarios": {}}

        def summary(self, start=0):
            return {"model_calls": len(self.calls) - start}

    model = IdleModel(lambda *_: tool_response("finish_search", {}))
    contexts = {name: district(name) for name in ("development", "validation", "test")}
    with (
        patch("evaluation.planning_experiment.spatial_task_split", return_value=contexts),
        patch("evaluation.planning_experiment.cached_weights", side_effect=lambda s: EQUITY_BASE if s == EQUITY else BASE),
    ):
        run_experiment(contexts["development"], tmp_path, seeds=(42,), budget=3, policy_rounds=1, model=model)
    report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    arms = {(r["scenario"], r["method"]): r for r in report["rows"] if r["method"] in {"C", "D"}}
    for scenario, initial in ((EQUITY, EQUITY_BASE), (EFFICIENCY, BASE), (BALANCE, BASE)):
        for method in ("C", "D"):
            assert arms[scenario, method]["search"]["initial_weights"] == [list(row) for row in initial]
    assert len(report["planning_usage"]) == 6
    assert all(r["model_calls"] == 1 and r["input_tokens"] == 10 for r in report["planning_usage"])
