"""共同资源、真实分区需求、累计收益和持久搜索验证。"""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from dataclasses import replace

from rcpp_core.planning_metrics import (
    Candidate, EvaluationParameters, FrozenPlanningContext, common_quotas, evaluate_plan,
    evaluate_selection, ranked_plan, reference_plan, cost_sensitivity, validate_weights,
)
from rcpp_core.planning_search import PlanningPolicy, optimize_plan, optimize_policy, replay_trace
from rcpp_core.planning_data import spatial_task_split


def fixture(prefix="", zones=10):
    candidates = []
    for z in range(zones):
        for j in range(4):
            f = (0.1 + j * 0.2, 0.8, 1 - j * 0.1, 0.4 + j * 0.1, 0.6)
            candidates.append(Candidate(f"{prefix}{z}-{j}", f"{prefix}g{z}", (f,) * 3,
                                        50 + 100 * j, (f"{prefix}p{z}-{j}",)))
    pois = tuple(f"{prefix}p{z}-{j}" for z in range(zones) for j in range(4))
    return FrozenPlanningContext(tuple(candidates), {f"{prefix}g{z}": 1000 + 200 * z for z in range(zones)},
                                 pois, {f"{prefix}p{z}-{j}": f"{prefix}g{z}" for z in range(zones) for j in range(4)})


class PlanningMetricsTests(unittest.TestCase):
    def test_quotas_use_frozen_candidate_count_and_largest_remainder(self):
        for m in range(101):
            q = common_quotas(m)
            self.assertEqual(sum(q), m // 2)
            self.assertTrue(all(abs(a - b * (m // 2)) < 1 for a, b in zip(q, (.25, .5, .25))))
        self.assertEqual(common_quotas(1944), (243, 486, 243))
        self.assertEqual(common_quotas(6), (1, 1, 1))

    def test_unserved_zones_remain_in_denominator_and_supply_is_capped(self):
        c = fixture(zones=2)
        result = evaluate_selection(c, ["0-0", "0-1"], ["0-0", "0-1"])
        self.assertEqual(result["served_kwh_per_day"], 1000)
        self.assertAlmostEqual(result["dcr"], 1000 / 2200)
        self.assertEqual(result["zone_served_kwh"]["g1"], 0)
        self.assertEqual(result["nle"], 0.5)

    def test_equal_demand_values_do_not_merge_zones(self):
        c = fixture(zones=2)
        c = replace(c, zone_demand_kwh={"g0": 1000, "g1": 1000})
        x = evaluate_selection(c, ["0-0"], ["0-0"])
        self.assertAlmostEqual(x["dcr"], 0.48)

    def test_eb_uses_shared_served_energy_and_currency_units(self):
        c = fixture()
        x = evaluate_selection(c, ["0-0", "0-1"], ["0-0", "0-1"])
        self.assertEqual(x["dcr"], x["eb"])
        self.assertAlmostEqual(x["daily_savings_yuan"], 1000 * (6.8 * .07 - 1.2 * .15) / .15)

    def test_poi_overlap_is_deduplicated(self):
        c = fixture()
        a, b, *rest = c.candidates
        c = replace(c, candidates=(a, replace(b, covered_pois=a.covered_pois), *rest))
        x = evaluate_selection(c, [a.rps_id, b.rps_id], [a.rps_id, b.rps_id])
        self.assertEqual(x["covered_poi_count"], 1)

    def test_stage_order_affects_mean_but_preserves_terminal_metrics(self):
        c = fixture()
        plan = reference_plan(c)
        changed = [list(x) for x in plan]
        changed[0][0], changed[2][0] = changed[2][0], changed[0][0]
        a, b = evaluate_plan(c, plan), evaluate_plan(c, changed)
        self.assertEqual(a["stages"][-1]["metrics"], b["stages"][-1]["metrics"])
        self.assertNotEqual(a["utility"], b["utility"])

    def test_invalid_plan_and_weights_are_rejected(self):
        c = fixture()
        plan = [list(x) for x in reference_plan(c)]
        plan[1][0] = plan[0][0]
        with self.assertRaises(ValueError):
            evaluate_plan(c, plan)
        for row in ((-1, 1, 1, 0, 0), (float("nan"), .2, .2, .2, .2), (.1,) * 5):
            with self.assertRaises(ValueError):
                validate_weights((row,) * 3)

    def test_context_roundtrip_and_facts_are_immutable(self):
        c = fixture()
        restored = FrozenPlanningContext.from_dict(json.loads(json.dumps(c.to_dict())))
        self.assertEqual(restored.to_dict(), c.to_dict())
        with self.assertRaises(TypeError):
            c.zone_demand_kwh["g0"] = 0

    def test_fixed_reference_and_weights_survive_candidate_comparison(self):
        c = fixture()
        before = c.to_dict()
        a = reference_plan(c)
        b = ranked_plan(c, ((.6, .1, .1, .1, .1),) * 3)
        x, y = evaluate_plan(c, a), evaluate_plan(c, b)
        self.assertEqual(x["evaluation_weights"], y["evaluation_weights"])
        self.assertEqual([s["metrics"]["reference_loss_kwh_per_day"] for s in x["stages"]],
                         [s["metrics"]["reference_loss_kwh_per_day"] for s in y["stages"]])
        self.assertEqual(c.to_dict(), before)

    def test_zero_loss_reference_is_neutral(self):
        c = fixture()
        c = replace(c, candidates=tuple(replace(x, grid_distance_m=0) for x in c.candidates))
        self.assertEqual(evaluate_plan(c, reference_plan(c))["stages"][-1]["metrics"]["nle"], .5)

    def test_cost_sensitivity_uses_same_quota_and_preserves_currency(self):
        c = fixture()
        plan = reference_plan(c)
        result = cost_sensitivity(c, plan, plan, (100, 200))
        self.assertIsNone(result["break_even_yuan_per_m"])
        self.assertEqual(result["samples"][0]["net_delta_yuan"], 0)


class PlanningSearchTests(unittest.TestCase):
    def test_budget_seed_and_best_known_solution(self):
        c = fixture()
        a = optimize_plan(c, max_evaluations=8)
        b = optimize_plan(c, max_evaluations=8)
        self.assertEqual(a["plan"], b["plan"])
        self.assertEqual(a["trace"], b["trace"])
        self.assertEqual(a["attempts"], 8)
        self.assertGreaterEqual(a["evaluation"]["utility"], a["baseline"]["utility"])

    def test_failed_proposals_consume_budget_and_stop(self):
        def fail(request):
            raise RuntimeError("测试模型异常")
        a = optimize_plan(fixture(), proposer=fail)
        self.assertEqual(a["attempts"], 10)
        self.assertEqual(a["stop_reason"], "no_effective_improvement")
        self.assertTrue(all(not r["accepted"] for r in a["trace"]))

    def test_callable_proposer_receives_previous_weight_evaluation(self):
        requests = []
        revised = [[0, 0, 1, 0, 0]] * 3

        def propose(request):
            requests.append(request)
            return {"weights": revised}

        result = optimize_plan(fixture(), policy=PlanningPolicy(operators=("weights",)),
                               max_evaluations=2, proposer=propose)
        self.assertEqual(2, len(requests))
        self.assertEqual(requests[1]["last_weight_feedback"], result["trace"][0]["feedback"])
        weights = revised if result["trace"][0]["accepted"] else PlanningPolicy().weights
        self.assertEqual(requests[1]["current_weights"], tuple(map(tuple, weights)))

    def test_sqlite_pause_reopen_resume_matches_uninterrupted(self):
        c = fixture()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "state.sqlite"
            paused = optimize_plan(c, max_evaluations=8, checkpoint_path=path, max_steps=3)
            self.assertEqual(paused["stop_reason"], "paused")
            resumed = optimize_plan(c, max_evaluations=8, checkpoint_path=path)
            expected = optimize_plan(c, max_evaluations=8)
            self.assertEqual(resumed["plan"], expected["plan"])
            self.assertEqual(resumed["trace"], expected["trace"])
            with self.assertRaises(ValueError):
                optimize_plan(c, max_evaluations=8, checkpoint_path=path, seed=43)

    def test_replay_requires_recorded_nodes(self):
        result = optimize_plan(fixture(), max_evaluations=8)
        self.assertEqual(len(replay_trace(result["trace"], list(range(8)))), 8)
        with self.assertRaises(ValueError):
            replay_trace(result["trace"], [100])

    def test_policy_split_prevents_zone_leakage(self):
        c = fixture()
        with self.assertRaises(ValueError):
            optimize_policy({"dev": (c, "balance_oriented")}, {"val": (c, "balance_oriented")})

    def test_policy_selection_and_resume_use_validation_only(self):
        dev, val = fixture("dev", 3), fixture("val", 3)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "policy.json"
            kwargs = {"max_evaluations": 2, "rounds": 1, "state_path": path}
            a = optimize_policy({"dev": (dev, "balance_oriented")}, {"val": (val, "balance_oriented")}, **kwargs)
            b = optimize_policy({"dev": (dev, "balance_oriented")}, {"val": (val, "balance_oriented")}, **kwargs)
            self.assertEqual(a, b)
            self.assertEqual(len(a["history"][0]["candidates"]), 2)

    def test_policy_proposer_receives_scored_development_weight_feedback(self):
        requests = []

        def propose(request):
            requests.append(request)
            return {"weights": [[0, 0, 1, 0, 0]] * 3}

        result = optimize_policy({"dev": (fixture("dev", 3), "balance_oriented")},
                                 {"val": (fixture("val", 3), "balance_oriented")},
                                 policy=PlanningPolicy(operators=("weights",)), rounds=1, max_evaluations=1,
                                 policy_proposer=propose)
        self.assertEqual(2, len(requests))
        for request in requests:
            self.assertEqual(set(request["development_feedback"]), {"dev"})
            feedback = request["development_feedback"]["dev"]["last_weight_feedback"]
            self.assertEqual(feedback["operator"], "weights")
            self.assertEqual(len(feedback["stage_deltas"]), 3)
        self.assertTrue(all("validation_score" in row for row in result["history"][0]["candidates"]))

    def test_real_zone_split_has_no_cross_split_ids(self):
        split = spatial_task_split(fixture())
        sets = [set(c.zone_demand_kwh) for c in split.values()]
        self.assertEqual(tuple(map(len, sets)), (6, 2, 2))
        self.assertFalse(sets[0] & sets[1] or sets[1] & sets[2] or sets[0] & sets[2])

    def test_experiment_cli_and_default_runtime_method(self):
        from rcpp_cli.app import build_parser
        parser = build_parser()
        args = parser.parse_args(["plan", "run", "--area", "gulou"])
        self.assertEqual(args.planning_method, "optimize")
        args = parser.parse_args(["experiment", "planning", "run", "--context", "a", "--output", "b"])
        self.assertEqual(args.seeds, [42, 43, 44])
        self.assertFalse(args.execute)

    def test_full_experiment_and_resume_keep_test_results(self):
        from evaluation.planning_experiment import run_experiment
        with tempfile.TemporaryDirectory() as tmp:
            a = run_experiment(fixture(), tmp, seeds=(42,), budget=2, policy_rounds=1)
            b = run_experiment(fixture(), tmp, seeds=(42,), budget=2, policy_rounds=1)
            self.assertEqual(a, b)
            report = json.loads((Path(tmp) / "report.json").read_text(encoding="utf-8"))
            self.assertEqual(len(report["rows"]), 18)
            self.assertEqual(len(report["summary"]), 15)
            self.assertTrue(all(r["status"] == "requires_model" for r in report["rows"] if r["method"] == "C"))

    def test_decision_adapter_is_consumed_by_review(self):
        from rcpp_core.planning_agent_adapter import decision_result
        from src.review_agent import ReviewAgent
        c = fixture()
        search = optimize_plan(c, max_evaluations=2)
        result = decision_result(c, search, "balance_oriented", scenario_weights=dict(zip(("social", "traffic", "technical", "economic", "policy"), [.2]*5)))
        review = ReviewAgent().evaluate_outcomes(result["combined_phased_strategy"], [], evaluation_context=c)
        self.assertEqual(review["comprehensive_score"], search["evaluation"]["utility"])
        self.assertEqual(len(review["stages"]), 3)
        self.assertFalse(review["readjust_scheduled"])

    def test_model_cannot_change_evaluation_parameters_in_policy(self):
        def illegal(request):
            return {"evaluation_weights": [1, 0, 0, 0]}
        dev, val = fixture("dev", 3), fixture("val", 3)
        result = optimize_policy({"dev": (dev, "balance_oriented")}, {"val": (val, "balance_oriented")},
                                 rounds=1, max_evaluations=1, policy_proposer=illegal)
        self.assertFalse(result["history"][0]["accepted"])
        self.assertTrue(all("error" in r for r in result["history"][0]["candidates"]))


if __name__ == "__main__":
    unittest.main()
