"""核对 P0 指标按累计布局、固定分区和论文公式计算。"""
from dataclasses import replace
import math
import unittest

import numpy as np

from evaluation.agent_comparison_quality import compare_saved_layouts
from evaluation.planning_quality import evaluate_layout
from rcpp_core.planning_metrics import Candidate, FrozenPlanningContext, SCENARIO_WEIGHTS, compare_plans, evaluate_plan
from src.review_agent import ReviewAgent


class PlanningQualityTests(unittest.TestCase):
    def test_cumulative_metrics_and_verified_substation_distance(self):
        features = ((0.2,) * 5,) * 3
        candidates = tuple(Candidate(str(i), "a" if i < 2 else "b", features, 0)
                           for i in range(6))
        context = FrozenPlanningContext(candidates, {"a": 1200, "b": 1200}, ("poi",))
        plan = (("0",), ("1",), ("2",))
        distances = np.array([[0, 0.5, 4, 5, 6, 7], [4, 4, 0.25, 2, 3, 4]])
        substations = {"0": 1.0, "1": 2.0, "2": 3.0}
        stages = evaluate_layout(context, plan, distances, substations)

        self.assertEqual([row["cumulative_count"] for row in stages], [1, 2, 3])
        self.assertEqual([row["metrics"]["dcr"] for row in stages], [0.4, 0.5, 0.9])
        self.assertEqual([row["metrics"]["mean_substation_distance_km"] for row in stages], [1, 1.5, 2])
        first = stages[0]["metrics"]
        self.assertEqual(first["gravity_access"]["a"], 1)
        self.assertAlmostEqual(first["gravity_access"]["b"], math.exp(-0.08 * 4))
        self.assertAlmostEqual(first["demand_weighted_service_effectiveness"],
                               1200 * (1 + math.exp(-4 / 2.5)))
        self.assertEqual(set(first), {"dcr", "gravity_access", "demand_weighted_service_effectiveness",
                                      "mean_substation_distance_km"})

    def test_gravity_only_counts_the_nearest_twenty_sites(self):
        features = ((0.2,) * 5,) * 3
        candidates = tuple(Candidate(str(i), "a", features, 0) for i in range(42))
        context = FrozenPlanningContext(candidates, {"a": 1000}, ("poi",))
        plan = ((tuple(str(i) for i in range(5))), tuple(str(i) for i in range(5, 16)),
                tuple(str(i) for i in range(16, 21)))
        distances = np.zeros((1, 42))
        distances[0, 0] = 10
        result = evaluate_layout(context, plan, distances)[-1]["metrics"]
        self.assertEqual(result["gravity_access"]["a"], 20)
        self.assertIsNone(result["mean_substation_distance_km"])

    def test_search_and_review_use_the_same_frozen_p0_metrics(self):
        features = ((0.2,) * 5,) * 3
        candidates = tuple(Candidate(str(i), "a", features, 42, coordinates=(118.75, 32.0))
                           for i in range(8))
        context = FrozenPlanningContext(candidates, {"a": 10_000}, ("poi",), fixed_quotas=(0, 2, 2))
        context = replace(context, quality_crs="EPSG:32650", zone_centroids_m={"a": (666000, 3542000)},
                          substation_distances_km={c.rps_id: float(c.rps_id) for c in candidates})
        context = FrozenPlanningContext.from_dict(context.to_dict())
        near = ((), ("0", "1"), ("2", "3"))
        far = ((), ("7", "6"), ("5", "4"))
        direct = evaluate_layout(context, near, context.quality_distances_km, context.substation_distances_km)
        result = evaluate_plan(context, near)
        self.assertEqual(result["stages"][0]["score"], 0)
        self.assertIsNone(result["stages"][0]["metrics"]["mean_substation_distance_km"])
        self.assertEqual(result["stages"][1]["gravity_access_by_zone"], direct[1]["metrics"]["gravity_access"])
        self.assertEqual(result["stages"][1]["metrics"]["mean_substation_distance_km"], 0.5)
        comparison = compare_plans(context, near, far, "balance_oriented")
        self.assertGreater(comparison["delta_utility"], 0)
        self.assertEqual(set(comparison["stage_deltas"][1]), set(direct[1]["metrics"]))
        strategy = {"scenario": "balance_oriented", "phases": [{"selected_rps_ids": phase} for phase in near]}
        review = ReviewAgent().evaluate_outcomes(strategy, [], evaluation_context=context)
        self.assertEqual(review["comprehensive_score"], result["utility"])
        self.assertTrue(review["passed"])
        self.assertIsNone(review["threshold"])
        with self.assertRaisesRegex(ValueError, "全部候选车位"):
            replace(context, substation_distances_km={"0": 0})

    def test_compare_formal_layouts_at_same_phase_and_quota(self):
        features = ((0.2,) * 5,) * 3
        candidates = tuple(Candidate(str(i), "a" if i < 2 else "b", features, 0)
                           for i in range(6))
        context = FrozenPlanningContext(candidates, {"a": 1200, "b": 1200}, ("poi",))
        distances = np.array([[0, 0.5, 4, 5, 6, 7], [4, 4, 0.25, 2, 3, 4]])
        records = [dict(pair_id="round-01", arm=arm, run_kind="formal", status="passed",
                        layouts={scenario: plan for scenario in SCENARIO_WEIGHTS})
                   for arm, plan in (("single-agent", [["0"], ["1"], ["2"]]),
                                     ("rcpp-agents", [["2"], ["1"], ["0"]]))]
        report = compare_saved_layouts(context, ["round-01"], records, distances,
                                       {str(i): float(i + 1) for i in range(6)})
        self.assertEqual(report["low_access_zones"], ["b"])
        self.assertEqual(report["paired_stages"], 9)
        self.assertEqual(report["identical_cumulative_layouts"], 3)
        self.assertEqual(report["layouts"][0]["stages"][0]["metrics"]["gravity_access"]["a"], 1)
        first_summary = report["summary"][0]
        self.assertEqual(first_summary["comparable_rounds"], 1)
        self.assertEqual(first_summary["metrics"]["dcr"]["median_delta"], 0)
        self.assertGreater(first_summary["metrics"]["gravity_access"]["median_delta"], 0)
        self.assertEqual(first_summary["metrics"]["mean_substation_distance_km"]["median_delta"], 2)
        records[1]["layouts"][next(iter(SCENARIO_WEIGHTS))][1] = []
        with self.assertRaisesRegex(ValueError, "三个阶段名额"):
            compare_saved_layouts(context, ["round-01"], records, distances)

        records[1]["quotas"] = [1, 0, 2]
        records[1]["layouts"] = {scenario: [["2"], [], ["0", "1"]] for scenario in SCENARIO_WEIGHTS}
        unequal = compare_saved_layouts(context, ["round-01"], records, distances)
        self.assertEqual(unequal["paired_stages"], 6)
        self.assertEqual(len(unequal["unequal_count_stages"]), 3)
        self.assertEqual(unequal["unequal_count_stages"][0]["counts"], {"single-agent": 2, "rcpp-agents": 1})
