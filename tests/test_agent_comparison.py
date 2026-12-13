import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from rcpp_core.planning_metrics import FrozenPlanningContext, ranked_plan
from test_planning_optimization import fixture


class AgentComparisonTests(unittest.TestCase):
    def test_performance_counts_failures_in_both_arms(self):
        from evaluation.agent_comparison import performance_table

        rows = [
            {"pair_id": "equity-01", "arm": arm, "run_kind": "formal", "status": status,
             "elapsed_s": seconds, "input_tokens": tokens, "output_tokens": 8,
             "model_calls": 4, "tool_calls": 6}
            for arm, status, seconds, tokens in (("single-agent", "timed_out", 60, 12),
                                                ("rcpp-agents", "passed", 30, 16))
        ]
        report = performance_table(["equity-01"], rows)
        self.assertEqual(report["single-agent"]["task_success_rate"], 0)
        self.assertEqual(report["single-agent"]["median_elapsed_s"], 60)
        self.assertEqual(report["rcpp-agents"]["task_success_rate"], 1)
        self.assertEqual(report["rcpp-agents"]["total_tokens"], 24)
        with self.assertRaisesRegex(ValueError, "缺少正式运行记录"):
            performance_table(["equity-01"], rows[:1])
        with self.assertRaisesRegex(ValueError, "正式运行"):
            performance_table(["equity-01"], [rows[0], {**rows[1], "run_kind": "preflight"}])
        with self.assertRaisesRegex(ValueError, "input_tokens"):
            performance_table(["equity-01"], [rows[0], {**rows[1], "input_tokens": None}])

    def test_fixed_quotas_survive_round_trip_and_drive_selection(self):
        context = replace(fixture(zones=2), fixed_quotas=(2, 2, 1))
        context = FrozenPlanningContext.from_dict(context.to_dict())
        self.assertEqual(context.quotas, (2, 2, 1))
        self.assertEqual(tuple(map(len, ranked_plan(context, ((0.2,) * 5,) * 3))), (2, 2, 1))

    def test_screening_shortfall_does_not_reduce_target(self):
        with self.assertRaisesRegex(ValueError, "适宜车位不足"):
            replace(fixture(zones=1), fixed_quotas=(2, 2, 1))

    def test_manifest_pairs_use_same_road_and_quota(self):
        from evaluation.agent_comparison import make_manifest

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = [{"rps_id": f"raw-{i}", "image": f"BSV/{i}.jpg", "zone_id": "1"} for i in range(6)]
            manifest = make_manifest(root, "测试路", rows, (1, 2, 1), repetitions=5)

        self.assertEqual(len(manifest["tasks"]), 15)
        self.assertEqual(len({task["pair_id"] for task in manifest["tasks"]}), 15)
        self.assertEqual(manifest["phase_quotas"], [1, 2, 1])
        for task in manifest["tasks"]:
            self.assertEqual(set(task["run_order"]), {"single-agent", "rcpp-agents"})
        orders = [task["run_order"][0] for task in manifest["tasks"]]
        self.assertLessEqual(abs(orders.count("single-agent") - orders.count("rcpp-agents")), 1)
