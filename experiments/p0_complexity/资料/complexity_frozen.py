"""用本机或服务器的 R3 冻结样本检查配对条件及可行解。"""
import os
from pathlib import Path
import unittest

from complexity_design import (ARMS, LEVELS, ROADS, available, design, evidence, load_inputs, setup)
from match_spatial_gap import matched_design
from rcpp_core.planning_metrics import evaluate_plan, validate_plan
from rcpp_core.planning_tasks import gap_cost, quality_gaps
from summarize_complexity import aggregate
from threshold_076 import relaxed_design


class ComplexityTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ctx, cls.cases, _ = load_inputs(Path(os.environ.get("RCPP_R3", "r3")))
        cls.matrix, cls.proofs = design(cls.ctx, cls.cases)
        cls.tasks = {(r["road"], r["axis"]): r for r in cls.matrix["tasks"]}

    def test_design(self):
        self.assertEqual(len(self.matrix["tasks"]), len(ROADS)*len(LEVELS))
        self.assertEqual(set(self.tasks), {(r, a) for r in ROADS for a in LEVELS})
        self.assertEqual(sum(r["order"][0] == ARMS[0] for r in self.tasks.values()), 11)
        for spec in self.tasks.values():
            self.assertCountEqual(spec["order"], ARMS)
            self.assertNotIn("moves", spec)

    def test_common_state_and_interventions(self):
        self.assertEqual(len(evidence(self.ctx)["行"]), 59)
        for road, case in self.cases.items():
            base = self.tasks[road, "base"]
            _, _, before, initial = setup(self.ctx, case, base)
            for axis in LEVELS:
                spec = self.tasks[road, axis]
                self.assertEqual(spec["extra_evidence"], axis == "information")
                self.assertEqual(len(spec["targets"]), {"objectives": 3, "decision": 2}.get(axis, 1))
                self.assertIn(base["targets"][0], spec["targets"])
                self.assertEqual(bool(spec["blocked"]), axis == "constraints")
                self.assertEqual(len(spec["waves"]), 2 if axis == "dynamic" else 1)
                exits = sum(spec["waves"], [])
                self.assertEqual(len(set(exits)), len(base["waves"][0]))
                if axis == "space":
                    self.assertGreater(len(spec["exit_zones"]), len(base["exit_zones"]))
                else:
                    self.assertEqual(exits, base["waves"][0])
                if axis not in ("space", "dynamic"):
                    _, _, after, trial = setup(self.ctx, case, spec)
                    self.assertEqual(initial, trial)
                    self.assertEqual(set(available(after, trial)),
                                     set(available(before, initial)) - set(spec["blocked"]))

    def test_matched_space(self):
        matrix, proofs = matched_design(self.ctx, self.cases, self.matrix)
        for s in matrix["tasks"]:
            prev = self.tasks[s["road"], "space"]
            self.assertEqual(s["waves"], prev["waves"])
            self.assertEqual(s["order"], prev["order"])
            self.assertEqual(s["targets"][0]["metric"], prev["targets"][0]["metric"])
            proof = proofs[s["id"]]
            self.assertAlmostEqual(gap_cost(proof["initial_gaps"]), proof["base_cost"], places=10)

    def test_relaxed_thresholds(self):
        trial = relaxed_design(self.matrix)
        originals = [s for s in self.matrix["tasks"] if s["axis"] != "base"]
        self.assertEqual(len(trial["tasks"]), 18)
        self.assertEqual(trial, {**self.matrix, "relaxation": 0.0076, "tasks": trial["tasks"]})
        for old, new in zip(originals, trial["tasks"]):
            self.assertEqual(new, {**old, "targets": new["targets"]})
            self.assertEqual(len(old["targets"]), len(new["targets"]))
            for before, after in zip(old["targets"], new["targets"]):
                self.assertEqual(after, {**before, "value": after["value"]})
                factor = 1.0076 if before["metric"] == "mean_substation_distance_km" else 0.9924
                self.assertAlmostEqual(after["value"], before["value"] * factor, places=12)

    def test_initial_target_met(self):
        run = {"passed": True, "elapsed_s": 0.0, "gap_reduction": None}
        summary = aggregate([(run, run)])
        self.assertEqual(summary["both"], 1)
        for arm in ARMS:
            self.assertIsNone(summary[arm]["mean_gap_reduction"])

    def test_witness_and_sequential_lock(self):
        for (road, axis), spec in self.tasks.items():
            prior = None
            for wave, proof in enumerate(self.proofs[spec["id"]]):
                _, task, con, start = setup(self.ctx, self.cases[road], spec, wave, prior)
                plan = [list(row) for row in start]
                self.assertLessEqual(len(proof["moves"]), self.matrix["budget"]["evaluations"] // len(spec["waves"]))
                for stage, old, new in proof["moves"]:
                    plan[stage-1][plan[stage-1].index(old)] = new
                    validate_plan(con, plan)
                self.assertFalse(quality_gaps(evaluate_plan(con, plan), task["targets"]))
                self.assertEqual(list(plan[0]), self.cases[road]["reference_plan"][0])
                self.assertFalse(set(sum(spec["waves"][:wave+1], [])) & set(sum(plan, [])))
                prior = plan


if __name__ == "__main__":
    unittest.main()
