"""验证学习任务、发布库和端到端入口之间的策略交接。"""

from dataclasses import replace
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from evaluation.planning_experiment import run_experiment
from rcpp_cli.app import build_parser, command_plan_run
from rcpp_core.planning_policy_release import POLICY_ENV, publish_release, read_release
from rcpp_core.planning_search import PlanningPolicy, optimize_policy
from test_planning_optimization import fixture


class OfflineModel:
    calls = ()
    model = "offline-fixture"
    provider = "offline"

    def __call__(self, request):
        return {"weights": request["current_weights"], "plan": request["best_plan"]}

    def summary(self, start=0):
        return {"model_calls": 0, "cost_usd": 0}


class PlanningPolicyReleaseTests(unittest.TestCase):
    def test_comparison_binds_experience_without_applying_published_transfers(self):
        policy = PlanningPolicy(version="reviewed-v1", scenarios={"equity_oriented": {
            "transfers": [{"stage": 2, "source": "technical", "target": "social", "amount": .1}],
            "experiences": [{"stage": 2, "conditions": ["target_replacement"], "operation": "replace",
                             "alternative": "swap", "reason": "优先更换车位",
                             "evidence": [{"task": "independent", "stage_score_advantage": .1}]}]}})
        with (TemporaryDirectory() as tmp,
              patch.dict(os.environ, {"RCPP_RUN_ROOT": tmp, "RCPP_ROUTING_PROFILES": ""}),
              patch("rcpp_core.runtime.RCPPAgents") as runtime,
              patch("rcpp_cli.app._json_dump")):
            runtime.return_value.__enter__.return_value.run.return_value = {"status": "completed"}
            matrix = Path(tmp) / "matrix.json"
            matrix.write_text(json.dumps({"design": "p0-difficulty",
                "engine": {"planning_policy_source": "ahp", "planning_experience_release": {"policy": policy.to_dict()}},
                "tasks": [{"pair_id": "example", "scenarios": {"equity_oriented": {}}}],
                "quality_inputs": {"audit": {"area_proxy_zones": [], "missing_substation_distance_ids": []},
                                   "phase_quotas": [1, 1, 1]},
                "budgets": {"max_model_calls": 10, "max_tool_calls": 10}, "raw_candidates": []}), encoding="utf-8")
            instructions = []
            for architecture in ("single-agent", "rcpp-agents"):
                args = build_parser().parse_args(["plan", "run", "--area", "test", "--run-id", architecture,
                    "--architecture", architecture, "--planning-execute", "--comparison-matrix", str(matrix),
                    "--comparison-task", "example"])
                self.assertEqual(command_plan_run(args), 0)
                instructions.append(runtime.return_value.__enter__.return_value.run.call_args.args[0])
        for instruction in instructions:
            bound = PlanningPolicy.from_dict(instruction["planning_policy"])
            self.assertEqual(instruction["planning_policy_source"], "ahp")
            self.assertEqual(instruction["planning_experience_version"], policy.version)
            self.assertEqual(bound.scenarios["equity_oriented"]["transfers"], [])
            self.assertEqual(bound.scenarios["equity_oriented"]["experiences"], policy.scenarios["equity_oriented"]["experiences"])

    def test_validated_policy_reaches_next_runs_and_remains_frozen_during_resume(self):
        policy = replace(PlanningPolicy(), version="r1-c1", parent_version="initial")
        accepted = {"policy": policy.to_dict(), "validation_score": 0.4, "history": [{"accepted": True}]}
        rejected = {**accepted, "history": [{"accepted": False}]}
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            library = root / "policy.sqlite"
            kwargs = {"seeds": (42,), "budget": 1, "policy_rounds": 1,
                      "model": OfflineModel(), "publish_policy": library}
            with patch("evaluation.planning_experiment.optimize_policy", side_effect=(accepted, accepted, rejected)) as learn:
                first = run_experiment(fixture(), root / "first", **kwargs)
                resumed = run_experiment(fixture(), root / "first", **kwargs)
                second = run_experiment(fixture(), root / "second", **kwargs)
            self.assertIsNone(learn.call_args_list[0].kwargs["policy"])
            self.assertIsNone(learn.call_args_list[1].kwargs["policy"])
            self.assertEqual(learn.call_args_list[2].kwargs["policy"].to_dict(), policy.to_dict())
            self.assertEqual(first["published_policy"], resumed["published_policy"])
            self.assertIsNone(second["published_policy"])
            self.assertEqual(read_release(library), first["published_policy"])
            rows = json.loads((root / "first/report.json").read_text(encoding="utf-8"))["rows"]
            self.assertEqual({row["search"]["policy_version"] for row in rows if row["method"] == "C"},
                             {"initial"})
            self.assertEqual({row["search"]["policy_version"] for row in rows if row["method"] == "D"},
                             {policy.version})
            newer = {**accepted, "validation_score": 0.9}
            self.assertIsNone(publish_release(library, [(42, newer)], experiment=root / "stale", starting_release=None))
            with patch.dict(os.environ, {POLICY_ENV: str(library), "RCPP_ROUTING_PROFILES": ""}), \
                 patch("rcpp_cli.app.RUN_ROOT", root / "runs"), patch("rcpp_core.runtime.RCPPAgents") as runtime, \
                 patch("rcpp_cli.app._json_dump"):
                runtime.return_value.__enter__.return_value.run.return_value = {"status": "completed"}
                args = build_parser().parse_args(["plan", "run", "--area", "test", "--run-id", "next"])
                self.assertEqual(command_plan_run(args), 0)
                bound = runtime.return_value.__enter__.return_value.run.call_args.args[0]
                self.assertEqual(bound["planning_policy_source"], "selected_policy")
                self.assertEqual(bound["planning_policy"], policy.to_dict())
                self.assertEqual(bound["planning_policy_provenance"]["validation_score"], 0.4)

    def test_new_candidate_version_does_not_reuse_incumbent_checkpoint(self):
        model_requests = []

        def propose(request):
            model_requests.append(request["version"])
            return {"hypothesis": "调整策略"}

        with TemporaryDirectory() as tmp:
            policy = replace(PlanningPolicy(), version="r1-c1")
            optimize_policy({"development": (fixture("dev", 3), "balance_oriented")},
                            {"validation": (fixture("val", 3), "balance_oriented")},
                            policy=policy, rounds=1, max_evaluations=1, policy_proposer=propose,
                            state_path=Path(tmp) / "policy.json")
        self.assertEqual(len(set(model_requests)), 2)
        self.assertNotIn(policy.version, model_requests)


if __name__ == "__main__":
    unittest.main()
