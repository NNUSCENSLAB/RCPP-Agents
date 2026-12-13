"""情景权重、阶段初值和执行权重的来源及恢复验证。"""
from dataclasses import replace
import json
import os
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock, patch

from configs.config import PlanningPhase
from rcpp_core.planning_agent_adapter import decision_result, run_optimized_decision
from rcpp_core.planning_metrics import DIMENSIONS, ranked_plan
from rcpp_core.planning_search import PlanningPolicy, optimize_plan
from test_planning_optimization import fixture


SCENARIO = dict(zip(DIMENSIONS, (.4, .1, .2, .1, .2)))
INITIAL = ((.1, .2, .4, .2, .1), (.2, .3, .1, .3, .1), (.3, .1, .2, .1, .3))
FINAL = ((.2, .2, .3, .2, .1), (.2, .4, .1, .2, .1), (.4, .1, .1, .1, .3))


def phase_map(rows):
    return {f"phase{t + 1}": dict(zip(DIMENSIONS, row)) for t, row in enumerate(rows)}


class PhaseTool:
    def __init__(self):
        self.calls = []

    def run(self, **kwargs):
        self.calls.append(kwargs)
        index = list(PlanningPhase).index(kwargs["phase"])
        row = INITIAL[index]
        return {"weights": dict(zip(DIMENSIONS, row)), "source": "llm",
                "pairwise_matrix": [[a / b for b in row] for a in row],
                "consistency_ratio": 0.0, "reasoning": f"阶段{index + 1}测试判断"}


class PlanningWeightTests(unittest.TestCase):
    def instruction(self):
        return {"run_id": "weight-test", "planning_policy": PlanningPolicy().to_dict(),
                "planning_policy_source": "ahp", "planning_evaluations": 2}

    def run_decision(self, instruction, agent, scenario_weights=None):
        return run_optimized_decision(fixture(), "equity_oriented", instruction,
            agent=agent, scenario_weights=SCENARIO if scenario_weights is None else scenario_weights,
            scenario_weighting={"source": "test", "reasoning": "情景判断"}, time_horizon=[2025, 2030])

    def test_adapter_keeps_three_weight_meanings_and_scores_with_final_weights(self):
        context = fixture()
        search = {"plan": ranked_plan(context, FINAL), "weights": FINAL,
                  "initial_weights": INITIAL, "policy_version": "test"}
        result = decision_result(context, search, "equity_oriented", scenario_weights=SCENARIO)
        self.assertEqual(result["scenario_mcda_weights"], SCENARIO)
        self.assertEqual(result["phase_initial_weights"], phase_map(INITIAL))
        self.assertEqual(result["phase_final_weights"], phase_map(FINAL))
        self.assertEqual(result["mcda_weights"], phase_map(FINAL)["phase3"])
        for row in result["scored_candidates_memory"]:
            t = int(row["phase"][-1]) - 1
            candidate = context.candidate_index[row["rps_id"]]
            self.assertAlmostEqual(row["overall_priority_score"], sum(x * w for x, w in zip(candidate.features[t], FINAL[t])))
        result["phase_final_weights"]["phase1"]["social"] = .9
        self.assertEqual(result["phase_initial_weights"]["phase1"]["social"], .1)
        self.assertEqual(SCENARIO["social"], .4)

    def test_search_result_keeps_initial_weights_across_resume(self):
        policy = PlanningPolicy(weights=INITIAL)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "search.sqlite"
            paused = optimize_plan(fixture(), policy=policy, max_evaluations=3,
                                   checkpoint_path=path, max_steps=1)
            resumed = optimize_plan(fixture(), policy=policy, max_evaluations=3, checkpoint_path=path)
        self.assertEqual(phase_map(paused["initial_weights"]), phase_map(INITIAL))
        self.assertEqual(phase_map(resumed["initial_weights"]), phase_map(INITIAL))

    def test_phase_ahp_uses_scenario_prior_and_is_reused_on_resume(self):
        tool = PhaseTool()
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"RCPP_RUN_ROOT": tmp}):
            first = self.run_decision(self.instruction(), SimpleNamespace(llm_ahp_tool=tool))
            second = self.run_decision(self.instruction(), SimpleNamespace(llm_ahp_tool=tool))
            record = json.loads((Path(tmp) / "weight-test/planning_weights.json").read_text(encoding="utf-8"))
        self.assertEqual(len(tool.calls), 3)
        self.assertTrue(all(call["scenario_weights"] == SCENARIO for call in tool.calls))
        self.assertEqual(first["phase_initial_weights"], phase_map(INITIAL))
        self.assertEqual(second["phase_initial_weights"], first["phase_initial_weights"])
        self.assertEqual(second["phase_final_weights"], first["phase_final_weights"])
        self.assertEqual(record["scenario_mcda_weights"], SCENARIO)
        self.assertEqual(record["phase_initial_weights"], first["phase_initial_weights"])
        self.assertEqual(record["phase_final_weights"], first["phase_final_weights"])
        self.assertEqual(record["phase_weighting"]["phase1"]["consistency_ratio"], 0.0)

    def test_completed_initialization_survives_search_failure(self):
        tool = PhaseTool()
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"RCPP_RUN_ROOT": tmp}):
            with patch("rcpp_core.planning_agent_adapter.optimize_plan", side_effect=RuntimeError("搜索中断")):
                with self.assertRaises(RuntimeError):
                    self.run_decision(self.instruction(), SimpleNamespace(llm_ahp_tool=tool))
            result = self.run_decision(self.instruction(), SimpleNamespace(llm_ahp_tool=tool))
        self.assertEqual(len(tool.calls), 3)
        self.assertEqual(result["phase_initial_weights"], phase_map(INITIAL))

    def test_selected_policy_preserves_its_weights(self):
        instruction = self.instruction()
        instruction.update(planning_policy_source="selected_policy",
                           planning_policy=replace(PlanningPolicy(), weights=FINAL).to_dict())
        tool = Mock()
        tool.run.side_effect = AssertionError("显式策略应复用已选权重")
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"RCPP_RUN_ROOT": tmp}):
            result = self.run_decision(instruction, SimpleNamespace(llm_ahp_tool=tool))
        self.assertEqual(result["phase_initial_weights"], phase_map(FINAL))
        self.assertEqual(result["scenario_mcda_weights"], SCENARIO)
        self.assertEqual(result["weight_initialization"]["method"], "selected_policy")
        tool.run.assert_not_called()

    def test_resume_rejects_changed_scenario_weights(self):
        tool = PhaseTool()
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"RCPP_RUN_ROOT": tmp}):
            self.run_decision(self.instruction(), SimpleNamespace(llm_ahp_tool=tool))
            changed = dict(zip(DIMENSIONS, (.3, .2, .2, .1, .2)))
            with self.assertRaisesRegex(ValueError, "初始化条件"):
                self.run_decision(self.instruction(), SimpleNamespace(llm_ahp_tool=tool), changed)

    def test_cli_records_ahp_or_selected_policy_origin(self):
        from rcpp_cli.app import build_parser, command_plan_run
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {
            "RCPP_RUN_ROOT": tmp, "RCPP_ROUTING_PROFILES": ""}):
            policy_path = Path(tmp) / "selected.json"
            policy_path.write_text(json.dumps(PlanningPolicy(weights=FINAL).to_dict()), encoding="utf-8")
            for source, extra in (("ahp", []), ("selected_policy", ["--planning-policy", str(policy_path)])):
                with self.subTest(source=source), patch("rcpp_core.runtime.RCPPAgents") as runtime, \
                     patch("rcpp_cli.app._json_dump"):
                    runtime.return_value.__enter__.return_value.run.return_value = {"status": "completed"}
                    args = build_parser().parse_args(["plan", "run", "--area", "test", "--run-id", source, *extra])
                    self.assertEqual(command_plan_run(args), 0)
                    bound = runtime.return_value.__enter__.return_value.run.call_args.args[0]
                    self.assertEqual(bound["planning_policy_source"], source)
                    if extra:
                        self.assertEqual(phase_map(bound["planning_policy"]["weights"]), phase_map(FINAL))


if __name__ == "__main__":
    unittest.main()
