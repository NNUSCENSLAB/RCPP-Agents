"""模型接口与自研运行内核的规划集成验证。"""
import copy
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from test_planning_optimization import fixture
from rcpp_core.planning_search import PlanningPolicy


class PlanningIntegrationTests(unittest.TestCase):
    def test_provider_usage_is_measured_without_saving_credentials(self):
        from rcpp_core.planning_model import PlanningModel
        response = SimpleNamespace(usage=SimpleNamespace(prompt_tokens=100, completion_tokens=20),
                                   choices=[SimpleNamespace(message=SimpleNamespace(content='{"weights":[[0.2,0.2,0.2,0.2,0.2],[0.2,0.2,0.2,0.2,0.2],[0.2,0.2,0.2,0.2,0.2]]}'))])
        with patch("configs.config.get_provider_api_key", return_value="test-credential"), patch("openai.OpenAI") as client:
            client.return_value.chat.completions.create.return_value = response
            model = PlanningModel("test-model", "siliconflow", 1, 2)
            model({"kind": "plan"})
            self.assertEqual(model.summary()["prompt_tokens"], 100)
            self.assertAlmostEqual(model.summary()["cost_usd"], .00014)
            self.assertNotIn("test-credential", json.dumps(model.calls))

    def test_invalid_model_json_is_a_measured_failed_call(self):
        from rcpp_core.planning_model import PlanningModel
        response = SimpleNamespace(usage=SimpleNamespace(prompt_tokens=10, completion_tokens=2),
                                   choices=[SimpleNamespace(message=SimpleNamespace(content="invalid"))])
        with patch("configs.config.get_provider_api_key", return_value="test-credential"), patch("openai.OpenAI") as client:
            client.return_value.chat.completions.create.return_value = response
            model = PlanningModel("test-model", "siliconflow")
            with self.assertRaises(json.JSONDecodeError):
                model({"kind": "plan"})
            self.assertEqual(model.summary()["failed_calls"], 1)
            self.assertIsNone(model.summary()["cost_usd"])

    def test_optimized_business_nodes_consume_frozen_context_and_keep_quota(self):
        import os
        from rcpp_core.run_store import RunStore, StageCoordinator
        from rcpp_core.runtime import (RCPPAgentsState, _make_multi_scenario_evaluation_node,
            _make_phased_decision_making_node, _make_review_node)
        from src.phased_decision_making_agent import PhasedDecisionMakingAgent
        from src.multi_scenario_evaluation_agent import MultiScenarioEvaluationAgent
        from src.review_agent import ReviewAgent
        c = fixture()
        quotas = [1, 2, 1]
        state = {"global_instruction": {"planning_method": "optimize", "planning_policy": PlanningPolicy().to_dict(),
                                       "run_id": "integration", "planning_evaluations": 2, "phase_quotas": quotas},
                 "planning_context": c.to_dict(), "scenario": "balance_oriented",
                 "spatialite_context": {"area": "test"}, "year": 2025, "iteration_count": 0}
        nodes = {
            "Weights": _make_multi_scenario_evaluation_node(MultiScenarioEvaluationAgent(), object()),
            "Decision": _make_phased_decision_making_node(PhasedDecisionMakingAgent(), object()),
            "Review": _make_review_node(ReviewAgent(), 3, object()),
        }
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"RCPP_RUN_ROOT": tmp, "RCPP_WEIGHT_SOURCE": "cached"}), \
             patch("rcpp_core.runtime._load_progressive_memory", return_value={}), \
             patch("src.suitability_assessment_agent.load_rps_gdf_for_export", return_value=None), \
             patch("rcpp_core.runtime.path_output_multi_scenario_evaluation_agent", return_value=Path(tmp)/"weights"), \
             patch("rcpp_core.runtime.path_output_phased_decision_making_agent", return_value=Path(tmp)/"plans"), \
             patch("rcpp_core.runtime.path_output_review_agent", return_value=Path(tmp)/"review"), \
             patch("rcpp_core.runtime.default_poi_dir", return_value=Path(tmp)):
            workflow_path = Path(tmp) / "workflow.sqlite"
            with RunStore(workflow_path) as store:
                workflow = StageCoordinator(nodes, {"Weights": "Decision", "Decision": "Review", "Review": None},
                                            "Weights", store)
                paused = workflow.run("integration", state, max_steps=2)
                self.assertEqual(paused["next_step"], "Review")
                ref = paused["state"]["phased_strategy"]["plan_reference"]
                self.assertEqual(ref["scenario"], "balance_oriented")
                self.assertEqual(ref["quotas"], quotas)
            with RunStore(workflow_path) as store:
                workflow = StageCoordinator(nodes, {"Weights": "Decision", "Decision": "Review", "Review": None},
                                            "Weights", store)
                result = workflow.run("integration")["state"]
            invalid = copy.deepcopy(paused["state"])
            invalid["scenario"] = "equity_oriented"
            with self.assertRaisesRegex(ValueError, "复核.*情景"):
                nodes["Review"](invalid)
        self.assertEqual(result["phased_strategy"]["quotas_per_phase"], quotas)
        self.assertEqual(len(result["scored_candidates"]), sum(quotas))
        self.assertFalse(result["should_readjust_weights"])
        self.assertEqual(len(result["review_result"]["stages"]), 3)
        self.assertEqual(result["review_result"]["plan_reference"], ref)
        self.assertEqual(result["review_result"]["handoff"]["plan_reference"], ref)
        from rcpp_core.ahp_policy import cached_ahp_weights
        self.assertEqual(result["scenario_mcda_weights"], cached_ahp_weights("scenario", "balance_oriented")["weights"])
        self.assertNotEqual(result["scenario_mcda_weights"], result["phase_initial_weights"]["phase1"])
        self.assertEqual(set(result["phase_final_weights"]), {"phase1", "phase2", "phase3"})
        self.assertEqual(result["mcda_weights"], result["phase_final_weights"]["phase3"])

    def test_ahp_comparator_uses_common_quota_without_allocation_model(self):
        from src.phased_decision_making_agent import PhasedDecisionMakingAgent
        from rcpp_core.planning_metrics import DIMENSIONS
        c = fixture()
        agent = PhasedDecisionMakingAgent()
        class CachedTool:
            def run(self, **kwargs):
                return {"weights": dict(zip(DIMENSIONS, [.2]*5)), "reasoning": "测试", "pairwise_matrix": None, "consistency_ratio": None}
        agent._llm_ahp_tool = CachedTool()
        by_id = {x.rps_id: x for x in c.candidates}
        def scores(rid, coords, mem, ctx):
            return {d: SimpleNamespace(score=v, details={}, dimension=d) for d, v in zip(DIMENSIONS, by_id[rid].features[0])}
        agent.scoring_engine.score_rps = scores
        suitable = [{"id": x.rps_id, "coordinates": [118, 32]} for x in c.candidates]
        result = agent.formulate_phase_planning(suitable, {}, dict(zip(DIMENSIONS, [.2]*5)), "efficiency_oriented")
        self.assertEqual(result["combined_phased_strategy"]["quotas_per_phase"], list(c.quotas))
        self.assertEqual(result["combined_phased_strategy"]["total_planned_unique"], len(c.candidates)//2)
        self.assertEqual(result["phase_initial_weights"], result["phase_final_weights"])


if __name__ == "__main__":
    unittest.main()
