"""用 R3 的可控模型验证优化分支、停止优先级和中断恢复。"""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from rcpp_core.planning_search import optimize_plan
from test_agent_runtime import ScriptedModel, final_response, tool_response
from test_planning_repair import spatial_case


class SearchRuntimeTest(unittest.TestCase):
    def run_search(self, *, repeat=False, calls=12, feedback=True, enabled=True):
        ctx, plan, _, targets = spatial_case()
        plan[1][-4:] = ["28", "29", "30", "31"]

        def respond(messages, tools):
            task = json.loads(messages[1]["content"])
            if "question" in task:
                return final_response(summary="换点", suggested_operation="replace",
                                      selected_id="31", candidate_id="21")
            old = "31" if repeat else str(32 - task["attempt"])
            return tool_response("replace_candidate", {"stage": 2, "selected_id": old, "candidate_id": "21"})

        model = ScriptedModel(respond)
        with TemporaryDirectory() as work:
            options = dict(task={"reference_plan": plan, "targets": targets}, proposer=model,
                           max_evaluations=4, max_model_calls=calls, role_feedback=feedback,
                           limit_low_yield=enabled, checkpoint_path=Path(work) / "planning.sqlite")
            first = optimize_plan(ctx, max_steps=2, **options)
            self.assertEqual(first["stop_reason"], "paused")
            result = optimize_plan(ctx, **options)
        self.assertEqual(result["plan"], plan)
        self.assertEqual(result["model_calls"], len(model.calls))
        return result["stop_reason"], result["evaluations"]

    def test_plateau_after_two_scores(self):
        self.assertEqual(self.run_search(), ("quality_plateau", 2))

    def test_duplicate_spends_proposal_only(self):
        self.assertEqual(self.run_search(repeat=True), ("proposal_call_limit", 1))

    def test_global_budget_takes_priority(self):
        self.assertEqual(self.run_search(calls=4), ("planning_budget_exhausted", 2))

    def test_original_control_paths(self):
        self.assertEqual(self.run_search(enabled=False), ("budget_exhausted", 4))
        self.assertEqual(self.run_search(feedback=False), ("budget_exhausted", 4))


if __name__ == "__main__":
    unittest.main()
