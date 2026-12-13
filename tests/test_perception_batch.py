import tempfile
import unittest
from pathlib import Path

from rcpp_core import scene_semantic_inference as inference
from rcpp_core.execution_journal import ExecutionJournal


class BatchPerceptionTests(unittest.TestCase):
    def test_only_unfinished_samples_are_generated_again(self):
        def sample(value):
            answer = yield value
            if answer == "retry":
                answer = yield value + "-again"
            return value, answer

        calls = []

        def predict(prompts):
            calls.append(list(prompts))
            return ["retry" if prompt == "b" else "ok" for prompt in prompts]

        driver = getattr(inference, "_complete_records", None)
        self.assertIsNotNone(driver, "Per-record validation needs a batched generation driver")
        self.assertEqual(driver([sample("a"), sample("b"), sample("c")], predict),
                         [("a", "ok"), ("b", "ok"), ("c", "ok")])
        self.assertEqual(calls, [["a", "b", "c"], ["b-again"]])

    def test_batch_receipts_preserve_individual_cached_results(self):
        with tempfile.TemporaryDirectory() as path:
            journal = ExecutionJournal(Path(path) / "execution.sqlite")
            first = journal.execute("area/scene/a", {"source": "a"}, lambda: {"memory": "old"})
            driver = getattr(journal, "execute_many", None)
            self.assertIsNotNone(driver, "A batch must reuse existing per-car-park receipts")
            calls = []

            def compute(pending):
                calls.append(list(pending))
                return {key: {"memory": key} for key in pending}

            jobs = {"a": ("area/scene/a", {"source": "a"}), "b": ("area/scene/b", {"source": "b"})}
            results = driver(jobs, compute)
            self.assertEqual(results["a"], (first[0], True, first[2]))
            self.assertEqual(results["b"][:2], ({"memory": "b"}, False))
            self.assertEqual(calls, [["b"]])
            self.assertEqual(driver(jobs, compute)["b"][:2], ({"memory": "b"}, True))
            self.assertEqual(calls, [["b"]])

    def test_perception_releases_each_model_at_end_of_its_layer(self):
        import os
        from unittest.mock import patch

        from runtime_support import FakeRepository
        from src.environment_perception_agent import EnvironmentPerceptionAgent
        from tools.memory_construction_tool.memory_inference_tool import MemoryInferenceTool

        with tempfile.TemporaryDirectory() as temp, patch.dict(os.environ, {
            "RCPP_RUN_ROOT": str(Path(temp) / "runs"), "RCPP_ROUTING_PROFILES": "",
        }), patch("torch.cuda.is_available", return_value=False):
            repo = FakeRepository(Path(temp) / "domain.sqlite")
            tool = MemoryInferenceTool()

            def scene_worker(area, ids, context):
                tool._scene_cache[("scene", "adapter")] = (object(), None, None)
                return repo.worker("scene")(area, ids, context)

            def semantic_worker(area, ids, context):
                self.assertFalse(tool._scene_cache, "Scene model is still resident at semantic inference.")
                tool._semantic_cache[("semantic", "adapter")] = (object(), None)
                return repo.worker("semantic")(area, ids, context)

            agent = EnvironmentPerceptionAgent(scene_refresher=scene_worker, semantic_refresher=semantic_worker)
            agent.targeted_refresher._inference = tool
            result = agent.perceive({"area": "test"}, {"run_id": "release-by-layer", "perception_batch_size": 16},
                                    repository=repo)
            self.assertEqual(3, result["retrieval_summary"]["semantic_refresh"])
            self.assertFalse(tool._semantic_cache, "Semantic model is still resident at the end of perception.")
