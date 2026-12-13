import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier, Event, Thread
import unittest

from rcpp_core.task_usage import TaskUsage, measured_task, model_call


class FakeInference:
    def __init__(self, first_batch):
        self.first_batch = first_batch
        self.batches = []
        self.released = []

    def run(self, *, input_file, output_file, kind, batch_size, **kwargs):
        items = json.loads(Path(input_file).read_text(encoding="utf-8"))
        self.batches.append(items)
        if len(self.batches) == 1:
            self.first_batch.wait(timeout=5)
        with model_call(kind, len(items)) as usage:
            usage["output_tokens"] = len(items) * 2
            usage["batch_size"] = len(items)
        Path(output_file).write_text(json.dumps(items), encoding="utf-8")

    def release(self, kind):
        self.released.append(kind)


class ParallelMemoryInferenceTests(unittest.TestCase):
    def test_both_workers_run_concurrently_and_merge_order_and_usage(self):
        from rcpp_core import parallel_memory_inference as parallel

        with TemporaryDirectory() as directory:
            root = Path(directory)
            bus = root / "queue"
            bus.mkdir()
            overlap = Barrier(2)
            local = FakeInference(overlap)
            remote = FakeInference(overlap)
            stop = Event()
            worker = Thread(target=parallel.serve, args=(bus, remote, stop), daemon=True)
            worker.start()
            try:
                inference = parallel.ParallelMemoryInference(local, bus)
                inputs, outputs = root / "input.json", root / "output.json"
                items = list(range(8))
                inputs.write_text(json.dumps(items), encoding="utf-8")
                meter = TaskUsage(root / "usage.jsonl", 100, 100)
                with measured_task(meter):
                    inference.run(input_file=str(inputs), output_file=str(outputs), kind="scene", batch_size=2)
                inference.release("scene")
                self.assertEqual(items, json.loads(outputs.read_text(encoding="utf-8")))
                self.assertEqual((4, 8, 16), (meter.model_calls, meter.input_tokens, meter.output_tokens))
                self.assertTrue(local.batches)
                self.assertTrue(remote.batches)
                self.assertEqual(["scene"], local.released)
                self.assertEqual(["scene"], remote.released)
                usage = [json.loads(line) for line in meter.ledger.read_text().splitlines()]
                self.assertEqual(set(range(1, 5)), {row["call"] for row in usage})
                self.assertTrue(any(row.get("gpu_worker") == "32447" for row in usage))
            finally:
                stop.set()
                worker.join(timeout=5)


if __name__ == "__main__":
    unittest.main()
