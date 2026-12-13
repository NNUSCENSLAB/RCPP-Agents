"""Distribute complete perception batches across two GPU containers sharing a workspace."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Lock
from time import monotonic, sleep
from uuid import uuid4

from rcpp_core.task_usage import TaskUsage, current_task_usage, measured_task


# The scene and semantic drivers allow two generation attempts per production batch.
MODEL_CALLS_PER_BATCH = 2


def _write_json(path, payload):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def serve(bus, inference, stop=None):
    """Run queued inference requests on the GPU belonging to this container."""
    bus = Path(bus)
    while stop is None or not stop.is_set():
        pending = sorted(bus.glob("*.request.json"))
        if not pending:
            sleep(0.25)
            continue
        for request in pending:
            job = json.loads(request.read_text(encoding="utf-8"))
            name = request.name.removesuffix(".request.json")
            usage_file = bus / f"{name}.usage.jsonl"
            result = {"events": []}
            try:
                if "release" in job:
                    inference.release(job["release"])
                else:
                    meter = TaskUsage(usage_file, MODEL_CALLS_PER_BATCH, 0)
                    with measured_task(meter):
                        inference.run(**job)
            except Exception as exc:
                result["error"] = f"{type(exc).__name__}: {exc}"
            if usage_file.exists():
                result["events"] = [
                    json.loads(line) for line in usage_file.read_text(encoding="utf-8").splitlines()
                ]
                usage_file.unlink()
            _write_json(bus / f"{name}.response.json", result)
            request.unlink()


class ParallelMemoryInference:
    """Use both cards for one layer while retaining one ordered output for the caller."""

    batches_per_wave = 4

    def __init__(self, local, bus):
        self.local = local
        self.bus = Path(bus)
        self._remote_used = False

    def _request(self, job, *, timeout=1200):
        name = uuid4().hex
        reply = self.bus / f"{name}.response.json"
        _write_json(self.bus / f"{name}.request.json", job)
        deadline = monotonic() + timeout
        while not reply.is_file():
            if monotonic() >= deadline:
                raise TimeoutError("The second perception GPU did not respond.")
            sleep(0.25)
        response = json.loads(reply.read_text(encoding="utf-8"))
        reply.unlink()
        return response

    def release(self, kind):
        self.local.release(kind)
        if self._remote_used:
            response = self._request({"release": kind}, timeout=60)
            self._remote_used = False
            if response.get("error"):
                raise RuntimeError(response["error"])

    def run(self, *, input_file, output_file, kind, batch_size, **options):
        from tools.memory_construction_tool.memory_inference_tool import _shadow_enabled

        args = {"kind": kind, "batch_size": batch_size, **options}
        records = json.loads(Path(input_file).read_text(encoding="utf-8"))
        chunks = [records[i:i + batch_size] for i in range(0, len(records), batch_size)]
        meter = current_task_usage()
        shadow = options.get("shadow_enabled")
        if shadow is None:
            shadow = _shadow_enabled()
        budget = meter.max_model_calls - meter.model_calls if meter else float("inf")
        if len(chunks) < 2 or shadow or budget < MODEL_CALLS_PER_BATCH * len(chunks):
            return self.local.run(input_file=input_file, output_file=output_file, **args)

        output = Path(output_file)
        with TemporaryDirectory(dir=output.parent, prefix="perception-shards-") as work:
            scratch = Path(work)
            requests = []
            for index, chunk in enumerate(chunks):
                source = scratch / f"{index}.input.json"
                _write_json(source, chunk)
                requests.append({"input_file": str(source),
                                 "output_file": str(scratch / f"{index}.output.json"), **args})

            # Give both workers a batch before either can take work from the shared queue.
            remaining = deque(requests[2:])
            lock = Lock()
            cancel = Event()
            remote_events = []

            def consume(first, run_batch):
                batch = first
                try:
                    while batch is not None and not cancel.is_set():
                        run_batch(batch)
                        with lock:
                            batch = remaining.popleft() if remaining else None
                except Exception as exc:
                    cancel.set()
                    return exc
                return None

            def run_remote(batch):
                response = self._request(batch)
                remote_events.extend(response["events"])
                if response.get("error"):
                    raise RuntimeError(response["error"])

            self._remote_used = True
            with ThreadPoolExecutor(max_workers=1) as runner:
                remote_result = runner.submit(consume, requests[1], run_remote)
                local_error = consume(requests[0], lambda batch: self.local.run(**batch))
                remote_error = remote_result.result()
            if meter:
                meter.record_external_model_calls(remote_events, "32447")
            if local_error or remote_error:
                raise local_error or remote_error

            ordered = []
            for request in requests:
                batch = json.loads(Path(request["output_file"]).read_text(encoding="utf-8"))
                ordered.extend(batch)
            _write_json(output, ordered)


if __name__ == "__main__":
    import argparse
    import logging

    from tools.memory_construction_tool.memory_inference_tool import MemoryInferenceTool

    parser = argparse.ArgumentParser(description="运行共享目录上的感知推理工作进程")
    parser.add_argument("bus", type=Path, help="主进程和工作进程共用的任务目录")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    bus = args.bus
    bus.mkdir(parents=True, exist_ok=True)
    (bus / "worker.ready").touch()
    serve(bus, MemoryInferenceTool())
