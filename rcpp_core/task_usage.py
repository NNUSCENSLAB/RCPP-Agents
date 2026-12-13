"""记录一次规划任务的实际模型和工具调用。"""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
import json
from time import perf_counter
from typing import Optional

from rcpp_core.agent_runtime import AgentBudgetExceeded


_meter = ContextVar("task_usage", default=None)
_section = ContextVar("task_usage_section", default="workflow")


@dataclass
class TaskUsage:
    ledger: object
    max_model_calls: int
    max_tool_calls: int
    model_calls: int = 0
    tool_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    planning_input_tokens: int = 0
    planning_output_tokens: int = 0
    planning_elapsed_s: float = 0.0
    targets: dict = field(default_factory=dict)

    @classmethod
    def recover(cls, ledger, max_model_calls, max_tool_calls):
        meter = cls(ledger, max_model_calls, max_tool_calls)
        if ledger.is_file():
            for line in ledger.read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                if row["kind"] == "quality_target":
                    meter.targets[row["scenario"]] = row["usage"]
                elif row["kind"] == "planning_elapsed":
                    meter.planning_elapsed_s += row["elapsed_s"]
                elif row["status"] == "started":
                    key = f"{row['kind']}_calls"
                    setattr(meter, key, max(getattr(meter, key), row["call"]))
                elif row["kind"] == "model":
                    meter.add_tokens(row, row.get("section"))
        return meter

    def add_tokens(self, row, section):
        input_tokens, output_tokens = row.get("input_tokens") or 0, row.get("output_tokens") or 0
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens
        if section == "planning":
            self.planning_input_tokens += input_tokens
            self.planning_output_tokens += output_tokens

    def target_reached(self, scenario):
        if scenario not in self.targets:
            snapshot = self.summary()
            snapshot.pop("targets")
            self.targets[scenario] = snapshot
            self.write({"kind": "quality_target", "scenario": scenario, "usage": snapshot})

    def write(self, row):
        with self.ledger.open("a", encoding="utf-8") as stream:
            print(json.dumps(row, ensure_ascii=False), file=stream)

    def start(self, kind, name):
        field = f"{kind}_calls"
        count = getattr(self, field) + 1
        if count > getattr(self, f"max_{field}"):
            raise AgentBudgetExceeded(f"任务 {kind} 总调用预算用尽")
        setattr(self, field, count)
        self.write({"kind": kind, "name": name, "call": count, "status": "started"})
        return count

    def record_external_model_calls(self, events, worker):
        calls = {}
        for event in events:
            number = event["call"]
            if event["status"] == "started":
                calls[number] = self.start("model", event["name"])
                continue
            self.add_tokens(event, event.get("section"))
            self.write({**event, "call": calls[number], "gpu_worker": worker})

    def summary(self):
        return {k: getattr(self, k) for k in ("model_calls", "tool_calls", "input_tokens", "output_tokens",
                                              "planning_input_tokens", "planning_output_tokens", "planning_elapsed_s", "targets")}


def current_task_usage():
    return _meter.get()


@contextmanager
def usage_section(section):
    meter = _meter.get()
    started = perf_counter() if meter and section == "planning" and _section.get() != section else None
    token = _section.set(section)
    try:
        yield
    finally:
        _section.reset(token)
        if started is not None:
            elapsed = perf_counter() - started
            meter.planning_elapsed_s += elapsed
            meter.write({"kind": "planning_elapsed", "elapsed_s": elapsed})


@contextmanager
def measured_task(meter):
    token = _meter.set(meter)
    try:
        yield meter
    finally:
        _meter.reset(token)


@contextmanager
def model_call(name, input_tokens: Optional[int] = None):
    meter = _meter.get()
    row = {"input_tokens": input_tokens, "output_tokens": None}
    if meter is None:
        yield row
        return
    call = meter.start("model", name)
    started = perf_counter()
    status = "failed"
    try:
        yield row
        status = "completed"
    finally:
        section = _section.get()
        meter.add_tokens(row, section)
        meter.write({"kind": "model", "name": name, "call": call, "status": status,
                     "elapsed_s": perf_counter() - started, "section": section, **row})


def tool_call(name):
    meter = _meter.get()
    if meter is not None:
        meter.start("tool", name)
