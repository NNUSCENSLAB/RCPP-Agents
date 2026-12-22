"""结构化工具循环、按需委派和共享调用预算。"""
from __future__ import annotations
from rcpp_core.runtime_events import emit

from dataclasses import dataclass
from contextlib import nullcontext
import json
from typing import Callable

from pydantic import BaseModel, ConfigDict
from rcpp_core.context_compaction import (
    FEEDBACK_PREFIX, MAX_REPEATED_FEEDBACK, planning_request, repeated_feedback, repeated_layout_diagnostics,
)

from rcpp_core.run_store import RunStore, json_value


class ToolInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


@dataclass(frozen=True)
class AgentTool:
    name: str
    description: str
    input_model: type[BaseModel]
    execute: Callable

    def schema(self):
        return {"type": "function", "function": {"name": self.name, "description": self.description,
                "parameters": self.input_model.model_json_schema()}}

    def invoke(self, arguments):
        from rcpp_core.task_usage import tool_call

        tool_call(self.name)
        values = self.input_model.model_validate(arguments).model_dump()
        return json_value(self.execute(**values))


@dataclass(frozen=True)
class AgentSpec:
    name: str
    instructions: str
    output_model: type[BaseModel]
    max_calls: int = 8
    compact_evidence: bool = False


class AgentBudgetExceeded(RuntimeError):
    pass


@dataclass
class CallBudget:
    max_model_calls: int = 12
    max_tool_calls: int = 20
    model_calls: int = 0
    tool_calls: int = 0
    max_prompt_tokens: int | None = None
    prompt_tokens: int = 0


def summarize_sessions(sessions):
    calls = [call for s in sessions for call in s.get("calls", [])]
    costs = [c.get("cost_usd") for c in calls]
    summary = {"model_calls": len(calls), "failed_calls": sum(c.get("status") != "completed" for c in calls),
            "prompt_tokens": sum(c.get("prompt_tokens", 0) for c in calls),
            "completion_tokens": sum(c.get("completion_tokens", 0) for c in calls),
            "cost_usd": sum(costs) if all(c is not None for c in costs) else None,
            "tool_calls": sum(len(s.get("events", [])) for s in sessions)}
    memory_sizes = [c["memory_input_bytes"] for c in calls if "memory_input_bytes" in c]
    if memory_sizes:
        summary.update(peak_memory_input_bytes=max(memory_sizes), total_memory_input_bytes=sum(memory_sizes))
    return summary


class AgentRunner:
    """保存模型返回后执行工具，会话恢复时继续处理待执行调用。"""

    def __init__(self, model, store: RunStore):
        self.model, self.store = model, store

    def run(self, spec: AgentSpec, task: dict, tools: list[AgentTool], session_id: str,
            *, budget: CallBudget | None = None, parent: str | None = None, accept_output=None, context_progress=None,
            omit_tools=None, complete_from_tools=None, tool_section=None):
        if len({tool.name for tool in tools}) != len(tools):
            raise ValueError("同一 Agent 的工具名称须唯一")
        if parent:
            emit("agent.delegated", agent=spec.name, parent=parent)
        definitions = [t.schema() for t in tools]
        definition = {"agent": spec.name, "instructions": spec.instructions, "task": task,
                      "tools": definitions, "output": spec.output_model.model_json_schema(),
                      "max_calls": spec.max_calls, "model": getattr(self.model, "model", None),
                      "provider": getattr(self.model, "provider", None)}
        self.store.bind("agent", session_id, definition)
        state = self.store.load("agent", session_id)
        if not state:
            state = {"agent": spec.name, "parent": parent, "status": "running", "calls": [], "events": [],
                     "pending": [], "messages": [
                         {"role": "system", "content": spec.instructions + "\n最终输出符合此JSON结构：" +
                          json.dumps(spec.output_model.model_json_schema(), ensure_ascii=False)},
                         {"role": "user", "content": json.dumps(task, ensure_ascii=False)}]}
            self.store.save("agent", session_id, state)
        if state.get("status") == "completed":
            return state["output"]
        state["status"] = "running"
        if budget is None:
            sessions = [s for s in self.store.entries("agent", session_id)
                        if s["session_id"] == session_id or s["session_id"].startswith(session_id + "/")]
            usage = summarize_sessions(sessions)
            budget = CallBudget(model_calls=usage["model_calls"], tool_calls=usage["tool_calls"])
        by_name = {tool.name: tool for tool in tools}

        def reused_diagnostics():
            return repeated_layout_diagnostics(state["events"]) if spec.compact_evidence else {}

        while True:
            while state["pending"]:
                if budget.tool_calls >= budget.max_tool_calls:
                    state["status"] = "budget_exhausted"
                    self.store.save("agent", session_id, state)
                    raise AgentBudgetExceeded("本轮工具调用预算用尽")
                call = state["pending"][0]
                function = call["function"]
                budget.tool_calls += 1
                emit("tool.started", agent=spec.name, tool=function["name"], call=call["id"])
                try:
                    arguments = json.loads(function["arguments"])
                    if function["name"] in reused_diagnostics():
                        raise ValueError("当前布局已读取该类诊断，请使用已有结果选择可用的布局修改或提交操作")
                    from rcpp_core.task_usage import usage_section
                    scope = usage_section(tool_section()) if tool_section else nullcontext()
                    with scope:
                        output = by_name[function["name"]].invoke(arguments)
                except AgentBudgetExceeded:
                    state["status"] = "budget_exhausted"
                    self.store.save("agent", session_id, state)
                    raise
                except Exception as exc:
                    output = {"error": f"{type(exc).__name__}: {exc}"}
                emit("tool.completed", agent=spec.name, tool=function["name"], call=call["id"],
                     failed=isinstance(output, dict) and "error" in output,
                     summary={k: str(output[k])[:180] for k in ("summary", "suggested_operation", "best_utility",
                              "accepted", "delta", "status") if isinstance(output, dict) and k in output})
                state["events"].append({"agent": spec.name, "call_id": call["id"], "tool": function["name"],
                                        "arguments": function["arguments"], "result": output})
                state["messages"].append({"role": "tool", "tool_call_id": call["id"],
                                          "content": json.dumps(output, ensure_ascii=False)})
                state["pending"].pop(0)
                self.store.save("agent", session_id, state)
            if complete_from_tools is not None:
                tool_result = complete_from_tools()
                if tool_result is not None:
                    output = spec.output_model.model_validate(tool_result).model_dump()
                    state.update(status="completed", output=output)
                    self.store.save("agent", session_id, state)
                    return output
            if budget.model_calls >= budget.max_model_calls or len(state["calls"]) >= spec.max_calls:
                state["status"] = "budget_exhausted"
                self.store.save("agent", session_id, state)
                raise AgentBudgetExceeded("本轮模型调用预算用尽")
            budget.model_calls += 1
            state["calls"].append({"status": "started", "prompt_tokens": 0, "completion_tokens": 0,
                                   "cost_usd": None})
            self.store.save("agent", session_id, state)
            try:
                retained = reused_diagnostics()
                omitted = set(omit_tools() if omit_tools else ()) | retained.keys()
                available = [d for d in definitions if d["function"]["name"] not in omitted]
                messages = state["messages"]
                tokens = None
                if spec.compact_evidence:
                    messages, tokens = planning_request(state, available, self.model, context_progress, retained.values())
                    if tokens is not None:
                        state["calls"][-1]["estimated_prompt_tokens"] = tokens
                    sent = {m["tool_call_id"]: m["content"] for m in messages if m["role"] == "tool"}
                    evidence = [event["call_id"] for event in state["events"]
                                if event["tool"] == "read_planning_evidence"]
                    state["calls"][-1]["memory_input_bytes"] = sum(
                        len(sent.get(call_id, "").encode("utf-8")) for call_id in evidence)
                if budget.max_prompt_tokens is not None and (
                        budget.prompt_tokens >= budget.max_prompt_tokens
                        or (tokens is not None and budget.prompt_tokens + tokens > budget.max_prompt_tokens)):
                    budget.model_calls -= 1
                    state["calls"].pop()
                    state.update(status="budget_exhausted", budget_reason="input_tokens")
                    self.store.save("agent", session_id, state)
                    raise AgentBudgetExceeded("规划输入 Token 预算用尽")
                emit("model.started", agent=spec.name, number=budget.model_calls)
                response = self.model.complete(messages, available)
                emit("model.completed", agent=spec.name, tokens=(response.get("usage") or {}).get("prompt_tokens"))
            except AgentBudgetExceeded:
                raise
            except Exception as exc:
                state["calls"][-1].update(status="failed", error=f"{type(exc).__name__}: {exc}")
                state["status"] = "failed"
                self.store.save("agent", session_id, state)
                raise
            state["calls"][-1].update(response.get("usage", {}), status="completed")
            budget.prompt_tokens += state["calls"][-1]["prompt_tokens"]
            message = response["message"]
            state["messages"].append(message)
            state["pending"] = list(message.get("tool_calls") or [])
            self.store.save("agent", session_id, state)
            if state["pending"]:
                continue
            try:
                output = spec.output_model.model_validate_json(message.get("content") or "").model_dump()
                if accept_output is not None:
                    accept_output(output)
            except ValueError as exc:
                state["messages"].append({"role": "user", "content": f"{FEEDBACK_PREFIX}{exc}"})
                stalled = spec.compact_evidence and repeated_feedback(state["messages"])[1] >= MAX_REPEATED_FEEDBACK
                if stalled:
                    state["status"] = "stalled"
                self.store.save("agent", session_id, state)
                if stalled:
                    raise RuntimeError("连续返回相同的无效规划结果，已保存当前进度")
                continue
            state.update(status="completed", output=output)
            self.store.save("agent", session_id, state)
            return output
