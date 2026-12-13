"""根据持久化状态构建规划模型可见的请求。"""
from __future__ import annotations

import json


DIAGNOSTIC_TOOLS = {
    "inspect_grid", "inspect_demand", "inspect_coverage",
    "read_planning_evidence",
    "adjust_weights", "replace_candidate", "swap_stages", "evaluate_candidate",
}
FEEDBACK_PREFIX = "请修正最终JSON结构："
MAX_REPEATED_FEEDBACK = 3
LAYOUT_DIAGNOSTICS = {"inspect_demand", "inspect_grid", "inspect_coverage"}


def repeated_layout_diagnostics(events):
    """识别当前布局上重复读取的同阶段诊断，保留最新有效回执。"""
    seen = {}
    repeated = {}
    for event in reversed(events):
        result = event["result"]
        if not isinstance(result, dict) or "error" in result:
            continue
        tool = event["tool"]
        if tool in {"advance_stage", "finish_search", "evaluate_candidate"}:
            break
        if tool in LAYOUT_DIAGNOSTICS:
            key = tool, json.loads(event["arguments"])["stage"]
            if key in seen:
                repeated.setdefault(tool, seen[key])
            else:
                seen[key] = event["call_id"]
    return repeated


def repeated_feedback(messages):
    """返回最后一组相同的纠正反馈及连续出现次数。"""
    end = len(messages)
    if end < 2:
        return end, 0
    feedback = messages[-1]
    if feedback["role"] != "user" or not (feedback.get("content") or "").startswith(FEEDBACK_PREFIX):
        return end, 0
    while end >= 4 and messages[end - 3] == feedback:
        previous = messages[end - 4]
        if previous["role"] != "assistant" or previous.get("tool_calls"):
            break
        end -= 2
    start = end - 2
    return start, (len(messages) - start) // 2


def diagnostic_reference(event):
    result = event["result"]
    reference = {"tool": event["tool"], "previous_call": event["call_id"],
                 "arguments": event["arguments"]}
    if isinstance(result, dict):
        reference.update({k: result[k] for k in (
            "stage", "rps_id", "decision_id", "branch", "memory_id", "rule_version", "missing",
            "matching_candidates", "covered_pois", "total_pois", "operator", "accepted",
            "utility", "delta", "attempt", "best_utility", "error") if k in result})
    return {"prior_diagnostic": reference, "detail": "需要详情时按当前方案重新调用相应工具"}


def _structured_progress(events, supplied):
    progress = {}
    for event in events:
        result = event["result"]
        if not isinstance(result, dict) or "error" in result:
            continue
        if event["tool"] in {"advance_stage", "begin_search", "finish_search"}:
            progress.update({k: result[k] for k in (
                "stage", "next_stage", "scenario", "scenarios_completed", "status",
                "disposition", "quotas", "attempt", "best_utility", "allowed_operations") if k in result})
        if event["tool"] == "evaluate_candidate":
            progress["last_evaluation"] = {k: result[k] for k in (
                "operator", "accepted", "utility", "delta", "attempt", "best_utility") if k in result}
    if supplied:
        progress.update(supplied())
    return progress


def planning_request(state, tools, model, progress=None, keep_diagnostic_calls=()):
    """保留原审计轨迹，只在请求中缩短重试和历史诊断。"""
    history = state["messages"]
    tail, count = repeated_feedback(history)
    messages = history if count < 2 else history[:tail] + history[-2:]
    last_tool = max((i for i, m in enumerate(messages) if m.get("tool_calls")), default=len(messages))
    events = state["events"]
    handoffs = {e["call_id"] for e in events if e["tool"] == "advance_stage"
                and isinstance(e["result"], dict) and e["result"].get("next_stage")
                and e["result"].get("stage") != e["result"]["next_stage"]}
    references = {e["call_id"]: diagnostic_reference(e) for e in events
                  if e["tool"] in DIAGNOSTIC_TOOLS and e["call_id"] not in keep_diagnostic_calls}
    for i, message in enumerate(messages[:last_tool]):
        if message.get("tool_call_id") in references:
            value = json.dumps(references[message["tool_call_id"]], ensure_ascii=False)
            if len(value) < len(message["content"]):
                if messages is history:
                    messages = list(messages)
                messages[i] = {**message, "content": value}

    # 只在模型适配器明确提供窗口及真实计数时执行预算重建。
    budget = getattr(model, "input_token_budget", None)
    measure = getattr(model, "count_input_tokens", None)
    boundary = max((i for i, m in enumerate(messages) if
                    any(call["id"] in handoffs for call in m.get("tool_calls") or [])), default=2)
    if boundary > 2 and progress:
        original = history[1]
        task = {"fixed_task": original["content"], "current_progress": _structured_progress(events, progress)}
        messages = [history[0], {**original, "content": json.dumps(task, ensure_ascii=False)}, *messages[boundary:]]
        last_tool -= boundary - 2
    if not isinstance(budget, int) or not callable(measure):
        return messages, None
    tokens = measure(messages, tools)
    if tokens <= budget * .75:
        return messages, tokens
    if history[0]["role"] != "system" or history[1]["role"] != "user":
        raise ValueError("规划会话缺少固定指令或任务输入")
    recent = messages[max(2, last_tool):] if last_tool < len(messages) else messages[-2:] if count else []
    snapshot = _structured_progress(events, progress)
    original = history[1]
    task = {"fixed_task": original["content"], "current_progress": snapshot}
    rebuilt = [history[0], {**original, "content": json.dumps(task, ensure_ascii=False)}, *recent]
    tokens = measure(rebuilt, tools)
    if tokens > budget:
        raise ValueError("当前任务及最新工具批次超出模型输入预算")
    return rebuilt, tokens
