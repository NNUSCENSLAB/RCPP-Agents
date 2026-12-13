"""共同规划任务的阶段事件、可行性约束及质量门槛。"""
from dataclasses import replace
from math import isfinite

from rcpp_core.planning_metrics import P0_METRICS, ranked_plan, validate_plan


def quality_gaps(result, targets):
    gaps = []
    for target in targets:
        stage = target["stage"]
        key = target["metric"]
        goal = target["value"]
        row = result["stages"][stage - 1]
        actual = (row["normalized_service_effectiveness"] if key == "normalized_service_effectiveness"
                  else row["metrics"][key])
        limit = key == "mean_substation_distance_km"
        delta = (actual - goal if limit else goal - actual) if actual is not None else None
        if delta is None or delta > 1e-10:
            gaps.append({**target, "actual": actual, "gap": delta, "direction": "decrease" if limit else "increase",
                         "constraint": "actual <= value" if limit else "actual >= value"})
    return gaps


def gap_cost(gaps):
    return sum(1 if item["gap"] is None else item["gap"] / max(abs(item["value"]), 1e-6) for item in gaps)


def prepare_search(context, task, weights):
    """在启动布局确认后应用扩张事件，以共同草案构造合法搜索起点。"""
    if not task:
        return context, ranked_plan(context, weights), {}
    draft = tuple(tuple(ids) for ids in task["reference_plan"])
    base = replace(context, locked_start=(), excluded_ids=())
    validate_plan(base, draft)
    event = task.get("event") or {}
    withdrawn = tuple(event.get("withdrawn_ids", ()))
    if event and (event.get("stage") != 2 or not withdrawn or not event.get("reason")
                  or not set(withdrawn).issubset(base.candidate_index) or not set(withdrawn).intersection(draft[1])):
        raise ValueError("扩张事件须说明原因，并撤出扩张参考草案上的已知车位")
    constrained = replace(base, locked_start=draft[0], excluded_ids=withdrawn)
    pre_event = [list(row) for row in draft]
    if withdrawn:
        available = set(base.candidate_index) - set(withdrawn) - set(sum(draft, ()))
        for phase, ids in enumerate(pre_event[1:], 1):
            for index, rid in enumerate(ids):
                if rid in withdrawn:
                    incoming = min(available, key=lambda c: (-sum(value * weight for value, weight in
                                   zip(base.candidate_index[c].features[phase], (0.2,) * 5)), c))
                    ids[index] = incoming
                    available.remove(incoming)
    plan = tuple(tuple(row) for row in pre_event)
    validate_plan(constrained, plan)
    return constrained, plan, {"stage": 2, "reason": event.get("reason"), "withdrawn_ids": withdrawn,
                               "reference_plan": draft} if event else {}


def validate_targets(targets, context):
    if not targets:
        raise ValueError("共同任务须声明至少一项阶段质量门槛")
    allowed = {*P0_METRICS, "normalized_service_effectiveness"}
    if context.activity_weights and context.capacity_kwh is None:
        allowed.remove("dcr")
    for item in targets:
        if (item["stage"] not in (1, 2, 3) or item["metric"] not in allowed or
                not isfinite(item["value"]) or item["value"] < 0):
            raise ValueError("阶段质量门槛与评价口径不匹配")
