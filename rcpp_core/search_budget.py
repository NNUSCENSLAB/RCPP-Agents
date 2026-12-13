"""按当前通知的剩余预算分配多角色提案调用，并根据已保留方案的质量决定是否继续。"""
from math import ceil


def proposal_limit(remaining_calls, remaining_evaluations, evaluations):
    """首个评分沿用完整额度。后续按剩余名额均分，允许多一次角色咨询。"""
    if evaluations == 0:
        return remaining_calls
    return min(remaining_calls, ceil(remaining_calls / remaining_evaluations) + 1)


def low_yield_stop(trace, row):
    """在原有达标、主动提交、硬预算等停止条件之后检查。"""
    if (not row["evaluated"] and row.get("candidate_budget_exhausted") and row.get("proposal_call_limit")
            and row["usage"]["model_calls"] >= row["proposal_call_limit"]):
        return "proposal_call_limit"
    if not row["evaluated"] or row["review"]["gap_reduction"] > 0:
        return ""
    previous = next((step for step in reversed(trace) if step["evaluated"]), None)
    if previous and previous["review"]["gap_reduction"] <= 0:
        return "quality_plateau"
    return ""
