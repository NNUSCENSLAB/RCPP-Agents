"""四指标工具共享同一冻结评价上下文。"""
from tools.base import BaseTool, ToolCategory
from tools.registry import register_tool
from rcpp_core.planning_metrics import FrozenPlanningContext, evaluate_selection, reference_plan


class _ReviewMetricTool(BaseTool):
    category = ToolCategory.REVIEW
    metric = ""

    def run(self, ctx=None, *, scored_candidates, evaluation_context, stage=3, **kwargs):
        context = (FrozenPlanningContext.from_dict(evaluation_context)
                   if isinstance(evaluation_context, dict) else evaluation_context)
        reference = reference_plan(context)
        ref_ids = [rid for rows in reference[:stage] for rid in rows]
        value = evaluate_selection(context, [c["rps_id"] for c in scored_candidates], ref_ids)[self.metric]
        if ctx is not None:
            ctx.set(self.metric, value)
        return float(value)


@register_tool
class ReviewSCRTool(_ReviewMetricTool):
    name = "review_scr"
    metric = "scr"


@register_tool
class ReviewDCRTool(_ReviewMetricTool):
    name = "review_dcr"
    metric = "dcr"


@register_tool
class ReviewNLETool(_ReviewMetricTool):
    name = "review_nle"
    metric = "nle"


@register_tool
class ReviewEBTool(_ReviewMetricTool):
    name = "review_eb"
    metric = "eb"
