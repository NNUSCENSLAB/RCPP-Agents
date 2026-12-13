"""基于固定四指标的分阶段累计结果复核。"""
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path

from configs.data_config import REVIEW_SCORE_THRESHOLD_DEFAULT
from rcpp_core.planning_metrics import SCENARIO_WEIGHTS, evaluate_plan


@dataclass
class ReviewMetrics:
    scr: float
    dcr: float
    nle: float
    eb: float
    scenario: str

    def to_dict(self):
        return asdict(self)

    def calculate_score(self):
        return sum(w * value for w, value in zip(SCENARIO_WEIGHTS[self.scenario], (self.scr, self.dcr, self.nle, self.eb)))


class ReviewAgent:
    def __init__(self, threshold_mu=REVIEW_SCORE_THRESHOLD_DEFAULT):
        self.threshold_mu = threshold_mu

    def evaluate_plan(self, context, plan, scenario):
        return evaluate_plan(context, plan, scenario)

    @staticmethod
    def review_step(before, retained, targets, row):
        """在同一次搜索内复核实际效果，用原预算把反例交回决策角色。"""
        from rcpp_core.planning_tasks import gap_cost, quality_gaps

        gaps = quality_gaps(retained, targets)
        previous = quality_gaps(before, targets)
        rejected = row.get("evaluated") and not row["accepted"]
        feedback = row.get("feedback") or {}
        if not gaps:
            action = "complete"
        elif rejected or feedback.get("status") == "review_required":
            role = (row.get("collaboration") or {}).get("role")
            action = "replan" if role == "Review" else "review"
        else:
            action = "diagnose"
        rejected_move = row.get("layout_changes", []) if rejected else []
        return {"next_action": action, "gaps_remaining": len(gaps),
                "gap_reduction": gap_cost(previous) - gap_cost(gaps),
                "rejected_move": [{"stage": item["stage"], "removed": item["removed"][:2],
                                   "added": item["added"][:2]} for item in rejected_move],
                "rejected_operation": row["operator"] if rejected else None,
                "last_advice_id": ((row.get("collaboration") or {}).get("advice") or {}).get("advice_id")}

    def evaluate_outcomes(self, phased_strategy, scored_candidates, *, evaluation_context=None,
                          review_attempt=0, max_readjust_rounds=0, task=None, **kwargs):
        if evaluation_context is None:
            raise ValueError("Review评价须提供冻结OD需求与共同候选上下文")
        plan = tuple(tuple(p["selected_rps_ids"]) for p in phased_strategy["phases"])
        if task:
            from rcpp_core.planning_tasks import prepare_search, quality_gaps
            evaluation_context, _, _ = prepare_search(evaluation_context, task, ((0.2,) * 5,) * 3)
        result = self.evaluate_plan(evaluation_context, plan, phased_strategy["scenario"])
        threshold = None if evaluation_context.quality_crs else self.threshold_mu
        passed = result["feasible"] if threshold is None else result["utility"] >= threshold
        gaps = quality_gaps(result, task["targets"]) if task else []
        passed = passed and not gaps
        return {**result, "metrics": result["stages"][-1]["metrics"],
                "comprehensive_score": result["utility"], "threshold": threshold, "passed": passed,
                "quality_gaps": gaps,
                "feedback": "质量门槛已通过" if passed else "按剩余缺口记录本次复核结果",
                "search_review": (phased_strategy.get("optimization") or {}).get("last_review"),
                # 改策在搜索内完成，终验不重新分配候选和推理预算。
                "readjust_scheduled": False,
                "review_round": review_attempt + 1, "max_readjust_rounds": max_readjust_rounds,
                "timestamp": datetime.now(timezone.utc).isoformat()}


def write_review_metrics_json(path, review_result):
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(review_result, ensure_ascii=False, indent=2), encoding="utf-8")
