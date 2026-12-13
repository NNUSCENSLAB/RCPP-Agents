"""基于冻结OD需求与共同参照的NLE评价。"""
from rcpp_core.planning_metrics import evaluate_selection, reference_plan


class NetworkLossEfficiencyCalculator:
    def calculate(self, planning_results, scene_semantic_memory=None, poi_gdf=None, grid_points_gdf=None,
                  *, evaluation_context, stage=3):
        """评价累计布局，所有指标使用同一冻结上下文。"""
        reference = reference_plan(evaluation_context)
        ref_ids = [rid for rows in reference[:stage] for rid in rows]
        selected = [p.rps_id for p in planning_results]
        return evaluate_selection(evaluation_context, selected, ref_ids)["nle"]
