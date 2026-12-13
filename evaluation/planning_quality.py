"""评估已保存的分阶段布局，不重跑搜索。"""
import json
from pathlib import Path

from rcpp_core.planning_data import spatial_task_split
from rcpp_core.planning_metrics import FrozenPlanningContext
from rcpp_core.planning_quality import METRIC_NAMES, evaluate_layout, load_substation_distances, zone_distances_km


def command(args):
    from evaluation.planning_experiment import write_json

    root = Path(args.experiment_dir)
    manifest = json.loads((root / "experiment.json").read_text(encoding="utf-8"))
    context = spatial_task_split(FrozenPlanningContext.from_dict(manifest["context"]))["test"]
    split = json.loads((root / "spatial_split.json").read_text(encoding="utf-8"))["test"]
    if split != {"zones": sorted(context.zone_demand_kwh),
                 "candidates": [c.rps_id for c in context.candidates], "quotas": list(context.quotas)}:
        raise ValueError("评价候选或配额与已保存的测试划分不一致")

    distances = (context.quality_distances_km if context.quality_crs else
                 zone_distances_km(context, args.od_regions))
    substation_distances = (load_substation_distances(context, args.substation_distances)
                            if args.substation_distances else context.substation_distances_km or None)

    report = json.loads((root / "report.json").read_text(encoding="utf-8"))
    layouts = []
    for row in report["rows"]:
        if row["method"] not in {"A", "C", "D"}:
            continue
        layout = {key: row[key] for key in ("method", "scenario", "seed", "status")}
        layout["mode"] = row.get("mode")
        if row["status"] == "completed":
            layout["stages"] = evaluate_layout(context, row["plan"], distances, substation_distances)
        layouts.append(layout)
    result = {
        "metrics": METRIC_NAMES,
        "quotas": list(context.quotas),
        "substation_distance_status": "provided" if substation_distances is not None else "input_missing",
        "layouts": layouts,
    }
    write_json(args.output, result)
    return {"output": args.output, "layouts": len(layouts),
            "substation_distance_status": result["substation_distance_status"]}
