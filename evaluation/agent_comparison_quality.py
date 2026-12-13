"""离线评价两种架构在同一鼓楼区正式批次中提交的布局。"""
from __future__ import annotations

import argparse
from contextlib import closing
from dataclasses import replace
import json
from pathlib import Path
import sqlite3
from statistics import mean, median

from evaluation.agent_comparison import ARMS, performance_table
from evaluation.planning_quality import (METRIC_NAMES, evaluate_layout, load_substation_distances,
                                         zone_distances_km)
from rcpp_core.planning_metrics import FrozenPlanningContext, SCENARIO_WEIGHTS
from rcpp_core.planning_quality import low_access_zones


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def snapshot_batch(batch_dir):
    """提取验收通过的车位清单和共同评价输入，原任务文件只读。"""
    root = Path(batch_dir)
    result_dir = root / "formal-results"
    pair_ids = [task["pair_id"] for task in _read_json(root / "round-matrix.json")["tasks"]]
    formal = _read_json(result_dir / "results.json")
    performance_table(pair_ids, formal)
    reference_path = root / "quality-reference-context.json"
    reference = (FrozenPlanningContext.from_dict(_read_json(reference_path))
                 if reference_path.is_file() else None)
    context = reference
    candidates = dict(reference.candidate_index) if reference else {}
    station_distances = dict(reference.substation_distances_km) if reference else {}
    first_binding = None
    runs = []
    for row in formal:
        record = {key: row[key] for key in ("pair_id", "arm", "run_kind", "status")}
        runs.append(record)
        if row["status"] != "passed":
            continue
        run_id = f"{row['pair_id']}-{row['arm']}"
        run_dir = result_dir / run_id
        result = _read_json(run_dir / "result.json")
        if (result["runtime"], result["thread_id"]) != (row["arm"], run_id):
            raise ValueError(f"方案来源与正式验收记录不一致：{run_id}")
        if row["scenario_validation"] != dict.fromkeys(SCENARIO_WEIGHTS, []):
            raise ValueError(f"正式情景验收记录有缺项或保留问题：{run_id}")
        db = (run_dir / "workflow.sqlite").resolve().as_uri() + "?mode=ro"
        with closing(sqlite3.connect(db, uri=True)) as connection:
            saved = connection.execute("SELECT payload FROM runtime_state WHERE namespace='workflow' AND run_id=?",
                                       (run_id,)).fetchone()
        payload = json.loads(saved[0]) if saved else {}
        if payload.get("status") != "completed":
            raise ValueError(f"正式运行缺少已完成的阶段检查点：{run_id}")
        state = payload["state"]
        frozen = FrozenPlanningContext.from_dict(state["planning_context"])
        if len(frozen.candidates) != row["suitable_count"]:
            raise ValueError(f"冻结适宜车位数与验收记录不一致：{run_id}")
        layouts = {}
        for scenario in SCENARIO_WEIGHTS:
            recorded = result["scenario_results"][scenario]
            committed = state["scenario_results"][scenario]
            phases = recorded["phased_strategy"]["phases"]
            layout = [phase["selected_rps_ids"] for phase in phases]
            if (recorded["status"] != "review_completed"
                    or phases != committed["phased_strategy"]["phases"]
                    or list(map(len, layout)) != row["phase_counts"][scenario]
                    or any(rid not in frozen.candidate_index for phase in layout for rid in phase)):
                raise ValueError(f"方案与阶段检查点或验收名额不一致：{run_id}/{scenario}")
            layouts[scenario] = layout
        quotas = tuple(row["phase_counts"][next(iter(SCENARIO_WEIGHTS))])
        for layout in layouts.values():
            if tuple(map(len, layout)) != quotas:
                raise ValueError(f"同一轮的多情景缺少共同阶段名额：{run_id}")
        if context is None:
            context = replace(frozen, fixed_quotas=None)
        if frozen.zone_demand_kwh != context.zone_demand_kwh or frozen.parameters != context.parameters:
            raise ValueError(f"全区需求或评价参数与共同参考不一致：{run_id}")
        if context.quality_crs:
            if (frozen.quality_crs != context.quality_crs
                    or frozen.zone_centroids_m != context.zone_centroids_m):
                raise ValueError(f"评价分区质心与共同参考不一致：{run_id}")
            for rid, distance in frozen.substation_distances_km.items():
                if station_distances.setdefault(rid, distance) != distance:
                    raise ValueError(f"车位变电站路网距离与共同评价输入不一致：{rid}")
        if reference is None:
            binding = replace(frozen, fixed_quotas=None).to_dict()
            if first_binding is not None and binding != first_binding:
                raise ValueError("各轮冻结候选不同时，请提供独立冻结的共同参考布局上下文")
            first_binding = binding
        for candidate in frozen.candidates:
            existing = candidates.setdefault(candidate.rps_id, candidate)
            if (existing.zone_id, existing.coordinates) != (candidate.zone_id, candidate.coordinates):
                raise ValueError(f"车位空间信息与共同评价输入不一致：{run_id}/{candidate.rps_id}")
        record["layouts"] = layouts
        record["quotas"] = list(quotas)
    if not any(row["status"] == "passed" for row in runs):
        raise ValueError("正式批次没有通过验收的规划结果")
    evaluation_context = replace(context, candidates=tuple(candidates.values()), fixed_quotas=context.quotas,
                                 substation_distances_km=station_distances)
    return {"batch": root.name, "evaluation_context": evaluation_context.to_dict(),
            "reference_layout": context.reference_stages, "pair_ids": pair_ids, "runs": runs}


def compare_saved_layouts(context, pair_ids, runs, distances_km, substation_distances_km=None, *,
                          reference_layout=None):
    """按同轮、情景和阶段汇总四项指标，保留逐分区可达性。"""
    expected = {(pair, arm) for pair in pair_ids for arm in ARMS}
    records = {(row["pair_id"], row["arm"]): row for row in runs if row["run_kind"] == "formal"}
    if not pair_ids or len(set(pair_ids)) != len(pair_ids) or set(records) != expected or len(runs) != len(expected):
        raise ValueError("正式运行须与两组完整的轮次清单一致")
    if reference_layout is None:
        reference_layout = context.reference_stages
    reference = evaluate_layout(context, reference_layout, distances_km)[0]["metrics"]["gravity_access"]
    low_zones = list(context.reference_low_access_zones) or low_access_zones(reference)
    samples, layouts, comparable, unmatched, outside = {}, [], [], [], []
    for pair in pair_ids:
        left, right = (records[pair, arm] for arm in ARMS)
        if left["status"] != "passed" or right["status"] != "passed":
            continue
        comparable.append(pair)
        for scenario in SCENARIO_WEIGHTS:
            by_arm = {}
            for arm in ARMS:
                run = records[pair, arm]
                plan = tuple(tuple(sorted(stage)) for stage in run["layouts"][scenario])
                first_outside = next((i for i, ids in enumerate(plan) if not set(ids).issubset(context.candidate_index)), 3)
                if first_outside != 3:
                    if not context.activity_weights:
                        raise ValueError("历史布局包含冻结评价范围之外的车位")
                    outside.append({"pair_id": pair, "arm": arm, "scenario": scenario,
                                    "first_affected_stage": first_outside + 1,
                                    "rps_ids": sorted(set(sum(plan, ())) - context.candidate_index.keys())})
                    plan = plan[:first_outside] + ((),) * (3 - first_outside)
                    run_context = replace(context, fixed_quotas=tuple(map(len, plan)))
                else:
                    run_context = replace(context, fixed_quotas=tuple(run["quotas"])) if "quotas" in run else context
                stages = evaluate_layout(run_context, plan, distances_km, substation_distances_km)[:first_outside]
                layouts.append({"pair_id": pair, "arm": arm, "scenario": scenario, "stages": stages})
                selected = set()
                for additions, stage in zip(plan, stages):
                    selected.update(additions)
                    access = stage["metrics"]["gravity_access"]
                    values = {**stage["metrics"], "gravity_access": mean(access[z] for z in low_zones),
                              "normalized_service_effectiveness": stage["normalized_service_effectiveness"]}
                    by_arm.setdefault(stage["stage"], {})[arm] = (selected.copy(), values)
            for phase, arms in by_arm.items():
                if set(arms) != set(ARMS):
                    continue
                (first_ids, first), (second_ids, second) = (arms[arm] for arm in ARMS)
                if len(first_ids) != len(second_ids):
                    unmatched.append({"pair_id": pair, "scenario": scenario, "stage": phase,
                                      "counts": dict(zip(ARMS, (len(first_ids), len(second_ids))))})
                    continue
                samples.setdefault((scenario, phase, len(first_ids)), []).append({
                    "pair_id": pair, "identical_layout": first_ids == second_ids,
                    **dict(zip(ARMS, (first, second))),
                })

    summary = []
    for (scenario, phase, count), observations in samples.items():
        metrics = {}
        for name in (*METRIC_NAMES, "normalized_service_effectiveness"):
            first, second = ([row[arm][name] for row in observations] for arm in ARMS)
            metrics[name] = None if first[0] is None else {
                **dict(zip(ARMS, (median(first), median(second)))),
                "median_delta": median(b - a for a, b in zip(first, second)),
            }
        summary.append({"scenario": scenario, "stage": phase, "cumulative_count": count,
                        "comparable_rounds": len(observations),
                        "identical_layouts": sum(row["identical_layout"] for row in observations), "metrics": metrics,
                        "rounds": observations})
    return {"metrics": METRIC_NAMES, "comparison_pair_ids": comparable, "evaluation_zones": len(reference),
            "quotas": list(context.quotas), "available_rounds": len(pair_ids), "low_access_zones": low_zones,
            "substation_distance_status": "provided" if substation_distances_km is not None else "input_missing",
            "paired_stages": sum(row["comparable_rounds"] for row in summary),
            "unequal_count_stages": unmatched,
            "outside_scope_layouts": outside,
            "identical_cumulative_layouts": sum(row["identical_layouts"] for row in summary),
            "summary": summary, "layouts": layouts}


def markdown_report(report):
    names = {"equity_oriented": "公平", "efficiency_oriented": "效率", "balance_oriented": "均衡"}
    formats = dict(zip(METRIC_NAMES, (".3%", ".3f", ",.1f", ".3f")))
    headings = ("情景", "阶段", "累计车位", *METRIC_NAMES.values())
    lines = ["# 1 规划方案质量对比", "",
             f"　　{report['batch']} 正式批次包含 {report['available_rounds']} 轮。"
             f"{report['paired_stages']} 个同轮、同情景、同阶段对照中，"
             f"{report['identical_cumulative_layouts']} 个累计车位集合完全相同。",
             "",
             "　　各单元格按单 Agent／RCPP-Agents／逐轮差值中位数显示。"
             "前三项为用户侧指标，数值越高越好。Mean substation-distance proxy 为政府实施侧指标，"
             "单位为 km，数值越小越好。"
             f"Gravity access 取共同五维等权参考布局的 {len(report['low_access_zones'])} 个低可达分区均值。",
             "", "| " + " | ".join(headings) + " |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for row in report["summary"]:
        cells = [names[row["scenario"]], str(row["stage"]), str(row["cumulative_count"])]
        for name, spec in formats.items():
            metric = row["metrics"][name]
            cells.append("／".join(format(metric[key], spec) for key in (*ARMS, "median_delta"))
                         if metric is not None else "数据缺失")
        lines.append("| " + " | ".join(cells) + " |")
    if report["substation_distance_status"] == "input_missing":
        lines.extend(("", "　　本批次的政府实施侧指标缺少按车位 ID 提供的、经核实的最近变电站路网距离表。"
                      "适宜性筛查使用的是到电力设施 POI 的直线距离，两项距离使用不同的输入和算法。"))
    if report["unequal_count_stages"]:
        lines.extend(("", f"　　另有 {len(report['unequal_count_stages'])} 个阶段的累计车位数不同，"
                      "各组数量在 JSON 中逐阶段报告。"))
    if report.get("outside_scope_layouts"):
        lines.extend(("", f"　　{len(report['outside_scope_layouts'])} 套历史布局含新评价范围外的车位。"
                      "报告仅汇总双方仍在范围内的累计阶段，受影响阶段和车位 ID 见 JSON。"))
    return "\n".join(lines) + "\n"


def main():
    from evaluation.planning_experiment import write_json

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    snapshot = commands.add_parser("snapshot", help="从正式批次提取保存的布局和冻结输入")
    snapshot.add_argument("batch_dir", type=Path)
    snapshot.add_argument("--output", required=True, type=Path)
    score = commands.add_parser("score", help="对已保存的方案逐阶段计分并生成报告")
    score.add_argument("snapshot", type=Path)
    score.add_argument("--od-regions", type=Path)
    score.add_argument("--quality-inputs", type=Path, help="按冻结的鼓楼评价范围重算历史布局")
    score.add_argument("--substation-distances", type=Path, help="经核实的最近变电站路网距离，按车位 ID 提供公里数")
    score.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "snapshot":
        write_json(args.output, snapshot_batch(args.batch_dir))
        return
    inputs = _read_json(args.snapshot)
    context = FrozenPlanningContext.from_dict(inputs["evaluation_context"])
    reference = inputs.get("reference_layout")
    if args.quality_inputs:
        from rcpp_core.planning_data import bind_study_inputs
        context = bind_study_inputs(context, _read_json(args.quality_inputs), restrict=True)
        reference = None
    if not context.quality_crs and not args.od_regions:
        parser.error("无冻结几何的历史快照须提供 --od-regions")
    distances = (context.quality_distances_km if context.quality_crs else
                 zone_distances_km(context, args.od_regions))
    substations = (load_substation_distances(context, args.substation_distances)
                   if args.substation_distances else context.substation_distances_km or None)
    report = compare_saved_layouts(context, inputs["pair_ids"], inputs["runs"], distances, substations,
                                   reference_layout=reference)
    report["batch"] = inputs["batch"]
    write_json(args.output, report)
    args.output.with_suffix(".md").write_text(markdown_report(report), encoding="utf-8")


if __name__ == "__main__":
    main()
