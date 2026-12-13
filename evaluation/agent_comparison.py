"""生成单 Agent 和 RCPP-Agents 共用的道路任务清单。"""
from __future__ import annotations

import argparse
import json
from math import isfinite
from pathlib import Path
from shutil import copy2
from statistics import median

from rcpp_core.planning_metrics import SCENARIO_WEIGHTS


ARMS = ("single-agent", "rcpp-agents")
USAGE_FIELDS = ("input_tokens", "output_tokens", "model_calls", "tool_calls")


def performance_table(pair_ids: list[str], results: list[dict]) -> dict:
    """按冻结任务矩阵汇总正式运行，不把联调或缺失计量当作零。"""
    if not pair_ids or len(set(pair_ids)) != len(pair_ids):
        raise ValueError("正式配对标识须非空且唯一")
    expected = {(pair_id, arm) for pair_id in pair_ids for arm in ARMS}
    received = {}
    for row in results:
        key = row["pair_id"], row["arm"]
        if row.get("run_kind") != "formal" or key not in expected or key in received:
            raise ValueError(f"正式运行标识无效或重复：{key}")
        if row.get("status") not in {"passed", "failed", "timed_out", "interrupted"}:
            raise ValueError(f"正式运行缺少终态：{key}")
        elapsed = row.get("elapsed_s")
        if type(elapsed) not in (int, float) or elapsed < 0 or not isfinite(elapsed):
            raise ValueError(f"正式运行缺少有效耗时：{key}")
        for field in USAGE_FIELDS:
            if type(row.get(field)) is not int or row[field] < 0:
                raise ValueError(f"正式运行缺少有效 {field}：{key}")
        received[key] = row
    if expected - received.keys():
        raise ValueError(f"缺少正式运行记录：{len(expected - received.keys())} 条")

    report = {}
    for arm in ARMS:
        rows = [received[pair_id, arm] for pair_id in pair_ids]
        passed = sum(row["status"] == "passed" for row in rows)
        usage = {field: sum(row[field] for row in rows) for field in USAGE_FIELDS}
        report[arm] = {"runs": len(rows), "passed": passed, "task_success_rate": passed / len(rows),
                       "median_elapsed_s": median(row["elapsed_s"] for row in rows), **usage,
                       "total_tokens": usage["input_tokens"] + usage["output_tokens"]}
    return report


def make_pair_tasks(repetitions: int) -> list[dict]:
    if repetitions < 1:
        raise ValueError("重复次数须大于零")

    tasks = []
    for scenario in SCENARIO_WEIGHTS:
        for repeat in range(1, repetitions + 1):
            arms = list(ARMS)
            if len(tasks) % 2:
                arms.reverse()
            tasks.append({"pair_id": f"{scenario}-{repeat:02d}", "scenario": scenario,
                          "repetition": repeat, "run_order": arms})
    return tasks


def make_difficulty_matrix(quality_inputs, raw_candidates, reference_context, cases, *, repetitions, budgets):
    """用确定性可行方案核对两档任务，只向执行组提供草案、事件和目标。"""
    from rcpp_core.planning_data import bind_study_inputs
    from rcpp_core.planning_metrics import evaluate_plan
    from rcpp_core.planning_tasks import prepare_search, quality_gaps, validate_targets

    context = bind_study_inputs(reference_context, quality_inputs, restrict=True)
    keys = ("max_model_calls", "max_tool_calls", "planning_max_model_calls", "planning_max_input_tokens", "planning_evaluations")
    if (not cases or repetitions < 1 or any(type(budgets.get(key)) is not int or budgets[key] <= 0 for key in keys)
            or budgets["planning_evaluations"] > 50):
        raise ValueError("须冻结基础任务、重复次数和有效的共同预算")
    tasks, case_ids = [], set()
    for case in cases:
        case_id = case["id"]
        if not case_id or case_id in case_ids or set(case["scenarios"]) != set(SCENARIO_WEIGHTS):
            raise ValueError("基础任务 ID 须唯一，并包含三个情景")
        case_ids.add(case_id)
        for difficulty in ("standard", "complex"):
            scenarios = {}
            needs_recovery = False
            for scenario, item in case["scenarios"].items():
                task = {"reference_plan": item["reference_plan"], "targets": item["targets"]}
                if difficulty == "complex":
                    task["event"] = case["event"]
                validate_targets(task["targets"], context)
                expected = {"equity_oriented": {"gravity_access"},
                            "efficiency_oriented": {"normalized_service_effectiveness"},
                            "balance_oriented": {"mean_substation_distance_km"}}[scenario]
                stage_metrics = {target["metric"] for target in task["targets"] if target["stage"] == 2}
                if not expected.issubset(stage_metrics) or (scenario == "balance_oriented" and not stage_metrics - expected):
                    raise ValueError(f"{scenario} 缺少预定的扩张阶段质量门槛")
                constrained, seed, _ = prepare_search(context, task, ((0.2,) * 5,) * 3)
                if difficulty == "complex" and quality_gaps(evaluate_plan(constrained, seed, scenario), task["targets"]):
                    needs_recovery = True
                witness = item["feasible_plans"][difficulty]
                if quality_gaps(evaluate_plan(constrained, witness, scenario), task["targets"]):
                    raise ValueError(f"{case_id}/{difficulty}/{scenario} 的可行方案未达到门槛")
                scenarios[scenario] = task
            if difficulty == "complex" and not needs_recovery:
                raise ValueError(f"{case_id} 的退出事件经等权补位即可达标，须采用存在阶段服务缺口的任务")
            for repeat in range(1, repetitions + 1):
                order = list(ARMS) if (repeat + len(case_ids)) % 2 == 0 else list(reversed(ARMS))
                tasks.append({"pair_id": f"{case_id}-{difficulty}-{repeat:02d}", "base_task_id": case_id,
                              "difficulty": difficulty, "repetition": repeat, "run_order": order,
                              "scenarios": scenarios})
    raw = [row for row in raw_candidates if row["rps_id"] in quality_inputs["candidate_zones"]]
    if len({row["rps_id"] for row in raw}) != len(raw) or set(quality_inputs["candidate_zones"]) != {row["rps_id"] for row in raw}:
        raise ValueError("共同原始车位须与本次边界冻结记录一致")
    return {"design": "p0-difficulty", "quality_inputs": quality_inputs, "raw_candidates": raw,
            "budgets": {key: budgets[key] for key in keys}, "tasks": tasks}


def evaluate_difficulty_round(result, matrix, task):
    from rcpp_core.planning_data import bind_study_inputs
    from rcpp_core.planning_metrics import FrozenPlanningContext, evaluate_plan
    from rcpp_core.planning_tasks import prepare_search, quality_gaps

    stages = [row["stage"] for row in result.get("stage_trace", [])]
    shared = ("TaskOrchestration", "EnvironmentPerception", "SuitabilityAssessment")
    shared_errors = [] if [stage for stage in stages if stage in shared] == list(shared) else ["共同感知和筛查各执行一次"]
    eligible = {str(row["rps_id"]) for row in result.get("suitability_evaluations", []) if row.get("status") == "suitable"}
    raw_ids = {row["rps_id"] for row in matrix["raw_candidates"]}
    frozen = result.get("planning_context")
    context = FrozenPlanningContext.from_dict(frozen) if frozen else None
    if context and (eligible != set(context.candidate_index) or not eligible.issubset(raw_ids)):
        shared_errors.append("阶段规划输入须匹配本轮适宜性证据及共同原始范围")
    if context:
        try:
            expected = bind_study_inputs(context, matrix["quality_inputs"])
            if context.to_dict() != expected.to_dict():
                shared_errors.append("执行时的评分输入与冻结口径不一致")
            context = expected
        except (ValueError, KeyError) as exc:
            context = None
            shared_errors.append(str(exc))
    outcomes = {}
    for scenario, specification in task["scenarios"].items():
        branch = (result.get("scenario_results") or {}).get(scenario, {})
        errors = list(shared_errors)
        completed = iter(row["stage"] for row in result.get("stage_trace", []) if row.get("scenario") == scenario)
        if not all(any(stage == expected for stage in completed)
                   for expected in ("MultiScenarioEvaluation", "PhasedDecisionMaking", "Review")):
            errors.append("情景缺少赋权、分阶段决策或复核记录")
        outcome = {"issues": errors}
        if not context or not branch.get("phased_strategy"):
            errors.append("规划交付不完整")
        else:
            strategy = branch["phased_strategy"]
            if strategy.get("scenario") != scenario or [row.get("phase") for row in strategy["phases"]] != ["phase1", "phase2", "phase3"]:
                errors.append("情景和三个阶段的交付字段须完整")
            try:
                constrained, _, event = prepare_search(context, specification, ((0.2,) * 5,) * 3)
                if tuple(matrix["quality_inputs"]["phase_quotas"]) != constrained.quotas:
                    raise ValueError("执行的阶段配额与任务清单不一致")
                plan = [row["selected_rps_ids"] for row in strategy["phases"]]
                score = evaluate_plan(constrained, plan, scenario)
                assessments = {row["rps_id"]: row.get("rule_results", {}) for row in result["suitability_evaluations"]}
                required = {"PS-1", "SE-1", "GR-1", "TF-1", "RL-1"}
                if any(not required.issubset(assessments.get(rid, {})) or
                       any(assessments[rid][key]["status"] != "passed" for key in required)
                       for phase in plan for rid in phase):
                    errors.append("入选车位须具备五项适宜性通过证据")
                gaps = quality_gaps(score, specification["targets"])
                if gaps:
                    errors.append("阶段质量门槛未达到")
                if event and set((strategy.get("optimization", {}).get("task_event") or {}).get("withdrawn_ids", ())) != set(event["withdrawn_ids"]):
                    errors.append("扩张约束未进入规划轨迹")
                outcome.update(stages=score["stages"], quality_gaps=gaps, layout=plan,
                               optimization=strategy.get("optimization", {}))
            except (ValueError, KeyError, TypeError) as exc:
                errors.append(str(exc))
        outcomes[scenario] = outcome
    return outcomes


def make_manifest(district: Path, road: str, candidates: list[dict], quotas: tuple[int, int, int],
                  *, repetitions: int) -> dict:
    if len(quotas) != 3 or any(type(count) is not int or count < 1 for count in quotas):
        raise ValueError("联调任务须为三个阶段各指定至少一个车位")
    if sum(quotas) > len(candidates) or len({row["rps_id"] for row in candidates}) != len(candidates):
        raise ValueError("原始候选须唯一，且数量须达到投放名额")
    return {"status": "inputs_prepared", "district_root": str(district.resolve()), "road": road,
            "phase_quotas": list(quotas), "raw_candidates": candidates, "tasks": make_pair_tasks(repetitions)}


def load_road(district: Path, road: str | None, minimum_candidates: int) -> tuple[str, list[dict]]:
    import geopandas as gpd
    import pandas as pd

    points = []
    for source in sorted((district / "RPS").glob("*.shp")):
        rows = gpd.read_file(source)[["ID", "name", "Pic", "geometry"]].to_crs(4326)
        rows["source"] = source.relative_to(district).as_posix()
        points.append(rows)
    if not points:
        raise FileNotFoundError("未找到车位图层")
    points = pd.concat(points, ignore_index=True)
    if road is not None:
        points = points[points["name"] == road]
        if points.empty:
            raise ValueError(f"未找到道路：{road}")

    regions = gpd.read_file(district / "OD/regions.shp")[["ID", "geometry"]].to_crs(4326)
    regions = regions.rename(columns={"ID": "zone_id"})
    linked = points.sjoin(regions, how="left", predicate="intersects")
    zone_counts = linked.groupby(level=0)["zone_id"].transform("nunique")
    images = {}
    for path in (district / "BSV").rglob("*.jpg"):
        images.setdefault(path.name.casefold(), []).append(path.relative_to(district).as_posix())
    keys = linked["Pic"].fillna("").str.casefold()
    linked["image_key"] = keys
    linked["has_image"] = keys.map(lambda key: len(images.get(key, ())) == 1)
    linked["has_zone"] = zone_counts == 1

    complete = []
    for name, rows in linked.groupby("name"):
        if not rows["has_image"].all() or not rows["has_zone"].all():
            continue
        if rows.groupby("image_key").geometry.nunique().gt(1).any():
            continue
        unique = rows.sort_values(["source", "ID"]).drop_duplicates("image_key")
        if len(unique) >= minimum_candidates:
            complete.append((len(unique), name, unique))
    if not complete:
        raise ValueError("无符合最低候选数且街景、OD 关联完整的道路")
    _, name, selected = min(complete, key=lambda item: (item[0], item[1]))
    candidates = [{"rps_id": f"{Path(row.source).stem}:{row.ID}", "source_layer": row.source,
                   "source_id": int(row.ID), "coordinates": [row.geometry.x, row.geometry.y],
                   "image": images[row.image_key][0], "zone_id": str(int(row.zone_id))}
                  for row in selected.itertuples(index=False)]
    return name, candidates


def stage_inputs(manifest: dict, workspace: Path) -> tuple[int, int]:
    import geopandas as gpd
    import pandas as pd

    from tools.data_flow_tool.import_spatialite_tool import import_all
    from tools.memory_construction_tool.scene_inference_input_tool import generate_scene_inference_from_spatialite
    from tools.memory_construction_tool.semantic_inference_input_tool import generate_semantic_inference_from_spatialite

    district = Path(manifest["district_root"])
    destination = workspace / "data/China_jiangsu_nanjing_gulou"
    destination.mkdir(parents=True, exist_ok=False)
    sources = [district / name for name in manifest["shared_sources"]]
    for source in sources:
        files = sorted(source.parent.glob(source.stem + ".*")) if source.suffix == ".shp" else [source]
        for file in files:
            target = destination / file.relative_to(district)
            target.parent.mkdir(parents=True, exist_ok=True)
            copy2(file, target)

    layers = {}
    selected = []
    for row in manifest["raw_candidates"]:
        path = row["source_layer"]
        if path not in layers:
            layers[path] = gpd.read_file(district / path).to_crs(4326)
        layer = layers[path]
        records = layer[layer["ID"] == row["source_id"]].copy()
        if len(records) != 1 or records.iloc[0]["Pic"] != Path(row["image"]).name:
            raise ValueError(f"原始车位记录与任务清单不一致：{row['rps_id']}")
        records["ID"] = row["rps_id"]
        records["area"] = "gulou"
        selected.append(records)
        image = destination / row["image"]
        image.parent.mkdir(parents=True, exist_ok=True)
        copy2(district / row["image"], image)

    rps = destination / "RPS/road_task.shp"
    rps.parent.mkdir()
    pd.concat(selected, ignore_index=True).to_file(rps, encoding="UTF-8")
    database = workspace / "data/rcpp_spatial.sqlite"
    import_all(destination, database, False, area="gulou", write_engine="fiona")
    scene_count = generate_scene_inference_from_spatialite(database, workspace / "scene_inputs.json", "gulou", {})
    semantic_count = generate_semantic_inference_from_spatialite(database, workspace / "semantic_inputs.json", "gulou", {})
    if scene_count != len(selected) or semantic_count != len(selected):
        raise ValueError("街景与空间推理输入数量须与任务清单一致")
    return scene_count, semantic_count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--district", type=Path)
    parser.add_argument("--road", help="省略时选取满足最低候选数的最小完整道路")
    parser.add_argument("--minimum-candidates", type=int, default=16)
    parser.add_argument("--phase-quotas", nargs=3, type=int)
    parser.add_argument("--repetitions", type=int)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workspace", type=Path, help="将道路数据导入独立工作区并验证输入生成")
    parser.add_argument("--difficulty-design", type=Path, help="含 cases 和 budgets 的两档全区任务定义")
    parser.add_argument("--quality-inputs", type=Path)
    parser.add_argument("--shared-input", type=Path)
    parser.add_argument("--reference-context", type=Path)
    args = parser.parse_args()
    if args.difficulty_design:
        from evaluation.p0_inputs import read_json
        from rcpp_core.planning_metrics import FrozenPlanningContext
        if not all((args.quality_inputs, args.shared_input, args.reference_context)) or args.repetitions is None:
            parser.error("两档任务需要评价输入、共同车位、适宜车位证据和明确的重复次数")
        design = read_json(args.difficulty_design)
        matrix = make_difficulty_matrix(read_json(args.quality_inputs), read_json(args.shared_input)["raw_candidates"],
                                        FrozenPlanningContext.from_dict(read_json(args.reference_context)), design["cases"],
                                        repetitions=args.repetitions, budgets=design["budgets"])
        with args.output.open("x", encoding="utf-8") as output:
            json.dump(matrix, output, ensure_ascii=False, indent=2)
        return
    if not args.district or args.phase_quotas is None:
        parser.error("道路任务需要 --district 和 --phase-quotas")
    district = args.district
    sources = [district / "OD/regions.shp", district / "OD/od_flows.shp",
               district / "roads/gulou_roads_merge.shp", district / "POI/gulou_Grid_Power.csv"]
    for path in sources:
        if not path.is_file():
            raise FileNotFoundError(path)
    road, candidates = load_road(district, args.road, max(args.minimum_candidates, sum(args.phase_quotas)))
    manifest = make_manifest(district, road, candidates, tuple(args.phase_quotas),
                             repetitions=5 if args.repetitions is None else args.repetitions)
    manifest["shared_sources"] = [p.relative_to(district).as_posix() for p in sources]
    manifest["shared_sources"] += [p.relative_to(district).as_posix() for p in sorted((district / "POI").glob("*.csv"))
                                   if p not in sources]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(manifest, output, ensure_ascii=False, indent=2)
    if args.workspace is not None:
        stage_inputs(manifest, args.workspace.resolve())
    print(f"{road}，{len(candidates)} 个原始车位，{len(manifest['tasks'])} 个配对任务。{args.output.resolve()}")


if __name__ == "__main__":
    main()
