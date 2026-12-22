"""空间留出、相同资源与搜索预算的规划策略实验。"""
from __future__ import annotations
from rcpp_core.runtime_events import emit

from dataclasses import replace
import json
from pathlib import Path
from statistics import mean, stdev
from time import perf_counter

from rcpp_core.planning_metrics import (DIMENSIONS, SCENARIO_WEIGHTS, FrozenPlanningContext,
    compare_plans, cost_sensitivity, evaluate_plan, ranked_plan)
from rcpp_core.planning_search import PlanningPolicy, optimize_plan, optimize_policy
from rcpp_core.planning_experience import initialize_scenario_policy
from rcpp_core.planning_data import bind_quality_inputs, build_context, spatial_task_split
from rcpp_core.planning_policy_release import publish_release, read_release


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


def _record_method_result(row, context, ahp):
    if row["status"] == "completed":
        emit("plan.final", plan=row["plan"], scenario=row["scenario"],
             weights=row["search"].get("weights", ahp),
             points={c.rps_id: c.coordinates for c in context.candidates})
    emit("experiment.result", method=row["method"], status=row["status"],
         delta=row.get("delta_utility"), scenario=row["scenario"])


def cached_weights(scenario):
    from configs.config import PlanningPhase
    from rcpp_core.ahp_policy import cached_ahp_weights
    base = cached_ahp_weights("scenario", scenario)["weights"]
    return tuple(tuple(cached_ahp_weights("phase", scenario, base, phase)["weights"][d] for d in DIMENSIONS)
                 for phase in PlanningPhase)


def prepare_experiment(args):
    from src.suitability_assessment_agent import SuitabilityAssessmentAgent
    from rcpp_core.planning_data import ODCoverageError
    if Path(args.output).exists():
        raise ValueError("冻结快照已存在，请使用新的输出路径")
    if args.memory_file:
        from rcpp_core.build_scene_semantic_memory import load_scene_semantic_memory_json_file
        memories = load_scene_semantic_memory_json_file(args.memory_file)
        source = str(Path(args.memory_file).resolve())
    else:
        from rcpp_core.graph_memory_repository import GraphMemoryRepository
        from rcpp_core.runtime import _load_progressive_memory
        memories = _load_progressive_memory(GraphMemoryRepository(), args.area)
        source = f"Neo4j/{args.area}"
    suitable, evaluations = SuitabilityAssessmentAgent().assess_suitability(memories)
    try:
        context = build_context(suitable, memories, args.district_dir, road_network_path=args.road_network,
                                source=source, substation_distances_path=getattr(args, "substation_distances", None))
    except ODCoverageError as exc:
        write_json(Path(args.output).with_suffix(".audit.json"), {
            "source": source, "assessed": len(evaluations), "physically_suitable": len(suitable),
            "status": "od_assignment_review", "unassigned_rps_ids": exc.rps_ids})
        raise
    write_json(args.output, context.to_dict())
    write_json(Path(args.output).with_suffix(".audit.json"), {
        "source": source, "assessed": len(evaluations), "suitable": len(suitable),
        "deployment_count": sum(context.quotas), "quotas": context.quotas,
        "od_regions": len(context.zone_demand_kwh), "poi_count": len(context.poi_ids),
        "rule_results": [e.to_dict() for e in evaluations]})
    return {"context": str(args.output), "M": len(suitable), "N": sum(context.quotas), "quotas": context.quotas}


def _prepare_ahp(output, seed, scenario, ahp_source, model):
    baseline_path = output / f"seed-{seed}/{scenario}/ahp_weights.json"
    if baseline_path.exists():
        ahp = json.loads(baseline_path.read_text(encoding="utf-8"))["weights"]
    elif ahp_source == "llm":
        import numpy as np
        from tools.multi_scenario_evaluation_tool.ahp_common import ahp_weights_from_matrix
        response = model({"kind": "ahp", "scenario": scenario, "seed": seed,
                          "stages": ["启动示范", "规模扩展", "完善提升"]})
        matrices = response["matrices"]
        if len(matrices) != 3:
            raise ValueError("AHP须返回三个阶段的矩阵")
        ahp, crs = [], []
        for matrix in matrices:
            a = np.asarray(matrix, dtype=float)
            if (a.shape != (5, 5) or not np.isfinite(a).all() or (a < 1/9 - 1e-6).any()
                    or (a > 9 + 1e-6).any() or not np.allclose(a * a.T, 1, atol=1e-4)
                    or not np.allclose(np.diag(a), 1)):
                raise ValueError("AHP矩阵不符合Saaty互反约束")
            weights, cr = ahp_weights_from_matrix(a.tolist())
            if cr >= .1:
                raise ValueError("AHP矩阵一致性比率须小于0.1")
            ahp.append(weights)
            crs.append(cr)
        write_json(baseline_path, {"weights": ahp, "source": "llm", "consistency_ratios": crs,
                                  "usage": response.get("usage", {})})
    else:
        ahp = cached_weights(scenario)
        write_json(baseline_path, {"weights": ahp, "source": "cached"})
    return ahp


def _planning_usage(rows):
    report = []
    for scenario in SCENARIO_WEIGHTS:
        for method in ("C", "D"):
            searches = [r["search"] for r in rows if r["scenario"] == scenario and r["method"] == method
                        and r["status"] == "completed" and r["mode"] == "model"]
            if not searches:
                continue
            inputs = sum(r["usage"]["prompt_tokens"] for r in searches)
            scored = sum(r["evaluations"] for r in searches)
            counts = {key: sum(r["usage"][key] for r in searches) for key in (
                "completion_tokens", "tool_calls", "repeated_diagnostics", "ineffective_weight_proposals",
                "attempts_exhausted_before_scoring")}
            counts["duplicate_layout_proposals"] = sum(r["usage"].get("duplicate_layout_proposals", 0) for r in searches)
            report.append({"scenario": scenario, "method": method, "runs": len(searches), "input_tokens": inputs,
                           "model_calls": sum(r["model_calls"] for r in searches),
                           "scored_candidates": scored, "input_tokens_per_scored_candidate": inputs / scored if scored else None,
                           **counts})
    return report


def run_experiment(context, output, *, seeds=(42, 43, 44), budget=50, policy_rounds=5, model=None,
                   connection_costs=(), cost_source="", ahp_source="cached", publish_policy=None,
                   max_model_calls=None, max_input_tokens=None):
    output = Path(output)
    if ahp_source == "llm" and model is None:
        raise ValueError("实时AHP对照须配置模型并使用--execute")
    if connection_costs and not cost_source.strip():
        raise ValueError("成本敏感性参数须注明来源或假设说明")
    if publish_policy is not None and model is None:
        raise ValueError("发布已验证策略须启用模型")
    identity = {"runtime": "rcpp-native-1", "context": context.to_dict(), "seeds": list(seeds), "budget": budget, "policy_rounds": policy_rounds,
                "model": getattr(model, "model", None), "provider": getattr(model, "provider", None),
                "prices": list(getattr(model, "prices", ())),
                "connection_costs": list(connection_costs), "cost_source": cost_source}
    identity["ahp_source"] = ahp_source
    if context.quality_crs:
        identity.update(strategy_mode="scenario_rules", max_model_calls=max_model_calls, max_input_tokens=max_input_tokens)
    identity = json.loads(json.dumps(identity))
    manifest = output / "experiment.json"
    saved_identity = json.loads(manifest.read_text(encoding="utf-8")) if manifest.exists() else None
    starting_release = None
    if publish_policy is not None:
        publish_policy = Path(publish_policy).resolve()
        starting_release = (saved_identity.get("starting_release") if saved_identity is not None
                            else read_release(publish_policy))
        identity.update(publish_policy=str(publish_policy), starting_release=starting_release)
    if saved_identity is not None and saved_identity != identity:
        raise ValueError("实验配置与现有输出不一致，请选择另一个输出目录")
    write_json(manifest, identity)
    split = spatial_task_split(context, 42)
    write_json(output / "spatial_split.json", {name: {"zones": sorted(c.zone_demand_kwh),
        "candidates": [x.rps_id for x in c.candidates], "quotas": c.quotas} for name, c in split.items()})
    development = {f"development/{s}": (split["development"], s) for s in SCENARIO_WEIGHTS}
    validation = {f"validation/{s}": (split["validation"], s) for s in SCENARIO_WEIGHTS}
    rows = []
    selections = []
    starting_policy = PlanningPolicy.from_dict(starting_release["policy"]) if starting_release else None
    for seed in seeds:
        emit("experiment.seed", seed=seed, rounds=policy_rounds, budget=budget)
        policy_path = output / f"seed-{seed}/policy.json"
        start = perf_counter()
        meter = len(model.calls) if model else 0
        ahp_by_scenario = {scenario: _prepare_ahp(output, seed, scenario, ahp_source, model)
                           for scenario in SCENARIO_WEIGHTS}
        scenario_options = ({"scenario_initial_weights": ahp_by_scenario,
                             "max_model_calls": max_model_calls, "max_input_tokens": max_input_tokens}
                            if context.quality_crs else {})
        evolved = optimize_policy(development, validation, policy=starting_policy, seed=seed, rounds=policy_rounds,
                                  max_evaluations=budget, proposer=model, policy_proposer=model,
                                  state_path=policy_path, **scenario_options)
        learned = PlanningPolicy.from_dict(evolved["policy"])
        emit("policy.retained", version=learned.version, reason=evolved.get("stop_reason"))
        if publish_policy is not None and any(step["accepted"] for step in evolved["history"]):
            selections.append((seed, evolved))
        write_json(output / f"seed-{seed}/selected_policy.json", learned.to_dict())
        report_path = output / f"seed-{seed}/policy_report.json"
        previous_invocations = json.loads(report_path.read_text(encoding="utf-8")).get("invocations", []) if report_path.exists() else []
        invocation = {"elapsed_ms": (perf_counter() - start) * 1000,
                      "usage": model.summary(meter) if model else {"model_calls": 0, "cost_usd": 0}}
        write_json(report_path, {**evolved, "invocations": previous_invocations + [invocation]})
        # 获选策略确定后才执行测试组；测试结果不传给策略优化器。
        test = split["test"]
        for scenario in SCENARIO_WEIGHTS:
            baseline_path = output / f"seed-{seed}/{scenario}/ahp_weights.json"
            ahp = ahp_by_scenario[scenario]
            baseline = ranked_plan(test, ahp)
            for method in ("A", "B", "C", "D", "D1", "D2"):
                path = output / f"seed-{seed}/{scenario}/{method}.json"
                emit("experiment.method", scenario=scenario, method=method, cached=path.exists())
                if path.exists():
                    rows.append(json.loads(path.read_text(encoding="utf-8")))
                    _record_method_result(rows[-1], test, ahp)
                    continue
                before = len(model.calls) if model else 0
                started = perf_counter()
                label = {"A": f"{ahp_source} AHP共同名额基线", "B": "固定权重普通局部搜索",
                         "C": "固定提示Agent搜索", "D": "历史反馈规划策略",
                         "D1": "获选策略关闭权重调整", "D2": "获选策略关闭局部修改"}[method]
                if method == "C" and model is None:
                    row = {"method": method, "scenario": scenario, "seed": seed, "status": "requires_model", "label": label}
                else:
                    if method == "A":
                        plan = baseline
                        search = {"attempts": 0, "trace": [], "stop_reason": "baseline", "evaluation": evaluate_plan(test, plan, scenario)}
                    else:
                        policy = (PlanningPolicy(weights=ahp, operators=("swap", "replace")) if method == "B"
                                  else (PlanningPolicy(weights=ahp, scenarios={}) if context.quality_crs else PlanningPolicy())
                                  if method == "C" else learned)
                        transfers = []
                        if context.quality_crs and method != "B":
                            if method == "D1":
                                from rcpp_core.planning_experience import ScenarioRules
                                rules = ScenarioRules.model_validate((policy.scenarios or {}).get(scenario, {}))
                                policy = replace(policy, scenarios={scenario: {
                                    "experiences": [row.model_dump(mode="json") for row in rules.experiences
                                                    if row.operation != "weights"]}})
                            policy, transfers = initialize_scenario_policy(
                                policy, test, scenario, ahp, evaluate_plan(test, baseline, scenario))

                        if method == "D1":
                            policy = replace(policy, weights=ahp if context.quality_crs else PlanningPolicy().weights,
                                             operators=("swap", "replace"))
                        if method == "D2":
                            policy = replace(policy, operators=("weights",))
                        search = optimize_plan(test, scenario, policy, seed=seed, max_evaluations=budget,
                                               proposer=model if method != "B" else None,
                                               checkpoint_path=path.with_suffix(".sqlite"), thread_id=method,
                                               max_model_calls=max_model_calls, max_input_tokens=max_input_tokens)
                        if context.quality_crs:
                            search["weight_transfers"] = transfers
                        plan = search["plan"]
                    row = {"method": method, "scenario": scenario, "seed": seed, "status": "completed", "label": label,
                           "mode": "model" if (method == "A" and ahp_source == "llm") or (model and method in ("C", "D", "D1", "D2")) else "deterministic",
                           "baseline_generation": json.loads(baseline_path.read_text(encoding="utf-8")),
                           **compare_plans(test, plan, baseline, scenario), "plan": plan, "search": search,
                           "elapsed_ms": (perf_counter() - started) * 1000,
                           "usage_this_invocation": model.summary(before) if model else {"model_calls": 0, "cost_usd": 0},
                           "cost_sensitivity": {**cost_sensitivity(test, plan, baseline, connection_costs), "parameter_source": cost_source}}
                write_json(path, row)
                rows.append(row)
                _record_method_result(row, test, ahp)
    summary = []
    for scenario in SCENARIO_WEIGHTS:
        for method in ("A", "B", "C", "D", "D1", "D2"):
            records = [r for r in rows if r["scenario"] == scenario and r["method"] == method and r["status"] == "completed"]
            if records:
                values = [r["delta_utility"] for r in records]
                summary.append({"scenario": scenario, "method": method, "trials": len(values),
                                "mean_delta_utility": mean(values), "std_delta_utility": stdev(values) if len(values) > 1 else 0})
    score_note = ("综合收益为三个阶段累计 P0 四指标归一化加权得分的平均值。"
                  if context.quality_crs else "综合收益为三个阶段累计历史四指标得分的平均值。")
    result = {"summary": summary, "rows": rows,
              "economic_note": ("接网单价敏感性为独立分析。" if context.quality_crs
                                else "统一价格和能耗下归一化EB与DCR相等"),
              "interpretation": "空间留出任务上的规划收益；确定性运行不代表模型实验结果"}
    if publish_policy is not None:
        result["published_policy"] = publish_release(publish_policy, selections, experiment=output,
                                                     starting_release=starting_release)
    if context.quality_crs:
        result["planning_usage"] = _planning_usage(rows)
    write_json(output / "report.json", result)
    lines = ["# 1 分阶段规划实验报告", "", result["economic_note"], "", result["interpretation"], "",
             "| 情景 | 方法 | 次数 | 平均综合分增益 | 标准差 |", "|---|---|---:|---:|---:|"]
    lines += [f'| {r["scenario"]} | {r["method"]} | {r["trials"]} | {r["mean_delta_utility"]:.6f} | {r["std_delta_utility"]:.6f} |' for r in summary]
    lines += ["", "## 1.1 计算口径", "", score_note + "主表增益相对于相同任务的 AHP 基线。",
              "模型token与费用、逐阶段指标、搜索曲线和停止原因保存在各组JSON记录中。单价未配置时费用记为未知。"]
    if result.get("planning_usage"):
        lines += ["", "## 1.2 规划调用开销", "",
                  "| 情景 | 方法 | 输入 Token | 输出 Token | 模型调用 | 有效候选 | 每个有效候选的输入 Token |",
                  "|---|---|---:|---:|---:|---:|---:|"]
        for row in result["planning_usage"]:
            ratio = row["input_tokens_per_scored_candidate"]
            ratio_text = f"{ratio:.1f}" if ratio is not None else "—"
            lines.append(f"| {row['scenario']} | {row['method']} | {int(row['input_tokens'])} | "
                         f"{int(row['completion_tokens'])} | {row['model_calls']} | "
                         f"{row['scored_candidates']} | {ratio_text} |")
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    status = {"output": str(output), "summary": summary}
    if publish_policy is not None:
        status["published_policy"] = result["published_policy"]
    return status


def command(args):
    if args.action == "prepare":
        return prepare_experiment(args)
    frozen = json.loads(Path(args.context).read_text(encoding="utf-8"))
    context = FrozenPlanningContext.from_dict(frozen)
    if frozen.get("area") and frozen.get("time_horizon"):
        emit("task.bound", area=frozen["area"], period=frozen["time_horizon"], scenario="all")
    regions = getattr(args, "od_regions", None)
    substations = getattr(args, "substation_distances", None)
    if regions or substations:
        if not regions or not substations:
            raise ValueError("补充 P0 评分输入须同时提供 --od-regions 和 --substation-distances")
        from rcpp_core.planning_quality import read_od_regions
        context = bind_quality_inputs(context, read_od_regions(regions), substations)
    if not context.quality_crs:
        raise ValueError("策略实验需要 P0 评分输入，请提供 OD 分区和变电站路网距离")
    model = None
    if args.execute:
        from rcpp_core.planning_model import PlanningModel
        model = PlanningModel(args.model, args.provider, args.input_price, args.output_price,
                              ledger_path=Path(args.output) / "model_calls.jsonl")
    try:
        return run_experiment(context, args.output, seeds=tuple(args.seeds), budget=args.budget,
                              policy_rounds=args.policy_rounds, model=model,
                              connection_costs=args.connection_costs, cost_source=args.cost_source,
                              ahp_source=args.ahp_source, publish_policy=getattr(args, "publish_policy", None),
                              max_model_calls=getattr(args, "max_model_calls", None),
                              max_input_tokens=getattr(args, "max_input_tokens", None))
    finally:
        if model:
            write_json(Path(args.output) / "model_calls_latest.json", model.calls)
