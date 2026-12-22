"""The only supported executable entrypoint for RCPP-Agents."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import sys
import uuid
from typing import Any, Sequence

from configs.config import get_provider_api_key
from configs.data_config import DEFAULT_WORKSPACE, resolve_area
from rcpp_core.periods import horizon
from rcpp_core.model_registry import MODEL_REGISTRY
from rcpp_core.provider_registry import general_reasoning_deployment
from rcpp_core.routing import MemoryAwareRouter, RoutingContext
from rcpp_core.execution_journal import run_directory

RUN_ROOT = Path(os.getenv("RCPP_RUN_ROOT", ".rcpp/runs"))


def _json_dump(value: Any) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2, default=str))


def _run_dir(run_id: str) -> Path:
    # RUN_ROOT remains patchable for tests and callers.
    run_directory(run_id)  # validate the identifier before joining paths
    return Path(os.environ.get("RCPP_RUN_ROOT", RUN_ROOT)) / run_id


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def command_doctor(_: argparse.Namespace) -> int:
    general = general_reasoning_deployment()
    models = {
        key: {
            "kind": item.kind,
            "stage": item.stage,
            "availability": item.availability,
            "base_model": item.base_model,
            "adapter": item.adapter_version,
        }
        for key, item in MODEL_REGISTRY.items()
    }
    checks = {
        "project": "RCPP-Agents",
        "runtime": {"engine": "rcpp-native", "state_store": "SQLite", "tool_calling": True},
        "python": sys.version.split()[0],
        "workspace": {"path": str(DEFAULT_WORKSPACE), "exists": Path(DEFAULT_WORKSPACE).exists()},
        "models": models,
        "general_reasoning": {
            "provider": general.provider,
            "model": general.model,
            "required": general.required,
            "availability": "ready" if general.ready else "disabled",
        },
        "credentials": {
            "deepseek": bool(get_provider_api_key("deepseek")),
            "openai": bool(get_provider_api_key("openai")),
            "siliconflow": bool(get_provider_api_key("siliconflow")),
        },
    }
    _json_dump(checks)
    return 0


def _structured_instruction(args: argparse.Namespace) -> dict[str, Any]:
    parsed = {}
    if args.instruction:
        from src.task_orchestration_agent import TaskOrchestrationAgent
        parsed = TaskOrchestrationAgent().parse_natural_language_to_global_instruction(
            args.instruction, workspace_dir=args.workspace)
    if args.start_year is None and args.end_year is None and parsed.get("time_horizon"):
        period = horizon(*parsed["time_horizon"])
    else:
        period = horizon(args.start_year, args.end_year)
    return {
        "area": resolve_area(args.area or parsed.get("area"), args.workspace),
        "scenario": args.scenario or parsed.get("scenario") or "balance_oriented",
        "time_horizon": period,
        "year": period[0],
        "workspace_dir": args.workspace,
    }


def command_plan_run(args: argparse.Namespace) -> int:
    run_id = args.run_id or uuid.uuid4().hex
    if (_run_dir(run_id) / "manifest.json").exists():
        raise ValueError("This run_id already exists; use rcpp plan resume or select a new run_id")
    os.environ["RCPP_WEIGHT_SOURCE"] = args.weight_source
    os.environ["RCPP_SHADOW_ENABLED"] = "true" if args.shadow else "false"
    instruction = _structured_instruction(args)
    instruction["run_id"] = run_id
    from rcpp_core.runtime_events import emit
    emit("task.bound", area=instruction["area"], period=instruction["time_horizon"],
         scenario="all" if args.all_scenarios else instruction["scenario"])
    if getattr(args, "substation_distances", None):
        path = Path(args.substation_distances).expanduser().resolve()
        if not path.is_file():
            raise ValueError(f"变电站路网距离表不存在：{path}")
        instruction["substation_distances_path"] = str(path)
    from rcpp_core.planning_search import PlanningPolicy
    from rcpp_core.planning_policy_release import POLICY_ENV, read_release
    matrix = None
    if getattr(args, "comparison_matrix", None):
        from evaluation.p0_inputs import read_json
        matrix = read_json(args.comparison_matrix)
    frozen_ahp = matrix is not None and matrix.get("engine", {}).get("planning_policy_source") == "ahp"
    if frozen_ahp and args.planning_policy:
        raise ValueError("本批对照使用共同 AHP 初值")
    release_path = os.getenv(POLICY_ENV) if args.planning_method == "optimize" and not frozen_ahp else None
    if args.planning_policy:
        policy = PlanningPolicy.from_dict(json.loads(Path(args.planning_policy).read_text(encoding="utf-8")))
        source = "selected_policy"
    else:
        release = read_release(release_path) if release_path else None
        if release:
            policy = PlanningPolicy.from_dict(release["policy"])
            source = "selected_policy"
            instruction["planning_policy_provenance"] = {key: value for key, value in release.items() if key != "policy"}
        else:
            policy, source = PlanningPolicy(), "ahp"
    if frozen_ahp and (experience_release := matrix["engine"].get("planning_experience_release")):
        from dataclasses import replace
        from rcpp_core.planning_experience import ScenarioRules

        published = PlanningPolicy.from_dict(experience_release["policy"])
        rules = {scenario: ScenarioRules(experiences=ScenarioRules.model_validate(row).experiences
                                        ).model_dump(mode="json")
                 for scenario, row in (published.scenarios or {}).items()}
        policy = replace(policy, version=published.version, scenarios=rules)
        instruction["planning_experience_version"] = published.version
    instruction.update(planning_method=args.planning_method, planning_policy=policy.to_dict(),
                       planning_policy_source=source,
                       planning_seed=args.planning_seed, planning_evaluations=args.planning_evaluations)
    if args.perception_batch_size < 1:
        raise ValueError("感知批量大小须为正整数")
    if args.perception_batch_size != 1:
        instruction["perception_batch_size"] = args.perception_batch_size
    if args.phase_quotas is not None:
        if args.planning_method != "optimize" or min(args.phase_quotas) < 0:
            raise ValueError("固定阶段配额须为三个非负整数，并采用优化规划入口")
        instruction["phase_quotas"] = args.phase_quotas
    instruction.update(planning_execute=args.planning_execute, planning_model=args.planning_model,
                       planning_provider=args.planning_provider)
    for field in ("planning_max_model_calls", "planning_max_input_tokens"):
        value = getattr(args, field, None)
        if value is not None:
            if value < 1:
                raise ValueError("规划调用和输入 Token 预算须为正数")
            instruction[field] = value
    architecture = getattr(args, "architecture", "rcpp-agents")
    if architecture != "rcpp-agents":
        instruction["architecture"] = architecture
    if getattr(args, "all_scenarios", False):
        from rcpp_core.planning_metrics import SCENARIO_WEIGHTS
        instruction.update(scenarios=list(SCENARIO_WEIGHTS), scenario=next(iter(SCENARIO_WEIGHTS)))
    if matrix is not None:
        matches = [task for task in matrix["tasks"] if task["pair_id"] == args.comparison_task]
        if matrix.get("design") != "p0-difficulty" or len(matches) != 1 or args.planning_method != "optimize":
            raise ValueError("须指定两档实验清单中唯一的任务，并使用优化规划入口")
        if args.phase_quotas is not None or not args.planning_execute:
            raise ValueError("实验使用任务清单的配额，并须启用模型规划")
        inputs = matrix["quality_inputs"]
        if inputs["audit"]["area_proxy_zones"]:
            raise ValueError("正式主对照须冻结有来源的跨界端点份额，面积分摊用于敏感性分析")
        if inputs["audit"]["missing_substation_distance_ids"]:
            raise ValueError("正式主对照须为共同输入补齐变电站路网距离")
        role_feedback = not args.disable_role_feedback
        if not role_feedback and architecture != "rcpp-agents":
            raise ValueError("角色反馈对照适用于 RCPP-Agents")
        task = matches[0]
        instruction.update(matrix["budgets"], scenarios=list(task["scenarios"]), scenario=next(iter(task["scenarios"])),
                           comparison_pair_id=task["pair_id"], quality_inputs=inputs, role_feedback=role_feedback,
                           planning_tasks=task["scenarios"], comparison_raw_candidates=matrix["raw_candidates"],
                           phase_quotas=inputs["phase_quotas"])
    instruction.update(latency_budget_ms=args.latency_budget_ms,
                       cost_budget_usd=args.cost_budget_usd, request_risk=args.risk)
    # Validate budgets even when all memory is fresh and no router call is needed.
    RoutingContext(run_id, "scene", latency_budget_ms=args.latency_budget_ms,
                   cost_budget=args.cost_budget_usd)
    profile_source = args.routing_profiles or os.getenv("RCPP_ROUTING_PROFILES")
    if profile_source:
        from rcpp_core.routing import load_profiles
        load_profiles(profile_source)
        profile_path = _run_dir(run_id) / "routing_profiles.json"
        _write_json(profile_path, json.loads(Path(profile_source).read_text(encoding="utf-8")))
        os.environ["RCPP_ROUTING_PROFILES"] = str(profile_path.resolve())
    started = datetime.now(timezone.utc).isoformat()
    manifest = {
        "run_id": run_id,
        "status": "running",
        "started_at": started,
        "instruction": instruction,
        "weight_source": args.weight_source,
        "shadow": args.shadow,
        "max_iterations": args.max_iterations,
        "routing_profiles": os.getenv("RCPP_ROUTING_PROFILES"),
    }
    _write_json(_run_dir(run_id) / "manifest.json", manifest)
    try:
        from rcpp_core.runtime import RCPPAgents

        runtime_options = {"memory_namespace": run_id} if instruction.get("comparison_pair_id") else {}
        with RCPPAgents(max_iterations=args.max_iterations, **runtime_options) as runtime:
            result = _run_planning_runtime(runtime, instruction, run_id)
        _save_plan_result(run_id, manifest, result)
        args.run_status = manifest["status"]
        _json_dump(result)
        return 0
    except Exception as exc:
        manifest.update(status="failed", error=f"{type(exc).__name__}: {exc}",
                        updated_at=datetime.now(timezone.utc).isoformat())
        _write_json(_run_dir(run_id) / "manifest.json", manifest)
        print(f"RCPP run failed; run_id={run_id}: {exc}", file=sys.stderr)
        return 1


def _run_planning_runtime(runtime, instruction, run_id, *, resume=False, review_response=None):
    from rcpp_core.task_usage import TaskUsage, measured_task

    if not instruction.get("comparison_pair_id"):
        if resume:
            return runtime.run(thread_id=run_id, review_response=review_response)
        return runtime.run(instruction, thread_id=run_id)
    meter = TaskUsage.recover(_run_dir(run_id) / "task-usage.jsonl", instruction["max_model_calls"],
                              instruction["max_tool_calls"])
    with measured_task(meter):
        result = runtime.run(None if resume else instruction, thread_id=run_id, review_response=review_response)
    return {**result, "comparison_pair_id": instruction["comparison_pair_id"],
            "role_feedback": instruction["role_feedback"], "task_usage": meter.summary()}


def _save_plan_result(run_id: str, manifest: dict[str, Any], result: dict[str, Any]) -> None:
    waiting = result.get("status") == "awaiting_review"
    paused = result.get("status") == "paused"
    manifest.update(status="awaiting_review" if waiting else "paused" if paused else "completed", result=result,
                    updated_at=datetime.now(timezone.utc).isoformat())
    manifest.pop("error", None)
    if not waiting and not paused:
        manifest["completed_at"] = datetime.now(timezone.utc).isoformat()
    else:
        manifest.pop("completed_at", None)
    _write_json(_run_dir(run_id) / "route.json", {
        "events": result.get("retrieval_events", []), "summary": result.get("retrieval_summary", {})})
    _write_json(_run_dir(run_id) / "result.json", result)
    _write_json(_run_dir(run_id) / "manifest.json", manifest)


def _resume_plan(args: argparse.Namespace, review_response: dict[str, Any] | None = None) -> int:
    manifest_path = _run_dir(args.run_id) / "manifest.json"
    if not manifest_path.is_file():
        raise ValueError(f"Unknown run_id: {args.run_id}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    os.environ["RCPP_WEIGHT_SOURCE"] = manifest.get("weight_source", "cached")
    os.environ["RCPP_SHADOW_ENABLED"] = "true" if manifest.get("shadow") else "false"
    if manifest.get("routing_profiles"):
        os.environ["RCPP_ROUTING_PROFILES"] = manifest["routing_profiles"]
    else:
        os.environ.pop("RCPP_ROUTING_PROFILES", None)
    try:
        from rcpp_core.runtime import RCPPAgents
        maximum = args.max_iterations if args.max_iterations is not None else manifest.get("max_iterations")
        instruction = manifest.get("instruction", {})
        if instruction.get("area") and instruction.get("time_horizon"):
            from rcpp_core.runtime_events import emit
            emit("task.bound", area=instruction["area"], period=instruction["time_horizon"],
                 scenario=instruction.get("scenario"))
        runtime_options = {"memory_namespace": args.run_id} if instruction.get("comparison_pair_id") else {}
        with RCPPAgents(max_iterations=maximum, **runtime_options) as runtime:
            result = _run_planning_runtime(runtime, instruction, args.run_id, resume=True, review_response=review_response)
        _save_plan_result(args.run_id, manifest, result)
        args.run_status = manifest["status"]
        _json_dump(result)
        return 0
    except Exception as exc:
        manifest.update(status="failed", error=f"{type(exc).__name__}: {exc}",
                        updated_at=datetime.now(timezone.utc).isoformat())
        _write_json(manifest_path, manifest)
        print(f"Resume failed for {args.run_id}: {exc}", file=sys.stderr)
        return 1


def command_plan_resume(args: argparse.Namespace) -> int:
    return _resume_plan(args)


def command_plan_reviews(args: argparse.Namespace) -> int:
    result = json.loads((_run_dir(args.run_id) / "result.json").read_text(encoding="utf-8"))
    _json_dump({"run_id": args.run_id, "pending_reviews": result.get("pending_reviews", [])})
    return 0


def command_plan_review(args: argparse.Namespace) -> int:
    from rcpp_core.planning_workflow import validate_review
    result = json.loads((_run_dir(args.run_id) / "result.json").read_text(encoding="utf-8"))
    pending = result.get("pending_reviews") or []
    if len(pending) != 1 or pending[0].get("kind") != "scene_review":
        raise ValueError("This run has no pending Scene review")
    payload = json.loads(Path(args.file).read_text(encoding="utf-8"))
    validate_review(payload, pending[0]["pending"], pending[0]["review_token"])
    return _resume_plan(args, payload)


def command_plan_status(args: argparse.Namespace) -> int:
    manifest = _run_dir(args.run_id) / "manifest.json"
    if not manifest.exists():
        print(f"Unknown run_id: {args.run_id}", file=sys.stderr)
        return 2
    print(manifest.read_text(encoding="utf-8"))
    return 0


def command_plan_watch(args: argparse.Namespace) -> int:
    from rcpp_cli.progress import watch

    return watch(Path(os.getenv("RCPP_RUN_ROOT", RUN_ROOT)), args.run_id, args.batch_dir, args.interval, args.format, args.once)


def command_router_explain(args: argparse.Namespace) -> int:
    if args.run_id:
        if args.rps:
            from rcpp_core.postgis_memory import memory_repository
            trace = _run_dir(args.run_id) / "route.json"
            route_events: list[dict[str, Any]] = []
            if trace.exists():
                payload = json.loads(trace.read_text(encoding="utf-8"))
                route_events = [x for x in payload.get("events", []) if x.get("rps_id") == args.rps]
            evidence_error = None
            try:
                paths = memory_repository().get_evidence_path(args.run_id, args.rps)
            except Exception as exc:
                paths = []
                evidence_error = f"{type(exc).__name__}: {exc}"
            _json_dump({"run_id": args.run_id, "rps_id": args.rps,
                        "route_events": route_events, "evidence_paths": paths,
                        **({"evidence_error": evidence_error} if evidence_error else {})})
            return 0 if paths or route_events else 2
        trace = _run_dir(args.run_id) / "route.json"
        if not trace.exists():
            print(f"No route trace for run_id: {args.run_id}", file=sys.stderr)
            return 2
        print(trace.read_text(encoding="utf-8"))
        return 0
    context = RoutingContext(
        run_id="explain",
        task_type=args.kind,
        memory_state=args.memory_state,
        memory_quality=args.memory_quality,
        request_risk=args.risk,
        shadow_enabled=args.shadow,
        latency_budget_ms=args.latency_budget_ms,
        cost_budget=args.cost_budget_usd,
    )
    from rcpp_core.routing import load_profiles
    decision = MemoryAwareRouter(profiles=load_profiles(args.routing_profiles)).decide(context)
    _json_dump({"context": vars(context), "decision": decision.to_dict()})
    return 0


def command_router_stats(_: argparse.Namespace) -> int:
    statuses: Counter[str] = Counter()
    routes: Counter[str] = Counter()
    if RUN_ROOT.exists():
        for manifest in RUN_ROOT.glob("*/manifest.json"):
            try:
                statuses[json.loads(manifest.read_text(encoding="utf-8")).get("status", "unknown")] += 1
            except (OSError, json.JSONDecodeError):
                statuses["invalid"] += 1
        for route in RUN_ROOT.glob("*/route.json"):
            try:
                payload = json.loads(route.read_text(encoding="utf-8"))
                if "decision" in payload:
                    routes[payload["decision"]["action"]] += 1
                elif "events" in payload:
                    for event in payload["events"]:
                        if isinstance(event.get("decision"), dict):
                            routes[event["decision"]["action"]] += 1
                else:
                    for item in payload.values():
                        routes[item["decision"]["action"]] += 1
            except (OSError, json.JSONDecodeError, KeyError):
                routes["invalid"] += 1
    _json_dump({"runs": dict(statuses), "route_actions": dict(routes)})
    return 0


def command_memory_inspect(args: argparse.Namespace) -> int:
    from rcpp_core.graph_memory_repository import assess_scene
    from rcpp_core.postgis_memory import memory_repository
    repo = memory_repository()
    scene = repo.get_current_scene(args.area, [args.rps]).get(args.rps)
    semantic = repo.get_current_semantic(args.area, [args.rps]).get(args.rps)
    assessment = assess_scene(scene, declared_status=(scene or {}).get("_meta", {}).get("status")) if scene else None
    _json_dump({"area": args.area, "rps_id": args.rps, "scene": scene, "semantic": semantic,
                "scene_assessment": vars(assessment) if assessment else {"state": "miss"}})
    return 0 if scene or semantic else 2


def command_memory_history(args: argparse.Namespace) -> int:
    from rcpp_core.postgis_memory import memory_repository
    _json_dump(memory_repository().get_memory_history(args.area, args.rps, args.kind))
    return 0


def command_memory_trace(args: argparse.Namespace) -> int:
    from rcpp_core.postgis_memory import memory_repository
    paths = memory_repository().get_evidence_path(args.run_id, args.rps)
    _json_dump({"run_id": args.run_id, "rps_id": args.rps, "evidence_paths": paths})
    return 0 if paths else 2


def command_memory_read(args: argparse.Namespace) -> int:
    from rcpp_core.postgis_memory import PostGISMemoryRepository

    result = PostGISMemoryRepository().read_planning_evidence(
        args.area.lower(), args.run_id, args.rps, args.branch, args.field,
        trace=args.trace, decision_id=args.decision_id)
    _json_dump(result)
    return 2 if result.get("status") in {"missing", "ambiguous"} else 0


def command_memory_migrate(args: argparse.Namespace) -> int:
    from rcpp_core.postgis_memory import memory_repository
    from rcpp_core.memory_migration import apply_migration, prepare_migration
    plan = prepare_migration(args.area, args.scene_file, args.combined_file)
    if args.apply:
        result = apply_migration(plan, memory_repository())
    else:
        result = {k: v for k, v in plan.audit.items()
                  if k not in {"unmatched_raw_scene_images", "raw_anomaly_records", "repair_records"}}
        result.update(applied=False, mode="dry-run")
    if args.report:
        _write_json(Path(args.report), {**plan.audit, **result})
    _json_dump(result)
    return 0


def command_memory_build(args: argparse.Namespace) -> int:
    from rcpp_core.build_scene_semantic_memory import load_scene_semantic_memory_json_file

    memory = load_scene_semantic_memory_json_file(Path(args.path))
    _json_dump({"validated_entries": len(memory), "source": str(Path(args.path).resolve())})
    return 0


def command_data_import(args: argparse.Namespace) -> int:
    from rcpp_core.postgis_spatial import configured, import_district, register_sites
    if configured():
        from configs.data_config import default_district_import_base
        from rcpp_core.postgis_memory import PostGISMemoryRepository
        repository = PostGISMemoryRepository()
        repository.ensure_schema()
        layers = import_district(args.area, default_district_import_base(args.area))
        _json_dump({**layers, "registered_sites": register_sites(args.area, repository)})
        return 0
    from tools.data_flow_tool.import_spatialite_tool import main as import_main

    old = sys.argv
    try:
        sys.argv = [old[0], "--area", args.area]
        import_main()
        return 0
    finally:
        sys.argv = old


def command_eval(args: argparse.Namespace) -> int:
    if args.target == "router":
        return command_router_stats(args)
    if args.target == "retrieval":
        from evaluation.retrieval_ablation import run_from_args

        result = run_from_args(args)
        _json_dump({
            "output": str(Path(args.output).resolve()),
            "metadata": result["metadata"],
            "comparison": result["comparison"],
        })
        return 0
    if args.target == "retrieval-live":
        if not args.scene_file or not args.combined_file:
            raise ValueError("--scene-file and --combined-file are required")
        from evaluation.live_semantic_ablation import run_from_args

        _json_dump(run_from_args(args))
        return 0
    if args.target == "scene-api":
        if not args.image_dir or not args.combined_file:
            raise ValueError("--image-dir and --combined-file are required")
        from evaluation.scene_api_experiment import run_from_args

        _json_dump(run_from_args(args))
        return 0
    if args.target == "qwen3-route":
        if not args.calls_file or not args.combined_file:
            raise ValueError("--calls-file and --combined-file are required")
        from evaluation.qwen3_route_ablation import run_from_args

        _json_dump(run_from_args(args))
        return 0
    print("Memory evaluation uses evaluation/evaluate_memory.py with a locked prediction and gold JSONL.")
    return 0


def command_agents_trace(args: argparse.Namespace) -> int:
    from contextlib import closing
    import sqlite3
    from rcpp_core.agent_runtime import summarize_sessions
    path = Path(args.database) if args.database else _run_dir(args.run_id) / "planning_search.sqlite"
    if not path.is_file():
        raise ValueError("Agent会话数据库不存在，请指定运行标识或--database")
    try:
        with closing(sqlite3.connect(str(path))) as connection:
            rows = connection.execute(
                "SELECT run_id,payload FROM runtime_state WHERE namespace='agent' ORDER BY run_id").fetchall()
    except sqlite3.OperationalError as exc:
        raise ValueError("指定数据库不包含RCPP-Agents运行记录") from exc
    sessions = [{"session_id": key, **json.loads(payload)} for key, payload in rows if key.startswith(args.run_id + "/")]
    _json_dump({"run_id": args.run_id, "usage": summarize_sessions(sessions),
                "sessions": [{k: row.get(k) for k in ("session_id", "agent", "parent", "status", "events", "output")}
                             for row in sessions]})
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rcpp", description="Run rcpp to open the RCPP-Agents split window.")
    sub = parser.add_subparsers(dest="group", required=True)
    replay = sub.add_parser("replay", help="Replay local planning events")
    replay.add_argument("run_id")
    replay.add_argument("--speed", type=float, default=1.0)
    doctor = sub.add_parser("doctor", help="check runtime, model and provider readiness")
    doctor.set_defaults(func=command_doctor)

    agents = sub.add_parser("agents", help="查看多Agent协作与工具执行轨迹")
    agents_sub = agents.add_subparsers(dest="command", required=True)
    agents_trace = agents_sub.add_parser("trace")
    agents_trace.add_argument("run_id")
    agents_trace.add_argument("--database", help="规划实验的SQLite状态路径")
    agents_trace.set_defaults(func=command_agents_trace)

    data = sub.add_parser("data")
    data_sub = data.add_subparsers(dest="command", required=True)
    data_import = data_sub.add_parser("import")
    data_import.add_argument("--area", required=True)
    data_import.set_defaults(func=command_data_import)

    memory = sub.add_parser("memory")
    memory_sub = memory.add_subparsers(dest="command", required=True)
    build = memory_sub.add_parser("build")
    build.add_argument("path")
    build.set_defaults(func=command_memory_build)
    inspect = memory_sub.add_parser("inspect")
    inspect.add_argument("--area", required=True)
    inspect.add_argument("--rps", required=True)
    inspect.set_defaults(func=command_memory_inspect)
    history = memory_sub.add_parser("history")
    history.add_argument("--area", required=True)
    history.add_argument("--rps", required=True)
    history.add_argument("--kind", choices=("scene", "semantic"), required=True)
    history.set_defaults(func=command_memory_history)
    trace = memory_sub.add_parser("trace")
    trace.add_argument("--run-id", required=True)
    trace.add_argument("--rps", required=True)
    trace.set_defaults(func=command_memory_trace)
    read = memory_sub.add_parser("read")
    read.add_argument("--area", required=True)
    read.add_argument("--run-id", required=True)
    read.add_argument("--rps", required=True)
    read.add_argument("--branch", choices=("scene", "semantic", "suitability"), required=True)
    read.add_argument("--field", action="append", required=True)
    read.add_argument("--decision-id")
    read.add_argument("--trace", action="store_true")
    read.set_defaults(func=command_memory_read)
    migrate = memory_sub.add_parser("migrate")
    migrate.add_argument("--area", required=True)
    migrate.add_argument("--scene-file", required=True)
    migrate.add_argument("--combined-file", required=True)
    mode = migrate.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--apply", action="store_true")
    migrate.add_argument("--report")
    migrate.set_defaults(func=command_memory_migrate)

    plan = sub.add_parser("plan")
    plan_sub = plan.add_subparsers(dest="command", required=True)
    run = plan_sub.add_parser("run")
    run.add_argument("--area", help="Study area, detected from the workspace by default")
    run.add_argument("--scenario", choices=("efficiency_oriented", "equity_oriented", "balance_oriented"), default=None)
    run.add_argument("--start-year", type=int, help="Defaults to the current year")
    run.add_argument("--end-year", type=int, help="Defaults to six years including the start year")
    run.add_argument("--workspace", default=str(DEFAULT_WORKSPACE))
    run.add_argument("--instruction", help="optional natural-language path; requires configured provider")
    run.add_argument("--weight-source", choices=("cached", "expert", "llm"), default="cached")
    run.add_argument("--shadow", action="store_true")
    run.add_argument("--run-id")
    run.add_argument("--architecture", choices=("single-agent", "rcpp-agents"), default="rcpp-agents")
    run.add_argument("--all-scenarios", action="store_true")
    run.add_argument("--comparison-matrix", type=Path)
    run.add_argument("--comparison-task")
    run.add_argument("--disable-role-feedback", action="store_true")
    run.add_argument("--max-iterations", type=int)
    run.add_argument("--planning-method", choices=("optimize", "ahp"), default="optimize")
    run.add_argument("--planning-policy", help="已选规划策略JSON，启动时绑定版本")
    run.add_argument("--substation-distances", type=Path, help="按车位 ID 记录的最近变电站路网距离 JSON（km）")
    run.add_argument("--phase-quotas", nargs=3, type=int, metavar=("启动", "扩张", "完善"),
                     help="实验任务预设的三个阶段新增车位数")
    run.add_argument("--perception-batch-size", type=int, default=1,
                     help="每个感知模型调用最多处理的车位数")
    run.add_argument("--planning-seed", type=int, default=42)
    run.add_argument("--planning-evaluations", type=int, choices=range(1, 51), default=50)
    run.add_argument("--planning-execute", action="store_true", help="调用模型提出权重与布局修改")
    run.add_argument("--planning-max-model-calls", type=int, help="每个情景的规划模型调用上限")
    run.add_argument("--planning-max-input-tokens", type=int, help="每个情景的累计规划输入 Token 上限")
    run.add_argument("--planning-model")
    run.add_argument("--planning-provider")
    run.add_argument("--latency-budget-ms", type=float)
    run.add_argument("--cost-budget-usd", type=float)
    run.add_argument("--routing-profiles")
    run.add_argument("--risk", choices=("low", "medium", "high"), default="medium")
    run.set_defaults(func=command_plan_run)
    resume = plan_sub.add_parser("resume")
    resume.add_argument("run_id")
    resume.add_argument("--max-iterations", type=int)
    resume.set_defaults(func=command_plan_resume)
    status = plan_sub.add_parser("status")
    status.add_argument("run_id")
    status.set_defaults(func=command_plan_status)
    watch = plan_sub.add_parser("watch", help="只读监控运行中的规划任务或正式批次")
    watch.add_argument("run_id", nargs="?")
    watch.add_argument("--batch-dir", type=Path)
    watch.add_argument("--interval", type=float, default=2, help="读取间隔，单位为秒")
    watch.add_argument("--format", choices=("text", "sse"), default="text")
    watch.add_argument("--once", action="store_true", help="读取一次进度后退出")
    watch.set_defaults(func=command_plan_watch)
    reviews = plan_sub.add_parser("reviews", help="show pending Scene review and its token")
    reviews.add_argument("run_id")
    reviews.set_defaults(func=command_plan_reviews)
    review = plan_sub.add_parser("review", help="submit Scene corrections/exclusions and resume")
    review.add_argument("run_id")
    review.add_argument("--file", required=True)
    review.add_argument("--max-iterations", type=int)
    review.set_defaults(func=command_plan_review)

    router = sub.add_parser("router")
    router_sub = router.add_subparsers(dest="command", required=True)
    explain = router_sub.add_parser("explain")
    explain.add_argument("run_id", nargs="?")
    explain.add_argument("--rps")
    explain.add_argument("--kind", choices=("scene", "semantic"), default="scene")
    explain.add_argument("--memory-state", choices=("miss", "fresh", "partial", "stale", "conflicted"), default="miss")
    explain.add_argument("--memory-quality", type=float, default=0.0)
    explain.add_argument("--risk", choices=("low", "medium", "high"), default="medium")
    explain.add_argument("--shadow", action="store_true")
    explain.add_argument("--latency-budget-ms", type=float)
    explain.add_argument("--cost-budget-usd", type=float)
    explain.add_argument("--routing-profiles")
    explain.set_defaults(func=command_router_explain)
    stats = router_sub.add_parser("stats")
    stats.set_defaults(func=command_router_stats)

    experiment = sub.add_parser("experiment", help="冻结条件下的分阶段规划实验")
    experiment_sub = experiment.add_subparsers(dest="experiment", required=True)
    planning = experiment_sub.add_parser("planning")
    planning_sub = planning.add_subparsers(dest="action", required=True)
    prepare = planning_sub.add_parser("prepare", help="冻结候选与空间评价数据")
    prepare.add_argument("--area", default="gulou")
    prepare.add_argument("--district-dir", required=True)
    prepare.add_argument("--memory-file", help="显式离线记忆快照；省略时读取Neo4j")
    prepare.add_argument("--road-network")
    prepare.add_argument("--substation-distances", type=Path, help="按车位 ID 记录的最近变电站路网距离 JSON（km）")
    prepare.add_argument("--output", required=True)
    prepare.set_defaults(func=command_planning_experiment)
    experiment_run = planning_sub.add_parser("run", help="空间留出策略实验；相同配置自动续跑")
    experiment_run.add_argument("--run-id")
    experiment_run.add_argument("--context", required=True)
    experiment_run.add_argument("--output", required=True)
    experiment_run.add_argument("--od-regions", type=Path, help="给已有快照补充 P0 评分几何时使用")
    experiment_run.add_argument("--substation-distances", type=Path, help="给已有快照补充 P0 评分距离时使用")
    experiment_run.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    experiment_run.add_argument("--budget", type=int, choices=range(1, 51), default=50)
    experiment_run.add_argument("--max-model-calls", type=int, help="每个对照任务的规划模型调用上限")
    experiment_run.add_argument("--max-input-tokens", type=int, help="每个对照任务的累计规划输入 Token 上限")
    experiment_run.add_argument("--policy-rounds", type=int, choices=range(1, 6), default=5)
    experiment_run.add_argument("--publish-policy", type=Path, help="把通过独立验证的模型策略写入指定 SQLite 策略库")
    experiment_run.add_argument("--execute", action="store_true", help="调用已配置的模型API")
    experiment_run.add_argument("--ahp-source", choices=("cached", "llm"), default="cached")
    experiment_run.add_argument("--model")
    experiment_run.add_argument("--provider")
    experiment_run.add_argument("--input-price", type=float, help="每百万输入token美元单价")
    experiment_run.add_argument("--output-price", type=float, help="每百万输出token美元单价")
    experiment_run.add_argument("--connection-costs", type=float, nargs="*", default=[])
    experiment_run.add_argument("--cost-source", default="")
    experiment_run.set_defaults(func=command_planning_experiment)

    quality = planning_sub.add_parser("evaluate-p0", help="用四项 P0 指标评价已保存的分阶段布局")
    quality.add_argument("--experiment-dir", required=True, help="已有规划实验输出目录")
    quality.add_argument("--od-regions", required=True, help="带 locations 标识的 OD 分区几何")
    quality.add_argument("--substation-distances", help="已核实的泊位到最近变电站路网距离 JSON，单位 km")
    quality.add_argument("--output", required=True)
    quality.set_defaults(func=command_planning_experiment)

    evaluate = sub.add_parser("eval")
    evaluate.add_argument(
        "target", choices=(
            "memory", "router", "retrieval", "retrieval-live", "scene-api", "qwen3-route"
        )
    )
    evaluate.add_argument("--source", choices=("json", "neo4j"), default="json")
    evaluate.add_argument("--area", default="gulou")
    evaluate.add_argument("--scene-file")
    evaluate.add_argument("--combined-file")
    evaluate.add_argument("--image-dir")
    evaluate.add_argument("--old-lora-file")
    evaluate.add_argument("--calls-file", help="qwen3-route: scene_calls.jsonl from scene-api")
    evaluate.add_argument(
        "--historical-route-summary",
        help="qwen3-route: optional historical LoRA retrieval summary.json",
    )
    evaluate.add_argument("--cohort", choices=("detailed-active", "detailed-all", "all"), default="detailed-active")
    evaluate.add_argument("--warmup", type=int, default=2)
    evaluate.add_argument("--repeats", type=int, default=10)
    evaluate.add_argument("--tokenizer", help="Hugging Face tokenizer path or model id; omit for an explicitly labelled estimate")
    evaluate.add_argument("--bootstrap-samples", type=int, default=1000)
    evaluate.add_argument("--model", help="SiliconFlow model id for retrieval-live")
    evaluate.add_argument(
        "--max-calls", type=int, default=20,
        help="retrieval-live: 0 runs the full cohort; default 20",
    )
    evaluate.add_argument("--seed", type=int, default=42)
    evaluate.add_argument("--max-samples", type=int, default=20,
                          help="scene-api: 0 runs every available image")
    evaluate.add_argument("--workers", type=int, default=2)
    evaluate.add_argument("--image-detail", choices=("low", "high", "auto"), default="high")
    evaluate.add_argument("--retry-failures", action="store_true")
    evaluate.add_argument("--progress-every", type=int, default=10)
    evaluate.add_argument(
        "--execute", action="store_true",
        help="issue billable live API requests; omitted means dry-run",
    )
    evaluate.add_argument("--output", default="evaluation/results/retrieval_ablation")
    evaluate.set_defaults(func=command_eval)
    return parser


def command_planning_experiment(args):
    if args.action == "evaluate-p0":
        from evaluation.planning_quality import command
    else:
        from evaluation.planning_experiment import command
    _json_dump(command(args))
    return 0


def observed_run(args):
    from rcpp_core.runtime_events import recording, emit

    args.run_id = args.run_id or uuid.uuid4().hex
    folder = _run_dir(args.run_id)
    resume = args.func in (command_plan_resume, command_plan_review)
    if not resume and any((folder / name).exists() for name in ("manifest.json", "events.sqlite")):
        raise ValueError("任务标识已存在，请使用 plan resume 或指定新标识")
    if resume and not (folder / "manifest.json").exists():
        raise ValueError(f"Unknown run_id: {args.run_id}")
    print(f"run_id={args.run_id}", file=sys.stderr, flush=True)
    with recording(folder):
        emit("run.started", run_id=args.run_id, mode=args.group, resume=resume)
        try:
            code = int(args.func(args))
        except BaseException as exc:
            emit("run.ended", status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                 error=type(exc).__name__)
            raise
        status = "failed" if code else "completed"
        emit("run.ended", status=getattr(args, "run_status", status))
        return code


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    argv = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(argv) if argv else None
    try:
        replay = args is None or args.group == "replay"
        run = not replay and (args.func == command_plan_run or (
            args.func == command_planning_experiment and args.action == "run"))
        watch = not replay and args.func == command_plan_watch and (
            args.run_id and not args.batch_dir and not args.once and args.format == "text"
            and (_run_dir(args.run_id) / "events.sqlite").is_file())
        # 后台任务及批处理的标准输出重定向到日志，不再打开交互窗口。
        if replay or ((run or watch) and sys.stdout.isatty()):
            from rcpp_cli.tui.app import launch
            return launch(argv, args, Path(os.getenv("RCPP_RUN_ROOT", RUN_ROOT)))
        if run or args.func in (command_plan_resume, command_plan_review):
            return observed_run(args)
        return int(args.func(args))
    except (ValueError, FileNotFoundError, json.JSONDecodeError) as exc:
        print(str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
