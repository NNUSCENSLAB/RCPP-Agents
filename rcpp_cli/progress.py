"""从现有规划检查点和车位记忆读取进度。"""
from collections import Counter
from contextlib import closing
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from time import sleep

from configs.data_config import REL_CHECKPOINT_DB, default_checkpoint_db_path
from rcpp_core.execution_journal import run_directory


TERMINAL = {"completed", "failed", "interrupted", "timed_out"}
AGENTS = {
    "TaskOrchestration": "任务编排",
    "EnvironmentPerception": "环境感知",
    "SuitabilityAssessment": "适宜性评价",
    "MultiScenarioEvaluation": "多情景评价",
    "PhasedDecisionMaking": "分阶段决策",
    "MemoryUpdate": "记忆更新",
    "Review": "复核",
    "HumanReview": "人工复核",
}
ARCHITECTURES = {"single-agent": "单 Agent", "rcpp-agents": "RCPP-Agents"}
STATUSES = {"running": "运行中", "waiting": "等待启动", "completed": "完成",
            "failed": "失败", "timed_out": "超时", "interrupted": "中断",
            "paused": "暂停", "blocked": "阻塞", "awaiting_review": "等待人工复核"}
SCENARIOS = {"equity_oriented": "公平", "efficiency_oriented": "效率", "balance_oriented": "均衡"}
CASES = {"hanjiang": "汉江路", "matai": "马台街", "baoyan-middle": "宝燕中路"}


def _read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def _modified(path):
    try:
        return path.stat().st_mtime_ns
    except FileNotFoundError:
        return -1


def _checkpoint(run_id, workspace):
    preferred = Path(workspace) / REL_CHECKPOINT_DB if workspace else default_checkpoint_db_path()
    for db in dict.fromkeys((preferred, default_checkpoint_db_path())):
        if not db.is_file():
            continue
        try:
            with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True, timeout=0.2)) as conn:
                conn.row_factory = sqlite3.Row
                row = conn.execute("""
                    SELECT json_extract(payload, '$.next_step') AS agent,
                           json_extract(payload, '$.state.scenario') AS scenario,
                           json_extract(payload, '$.state.spatialite_context.area') AS area,
                           json_array_length(payload, '$.state.suitability_evaluations') AS screened,
                           json_array_length(payload, '$.state.suitable_rps') AS suitable
                    FROM runtime_state WHERE namespace='workflow' AND run_id=?
                """, (run_id,)).fetchone()
        except sqlite3.OperationalError as exc:
            if "locked" in str(exc) or "no such table" in str(exc):
                continue
            raise
        if row:
            return dict(row)
    return {}


def _perception_counts(area, namespace):
    from rcpp_core.postgis_spatial import connection_dsn

    dsn = connection_dsn()
    if not dsn:
        return {}, None
    import psycopg
    from psycopg.rows import dict_row
    from rcpp_core.postgis_memory import PostGISMemoryRepository

    try:
        with psycopg.connect(dsn, row_factory=dict_row, connect_timeout=2,
                             options="-c statement_timeout=2000") as conn:
            conn.read_only = True
            repo = PostGISMemoryRepository(connection=conn, namespace=namespace)
            return repo.get_area_counts(area), None
    except psycopg.Error:
        return {}, "车位计数暂时无法读取"


def snapshot(run_root, run_id=None, batch_dir=None):
    """返回当前一轮及批次进度，批次换轮后自动跟随。"""
    status = {"status": "waiting"}
    if batch_dir is not None:
        batch = _read_json(batch_dir / "batch-status.json") or {}
        active = batch.get("active") or {}
        ended = batch.get("ended", ())
        primary = Counter(row["architecture"] for row in ended
                          if row.get("role_feedback") is not False and row["status"] in {"completed", "passed"})
        status.update(status=batch.get("state", "waiting"), error=batch.get("error"),
                      batch={"total": batch.get("total"), "ended": len(ended),
                             "primary": dict.fromkeys(ARCHITECTURES, 0) | dict(primary)},
                      case_id=active.get("pair_id"), architecture=active.get("architecture"))
        run_id = active.get("run_id")
        if not run_id and batch.get("state") == "blocked" and ended:
            last = ended[-1]
            if last["run_number"] == active.get("run_number"):
                run_id = last["run_id"]
        run_root = batch_dir / "formal-results"
    status["run_id"] = run_id
    if not run_id:
        return status
    run_directory(run_id)  # Match the identifier rules used by plan run.
    folder = run_root / run_id
    manifest = _read_json(folder / "manifest.json")
    if not manifest:
        return status

    instruction = manifest["instruction"]
    checkpoint = _checkpoint(run_id, instruction.get("workspace_dir"))
    area = checkpoint.get("area") or instruction.get("area")
    agent = checkpoint.get("agent")
    formal = bool(instruction.get("comparison_pair_id"))
    raw = instruction.get("comparison_raw_candidates")
    counts, note = _perception_counts(area, run_id if formal else "") if area else ({}, None)
    source = folder / "inputs" / area if area else None
    layer = None
    inference_records = None
    if agent == "EnvironmentPerception" and source is not None:
        layer, modified = max(((kind, _modified(source / f"{kind}_refresh_input.json"))
                               for kind in ("scene", "semantic")), key=lambda row: row[1])
        wave = max(source.glob("perception-shards-*"), key=_modified, default=None)
        if wave is not None and _modified(wave) >= modified >= 0:
            inference_records = sum(len(_read_json(path) or ()) for path in wave.glob("*.output.json"))
    status.update(area=area, case_id=instruction.get("comparison_pair_id", status.get("case_id")),
                  architecture=instruction.get("architecture", "rcpp-agents"), agent=agent,
                  scenario=checkpoint.get("scenario") if agent not in
                  {"TaskOrchestration", "EnvironmentPerception", "SuitabilityAssessment", "HumanReview"} else None,
                  experience_version=instruction.get("planning_experience_version"),
                  run_status=manifest["status"], error=manifest.get("error") or status.get("error"),
                  perception={"candidate_total": len(raw) if raw is not None else counts.get("rps"),
                              "scene": counts.get("scene"), "semantic": counts.get("semantic"),
                              "layer": layer, "wave_results": inference_records},
                  screening={"processed": checkpoint.get("screened"), "suitable": checkpoint.get("suitable")},
                  note=note)
    if batch_dir is None:
        status["status"] = manifest["status"]
    return status


def _text(progress):
    fields = []
    if progress.get("area"):
        fields.append("南京市鼓楼区全区规划" if progress["area"] == "gulou" and progress.get("case_id")
                      else progress["area"])
    if architecture := progress.get("architecture"):
        fields.append(ARCHITECTURES.get(architecture, architecture))
    if case := progress.get("case_id"):
        parts = case.rsplit("-", 2)
        if len(parts) == 3 and parts[1] in {"standard", "complex"}:
            base, level, _ = parts
            case = f"{CASES.get(base, base)}{'复杂' if level == 'complex' else '常规'}案例"
        fields.append(case)
    status = progress.get("run_status", progress["status"])
    fields.append(AGENTS.get(progress.get("agent"), STATUSES.get(status, status)))
    if progress.get("agent") and status in TERMINAL | {"paused", "awaiting_review"}:
        fields.append(STATUSES.get(status, status))
    if progress.get("batch") and progress["status"] == "blocked" and status != "blocked":
        fields.append("批次阻塞")
    if scenario := progress.get("scenario"):
        fields.append(SCENARIOS.get(scenario, scenario))
    if counts := progress.get("perception"):
        if counts["layer"]:
            fields.append("街景感知" if counts["layer"] == "scene" else "语义感知")
        if counts["scene"] is not None:
            total = f"/{counts['candidate_total']}" if counts["candidate_total"] is not None else ""
            fields.append(f"场景已入库 {counts['scene']}{total}")
        if counts["semantic"] is not None:
            fields.append(f"语义已入库 {counts['semantic']}")
        if counts["wave_results"]:
            fields.append(f"当前批次已生成 {counts['wave_results']} 条推理结果")
    if (screening := progress.get("screening")) and screening["processed"]:
        fields.append(f"已筛查 {screening['processed']}，适宜 {screening['suitable']}")
    if batch := progress.get("batch"):
        if batch["total"] is not None:
            fields.append(f"批次已结束 {batch['ended']}/{batch['total']}")
            counts = batch["primary"]
            fields.append(f"主对照已完成 单 Agent {counts['single-agent']}，RCPP-Agents {counts['rcpp-agents']}")
    fields.extend(progress[key] for key in ("note", "error") if progress.get(key))
    return "  ".join(fields)


def watch(run_root, run_id, batch_dir, interval, output_format, once):
    if bool(run_id) == bool(batch_dir):
        raise ValueError("请指定一个 run_id 或使用 --batch-dir")
    if not 0 < interval < float("inf"):
        raise ValueError("--interval 须为正数")
    if batch_dir is not None and not batch_dir.is_dir():
        raise FileNotFoundError(batch_dir)
    if run_id and not (run_root / run_directory(run_id).name / "manifest.json").is_file():
        raise ValueError(f"Unknown run_id: {run_id}")
    previous, index = None, 0
    try:
        while True:
            current = snapshot(run_root, run_id, batch_dir)
            if current != previous:
                index += 1
                timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
                if output_format == "sse":
                    payload = json.dumps({**current, "observed_at": timestamp}, ensure_ascii=False)
                    print(f"id: {index}\nevent: progress\ndata: {payload}\n", flush=True)
                else:
                    print(f"[{timestamp}] {_text(current)}", flush=True)
                previous = current
            if once or current["status"] in TERMINAL | {"blocked"}:
                return 0
            sleep(interval)
    except (KeyboardInterrupt, BrokenPipeError):
        return 0
