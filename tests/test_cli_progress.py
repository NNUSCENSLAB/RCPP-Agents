"""核验只读进度订阅、批次跟随和 SSE 输出。"""
import json

from configs.data_config import REL_CHECKPOINT_DB
from rcpp_cli.app import main
from rcpp_cli import progress
from rcpp_core.run_store import RunStore


def _save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def test_progress_reads_active_batch_without_changing_run(tmp_path, monkeypatch, capsys):
    batch = tmp_path / "batch"
    run_id = "second"
    run = batch / "formal-results" / run_id
    workspace = run / "workspace"
    manifest = run / "manifest.json"
    _save(manifest, {"status": "running", "instruction": {
        "area": "gulou", "architecture": "rcpp-agents", "comparison_pair_id": "hanjiang-complex-01",
        "comparison_raw_candidates": [{}, {}], "workspace_dir": str(workspace),
        "planning_experience_version": "verified-v1"}})
    _save(batch / "batch-status.json", {"state": "running", "total": 3,
        "active": {"architecture": "rcpp-agents", "run_id": run_id},
        "ended": [{"architecture": "single-agent", "status": "passed"},
                  {"architecture": "rcpp-agents", "status": "passed", "role_feedback": False}]})
    with RunStore(workspace / REL_CHECKPOINT_DB) as store:
        store.bind("workflow", run_id, {})
        store.save("workflow", run_id, {"next_step": "EnvironmentPerception",
                                        "state": {"scenario": "equity_oriented"}})
    inputs = run / "inputs" / "gulou"
    _save(inputs / "scene_refresh_input.json", [{}])
    _save(inputs / "perception-shards-current" / "0.output.json", [{}])
    monkeypatch.setattr(progress, "_perception_counts",
                        lambda area, namespace: ({"rps": 2, "scene": 1, "semantic": 0}, None))
    before = manifest.read_bytes()

    assert main(["plan", "watch", "--batch-dir", str(batch), "--format", "sse", "--once"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[:2] == ["id: 1", "event: progress"]
    payload = json.loads(lines[2].removeprefix("data: "))
    assert payload["run_id"] == run_id and payload["agent"] == "EnvironmentPerception"
    assert payload["scenario"] is None and payload["experience_version"] == "verified-v1"
    assert payload["perception"] == {"candidate_total": 2, "scene": 1, "semantic": 0,
                                     "layer": "scene", "wave_results": 1}
    assert payload["batch"] == {"ended": 2, "total": 3, "primary": {"single-agent": 1, "rcpp-agents": 0}}
    assert manifest.read_bytes() == before

    assert main(["plan", "watch", "--batch-dir", str(batch), "--once"]) == 0
    line = capsys.readouterr().out
    assert "南京市鼓楼区全区规划" in line and "汉江路复杂案例" in line and "场景已入库 1/2" in line


def test_blocked_batch_keeps_failed_run_progress(tmp_path, monkeypatch, capsys):
    run_id = "first"
    run = tmp_path / "formal-results" / run_id
    _save(run / "manifest.json", {"status": "failed", "instruction": {"area": "gulou"}})
    _save(tmp_path / "batch-status.json", {
        "state": "blocked", "total": 2, "active": {"run_number": 1},
        "ended": [{"run_number": 1, "run_id": run_id, "architecture": "single-agent", "status": "failed"}],
    })
    monkeypatch.setattr(progress, "_checkpoint", lambda *_: {"screened": 25, "suitable": 0})
    monkeypatch.setattr(progress, "_perception_counts", lambda *_: ({}, None))

    assert main(["plan", "watch", "--batch-dir", str(tmp_path)]) == 0
    line = capsys.readouterr().out
    assert "批次阻塞" in line and "已筛查 25，适宜 0" in line
    assert "批次已结束 1/2" in line and "主对照已完成 单 Agent 0，RCPP-Agents 0" in line


def test_watch_emits_only_changes_until_batch_finishes(tmp_path, monkeypatch, capsys):
    first = {"status": "running", "run_id": "first"}
    second = {"status": "running", "run_id": "second"}
    samples = iter([first, first, second, {"status": "completed", "run_id": None}])
    monkeypatch.setattr(progress, "snapshot", lambda *args: next(samples))
    monkeypatch.setattr(progress, "sleep", lambda _: None)
    assert progress.watch(tmp_path, None, tmp_path, 2, "sse", False) == 0
    rows = [json.loads(line.removeprefix("data: ")) for line in capsys.readouterr().out.splitlines()
            if line.startswith("data: ")]
    assert [row["run_id"] for row in rows] == ["first", "second", None]
    assert rows[-1]["status"] == "completed"
