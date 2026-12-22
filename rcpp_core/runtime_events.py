"""按运行目录保存供终端观察的增量事件。"""
from contextlib import contextmanager, closing
from contextvars import ContextVar
import json
import logging
import sqlite3
import time
from pathlib import Path

_active = ContextVar("current_events", default=None)


@contextmanager
def recording(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(folder / "events.sqlite", isolation_level=None)) as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("PRAGMA synchronous=NORMAL")
        db.execute("CREATE TABLE IF NOT EXISTS events(seq INTEGER PRIMARY KEY, ts REAL, name TEXT, payload TEXT)")
        token = _active.set(db)
        try:
            yield
        finally:
            _active.reset(token)


def emit(name, **data):
    db = _active.get()
    if db is None:
        return
    try:
        payload = json.dumps(data, ensure_ascii=False, default=str)
        db.execute("INSERT INTO events(ts,name,payload) VALUES(?,?,?)", (time.time(), name, payload))
    except sqlite3.Error as exc:
        logging.warning("运行事件记录暂停 %s", exc)
        _active.set(None)


def read_events(folder, after=0, limit=256):
    path = Path(folder) / "events.sqlite"
    if not path.is_file():
        return []
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=0.15)) as db:
        if not db.execute("SELECT 1 FROM sqlite_master WHERE name='events'").fetchone():
            return []
        return [(seq, ts, name, json.loads(payload)) for seq, ts, name, payload in db.execute(
            "SELECT seq,ts,name,payload FROM events WHERE seq>? ORDER BY seq LIMIT ?", (after, limit))]


def changes(before, after):
    """仅传递本次变化的车位。"""
    return [{"remove": sorted(set(old) - set(new)), "add": sorted(set(new) - set(old))}
            for old, new in zip(before, after)]


def stage_result(name, state):
    if _active.get() is None:
        return
    if name == "SuitabilityAssessment":
        emit("site.assessed", ids=[r["id"] for r in state.get("suitable_rps", [])],
             summary=state.get("suitability_summary", {}).get("outcomes", {}),
             assessments=[[r["rps_id"], r["status"], r.get("violated_rules", []), r.get("memory_versions", {})]
                          for r in state.get("suitability_evaluations", [])])
    elif name == "MultiScenarioEvaluation":
        emit("weights.scenario", scenario=state.get("scenario"), weights=state.get("scenario_mcda_weights"))
    elif name == "PhasedDecisionMaking":
        strategy = state.get("phased_strategy") or {}
        phases = strategy.get("phases") or []
        if phases:
            emit("plan.final", plan=[p["selected_rps_ids"] for p in phases],
                 weights=state.get("phase_final_weights"), scenario=state.get("scenario"))


def record_roads(path, area=None):
    if _active.get() is None or not path:
        return
    try:
        import geopandas as gpd
        if area:
            from rcpp_core.postgis_spatial import read_layer
            roads = read_layer(area, "roads", source_file=Path(path).name)
        else:
            roads = gpd.read_file(path, columns=[])
        roads = roads.to_crs(4326).explode(index_parts=False)
        lines = [[[round(x, 6), round(y, 6)] for x, y, *_ in geom.simplify(.00008).coords]
                 for geom in roads.geometry if geom is not None and geom.geom_type == "LineString"]
        emit("map.roads", lines=lines)
    except Exception as exc:
        logging.warning("路网预览不可用，显示车位点图 %s", type(exc).__name__)
