"""保存通过独立验证的规划策略，供新任务绑定。"""

from contextlib import closing
import json
from pathlib import Path
import sqlite3
from dataclasses import replace

from rcpp_core.planning_search import PlanningPolicy


POLICY_ENV = "RCPP_VALIDATED_PLANNING_POLICY"


def _current(connection):
    row = connection.execute("SELECT payload FROM active_policy WHERE id = 1").fetchone()
    return json.loads(row[0]) if row else None


def read_release(path):
    path = Path(path).resolve()
    if not path.exists():
        return None
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as connection:
        table = connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'active_policy'").fetchone()
        release = _current(connection) if table else None
    if release:
        PlanningPolicy.from_dict(release["policy"])
    return release


def publish_release(path, selections, *, experiment, starting_release):
    """只发布在验证任务上被采纳的模型策略。"""
    if not selections:
        return None
    path = Path(path)
    if any("scenario_validation" in item for _, item in selections):
        choices = {}
        for seed, selected in selections:
            for scenario, outcome in selected["scenario_validation"].items():
                rank = (outcome["reason"] == "quality", outcome["score"], -outcome["input_tokens"])
                if scenario not in choices or rank > choices[scenario][0]:
                    choices[scenario] = (rank, seed, selected["policy"]["scenarios"][scenario], outcome)
        if not choices:
            return None
        previous = PlanningPolicy.from_dict(starting_release["policy"]) if starting_release else None
        base = previous if previous and previous.scenarios is not None else PlanningPolicy(scenarios={})
        versions = {name: f"s{row[1]}-{row[3]['candidate']}" for name, row in choices.items()}
        label = Path(experiment).resolve().name
        revision = (starting_release or {}).get("revision", 0) + 1
        policy = replace(base, version=f"{label}-v{revision}", parent_version=base.version,
                         scenarios={**base.scenarios, **{name: row[2] for name, row in choices.items()}})
        release = {"policy": policy.to_dict(), "revision": revision, "scenario_validation": {
            **(starting_release or {}).get("scenario_validation", {}),
            **{name: {**row[3], "seed": row[1], "version": versions[name],
                       "source_experiment": str(Path(experiment).resolve())} for name, row in choices.items()}},
            "source_experiment": str(Path(experiment).resolve()), "score_version": "p0-quality-v1"}
    else:
        seed, selected = max(selections, key=lambda item: item[1]["validation_score"])
        release = {"policy": selected["policy"], "validation_score": selected["validation_score"],
                   "seed": seed, "source_experiment": str(Path(experiment).resolve())}
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute("BEGIN IMMEDIATE")
        connection.execute("CREATE TABLE IF NOT EXISTS active_policy (id INTEGER PRIMARY KEY, payload TEXT NOT NULL)")
        previous = _current(connection)
        if previous == release:
            return release
        if previous != starting_release:
            return None
        connection.execute("INSERT OR REPLACE INTO active_policy (id, payload) VALUES (1, ?)",
                           (json.dumps(release, ensure_ascii=False),))
    return release
