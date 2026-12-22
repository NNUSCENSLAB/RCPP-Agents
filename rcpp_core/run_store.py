"""单机运行状态与业务阶段调度。"""
from __future__ import annotations
from rcpp_core.runtime_events import emit, stage_result

from copy import deepcopy
from dataclasses import dataclass
import json
from pathlib import Path
import sqlite3
from typing import Any, Callable, Mapping


def json_value(value):
    return json.loads(json.dumps(value, ensure_ascii=False, allow_nan=False))


class RunStore:
    """SQLite 原子保存阶段、Agent 会话与冻结的运行定义。"""

    def __init__(self, path: str | Path = ":memory:"):
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(str(path))
        with self.connection:
            self.connection.execute("""CREATE TABLE IF NOT EXISTS runtime_state (
                namespace TEXT NOT NULL, run_id TEXT NOT NULL, definition TEXT NOT NULL,
                payload TEXT NOT NULL, PRIMARY KEY(namespace, run_id))""")

    def bind(self, namespace: str, run_id: str, definition: Mapping):
        definition = json_value(definition)
        row = self.connection.execute(
            "SELECT definition FROM runtime_state WHERE namespace=? AND run_id=?", (namespace, run_id)).fetchone()
        if row and json.loads(row[0]) != definition:
            raise ValueError("续跑配置与冻结的原任务不一致")
        if row is None:
            with self.connection:
                self.connection.execute("INSERT INTO runtime_state VALUES (?,?,?,?)",
                                        (namespace, run_id, json.dumps(definition), "{}"))

    def load(self, namespace: str, run_id: str) -> dict:
        row = self.connection.execute("SELECT payload FROM runtime_state WHERE namespace=? AND run_id=?",
                                      (namespace, run_id)).fetchone()
        return json.loads(row[0]) if row else {}

    def save(self, namespace: str, run_id: str, payload: Mapping):
        text = json.dumps(payload, ensure_ascii=False, allow_nan=False)
        with self.connection:
            changed = self.connection.execute(
                "UPDATE runtime_state SET payload=? WHERE namespace=? AND run_id=?",
                (text, namespace, run_id)).rowcount
            if not changed:
                raise ValueError("运行定义须先绑定")

    def entries(self, namespace: str, prefix: str = "") -> list[dict]:
        rows = self.connection.execute("SELECT run_id,payload FROM runtime_state WHERE namespace=? ORDER BY run_id",
                                       (namespace,)).fetchall()
        return [{"session_id": key, **json.loads(value)} for key, value in rows if key.startswith(prefix)]

    def close(self):
        self.connection.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


@dataclass(frozen=True)
class AwaitingReview:
    payload: dict


class StageCoordinator:
    """提交阶段结果后推进游标，暂停时保留人工复核请求。"""

    def __init__(self, nodes: Mapping[str, Callable], transitions: Mapping[str, Any],
                 first: str, store: RunStore, *, namespace="workflow", definition=None, reducers=None):
        self.nodes, self.transitions, self.first = dict(nodes), dict(transitions), first
        self.store, self.namespace = store, namespace
        self.definition = definition or {}
        self.reducers = reducers or {}

    def snapshot(self, run_id: str) -> dict:
        return self.store.load(self.namespace, run_id)

    def run(self, run_id: str, initial: Mapping | None = None, *, review_response=None,
            max_steps: int | None = None) -> dict:
        if max_steps is not None and max_steps < 1:
            raise ValueError("分段执行步数须为正整数")
        self.store.bind(self.namespace, run_id, {"stages": list(self.nodes), **self.definition})
        snapshot = self.snapshot(run_id)
        if not snapshot:
            if initial is None:
                raise ValueError("启动任务须提供初始状态")
            snapshot = {"state": json_value(initial), "next_step": self.first, "pending_review": None,
                        "status": "running", "events": []}
            self.store.save(self.namespace, run_id, snapshot)
        if review_response is not None and not snapshot.get("pending_review"):
            raise ValueError("当前任务没有待处理的人工复核")
        steps = 0
        while snapshot["next_step"] is not None:
            name = snapshot["next_step"]
            handler = self.nodes[name]
            if self.namespace == "workflow":
                emit("agent.started", agent=name, scenario=snapshot["state"].get("scenario"))
            if snapshot.get("pending_review"):
                if review_response is None:
                    return snapshot
                update = handler.resume(deepcopy(snapshot["state"]), review_response)
                review_response = None
            else:
                update = handler(deepcopy(snapshot["state"]))
            if isinstance(update, AwaitingReview):
                snapshot.update(pending_review=update.payload, status="awaiting_review")
                self.store.save(self.namespace, run_id, snapshot)
                return snapshot
            state = deepcopy(snapshot["state"])
            for key, value in update.items():
                state[key] = self.reducers[key](state.get(key), value) if key in self.reducers else value
            transition = self.transitions.get(name)
            next_step = transition(state) if callable(transition) else transition
            if next_step is not None and next_step not in self.nodes:
                raise ValueError(f"业务阶段未注册：{next_step}")
            event = {"stage": name, "next_step": next_step}
            if self.namespace == "workflow" and snapshot["state"].get("global_instruction", {}).get("scenarios"):
                event["scenario"] = snapshot["state"].get("scenario")
            snapshot = {"state": json_value(state), "next_step": next_step, "pending_review": None,
                        "status": "completed" if next_step is None else "running",
                        "events": snapshot["events"] + [event]}
            self.store.save(self.namespace, run_id, snapshot)
            if self.namespace == "workflow":
                stage_result(name, state)
                emit("agent.completed", agent=name)
            elif self.namespace == "planning" and name == "Review":
                row = state["trace"][-1]
                emit("candidate.evaluated", **{k: row.get(k) for k in
                     ("attempt", "operator", "accepted", "evaluations", "utility", "best_utility", "delta", "review")},
                     stage_deltas=(row.get("feedback") or {}).get("stage_deltas", []),
                     experiences=row.get("used_experiences", []), invalid="error" in row)
            steps += 1
            if max_steps is not None and steps >= max_steps:
                return snapshot
        return snapshot
