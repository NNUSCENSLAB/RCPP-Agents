"""PostgreSQL 中的车位、长期记忆版本及评价证据。"""
from __future__ import annotations

import json
from contextlib import nullcontext

from rcpp_core.graph_memory_repository import GraphMemoryRepository, _canonical, _now, normalize_scene, stable_id
from rcpp_core.graph_memory_repository import assessment_fields, decision_record_id
from rcpp_core.graph_memory_repository import quality_score, validate_scene_memory, validate_semantic_memory
from rcpp_core.postgis_spatial import connection_dsn


def memory_repository(*, namespace=""):
    if connection_dsn():
        return PostGISMemoryRepository(namespace=namespace)
    if namespace:
        raise ValueError("独立实验记忆需使用 PostGIS")
    return GraphMemoryRepository()


class PostGISMemoryRepository(GraphMemoryRepository):
    def __init__(self, *, connection=None, namespace=""):
        self._bound_connection = connection
        self.namespace = namespace

    def _area(self, area):
        return f"{self.namespace}:{area.lower()}" if self.namespace else area.lower()

    def _connection(self):
        import psycopg
        from psycopg.rows import dict_row

        if self._bound_connection is not None:
            return nullcontext(self._bound_connection)
        dsn = connection_dsn()
        if not dsn:
            raise ValueError("使用 PostGIS 前须配置 RCPP_POSTGIS_DSN 或 RCPP_POSTGIS_DSN_FILE")
        return psycopg.connect(dsn, row_factory=dict_row)

    def ensure_schema(self):
        with self._connection() as conn:
            conn.execute("""
                CREATE SCHEMA IF NOT EXISTS rcpp_memory;
                CREATE TABLE IF NOT EXISTS rcpp_memory.rps (
                    area text, rps_id text, longitude double precision, latitude double precision,
                    street_name text, source_images text[], PRIMARY KEY (area, rps_id));
                CREATE TABLE IF NOT EXISTS rcpp_memory.memory (
                    memory_id text PRIMARY KEY, area text NOT NULL, rps_id text NOT NULL, kind text NOT NULL,
                    props jsonb NOT NULL, is_current boolean NOT NULL, supersedes text[] NOT NULL,
                    sources text[] NOT NULL, FOREIGN KEY (area,rps_id) REFERENCES rcpp_memory.rps);
                CREATE INDEX IF NOT EXISTS memory_car ON rcpp_memory.memory (area,rps_id,kind,is_current);
                CREATE TABLE IF NOT EXISTS rcpp_memory.fact (
                    fact_id text PRIMARY KEY, memory_id text NOT NULL REFERENCES rcpp_memory.memory, props jsonb NOT NULL);
                CREATE INDEX IF NOT EXISTS fact_version ON rcpp_memory.fact (memory_id);
                CREATE TABLE IF NOT EXISTS rcpp_memory.decision (
                    decision_id text PRIMARY KEY, area text NOT NULL, rps_id text NOT NULL, run_id text NOT NULL,
                    props jsonb NOT NULL, rules text[] NOT NULL, FOREIGN KEY (area,rps_id) REFERENCES rcpp_memory.rps);
                CREATE INDEX IF NOT EXISTS decision_site ON rcpp_memory.decision (run_id,rps_id);
                CREATE TABLE IF NOT EXISTS rcpp_memory.decision_fact (
                    decision_id text REFERENCES rcpp_memory.decision, fact_id text REFERENCES rcpp_memory.fact,
                    PRIMARY KEY (decision_id,fact_id));
            """)

    def upsert_rps(self, area, records):
        rows = []
        for item in records:
            coordinates = [*(item.get("coordinates") or []), None, None]
            rows.append((self._area(area), str(item["rps_id"]), *coordinates[:2], str(item.get("street_name") or ""),
                         list(map(str, item.get("source_images") or []))))
        with self._connection() as conn, conn.cursor() as cursor:
            cursor.executemany("""INSERT INTO rcpp_memory.rps VALUES (%s,%s,%s,%s,%s,%s)
                ON CONFLICT (area,rps_id) DO UPDATE SET longitude=excluded.longitude,latitude=excluded.latitude,
                street_name=excluded.street_name,source_images=excluded.source_images""", rows)

    def _append_memory(self, kind, area, rps_id, memory, metadata):
        area, rps_id = self._area(area), str(rps_id)
        payload = normalize_scene(memory) if kind == "scene" else dict(memory)
        errors = validate_scene_memory(payload) if kind == "scene" else validate_semantic_memory(payload)
        requested = str(metadata.get("status") or "active")
        status = "conflicted" if requested == "conflicted" else "partial" if errors else requested
        generated = str(metadata.get("generated_at") or _now())
        mid = str(metadata.get("memory_id") or stable_id(kind, area, rps_id, payload, generated))
        sources = list(map(str, metadata.get("source_images") or
                           ([metadata["source_image"]] if metadata.get("source_image") else [])))
        quality_input = {**payload, **{k: metadata[k] for k in ("evidence_source",) if metadata.get(k)}}
        if sources:
            quality_input["source_image"] = True
        props = dict(memory_id=mid, area_slug=area, rps_id=rps_id, payload_json=_canonical(payload), status=status,
                     created_at=_now(), generated_at=generated, expires_at=str(metadata.get("expires_at") or ""),
                     base_model=str(metadata.get("base_model") or "legacy"),
                     adapter_version=str(metadata.get("adapter_version") or "legacy"),
                     schema_version=str(metadata.get("schema_version") or "2.0"),
                     evidence_source=str(metadata.get("evidence_source") or "migration"),
                     quality_score=float(metadata.get("quality_score", quality_score(kind, errors, quality_input))))
        with self._connection() as conn:
            conn.execute("INSERT INTO rcpp_memory.rps (area,rps_id) VALUES (%s,%s) ON CONFLICT DO NOTHING",
                         (area, rps_id))
            conn.execute("SELECT 1 FROM rcpp_memory.rps WHERE area=%s AND rps_id=%s FOR UPDATE", (area, rps_id))
            old = conn.execute("SELECT area,rps_id,kind,props FROM rcpp_memory.memory WHERE memory_id=%s", (mid,)).fetchone()
            if old:
                if (old["area"], old["rps_id"], old["kind"], old["props"]["payload_json"]) != (
                        area, rps_id, kind, props["payload_json"]):
                    raise ValueError("memory_id already exists with a different payload or RPS identity")
                return mid
            previous = conn.execute("""UPDATE rcpp_memory.memory SET is_current=false,
                props=props || '{"status":"superseded"}'::jsonb
                WHERE area=%s AND rps_id=%s AND kind=%s AND is_current RETURNING memory_id""",
                (area, rps_id, kind)).fetchall()
            conn.execute("INSERT INTO rcpp_memory.memory VALUES (%s,%s,%s,%s,%s::jsonb,true,%s,%s)",
                         (mid, area, rps_id, kind, _canonical(props),
                          [row["memory_id"] for row in previous], sources if kind == "scene" else []))
            with conn.cursor() as cursor:
                cursor.executemany("INSERT INTO rcpp_memory.fact VALUES (%s,%s,%s::jsonb)",
                                   [(fact["fact_id"], mid, _canonical(fact))
                                    for fact in self._facts(kind, mid, payload, metadata)])
        return mid

    def list_rps(self, area):
        with self._connection() as conn:
            return conn.execute("""SELECT rps_id,longitude,latitude,street_name,source_images
                FROM rcpp_memory.rps WHERE area=%s ORDER BY rps_id""", (self._area(area),)).fetchall()

    def _get_current(self, kind, area, rps_ids):
        with self._connection() as conn:
            rows = conn.execute("""SELECT rps_id,props FROM rcpp_memory.memory
                WHERE area=%s AND kind=%s AND is_current AND (%s OR rps_id=ANY(%s)) ORDER BY memory_id""",
                (self._area(area), kind, not rps_ids, list(map(str, rps_ids or [])))).fetchall()
        output = {}
        for row in rows:
            key, props = row["rps_id"], row["props"]
            if key in output:
                meta = output[key]["_meta"]
                meta["status"] = "conflicted"
                meta["conflicting_current_count"] = meta.get("conflicting_current_count", 1) + 1
                continue
            output[key] = {**json.loads(props["payload_json"]), "_meta": {
                **{k: props.get(k) for k in ("memory_id", "status", "base_model", "adapter_version",
                    "schema_version", "generated_at", "expires_at", "quality_score", "evidence_source")},
                "is_current": True}}
        return output

    def get_memory_history(self, area, rps_id, kind):
        with self._connection() as conn:
            return conn.execute("""SELECT props || jsonb_build_object('is_current',is_current) AS memory,supersedes
                FROM rcpp_memory.memory WHERE area=%s AND rps_id=%s AND kind=%s
                ORDER BY props->>'generated_at' DESC""", (self._area(area), rps_id, kind)).fetchall()

    def append_decisions(self, run_id, decisions):
        with self._connection() as conn:
            for d in decisions:
                rid, area = str(d["rps_id"]), self._area(str(d["area"]))
                assessment = d.get("assessment")
                did = decision_record_id(run_id, d)
                props = dict(decision_id=did, outcome=str(d.get("outcome") or ""),
                             reason=str(d.get("reason") or ""), created_at=_now())
                if assessment is not None:
                    props["assessment_json"] = _canonical(assessment)
                changed = conn.execute("""INSERT INTO rcpp_memory.decision
                    SELECT %s,area,rps_id,%s,%s::jsonb,%s FROM rcpp_memory.rps WHERE area=%s AND rps_id=%s
                    ON CONFLICT (decision_id) DO NOTHING RETURNING decision_id""",
                    (did, run_id, _canonical(props), list(map(str, d.get("rules") or [])), area, rid)).fetchone()
                if not changed:
                    if assessment is not None and conn.execute("""SELECT 1 FROM rcpp_memory.decision
                            WHERE decision_id=%s AND area=%s AND rps_id=%s AND run_id=%s""",
                            (did, area, rid, run_id)).fetchone() is None:
                        raise ValueError("适宜性评价关联的车位不存在")
                    continue
                facts, versions = list(d.get("fact_ids") or []), list(d.get("memory_ids") or [])
                conn.execute("""INSERT INTO rcpp_memory.decision_fact
                    SELECT %s,f.fact_id FROM rcpp_memory.fact f JOIN rcpp_memory.memory m USING (memory_id)
                    WHERE m.area=%s AND m.rps_id=%s AND
                      (f.fact_id=ANY(%s) OR (%s AND (m.memory_id=ANY(%s) OR
                        (%s AND m.is_current AND m.kind=ANY(%s))))) ON CONFLICT DO NOTHING""",
                    (did, area, rid, facts, not facts, versions, not versions and assessment is None,
                     list(d.get("fact_kinds", ["scene", "semantic"]))))

    def get_evidence_path(self, run_id, rps_id):
        with self._connection() as conn:
            decisions = conn.execute("""SELECT decision_id,props AS decision,area,rules
                FROM rcpp_memory.decision WHERE run_id=%s AND rps_id=%s""", (run_id, rps_id)).fetchall()
            for row in decisions:
                facts = conn.execute("""SELECT f.props AS fact,m.memory_id,
                    m.props || jsonb_build_object('is_current',m.is_current) AS memory,m.sources
                    FROM rcpp_memory.decision_fact df JOIN rcpp_memory.fact f USING (fact_id)
                    JOIN rcpp_memory.memory m USING (memory_id) WHERE df.decision_id=%s ORDER BY f.fact_id""",
                    (row.pop("decision_id"),)).fetchall()
                row["facts"] = [f["fact"] for f in facts]
                row["memories"] = list({f["memory_id"]: f["memory"] for f in facts}.values())
                row["sources"] = [{"source_id": path, "path": path}
                                  for path in sorted({p for f in facts for p in f["sources"]})]
        return decisions

    def get_area_counts(self, area):
        with self._connection() as conn:
            return conn.execute("""SELECT
                (SELECT count(*) FROM rcpp_memory.rps WHERE area=%s) AS rps,
                count(*) FILTER (WHERE kind='scene') AS scene,
                count(*) FILTER (WHERE kind='semantic') AS semantic
                FROM rcpp_memory.memory WHERE area=%s AND is_current""", (self._area(area), self._area(area))).fetchone()

    def read_planning_evidence(self, area, run_id, rps_id, branch, fields, *, trace=False, decision_id=None):
        area = self._area(area)
        """从已绑定的评价版本按字段读取，证据追溯只展开命中的事实。"""
        with self._connection() as conn:
            row = conn.execute("""SELECT decision_id,props->>'assessment_json' AS assessment
                FROM rcpp_memory.decision WHERE area=%s AND run_id=%s AND rps_id=%s
                AND props ? 'assessment_json' AND (%s::text IS NULL OR decision_id=%s)
                ORDER BY decision_id LIMIT 2""", (area, run_id, rps_id, decision_id, decision_id)).fetchall()
            if len(row) != 1:
                return {"rps_id": rps_id, "status": "missing" if not row else "ambiguous",
                        "decision_ids": [d["decision_id"] for d in row]}
            assessment = json.loads(row[0]["assessment"])
            reference = {"rps_id": rps_id, "decision_id": row[0]["decision_id"], "branch": branch,
                         "rule_version": assessment.get("rule_version")}
            if branch == "suitability":
                return {**reference, **assessment_fields(assessment, fields, trace)}
            version = assessment.get("memory_versions", {}).get(branch)
            rows = conn.execute("""SELECT f.props->>'field' AS field,f.props->'value_json' AS value,
                f.props->>'unit' AS unit, f.props->>'evidence_source' AS source, f.fact_id,
                CASE WHEN %s THEN f.props->>'raw_text' END AS raw_text,
                CASE WHEN %s THEN m.sources END AS sources
                FROM rcpp_memory.memory m JOIN rcpp_memory.fact f USING (memory_id)
                WHERE m.area=%s AND m.rps_id=%s AND m.kind=%s AND m.memory_id=%s
                AND f.props->>'field'=ANY(%s) ORDER BY field""",
                (trace, trace, area, rps_id, branch, version, fields)).fetchall()
        for fact in rows:
            fact["value"] = json.loads(fact.pop("value"))
            if not trace:
                del fact["raw_text"], fact["sources"]
        found = {f["field"] for f in rows}
        return {**reference, "memory_id": version, "fields": rows, "missing": [k for k in fields if k not in found]}

    def load_bound_memories(self, area, evaluations, candidate_ids):
        selected = set(candidate_ids)
        bound = {str(row["rps_id"]): row.get("memory_versions", {}) for row in evaluations
                 if str(row["rps_id"]) in selected}
        expected = {(rid, kind, mid) for rid, versions in bound.items() for kind, mid in versions.items()}
        with self._connection() as conn:
            rows = conn.execute("""SELECT rps_id,kind,memory_id,props->>'payload_json' AS payload
                FROM rcpp_memory.memory WHERE area=%s AND memory_id=ANY(%s)""",
                (self._area(area), list({mid for _, _, mid in expected}))).fetchall()
        result = {rid: {"memory_node": {}} for rid in selected}
        for row in rows:
            key = (row["rps_id"], row["kind"], row["memory_id"])
            if key in expected:
                expected.remove(key)
                result[key[0]]["memory_node"][f"{key[1]}_memory"] = json.loads(row["payload"])
        if expected or selected != bound.keys():
            raise ValueError("规划候选缺少本轮评价绑定的记忆版本")
        return result

    def delete_legacy_aggregate(self, area):
        return 0
