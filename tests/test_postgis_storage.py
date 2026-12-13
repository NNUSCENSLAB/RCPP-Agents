"""真实数据库迁移验收。"""
import os

import pytest


@pytest.mark.skipif(not os.getenv("RCPP_POSTGIS_DSN", "").strip(), reason="需要本地 PostGIS")
def test_postgis_storage_preserves_evidence_versions():
    from uuid import uuid4
    from rcpp_core.postgis_memory import PostGISMemoryRepository

    repo = PostGISMemoryRepository()
    repo.ensure_schema()
    area = f"test_{uuid4().hex}"
    repo.upsert_rps(area, [{"rps_id": "r1", "coordinates": [118, 32]}])
    first = repo.append_scene_memory(area, "r1", {"source_image": "a.jpg"}, source_image="a.jpg")
    assessment = {"rule_version": "v1", "status": "suitable", "memory_versions": {"scene": first},
                  "rule_results": {"TF-1": {"status": "passed", "reason": "clear", "evidence": {"visible": True}}}}
    repo.append_decisions(area, [{"rps_id": "r1", "area": area, "assessment": assessment,
                                  "memory_ids": [first], "rules": ["TF-1"]}])
    second = repo.append_scene_memory(area, "r1", {"source_image": "b.jpg"})
    repo.append_scene_memory(area, "r1", {"source_image": "a.jpg"}, memory_id=first)

    assert repo.get_current_scene(area)["r1"]["_meta"]["memory_id"] == second
    evidence, = repo.get_evidence_path(area, "r1")
    assert evidence["rules"] == ["TF-1"]
    assert [m["memory_id"] for m in evidence["memories"]] == [first]
    preview = repo.read_planning_evidence(area, area, "r1", "suitability", ["TF-1"])
    assert preview["fields"]["TF-1"] == {"status": "passed", "reason": "clear"}
    trace = repo.read_planning_evidence(area, area, "r1", "scene", ["source_image"], trace=True)
    assert trace["memory_id"] == first
    assert trace["fields"][0]["sources"] == ["a.jpg"]
    assert repo.load_bound_memories(area, [{"rps_id": "r1", **assessment}], ["r1"])["r1"][
        "memory_node"]["scene_memory"]["source_image"] == "a.jpg"


def test_planning_request_keeps_recent_evidence_and_audit_history():
    from rcpp_core.context_compaction import planning_request

    result = {"rps_id": "1", "decision_id": "decision", "branch": "scene",
              "missing": [], "fields": [{"field": "note", "value": "evidence" * 100}]}
    original = [{"role": "assistant", "tool_calls": [{"id": "old"}]}, {"role": "tool", "tool_call_id": "old", "content": "original" * 100},
                {"role": "assistant", "tool_calls": [{"id": "new"}]}, {"role": "tool", "tool_call_id": "new", "content": "current"}]
    state = {"messages": original, "events": [
        {"tool": "read_planning_evidence", "call_id": call, "arguments": "{}", "result": result} for call in ("old", "new")]}
    sent, _ = planning_request(state, [], object())
    assert sent[1]["tool_call_id"] == "old" and len(sent[1]["content"]) < len(original[1]["content"])
    assert sent[-1] == original[-1]
    assert state["messages"][1]["content"] == "original" * 100


@pytest.mark.skipif(not os.getenv("RCPP_POSTGIS_DSN", "").strip(), reason="需要本地 PostGIS")
def test_comparison_rounds_isolate_parking_stall_memories():
    import psycopg
    from psycopg.rows import dict_row
    from uuid import uuid4

    from rcpp_core.postgis_memory import PostGISMemoryRepository

    area = "gulou"
    prefix = uuid4().hex
    with psycopg.connect(os.environ["RCPP_POSTGIS_DSN"], row_factory=dict_row) as connection:
        first = PostGISMemoryRepository(connection=connection, namespace=f"{prefix}-single")
        second = PostGISMemoryRepository(connection=connection, namespace=f"{prefix}-multi")
        first.ensure_schema()
        row = {"rps_id": "r1", "coordinates": [118, 32]}
        first.upsert_rps(area, [row])
        second.upsert_rps(area, [row])
        version = first.append_scene_memory(area, "r1", {"source_image": "same.jpg"})
        assert second.get_area_counts(area) == {"rps": 1, "scene": 0, "semantic": 0}
        assert second.append_scene_memory(area, "r1", {"source_image": "same.jpg"}) != version
        assessment = {"status": "suitable", "memory_versions": {"scene": version},
                      "rule_results": {"TF-1": {"status": "passed"}}}
        first.append_decisions(prefix, [{"rps_id": "r1", "area": area, "assessment": assessment,
                                        "memory_ids": [version], "rules": ["TF-1"]}])
        assert first.read_planning_evidence(area, prefix, "r1", "scene", ["source_image"])["memory_id"] == version
        assert first.load_bound_memories(area, [{"rps_id": "r1", **assessment}], ["r1"])["r1"][
            "memory_node"]["scene_memory"]["source_image"] == "same.jpg"
        connection.rollback()
