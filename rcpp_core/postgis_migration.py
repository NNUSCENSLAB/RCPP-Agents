"""一次性导入现有 Neo4j 记录，保持原始 ID 与证据关系。"""
from rcpp_core.graph_memory_repository import GraphMemoryRepository, _canonical
from rcpp_core.postgis_memory import PostGISMemoryRepository


def migrate_archive(area, archive):
    from pathlib import Path
    from tempfile import TemporaryDirectory
    from rcpp_core.memory_migration import apply_migration, prepare_migration

    with TemporaryDirectory() as directory:
        no_raw_scene = Path(directory) / "scene.json"
        no_raw_scene.write_text("[]", encoding="utf-8")
        plan = prepare_migration(area, no_raw_scene, archive)
    with PostGISMemoryRepository()._connection() as conn:
        return apply_migration(plan, PostGISMemoryRepository(connection=conn))["graph_counts"]


def migrate_memory(area):
    area = area.lower()
    source, target = GraphMemoryRepository(), PostGISMemoryRepository()
    target.ensure_schema()
    with source._session() as graph, target._connection() as db, db.cursor() as cursor:
        counts = {}

        def transfer(name, query, statement, unpack):
            rows = [unpack(row) for row in graph.run(query, area=area)]
            cursor.executemany(statement, rows)
            counts[name] = len(rows)

        transfer("rps", """
            MATCH (r:RPS {area_slug:$area}) RETURN r.rps_id AS id,r.longitude AS lon,r.latitude AS lat,
                r.street_name AS street,r.source_images AS images
            """, "INSERT INTO rcpp_memory.rps VALUES (%s,%s,%s,%s,%s,%s) ON CONFLICT DO NOTHING",
            lambda r: (area, r["id"], r["lon"], r["lat"], r["street"], r["images"]))
        transfer("memory", """
            MATCH (r:RPS {area_slug:$area})-[:HAS_SCENE_MEMORY|HAS_SEMANTIC_MEMORY]->(m)
            OPTIONAL MATCH (m)-[:SUPERSEDES]->(old)
            OPTIONAL MATCH (m)-[:DERIVED_FROM]->(s:SourceImage)
            RETURN r.rps_id AS id, properties(m) AS props,
                CASE WHEN m:SceneMemory THEN 'scene' ELSE 'semantic' END AS kind,
                collect(DISTINCT old.memory_id) AS previous,collect(DISTINCT s.path) AS sources
            """, "INSERT INTO rcpp_memory.memory VALUES (%s,%s,%s,%s,%s::jsonb,%s,%s,%s) ON CONFLICT DO NOTHING",
            lambda r: (r["props"]["memory_id"], area, r["id"], r["kind"], _canonical(r["props"]),
                       bool(r["props"].get("is_current")), r["previous"], r["sources"]))
        transfer("fact", """
            MATCH (:RPS {area_slug:$area})-[:HAS_SCENE_MEMORY|HAS_SEMANTIC_MEMORY]->(m)-[:CONTAINS_FACT]->(f)
            RETURN m.memory_id AS mid,properties(f) AS props
            """, "INSERT INTO rcpp_memory.fact VALUES (%s,%s,%s::jsonb) ON CONFLICT DO NOTHING",
            lambda r: (r["props"]["fact_id"], r["mid"], _canonical(r["props"])))
        transfer("decision", """
            MATCH (r:RPS {area_slug:$area})<-[:ABOUT]-(d:Decision)-[:PRODUCED_IN]->(run:PlanningRun)
            OPTIONAL MATCH (d)-[:APPLIES_RULE]->(rule)
            RETURN r.rps_id AS id,run.run_id AS run,properties(d) AS props,collect(DISTINCT rule.name) AS rules
            """, "INSERT INTO rcpp_memory.decision VALUES (%s,%s,%s,%s,%s::jsonb,%s) ON CONFLICT DO NOTHING",
            lambda r: (r["props"]["decision_id"], area, r["id"], r["run"], _canonical(r["props"]), r["rules"]))
        transfer("decision_fact", """
            MATCH (:RPS {area_slug:$area})<-[:ABOUT]-(d:Decision)-[:SUPPORTED_BY]->(f)
            RETURN d.decision_id AS did,f.fact_id AS fid
            """, "INSERT INTO rcpp_memory.decision_fact VALUES (%s,%s) ON CONFLICT DO NOTHING",
            lambda r: (r["did"], r["fid"]))
    return counts


def main():
    import argparse
    import json
    from pathlib import Path
    from rcpp_core.postgis_spatial import import_district, import_spatialite, register_sites

    parser = argparse.ArgumentParser(description="将研究区空间数据与 Neo4j 长期记忆导入 PostGIS")
    parser.add_argument("area")
    parser.add_argument("--district", type=Path, required=True)
    parser.add_argument("--spatialite", type=Path)
    parser.add_argument("--archive-json", type=Path, help="把旧编号 JSON 单独导入历史研究区")
    parser.add_argument("--archive-area", help="历史数据使用的独立研究区标识")
    args = parser.parse_args()
    same_area = bool(args.archive_area and args.archive_area.casefold() == args.area.casefold())
    if bool(args.archive_json) != bool(args.archive_area) or same_area:
        parser.error("历史 JSON 必须指定不同于当前研究区的 --archive-area")
    if args.spatialite:
        spatial = import_spatialite(args.area, args.spatialite, args.district)
    else:
        spatial = import_district(args.area, args.district)
    memory = migrate_memory(args.area)
    sites = register_sites(args.area, PostGISMemoryRepository()) if not args.spatialite else None
    result = {"spatial": spatial, "memory": memory, "registered_sites": sites}
    if args.archive_json:
        result["archive"] = migrate_archive(args.archive_area, args.archive_json)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
