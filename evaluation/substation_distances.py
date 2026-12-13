"""用已核实的站点和道路图计算正式评价所需的车位接网距离代理。"""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import geopandas as gpd
import networkx as nx
from shapely.geometry import LineString, Point
from shapely.strtree import STRtree


ROAD_CLASSES = {
    "motorway", "trunk", "primary", "secondary", "tertiary",
    "unclassified", "residential", "service", "living_street", "road",
    "motorway_link", "trunk_link", "primary_link", "secondary_link", "tertiary_link",
}


def road_edges(roads):
    if "highway" in roads:
        roads = roads[roads["highway"].isin(ROAD_CLASSES)]
    graph = nx.Graph()
    for road in roads.geometry.explode(index_parts=False).dropna():
        vertices = [(round(x, 3), round(y, 3)) for x, y, *_ in road.coords]
        for a, b in zip(vertices, vertices[1:]):
            if a != b:
                graph.add_edge(a, b, weight=Point(a).distance(Point(b)))
    return graph


def distances(roads, candidates, stations):
    """在最近道路边上插入投影点，然后对各站执行共享的最短路径搜索。"""
    crs = roads.estimate_utm_crs()
    graph = road_edges(roads.to_crs(crs))
    edges = list(graph.edges)
    segments = [LineString(edge) for edge in edges]
    index = STRtree(segments)
    items = {("车位", row["rps_id"]): row["coordinates"] for row in candidates}
    items.update({("变电站", row["station_id"]): (float(row["longitude"]), float(row["latitude"]))
                  for row in stations})
    points = gpd.GeoSeries([Point(xy) for xy in items.values()], crs=4326).to_crs(crs)
    attachments = defaultdict(list)
    gaps = {}
    for key, point in zip(items, points):
        edge_id = int(index.nearest(point))
        segment = segments[edge_id]
        position = segment.project(point)
        attachments[edge_id].append((position, key))
        gaps[key] = segment.distance(point)

    for edge_id, along in attachments.items():
        a, b = edges[edge_id]
        graph.remove_edge(a, b)
        previous, distance = a, 0.0
        for at, point in sorted(along):
            graph.add_edge(previous, point, weight=at - distance)
            previous, distance = point, at
        graph.add_edge(previous, b, weight=segments[edge_id].length - distance)

    sources = [key for key in items if key[0] == "变电站"]
    lengths, paths = nx.multi_source_dijkstra(graph, sources, weight="weight")
    results = []
    for key in items:
        if key[0] == "车位":
            station = paths[key][0] if key in paths else None
            results.append({"rps_id": key[1], "station_id": station[1] if station else None,
                            "distance_km": lengths[key] / 1000 if station else None,
                            "stall_snap_m": gaps[key], "station_snap_m": gaps[station] if station else None})
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True, help="正式布局评价的输入快照")
    parser.add_argument("--roads", type=Path, required=True, help="包括研究区周边道路的矢量路网")
    parser.add_argument("--stations", type=Path, required=True, help="站点 CSV，采用 WGS 84 经纬度")
    parser.add_argument("--output", type=Path, required=True, help="按车位 ID 索引的公里数 JSON")
    args = parser.parse_args()
    candidates = json.loads(args.snapshot.read_text(encoding="utf-8-sig"))["evaluation_context"]["candidates"]
    with args.stations.open(encoding="utf-8-sig", newline="") as file:
        stations = list(csv.DictReader(file))
    rows = distances(gpd.read_file(args.roads), candidates, stations)
    with args.output.with_suffix(".csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    missing = sum(row["distance_km"] is None for row in rows)
    if missing:
        raise ValueError(f"{missing} 个车位在路网中无法到达任何变电站，详见路由诊断表")
    values = {row["rps_id"]: row["distance_km"] for row in rows}
    args.output.write_text(json.dumps(values, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{len(values)} 个车位得到路网距离，站点数 {len(stations)}")


if __name__ == "__main__":
    main()
