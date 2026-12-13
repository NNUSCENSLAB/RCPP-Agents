"""按鼓楼行政范围冻结通勤活动权重和可追溯的路侧补能估算。"""
from collections import Counter
from math import isfinite


def freeze_activity(regions, flows, boundary, candidates, endpoint_shares=None):
    """保留原始分区 ID，并记录边界、区内覆盖和共同车位范围。"""
    import geopandas as gpd

    metric_crs = boundary.estimate_utm_crs()
    source_district = boundary.geometry.union_all()
    district = boundary.to_crs(metric_crs).geometry.union_all()
    source = regions.to_crs(metric_crs).set_index(regions.locations.astype(str))
    if not source.index.is_unique or district.is_empty:
        raise ValueError("行政边界须有效，OD 分区 ID 须唯一")
    clipped = source.geometry.intersection(district)
    clipped = clipped[clipped.area > 0]
    fractions = (clipped.area / source.geometry.area).dropna().to_dict()
    # 用原坐标基准判定完全包含，避免投影后线段近似造成虚假的跨界细缝。
    inside_whole = regions.to_crs(boundary.crs).geometry.covered_by(source_district)
    for zone in regions.loc[inside_whole, "locations"].astype(str):
        clipped.loc[zone] = source.geometry.loc[zone]
        fractions[zone] = 1.0
    supplied = endpoint_shares or {}
    area_proxy = sorted(zone for zone, share in fractions.items() if share < 1 - 1e-8 and zone not in supplied)
    shares = {zone: {end: float(supplied[zone][end]) if zone in supplied else min(1.0, fraction)
                     for end in ("home", "work")} for zone, fraction in fractions.items()}
    if any(not 0 <= value <= 1 for pair in shares.values() for value in pair.values()):
        raise ValueError("行政区内端点份额须介于 0 和 1")
    ids = [str(candidate["rps_id"]) for candidate in candidates]
    if len(ids) != len(set(ids)):
        raise ValueError("冻结车位 ID 须唯一")
    points = gpd.GeoDataFrame({"rps_id": ids}, crs=4326, geometry=gpd.points_from_xy(
        [row["coordinates"][0] for row in candidates], [row["coordinates"][1] for row in candidates])).to_crs(metric_crs)
    inside = points[points.geometry.intersects(district)]
    zone_frame = gpd.GeoDataFrame({"zone_id": clipped.index}, geometry=list(clipped), crs=metric_crs)
    assignments = gpd.sjoin(inside, zone_frame, predicate="intersects").sort_values(["rps_id", "zone_id"])
    candidate_zones = assignments.drop_duplicates("rps_id").set_index("rps_id")["zone_id"].to_dict()
    od = od_trips(flows, source.index)
    work = Counter()
    for _, dest, flow in od:
        work[dest] += flow
    coverage = clipped.union_all().area
    centers = clipped.centroid
    return {"quality_crs": str(metric_crs), "boundary_wgs84": boundary.to_crs(4326).geometry.union_all().__geo_interface__,
            "zone_centroids_m": {zone: (point.x, point.y) for zone, point in centers.items()},
            "activity_weights": {zone: work[zone] * pair["work"] for zone, pair in shares.items()},
            "endpoint_shares": shares, "candidate_zones": candidate_zones,
            "audit": {"district_km2": district.area / 1e6, "od_covered_km2": coverage / 1e6,
                      "od_uncovered_km2": max(0, district.area - coverage) / 1e6,
                      "area_proxy_zones": area_proxy, "outside_boundary_ids": sorted(set(ids) - set(inside.rps_id)),
                      "outside_od_ids": sorted(set(inside.rps_id) - set(candidate_zones))}}


def od_trips(flows, zone_ids):
    valid = set(zone_ids)
    trips = [(str(i), str(j), float(n)) for i, j, n in
             flows[["origin_loc", "dest_loc", "flow"]].itertuples(index=False, name=None)]
    if any(i not in valid or j not in valid or not isfinite(n) or n < 0 for i, j, n in trips):
        raise ValueError("OD 流量须关联源分区，且为非负有限值")
    return trips


def estimate_energy(trips, endpoint_shares, round_trip_km, parameters):
    """按参数情景计算每个分区的 kWh／典型工作日。"""
    def parameter(name, minimum, maximum):
        row = parameters[name]
        value = float(row["value"])
        if not row.get("source") or not row.get("year") or not minimum <= value <= maximum:
            raise ValueError(f"{name} 须提供有效取值、来源和年份")
        return value

    attendance = parameter("attendance", 0, 1)
    vehicle_share = (parameter("car_driver_share", 0, 1) if "car_driver_share" in parameters else
                     parameter("car_passenger_share", 0, 1) / parameter("occupancy", 1, 100))
    ev_share = parameter("ev_share", 0, 1)
    kwh_km = parameter("kwh_per_km", 1e-9, 10)
    efficiency = parameter("charging_efficiency", 1e-9, 1) if "charging_efficiency" in parameters else 1
    home = parameter("curb_home_share", 0, 1)
    work = parameter("curb_work_share", 0, 1)
    if home + work > 1:
        raise ValueError("住宅端和工作端路侧补能份额合计不得超过 1")
    demand = dict.fromkeys(endpoint_shares, 0.0)
    for origin, dest, flow in trips:
        home_fraction = home * endpoint_shares.get(origin, {}).get("home", 0)
        work_fraction = work * endpoint_shares.get(dest, {}).get("work", 0)
        if flow == 0 or home_fraction + work_fraction == 0:
            continue
        distance = round_trip_km.get((origin, dest))
        if distance is None or not isfinite(distance) or distance < 0:
            raise ValueError(f"OD 对缺少有效的往返路网距离：{origin}/{dest}")
        energy = flow * attendance * vehicle_share * ev_share * distance * kwh_km / efficiency
        if home_fraction:
            demand[origin] += energy * home_fraction
        if work_fraction:
            demand[dest] += energy * work_fraction
    return demand


def capacity_matched_energy(demand, candidate_ids, reachable_zones, capacity):
    """在可达的车位和分区间最大化匹配电量。"""
    import networkx as nx

    graph = nx.DiGraph()
    source, sink = ("source",), ("sink",)
    graph.add_nodes_from((source, sink))
    graph.add_edges_from((("zone", zone), sink, {"capacity": amount}) for zone, amount in demand.items())
    # 服务范围相同的车位可合并为一个供给节点，保留总容量。
    groups = Counter(tuple(reachable_zones[rid]) for rid in candidate_ids)
    for index, (zones, count) in enumerate(groups.items()):
        node = ("supply", index)
        available = count * capacity
        graph.add_edge(source, node, capacity=available)
        graph.add_edges_from((node, ("zone", zone), {"capacity": available}) for zone in zones if demand[zone] > 0)
    flow = nx.maximum_flow(graph, source, sink, flow_func=nx.algorithms.flow.preflow_push)[1]
    return {zone: flow[("zone", zone)][sink] for zone in demand}
