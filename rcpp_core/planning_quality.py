"""P0 四项分阶段指标及其空间输入。"""
from collections import Counter
import json
import math
from pathlib import Path


METRIC_NAMES = {
    "dcr": "Demand Coverage Rate",
    "gravity_access": "Gravity access",
    "demand_weighted_service_effectiveness": "Demand-weighted service effectiveness (kernel-based coverage)",
    "mean_substation_distance_km": "Mean substation-distance proxy",
}


def evaluate_layout(context, plan, distances_km, substation_distances_km=None, *, include_served=False):
    """按固定分区和候选顺序评价各阶段累计建成的布局。"""
    import numpy as np

    from rcpp_core.planning_metrics import served_energy_by_zone, validate_plan
    from rcpp_core.planning_demand import capacity_matched_energy

    validate_plan(context, plan)
    zones = tuple(context.zone_demand_kwh)
    demand_total = sum(context.zone_demand_kwh.values())
    weights = np.array([(context.activity_weights or context.zone_demand_kwh)[z] for z in zones])
    weight_total = float(weights.sum())
    indices = {c.rps_id: i for i, c in enumerate(context.candidates)}
    selected = []
    stages = []
    for stage, additions in enumerate(plan, start=1):
        selected.extend(additions)
        if context.capacity_kwh is not None:
            served = capacity_matched_energy(context.zone_demand_kwh, selected, context.road_access, context.capacity_kwh)
        elif demand_total:
            counts = Counter(context.candidate_index[rid].zone_id for rid in selected)
            served = served_energy_by_zone(context, counts)
        else:
            served = {}
        gravity = dict.fromkeys(zones, 0.0)
        effectiveness = 0.0
        activity_gap = weights
        substation_distance = None
        if selected:
            distances = distances_km[:, [indices[rid] for rid in selected]]
            nearest = np.partition(distances, min(19, len(selected) - 1), axis=1)[:, :20]
            gravity = dict(zip(zones, (context.parameters.piles_per_stall *
                                       np.exp(-0.08 * nearest).sum(axis=1)).tolist()))
            service_factor = np.exp(-distances.min(axis=1) / 2.5)
            effectiveness = float(weights @ service_factor)
            activity_gap = weights * (1 - service_factor)
            if substation_distances_km is not None:
                substation_distance = sum(substation_distances_km[rid] for rid in selected) / len(selected)
        stages.append({
            "stage": stage,
            "cumulative_count": len(selected),
            "normalized_service_effectiveness": effectiveness / weight_total,
            "metrics": {
                "dcr": sum(served.values()) / demand_total if demand_total else None,
                "gravity_access": gravity,
                "demand_weighted_service_effectiveness": effectiveness,
                "mean_substation_distance_km": substation_distance,
            },
        })
        if demand_total:
            stages[-1].update(matched_energy_kwh=sum(served.values()),
                              capacity_coverage_bound=min(1.0, len(selected) *
                                  (context.capacity_kwh or context.parameters.capacity) / demand_total))
        if include_served:
            stages[-1]["zone_served_kwh"] = served
            if context.activity_weights:
                stages[-1]["zone_unserved_activity"] = dict(zip(zones, activity_gap.tolist()))
    return stages


def stall_contributions(context, selected):
    """将当前累计布局的两项空间指标分摊到已部署车位，同距车位均分边界名额。"""
    import numpy as np

    if not selected or not context.quality_crs:
        return {}
    zones = tuple(context.zone_demand_kwh)
    col = {r: i for i, r in enumerate(context.candidate_index)}
    distances = context.quality_distances_km[:, [col[r] for r in selected]]
    low = distances[[zones.index(z) for z in context.low_access_zones]]
    k = min(20, len(selected))
    boundary = np.partition(low, k - 1, axis=1)[:, k - 1:k]
    inside, tied = low < boundary, low == boundary
    fraction = (k - inside.sum(axis=1)) / tied.sum(axis=1)
    shares = inside + tied * fraction[:, None]
    gravity = (shares * np.exp(-.08 * low)).mean(axis=0) * context.parameters.piles_per_stall
    weights = context.activity_weights or context.zone_demand_kwh
    nearest = distances.min(axis=1)
    winners = distances == nearest[:, None]
    by_zone = np.array([weights[z] for z in zones]) * np.exp(-nearest / 2.5)
    service = ((by_zone / winners.sum(axis=1))[:, None] * winners).sum(axis=0)
    return {rid: {"gravity_access": round(float(gravity[i]), 9),
                  "demand_weighted_service_effectiveness": round(float(service[i]), 9)}
            for i, rid in enumerate(selected)}


def read_od_regions(od_regions):
    import fiona
    import geopandas as gpd

    with fiona.open(od_regions) as source:
        return gpd.GeoDataFrame.from_features(source, crs=source.crs_wkt)


def zone_centroids(zones, required):
    """在共享米制投影下确定 OD 分区质心。"""
    zones = zones.set_index(zones["locations"].astype(str))
    if zones.index.has_duplicates or not set(required).issubset(zones.index):
        raise ValueError("OD 几何须为全部评价分区提供唯一 locations 标识")
    zones = zones.loc[list(required)]
    metric_crs = zones.estimate_utm_crs()
    centers = zones.to_crs(metric_crs).geometry.centroid
    return metric_crs.to_string(), dict(zip(centers.index, zip(centers.x, centers.y)))


def distances_from_centroids(context, metric_crs, centers):
    import geopandas as gpd
    import numpy as np
    from scipy.spatial.distance import cdist

    points = gpd.GeoSeries(
        gpd.points_from_xy(
            [c.coordinates[0] for c in context.candidates],
            [c.coordinates[1] for c in context.candidates],
        ),
        crs="EPSG:4326",
    ).to_crs(metric_crs)
    coordinates = np.asarray([centers[z] for z in context.zone_demand_kwh], dtype=float)
    distances = cdist(coordinates, np.column_stack((points.x, points.y))) / 1000
    if not np.isfinite(distances).all():
        raise ValueError("评价分区和候选车位须有有效坐标")
    return distances


def zone_distances_km(context, od_regions):
    """计算 OD 分区质心至候选车位的投影距离及公里值。"""
    return distances_from_centroids(context, *zone_centroids(read_od_regions(od_regions), context.zone_demand_kwh))


def low_access_zones(access):
    return sorted(access, key=lambda zone: (access[zone], zone))[:math.ceil(len(access) * 0.25)]


def load_substation_distances(context, path):
    if path is None:
        return None
    distances = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(distances, dict) or any(
        rid not in distances or type(distances[rid]) not in (int, float)
        or not math.isfinite(distances[rid]) or distances[rid] < 0
        for rid in context.candidate_index
    ):
        raise ValueError("变电站路网距离文件须按车位 ID 提供完整的非负公里数")
    return distances
