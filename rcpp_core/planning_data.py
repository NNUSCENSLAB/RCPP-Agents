"""从真实 OD、POI 和冻结候选集构建评价上下文。"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import random

from rcpp_core.planning_metrics import Candidate, DIMENSIONS, EvaluationParameters, FrozenPlanningContext


class ODCoverageError(ValueError):
    def __init__(self, rps_ids):
        self.rps_ids = sorted(rps_ids)
        super().__init__(f"{len(self.rps_ids)}个适宜候选位于OD分区之外，须核对归属：{', '.join(self.rps_ids)}")


def employment_scores(inputs, rps_ids):
    """按评价区最高就业活动权重计算车位的社会维度分数。"""
    weights = inputs["activity_weights"]
    zones = inputs["candidate_zones"]
    scale = max(weights.values())
    return {rid: weights[zones[rid]] / scale for rid in rps_ids}


def build_context(suitable_rps, memories, district_dir, *, road_network_path=None, source="Neo4j冻结快照",
                  postgis_area=None, substation_distances_path=None, quality_inputs=None):
    import geopandas as gpd
    import numpy as np
    from scipy.spatial import cKDTree
    from src.phased_decision_making_agent import DimensionScoringEngine
    from tools.memory_construction_tool.od_flow_tool import load_od_flow_data, load_od_flow_data_from_gdfs
    from rcpp_core.postgis_spatial import read_layer
    from tools.review_tool.data_loader import ReviewDataLoader

    root = Path(district_dir)
    employment = (quality_inputs or {}).get("activity_basis") == "employment"
    if employment:
        from rcpp_core.planning_quality import read_od_regions
        summary = (read_layer(postgis_area, "od_region") if postgis_area else
                   read_od_regions(root / "OD/regions.shp")).to_crs(4326)
    elif postgis_area:
        summary = load_od_flow_data_from_gdfs(read_layer(postgis_area, "od_region"),
                                              read_layer(postgis_area, "od_flow"))
    else:
        summary = load_od_flow_data(root / "OD/regions.shp", root / "OD/od_flows.shp")
    zones = gpd.GeoDataFrame(summary, geometry="geometry", crs="EPSG:4326")
    zones["zone_id"] = zones["locations"].astype(str)
    if zones.zone_id.duplicated().any():
        raise ValueError("OD分区标识重复")
    loader = ReviewDataLoader(root / "POI")
    pois = (read_layer(postgis_area, "review_poi") if postgis_area else loader.load_poi_data()).reset_index(drop=True)
    grids = loader.load_grid_points(pois)
    if grids.empty:
        raise ValueError("网损评价须提供电网设施坐标")
    params = EvaluationParameters()
    items = sorted(suitable_rps, key=lambda r: r["id"])
    points = gpd.GeoDataFrame({"rps_id": [r["id"] for r in items]},
                             geometry=gpd.points_from_xy([r["coordinates"][0] for r in items],
                                                        [r["coordinates"][1] for r in items]), crs="EPSG:4326")
    if employment:
        assigned = quality_inputs["candidate_zones"]
        outside = set(points.rps_id) - assigned.keys()
        if outside:
            raise ODCoverageError(outside)
        social_scores = employment_scores(quality_inputs, points.rps_id)
    else:
        matches = gpd.sjoin(points, zones[["zone_id", "geometry"]], how="left", predicate="intersects")
        if matches.zone_id.isna().any():
            raise ODCoverageError(matches.loc[matches.zone_id.isna(), "rps_id"])
        assigned = matches.sort_values(["rps_id", "zone_id"]).drop_duplicates("rps_id").set_index("rps_id").zone_id
    # 当地投影统一距离单位，服务覆盖与接网距离共用米制坐标。
    metric_crs = zones.estimate_utm_crs()
    poi_metric = pois.to_crs(metric_crs)
    point_metric = points.to_crs(metric_crs)
    grid_metric = grids.to_crs(metric_crs)
    poi_xy = np.column_stack((poi_metric.geometry.x, poi_metric.geometry.y))
    point_xy = np.column_stack((point_metric.geometry.x, point_metric.geometry.y))
    grid_xy = np.column_stack((grid_metric.geometry.x, grid_metric.geometry.y))
    covers = cKDTree(poi_xy).query_ball_point(point_xy, 1000)
    distances, _ = cKDTree(grid_xy).query(point_xy)
    pois["poi_id"] = [str(i) for i in range(len(pois))]
    poi_join = gpd.sjoin(pois, zones[["zone_id", "geometry"]], how="left", predicate="intersects")
    poi_join = poi_join.sort_values(["poi_id", "zone_id"]).drop_duplicates("poi_id")
    poi_zones = {str(r.poi_id): str(r.zone_id) for r in poi_join.itertuples() if isinstance(r.zone_id, str)}
    engine = DimensionScoringEngine()
    from tools.multi_scenario_evaluation_tool.traffic_calculation_tool import IntersectionExtractor
    if postgis_area and road_network_path:
        source_file = Path(road_network_path).name
        road_network_path = f"postgis:{postgis_area}/roads/{source_file}"
        extractor = IntersectionExtractor(road_network_path, roads=read_layer(postgis_area, "roads", source_file=source_file))
    else:
        extractor = IntersectionExtractor(str(road_network_path)) if road_network_path else None
    candidates = []
    for index, item in enumerate(items):
        rid = item["id"]
        features = []
        for t, year in enumerate((2025, 2027, 2029)):
            scoring_context = {"phase": f"phase{t + 1}", "year": year}
            if employment:
                scoring_context["employment_activity_score"] = social_scores[rid]
            if road_network_path:
                scoring_context["road_network_path"] = str(road_network_path)
                scoring_context["intersection_extractor"] = extractor
            scores = engine.score_rps(rid, item["coordinates"], memories[rid], scoring_context)
            features.append(tuple(scores[d].score for d in DIMENSIONS))
        candidates.append(Candidate(rid, str(assigned[rid]), tuple(features),
                                    float(distances[index]), tuple(str(i) for i in sorted(covers[index])),
                                    tuple(item["coordinates"][:2])))
    if employment:
        return FrozenPlanningContext(tuple(candidates), poi_ids=tuple(pois.poi_id), poi_zones=poi_zones,
                                     parameters=params, source=source, **_study_settings(quality_inputs, candidates))
    demand = {str(row.zone_id): params.demand_from_flow(float(row.inflow) + float(row.outflow))
              for row in zones.itertuples()}
    context = FrozenPlanningContext(tuple(candidates), demand, tuple(pois.poi_id), poi_zones, params, source)
    if quality_inputs is not None:
        return bind_study_inputs(context, quality_inputs)
    return bind_quality_inputs(context, zones, substation_distances_path or root / "substation-distances.json")


def bind_study_inputs(context, inputs, *, restrict=False):
    """业务和存档布局复用同一行政范围及评价配置。"""
    zones = inputs["candidate_zones"]
    outside = set(context.candidate_index).difference(zones)
    if outside and not restrict:
        raise ValueError(f"{len(outside)} 个车位超出冻结评价输入，须核对共同车位清单")
    candidates = tuple(replace(c, zone_id=zones[c.rps_id]) for c in context.candidates if c.rps_id in zones)
    return replace(context, candidates=candidates, **_study_settings(inputs, candidates))


def _study_settings(inputs, candidates):
    distances = {c.rps_id: inputs["substation_distances_km"][c.rps_id] for c in candidates}
    activity = inputs["activity_weights"]
    demand = inputs.get("zone_demand_kwh", dict.fromkeys(activity, 0.0))
    return dict(zone_demand_kwh=demand, fixed_quotas=tuple(inputs["phase_quotas"]), quality_crs=inputs["quality_crs"],
                zone_centroids_m=inputs["zone_centroids_m"], substation_distances_km=distances,
                activity_weights=activity, activity_basis=inputs.get("activity_basis", ""),
                road_access=inputs.get("road_access", {}), capacity_kwh=inputs.get("capacity_kwh"),
                distance_scale_km=inputs["distance_scale_km"],
                reference_low_access_zones=tuple(inputs.get("reference_low_access_zones", ())))


def bind_quality_inputs(context, zones, substation_distances_path):
    from rcpp_core.planning_quality import load_substation_distances, zone_centroids

    path = Path(substation_distances_path)
    if not path.is_file():
        raise ValueError(f"P0 评分需要按车位 ID 保存的变电站路网距离表：{path}")
    distances = load_substation_distances(context, path)
    crs, centers = zone_centroids(zones, context.zone_demand_kwh)
    return replace(context, quality_crs=crs, zone_centroids_m=centers, substation_distances_km=distances)


def spatial_task_split(context, seed=42):
    """真实 OD 分区整体分配，60/20/20，所有分区都进入各自评价分母。"""
    keys = sorted(context.zone_demand_kwh)
    if len(keys) < 5:
        raise ValueError("空间留出实验至少需要5个OD分区")
    random.Random(seed).shuffle(keys)
    n_dev, n_val = int(len(keys) * 0.6), max(1, int(len(keys) * 0.2))
    groups = {"development": keys[:n_dev], "validation": keys[n_dev:n_dev + n_val], "test": keys[n_dev + n_val:]}
    result = {}
    for name, zones in groups.items():
        allowed = set(zones)
        pois = tuple(p for p in context.poi_ids if context.poi_zones.get(p) in allowed)
        selected = tuple(c for c in context.candidates if c.zone_id in allowed)
        allowed_pois = set(pois)
        trimmed = tuple(Candidate(c.rps_id, c.zone_id, c.features, c.grid_distance_m,
                                  tuple(p for p in c.covered_pois if p in allowed_pois), c.coordinates) for c in selected)
        result[name] = FrozenPlanningContext(trimmed, {g: context.zone_demand_kwh[g] for g in zones}, pois,
                                            {p: context.poi_zones[p] for p in pois}, context.parameters,
                                            f"{context.source}/{name}/seed={seed}",
                                            quality_crs=context.quality_crs, zone_centroids_m=context.zone_centroids_m,
                                            substation_distances_km=context.substation_distances_km)
    return result


def context_from_runtime(suitable, memories, spatial_context, workspace, *, substation_distances_path=None,
                         quality_inputs=None):
    from configs.data_config import default_district_import_base
    from rcpp_core.postgis_spatial import configured
    root = (spatial_context.get("district_data_dir") or spatial_context.get("district_dir")
            or spatial_context.get("area_data_root"))
    if root is None:
        root = Path(workspace or default_district_import_base().parent) / "data/China_jiangsu_nanjing_gulou"
    area = spatial_context.get("area") if configured() else None
    return build_context(suitable, memories, root, road_network_path=spatial_context.get("road_network_shp"),
                         postgis_area=area, source="PostGIS冻结快照" if area else "Neo4j冻结快照",
                         substation_distances_path=substation_distances_path, quality_inputs=quality_inputs)
