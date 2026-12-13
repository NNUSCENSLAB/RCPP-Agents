"""从行政边界、OD 和已有车位证据冻结 P0 评价输入。"""
import argparse
import csv
import json
from pathlib import Path
from statistics import median

from rcpp_core.planning_data import bind_study_inputs
from rcpp_core.planning_demand import estimate_energy, freeze_activity, od_trips
from rcpp_core.planning_metrics import FrozenPlanningContext, common_quotas
from rcpp_core.planning_quality import read_od_regions


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def prepare_inputs(regions, flows, boundary, raw_candidates, reference_context, grid_distances, *,
                   endpoint_shares=None, energy=None, routes=None, road_distances=None):
    if endpoint_shares and (not endpoint_shares.get("source") or not endpoint_shares.get("year")):
        raise ValueError("跨界端点分摊须注明来源和年份")
    inputs = freeze_activity(regions, flows, boundary, raw_candidates,
                             endpoint_shares["zones"] if endpoint_shares else None)
    if endpoint_shares:
        inputs["endpoint_provenance"] = {k: v for k, v in endpoint_shares.items() if k != "zones"}
    reference = set(reference_context.candidate_index).intersection(inputs["candidate_zones"])
    if not reference:
        raise ValueError("边界对齐后须有既有适宜车位作为共同配额依据")
    inputs["phase_quotas"] = common_quotas(len(reference))
    inputs["reference_suitable_count"] = len(reference)
    inputs["substation_distances_km"] = {rid: grid_distances[rid] for rid in inputs["candidate_zones"]
                                         if rid in grid_distances}
    inputs["audit"]["missing_substation_distance_ids"] = sorted(set(inputs["candidate_zones"]) - grid_distances.keys())
    inputs["distance_scale_km"] = median(grid_distances[rid] for rid in reference)
    if energy is not None:
        demand = estimate_energy(od_trips(flows, regions.locations.astype(str)), inputs["endpoint_shares"],
                                 routes or {}, energy["parameters"])
        service = energy["service"]
        if not service.get("source") or not 0 < service["effective_hours"] <= 24 or service["max_km"] <= 0:
            raise ValueError("供给和服务距离须提供有效参数及来源")
        if road_distances is None or set(inputs["candidate_zones"]) - road_distances.keys():
            raise ValueError("所有区内车位须提供路网距离记录，空记录表示无可达分区")
        inputs.update(zone_demand_kwh=demand, capacity_kwh=(service["rated_kw"] * service["effective_hours"]
                                                         * reference_context.parameters.piles_per_stall),
                      road_access={rid: sorted(zone for zone, distance in road_distances[rid].items()
                                               if zone in demand and distance is not None and 0 <= distance <= service["max_km"])
                                   for rid in inputs["candidate_zones"]}, energy_provenance=energy)
    inputs["reference_low_access_zones"] = bind_study_inputs(reference_context, inputs, restrict=True).low_access_zones
    return inputs


def main():
    import geopandas as gpd

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("boundary", "regions", "flows", "shared-input", "reference-context", "substation-distances", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("endpoint-shares", "energy", "round-trip-km", "road-distances"):
        parser.add_argument("--" + name, type=Path)
    args = parser.parse_args()
    reference = FrozenPlanningContext.from_dict(read_json(args.reference_context))
    routes = None
    if args.round_trip_km:
        with args.round_trip_km.open(encoding="utf-8-sig", newline="") as handle:
            routes = {(row["origin_loc"], row["dest_loc"]): float(row["round_trip_km"])
                      for row in csv.DictReader(handle)}
    result = prepare_inputs(read_od_regions(args.regions), gpd.read_file(args.flows), gpd.read_file(args.boundary),
                            read_json(args.shared_input)["raw_candidates"], reference, read_json(args.substation_distances),
                            endpoint_shares=read_json(args.endpoint_shares) if args.endpoint_shares else None,
                            energy=read_json(args.energy) if args.energy else None, routes=routes,
                            road_distances=read_json(args.road_distances) if args.road_distances else None)
    result["source_files"] = {key: str(path.resolve()) for key, path in vars(args).items() if path and key != "output"}
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
