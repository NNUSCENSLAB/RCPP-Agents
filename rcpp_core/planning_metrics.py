"""冻结资源条件下的累计布局评价。"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from functools import cached_property
import json
import math
from statistics import mean
from types import MappingProxyType
from typing import Mapping

from rcpp_core.planning_quality import METRIC_NAMES, distances_from_centroids, evaluate_layout, low_access_zones

DIMENSIONS = ("social", "traffic", "technical", "economic", "policy")
SCENARIO_WEIGHTS = {
    "equity_oriented": (0.40, 0.40, 0.10, 0.10),
    "efficiency_oriented": (0.15, 0.15, 0.30, 0.40),
    "balance_oriented": (0.25, 0.25, 0.25, 0.25),
}
METRICS = ("scr", "dcr", "nle", "eb")
P0_METRICS = tuple(METRIC_NAMES)
P0_SCENARIO_WEIGHTS = {
    "equity_oriented": (0.40, 0.40, 0.10, 0.10),
    "efficiency_oriented": (0.30, 0.15, 0.40, 0.15),
    "balance_oriented": (0.25, 0.25, 0.25, 0.25),
}
Plan = tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]


def common_quotas(candidate_count: int) -> tuple[int, int, int]:
    """共同部署一半候选，按最大余数分配三个阶段名额。"""
    if candidate_count < 0:
        raise ValueError("候选数量必须非负")
    n = candidate_count // 2
    numerators = [n, 2 * n, n]
    counts = [x // 4 for x in numerators]
    order = sorted(range(3), key=lambda i: (-(numerators[i] % 4), i))
    for i in order[:n - sum(counts)]:
        counts[i] += 1
    return tuple(counts)


def validate_weights(rows) -> tuple[tuple[float, ...], ...]:
    if len(rows) != 3:
        raise ValueError("选址权重必须包含三个阶段")
    result = []
    for row in rows:
        values = tuple(float(row[d]) for d in DIMENSIONS) if isinstance(row, dict) else tuple(map(float, row))
        if len(values) != 5 or any(not math.isfinite(v) or v < 0 for v in values) or not math.isclose(sum(values), 1, abs_tol=1e-6):
            raise ValueError("每阶段五维权重须非负、有限且和为1")
        result.append(values)
    return tuple(result)


@dataclass(frozen=True)
class Candidate:
    rps_id: str
    zone_id: str
    features: tuple[tuple[float, ...], ...]
    grid_distance_m: float
    covered_pois: tuple[str, ...] = ()
    coordinates: tuple[float, float] = (0.0, 0.0)

    def __post_init__(self):
        if len(self.features) != 3 or any(len(row) != 5 for row in self.features):
            raise ValueError("候选须提供三个阶段的五维指标")
        if any(not math.isfinite(v) or not 0 <= v <= 1 for row in self.features for v in row):
            raise ValueError("MCDA指标须在0到1之间")
        if not math.isfinite(self.grid_distance_m) or self.grid_distance_m < 0:
            raise ValueError("接网距离须非负且有限")


@dataclass(frozen=True)
class EvaluationParameters:
    ev_penetration_rate: float = 0.5407
    driving_license_ownership_ratio: float = 0.13
    daily_charge_probability: float = 0.33
    rcp_usage_probability: float = 0.5
    energy_per_charge: float = 48.0
    piles_per_stall: int = 1
    charges_per_day: float = 20.0
    gas_price: float = 6.8
    electricity_price: float = 1.2
    icev_consumption: float = 0.07
    ev_efficiency: float = 0.15
    rated_power_kw: float = 62.5
    voltage_kv: float = 10.0
    resistance_ohm_per_km: float = 0.2
    periods: tuple[tuple[float, float], ...] = ((1.5, 1.2), (2.0, 1.2), (20.5, 0.6))

    def __post_init__(self):
        for key, value in asdict(self).items():
            if key != "periods" and (not math.isfinite(value) or value <= 0):
                raise ValueError(f"评价参数{key}须为正数")
        if not math.isclose(sum(h for h, _ in self.periods), 24) or any(h <= 0 or f <= 0 for h, f in self.periods):
            raise ValueError("时段须覆盖24小时且具有正权重")
        if self.savings_per_kwh <= 0 or self.capacity > self.rated_power_kw * 24 * self.piles_per_stall:
            raise ValueError("能源价差或日服务能力配置无效")

    @property
    def capacity(self):
        return self.energy_per_charge * self.piles_per_stall * self.charges_per_day

    @property
    def savings_per_kwh(self):
        return (self.gas_price * self.icev_consumption - self.electricity_price * self.ev_efficiency) / self.ev_efficiency

    def demand_from_flow(self, total_flow):
        return (total_flow * self.ev_penetration_rate * self.driving_license_ownership_ratio
                * self.daily_charge_probability * self.rcp_usage_probability * self.energy_per_charge)


@dataclass(frozen=True)
class FrozenPlanningContext:
    candidates: tuple[Candidate, ...]
    zone_demand_kwh: Mapping[str, float]
    poi_ids: tuple[str, ...]
    poi_zones: Mapping[str, str] = field(default_factory=dict)
    parameters: EvaluationParameters = field(default_factory=EvaluationParameters)
    source: str = ""
    fixed_quotas: tuple[int, int, int] | None = None
    quality_crs: str = ""
    zone_centroids_m: Mapping[str, tuple[float, float]] = field(default_factory=dict)
    substation_distances_km: Mapping[str, float] = field(default_factory=dict)
    activity_weights: Mapping[str, float] = field(default_factory=dict)
    road_access: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    capacity_kwh: float | None = None
    distance_scale_km: float = 1.0
    reference_low_access_zones: tuple[str, ...] = ()
    locked_start: tuple[str, ...] = ()
    excluded_ids: tuple[str, ...] = ()
    activity_basis: str = ""

    def __post_init__(self):
        ids = [c.rps_id for c in self.candidates]
        if len(ids) != len(set(ids)):
            raise ValueError("候选停车位标识重复")
        if self.fixed_quotas is not None:
            quotas = tuple(self.fixed_quotas)
            if len(quotas) != 3 or any(type(count) is not int or count < 0 for count in quotas):
                raise ValueError("固定配额须为三个非负整数")
            if sum(quotas) > len(ids):
                raise ValueError(f"适宜车位不足：固定配额需 {sum(quotas)} 个，筛查通过 {len(ids)} 个")
            object.__setattr__(self, "fixed_quotas", quotas)
        demand = dict(self.zone_demand_kwh)
        if not demand or any(not math.isfinite(v) or v < 0 for v in demand.values()):
            raise ValueError("全区 OD 需求须为非负有限值")
        activity = dict(self.activity_weights)
        if activity and (demand.keys() != activity.keys() or any(not math.isfinite(v) or v < 0 for v in activity.values())
                         or sum(activity.values()) <= 0):
            raise ValueError("活动权重须覆盖全部评价分区且总量为正")
        if sum(demand.values()) <= 0 and not activity:
            raise ValueError("全区 OD 需求总量须大于 0")
        if activity and sum(demand.values()) > 0 and self.capacity_kwh is None:
            raise ValueError("容量评价须提供工作日车位供给及路网可达性")
        if self.capacity_kwh is not None:
            if not math.isfinite(self.capacity_kwh) or self.capacity_kwh <= 0 or sum(demand.values()) <= 0:
                raise ValueError("供需容量须为正")
            if any(rid not in self.road_access or not set(self.road_access[rid]).issubset(demand) for rid in ids):
                raise ValueError("路网可达关系须覆盖所有车位并指向有效分区")
        if not math.isfinite(self.distance_scale_km) or self.distance_scale_km <= 0:
            raise ValueError("变电站距离参考尺度须为正")
        if not set(self.reference_low_access_zones).issubset(demand):
            raise ValueError("低可达参考分区须位于固定评价范围内")
        object.__setattr__(self, "activity_weights", MappingProxyType(activity))
        object.__setattr__(self, "road_access", MappingProxyType({rid: tuple(zones) for rid, zones in self.road_access.items()}))
        for key in ("locked_start", "excluded_ids", "reference_low_access_zones"):
            object.__setattr__(self, key, tuple(getattr(self, key)))
        if self.locked_start and (len(set(self.locked_start)) != self.quotas[0] or len(self.locked_start) != self.quotas[0]
                                  or not set(self.locked_start).issubset(ids) or set(self.locked_start) & set(self.excluded_ids)):
            raise ValueError("已确认启动布局须合法且满足启动阶段配额")
        if sum(self.quotas) > len(set(ids) - set(self.excluded_ids)):
            raise ValueError("事件生效后适宜车位不足以满足共同配额")
        if any(c.zone_id not in demand for c in self.candidates):
            raise ValueError("每个候选须关联真实OD分区")
        if not self.poi_ids or len(self.poi_ids) != len(set(self.poi_ids)):
            raise ValueError("POI集合须非空且标识唯一")
        if any(not set(c.covered_pois).issubset(self.poi_ids) for c in self.candidates):
            raise ValueError("覆盖证据超出固定POI集合")
        object.__setattr__(self, "zone_demand_kwh", MappingProxyType(demand))
        object.__setattr__(self, "poi_zones", MappingProxyType(dict(self.poi_zones)))
        if self.quality_crs:
            centers = {zone: tuple(self.zone_centroids_m[zone]) for zone in demand
                       if zone in self.zone_centroids_m}
            if len(centers) != len(demand) or any(len(xy) != 2 or not all(map(math.isfinite, xy))
                                                  for xy in centers.values()):
                raise ValueError("P0 评分须为所有评价分区冻结有效的米制质心")
            distances = {rid: self.substation_distances_km[rid] for rid in ids
                         if rid in self.substation_distances_km}
            if len(distances) != len(ids) or any(type(v) not in (int, float) or not math.isfinite(v) or v < 0
                                                  for v in distances.values()):
                raise ValueError("P0 评分须为全部候选车位冻结变电站路网距离")
            object.__setattr__(self, "zone_centroids_m", MappingProxyType(centers))
            object.__setattr__(self, "substation_distances_km", MappingProxyType(distances))

    @property
    def quotas(self):
        return self.fixed_quotas if self.fixed_quotas is not None else common_quotas(len(self.candidates))

    @cached_property
    def candidate_index(self):
        return MappingProxyType({c.rps_id: c for c in self.candidates})

    @cached_property
    def reference_stages(self):
        return ranked_plan(self, ((0.2,) * 5,) * 3)

    @cached_property
    def reference_losses(self):
        cumulative, losses = [], {}
        for stage in self.reference_stages:
            cumulative.extend(stage)
            losses[tuple(cumulative)] = selection_facts(self, cumulative)["loss_kwh_per_day"]
        return MappingProxyType(losses)

    @cached_property
    def quality_distances_km(self):
        return distances_from_centroids(self, self.quality_crs, self.zone_centroids_m)

    @cached_property
    def low_access_zones(self):
        if self.reference_low_access_zones:
            return self.reference_low_access_zones
        reference = evaluate_layout(self, self.reference_stages, self.quality_distances_km)
        return low_access_zones(reference[0]["metrics"]["gravity_access"])

    def to_dict(self):
        result = {"schema_version": 1, "candidates": [asdict(c) for c in self.candidates],
                  "zone_demand_kwh": dict(self.zone_demand_kwh), "poi_ids": list(self.poi_ids),
                  "poi_zones": dict(self.poi_zones), "parameters": asdict(self.parameters), "source": self.source}
        if self.fixed_quotas is not None:
            result["fixed_quotas"] = list(self.fixed_quotas)
        if self.quality_crs:
            result.update(quality_crs=self.quality_crs, zone_centroids_m=dict(self.zone_centroids_m),
                          substation_distances_km=dict(self.substation_distances_km))
        for key in ("activity_weights", "activity_basis", "road_access", "capacity_kwh", "reference_low_access_zones",
                    "locked_start", "excluded_ids"):
            value = getattr(self, key)
            if value:
                result[key] = dict(value) if isinstance(value, Mapping) else value
        if self.distance_scale_km != 1:
            result["distance_scale_km"] = self.distance_scale_km
        return result

    @classmethod
    def from_dict(cls, data):
        params = dict(data.get("parameters", {}))
        if "periods" in params:
            params["periods"] = tuple(tuple(x) for x in params["periods"])
        candidates = tuple(Candidate(**{**c, "features": tuple(tuple(row) for row in c["features"]),
                                       "covered_pois": tuple(c.get("covered_pois", ())),
                                       "coordinates": tuple(c.get("coordinates", (0, 0)))}) for c in data["candidates"])
        fields = ("activity_weights", "activity_basis", "road_access", "capacity_kwh", "distance_scale_km",
                  "reference_low_access_zones", "locked_start", "excluded_ids")
        return cls(candidates, data["zone_demand_kwh"], tuple(data["poi_ids"]), data.get("poi_zones", {}),
                   EvaluationParameters(**params), data.get("source", ""), data.get("fixed_quotas"),
                   data.get("quality_crs", ""), data.get("zone_centroids_m", {}),
                   data.get("substation_distances_km", {}), **{key: data[key] for key in fields if key in data})


def ranked_plan(context: FrozenPlanningContext, weights) -> Plan:
    rows = validate_weights(weights)
    excluded = set(context.excluded_ids)
    available = {c.rps_id: c for c in context.candidates if c.rps_id not in excluded}
    stages = []
    for t, quota in enumerate(context.quotas):
        ranked = sorted(available, key=lambda rid: (-sum(v * w for v, w in zip(available[rid].features[t], rows[t])), rid))
        selected = context.locked_start if t == 0 and context.locked_start else tuple(ranked[:quota])
        stages.append(selected)
        for rid in selected:
            del available[rid]
    return tuple(stages)


def reference_plan(context):
    return context.reference_stages


def layout_key(plan: Plan) -> str:
    """阶段内按车位集合比较，跨阶段交换保留差异。"""
    return json.dumps([sorted(stage) for stage in plan], ensure_ascii=False, separators=(",", ":"))


def validate_plan(context, plan):
    if len(plan) != 3 or tuple(map(len, plan)) != context.quotas:
        raise ValueError("方案须满足共同的三个阶段名额")
    ids = [rid for stage in plan for rid in stage]
    if len(set(ids)) != len(ids) or not set(ids).issubset(c.rps_id for c in context.candidates):
        raise ValueError("方案包含重复泊位或非适宜候选")
    if set(ids).intersection(context.excluded_ids):
        raise ValueError("方案包含事件退出车位")
    if context.locked_start and set(plan[0]) != set(context.locked_start):
        raise ValueError("已确认启动阶段车位须保留")


def _daily_loss(energy_kwh: float, distance_m: float, p: EvaluationParameters):
    """按固定时段分配日能量，限制额定功率，计算简化日线路损耗。"""
    allocations = [0.0] * len(p.periods)
    remaining = energy_kwh
    active = set(range(len(p.periods)))
    while remaining > 1e-9 and active:
        total_weight = sum(p.periods[i][0] * p.periods[i][1] for i in active)
        capped = []
        for i in active:
            h, factor = p.periods[i]
            proposal = remaining * h * factor / total_weight
            cap = p.rated_power_kw * p.piles_per_stall * h
            if proposal > cap:
                allocations[i] = cap
                capped.append(i)
        if not capped:
            for i in active:
                h, factor = p.periods[i]
                allocations[i] = remaining * h * factor / total_weight
            break
        remaining -= sum(allocations[i] for i in capped)
        active.difference_update(capped)
    resistance = p.resistance_ohm_per_km * distance_m / 1000
    return sum(resistance * (e / h / p.voltage_kv) ** 2 * h / 1000
               for e, (h, _) in zip(allocations, p.periods))


def served_energy_by_zone(context, counts):
    return {zone: min(demand, counts.get(zone, 0) * context.parameters.capacity)
            for zone, demand in context.zone_demand_kwh.items()}


def selection_facts(context, selected):
    by_id = context.candidate_index
    if len(set(selected)) != len(selected) or not set(selected).issubset(by_id):
        raise ValueError("评价集合包含重复或未知泊位")
    groups = {}
    covered = set()
    for rid in selected:
        c = by_id[rid]
        groups.setdefault(c.zone_id, []).append(c)
        covered.update(c.covered_pois)
    served = served_energy_by_zone(context, {zone: len(sites) for zone, sites in groups.items()})
    loss = sum(_daily_loss(served[g] / len(cs), c.grid_distance_m, context.parameters)
               for g, cs in groups.items() for c in cs)
    return {"covered_poi_count": len(covered), "served_kwh_per_day": sum(served.values()),
            "zone_served_kwh": served, "loss_kwh_per_day": loss,
            "connection_distance_m": sum(by_id[r].grid_distance_m for r in selected)}


def evaluate_selection(context, selected, reference_selected):
    facts = selection_facts(context, selected)
    reference_key = tuple(reference_selected)
    reference_loss = (context.reference_losses[reference_key] if reference_key in context.reference_losses else
                      selection_facts(context, reference_selected)["loss_kwh_per_day"])
    total_demand = sum(context.zone_demand_kwh.values())
    k = context.parameters.savings_per_kwh
    loss_sum = reference_loss + facts["loss_kwh_per_day"]
    return {**facts, "scr": facts["covered_poi_count"] / len(context.poi_ids),
            "dcr": facts["served_kwh_per_day"] / total_demand,
            "nle": reference_loss / loss_sum if loss_sum > 0 else 0.5,
            "eb": facts["served_kwh_per_day"] / total_demand,
            "daily_savings_yuan": k * facts["served_kwh_per_day"],
            "max_daily_savings_yuan": k * total_demand,
            "reference_loss_kwh_per_day": reference_loss, "total_demand_kwh_per_day": total_demand}


def evaluation_weights(context, scenario):
    if context.quality_crs:
        weights = dict(zip(P0_METRICS, P0_SCENARIO_WEIGHTS[scenario]))
        if context.activity_weights and context.capacity_kwh is None:
            del weights["dcr"]
            total = sum(weights.values())
            return {key: value / total for key, value in weights.items()}
        return weights
    return dict(zip(METRICS, SCENARIO_WEIGHTS[scenario]))


def _evaluate_p0_plan(context, plan, scenario):
    weights = evaluation_weights(context, scenario)
    maximum_access = 20 * context.parameters.piles_per_stall
    stages = evaluate_layout(context, plan, context.quality_distances_km,
                             context.substation_distances_km, include_served=True)
    for stage, additions in zip(stages, plan):
        metrics = stage["metrics"]
        access = metrics["gravity_access"]
        metrics["gravity_access"] = mean(access[zone] for zone in context.low_access_zones)
        distance = metrics["mean_substation_distance_km"]
        normalized = dict(zip(P0_METRICS, (
            metrics["dcr"],
            metrics["gravity_access"] / maximum_access,
            stage["normalized_service_effectiveness"],
            1 / (1 + distance / context.distance_scale_km) if distance is not None else 0.0,
        )))
        stage.update(new_count=len(additions), gravity_access_by_zone=access, normalized_metrics=normalized,
                     score=sum(weights[key] * normalized[key] for key in weights))
    return {"scenario": scenario, "quotas": list(context.quotas), "stages": stages,
            "utility": mean(stage["score"] for stage in stages), "feasible": True,
            "score_version": "p0-quality-v2" if context.activity_weights else "p0-quality-v1", "evaluation_weights": weights,
            "low_access_zones": context.low_access_zones}


def evaluate_plan(context: FrozenPlanningContext, plan: Plan, scenario="balance_oriented"):
    if context.quality_crs:
        return _evaluate_p0_plan(context, plan, scenario)
    validate_plan(context, plan)
    weights = SCENARIO_WEIGHTS[scenario]
    reference = reference_plan(context)
    cumulative, reference_cumulative, stages = [], [], []
    for t in range(3):
        cumulative.extend(plan[t])
        reference_cumulative.extend(reference[t])
        metrics = evaluate_selection(context, cumulative, reference_cumulative)
        q = sum(w * metrics[m] for w, m in zip(weights, METRICS))
        stages.append({"stage": t + 1, "new_count": len(plan[t]), "cumulative_count": len(cumulative),
                       "metrics": metrics, "score": q})
    return {"scenario": scenario, "quotas": list(context.quotas), "stages": stages,
            "utility": sum(s["score"] for s in stages) / 3, "feasible": True,
            "evaluation_weights": dict(zip(METRICS, weights)),
            "economic_interpretation": "EB为用户能源成本节约；统一参数下归一化EB与DCR相等"}


def compare_plans(context, plan, baseline, scenario):
    new, old = evaluate_plan(context, plan, scenario), evaluate_plan(context, baseline, scenario)
    keys = list(new["evaluation_weights"])
    if not context.quality_crs:
        keys.append("daily_savings_yuan")
    return {"delta_utility": new["utility"] - old["utility"],
            "stage_deltas": [metric_deltas(a, b, keys) for a, b in zip(new["stages"], old["stages"])],
            "result": new, "baseline": old}


def metric_deltas(new, old, keys):
    a, b = new["metrics"], old["metrics"]
    return {key: a[key] - b[key] if a[key] is not None and b[key] is not None else None for key in keys}


def cost_sensitivity(context, plan, baseline, connection_costs=()):
    """固定共同名额下计算六年代理收益差和接网单价临界值。"""
    if any(not math.isfinite(c) or c < 0 for c in connection_costs):
        raise ValueError("接网单价须非负且有限")
    new, old = evaluate_plan(context, plan), evaluate_plan(context, baseline)
    if context.quality_crs:
        if context.activity_weights and context.capacity_kwh is None:
            raise ValueError("能源收益估计须提供路侧需求和供给容量")
        demand = sum(context.zone_demand_kwh.values())
        benefit = 730 * context.parameters.savings_per_kwh * demand * sum(
            a["metrics"]["dcr"] - b["metrics"]["dcr"] for a, b in zip(new["stages"], old["stages"]))
        distances = context.substation_distances_km
        distance = 1000 * (sum(distances[rid] for phase in plan for rid in phase) -
                           sum(distances[rid] for phase in baseline for rid in phase))
    else:
        benefit = sum((a["metrics"]["daily_savings_yuan"] - b["metrics"]["daily_savings_yuan"]) * 730
                      for a, b in zip(new["stages"], old["stages"]))
        distance = new["stages"][-1]["metrics"]["connection_distance_m"] - old["stages"][-1]["metrics"]["connection_distance_m"]
    return {"estimated_six_year_savings_delta_yuan": benefit, "connection_distance_delta_m": distance,
            "break_even_yuan_per_m": benefit / distance if distance else None,
            "assumption": "各阶段累计布局代表24个月，按每阶段730日估算；距离为工程量代理；未折现",
            "samples": [{"yuan_per_m": c, "net_delta_yuan": benefit - c * distance} for c in connection_costs]}
