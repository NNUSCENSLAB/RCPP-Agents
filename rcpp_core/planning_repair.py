"""按累计布局估计单次换点的边际影响，供两个架构选择操作。"""
from __future__ import annotations

from collections import Counter
from time import perf_counter

import numpy as np

from rcpp_core.planning_tasks import quality_gaps


def access_profile(context, plan):
    """调权探查只计算低可达分区的归一化值。"""
    zones = tuple(context.zone_demand_kwh)
    rows = [zones.index(zone) for zone in context.low_access_zones]
    index = {rid: i for i, rid in enumerate(context.candidate_index)}
    distances = context.quality_distances_km[rows]
    selected, values = [], []
    for phase in plan:
        selected.extend(index[rid] for rid in phase)
        nearest = np.sort(distances[:, selected], axis=1)[:, :20]
        values.append(float(np.exp(-.08 * nearest).sum(axis=1).mean() / 20))
    return values


def _spatial_delta(context, metric, selected, outgoing, incoming):
    """每列一个换入车位。只修正移出了原前 k 名的行。"""
    access = metric == "gravity_access"
    k = 20 if access else 1
    zones = tuple(context.zone_demand_kwh)
    weights = context.activity_weights or context.zone_demand_kwh
    low = context.low_access_zones
    indices = {rid: i for i, rid in enumerate(context.candidate_index)}
    distances = context.quality_distances_km
    current = distances[:, [indices[r] for r in selected]]
    proposed = distances[:, [indices[r] for r in incoming]]
    scale = -0.08 if access else -1 / 2.5
    normalizer = len(low) if access else (sum(weights.values()) if metric == "normalized_service_effectiveness" else 1)
    row = {rid: i for i, rid in enumerate(outgoing)}
    gains = np.zeros(len(incoming))
    corrections = np.zeros((len(outgoing), len(incoming)))
    for z, zone in enumerate(zones):
        if access and zone not in low:
            continue
        factor = (context.parameters.piles_per_stall if access else weights[zone]) / normalizer
        ids = current[z].argsort(kind="stable")[:k + 1]
        values = np.exp(scale * current[z, ids])
        boundary = values[k - 1] if len(ids) >= k else 0.
        backup = values[k] if len(ids) > k else 0.
        new = np.exp(scale * proposed[z])
        gain = np.maximum(new - boundary, 0.)
        gains += factor * gain
        for i, contribution in zip(ids[:k], values[:k]):
            old = row.get(selected[i])
            if old is not None:
                corrections[old] += factor * (np.maximum(new, backup) - contribution - gain)
    return corrections + gains


def _demand_delta(context, selected, outgoing, incoming, stage):
    zones = context.zone_demand_kwh
    total = sum(zones.values())
    if not total:
        return None
    index = context.candidate_index
    if context.capacity_kwh is not None:
        # 路网分配有容量耦合，使用可触达的未满足需求预排，正式供需分配交给评价器。
        served = stage["zone_served_kwh"]
        def useful(rid):
            return min(context.capacity_kwh, sum(zones[z] - served[z] for z in context.road_access[rid]))
        return np.broadcast_to(np.array([useful(r) / total for r in incoming]), (len(outgoing), len(incoming)))
    counts = Counter(index[r].zone_id for r in selected)
    capacity = context.parameters.capacity
    def served(z, n):
        return min(zones[z], (counts[z] + n) * capacity)
    new = np.array([index[r].zone_id for r in incoming])
    old = np.array([index[r].zone_id for r in outgoing])
    gain = np.array([served(z, 1) - served(z, 0) for z in new])
    loss = np.array([served(z, 0) - served(z, -1) for z in old])
    return np.where(old[:, None] == new, 0., gain - loss[:, None]) / total


def _benefit_zones(context, selected, outgoing, incoming, metric):
    """选择净增益最大的服务分区，车位本身可位于其他分区。"""
    access = metric == "gravity_access"
    k = 20 if access else 1
    zones = tuple(context.zone_demand_kwh)
    rows = [zones.index(z) for z in context.low_access_zones] if access else list(range(len(zones)))
    weights = context.activity_weights or context.zone_demand_kwh
    scale = -0.08 if access else -1 / 2.5
    index = {rid: i for i, rid in enumerate(context.candidate_index)}
    distance = context.quality_distances_km[rows]
    current = distance[:, [index[r] for r in selected]]
    nearest = np.argsort(current, axis=1, kind="stable")[:, :k + 1]
    values = np.exp(scale * np.take_along_axis(current, nearest, axis=1))
    ordered = np.array(selected)[nearest[:, :k]]
    backup = values[:, k] if len(selected) > k else 0.
    boundary = values[:, k - 1] if len(selected) >= k else np.zeros(len(rows))
    for old, new in zip(outgoing, incoming):
        hit = ordered == old
        lost = (values[:, :k] * hit).sum(axis=1)
        added = np.exp(scale * distance[:, index[new]])
        gains = np.where(hit.any(axis=1), np.maximum(added, backup) - lost, np.maximum(0., added - boundary))
        if not access:
            gains *= [weights[zones[i]] for i in rows]
        yield zones[rows[int(gains.argmax())]] if gains.max() > 0 else None


def rank_replacements(context, plan, baseline, targets, stage, outgoing, incoming, *, limit):
    """在同一初始布局下，按门槛缺口的预计缩减量预排合法车位对。"""
    start = perf_counter()
    index = context.candidate_index
    gap = next((g for g in quality_gaps(baseline, targets) if g["stage"] == stage), None)
    if not gap or not outgoing or not incoming:
        return [], {}
    shape = len(outgoing), len(incoming)
    improvement = np.zeros(shape)
    primary = np.zeros(shape)
    margins = []
    for target in targets:
        t, metric, bound = target["stage"], target["metric"], target["value"]
        if t < stage:
            continue
        selected = [rid for ids in plan[:t] for rid in ids]
        row = baseline["stages"][t - 1]
        value = row["normalized_service_effectiveness"] if metric == "normalized_service_effectiveness" else row["metrics"][metric]
        if value is None:
            continue
        if metric == "mean_substation_distance_km":
            d = context.substation_distances_km
            delta = (np.array([d[r] for r in incoming]) - np.array([d[r] for r in outgoing])[:, None]) / len(selected)
        elif metric == "dcr":
            delta = _demand_delta(context, selected, outgoing, incoming, row)
        else:
            delta = _spatial_delta(context, metric, selected, outgoing, incoming)
        if delta is None:
            continue
        sign = -1 if metric == "mean_substation_distance_km" else 1
        before = sign * (value - bound)
        change = sign * delta
        if t == stage and metric == gap["metric"]:
            primary = change
        if metric == "dcr" and context.capacity_kwh is not None:
            if before < 0:
                improvement += np.minimum(-before, change) / max(abs(bound), 1e-6)
            continue
        improvement += (max(0., -before) - np.maximum(0., -before - change)) / max(abs(bound), 1e-6)
        margins.append((t, metric, before, change))
    # 每个换入车位优先保留一组移出选择，按新布局的预期改善排序。
    maxima = improvement.max(axis=0)
    best = np.where(improvement == maxima, primary, -np.inf).argmax(axis=0)
    order = sorted(range(len(incoming)), key=lambda j: (
        -improvement[best[j], j], -primary[best[j], j], incoming[j]))
    options = []
    for position, j in enumerate(order[:limit]):
        i = best[j]
        new, old = incoming[j], outgoing[i]
        options.append({"option_id": f"{stage}/{position + 1}", "selected_id": old, "candidate_id": new,
                        "selected_zone": index[old].zone_id, "candidate_zone": index[new].zone_id,
                        "estimated_gap_reduction": round(float(improvement[i, j]), 10),
                        "estimated_margins": [
                            {"stage": t, "metric": key, "delta": round(float(change[i, j]) *
                                (-1 if key == "mean_substation_distance_km" else 1), 9),
                             "margin": round(float(before + change[i, j]), 9)}
                            for t, key, before, change in margins]})
    if gap["metric"] in {"gravity_access", "normalized_service_effectiveness", "demand_weighted_service_effectiveness"}:
        beneficiaries = _benefit_zones(context, [rid for ids in plan[:stage] for rid in ids],
                                       [o["selected_id"] for o in options], [o["candidate_id"] for o in options],
                                       gap["metric"])
        for option, zone in zip(options, beneficiaries):
            option["benefit_zone"] = zone
    return options, {"stage": stage, "pairs": shape[0] * shape[1],
                     "elapsed_ms": round((perf_counter() - start) * 1000, 3)}


def action_history(trace, revision):
    """只给模型保留同一布局的代表性操作，完整证据留在轨迹中。"""
    examples = {}
    for row in trace:
        if not row.get("layout_changes") or row.get("layout_revision") != revision:
            continue
        change = row["layout_changes"][0]
        stage = change["stage"]
        conditions = row.get("conditions_before") or []
        if not conditions:
            continue
        metric = conditions[stage - 1]["metric"]
        example = {"operation": row["operator"], "stage": stage, "metric": metric,
                   "local_replacement": conditions[stage - 1]["target_replacement"],
                   "removed": change["removed"][:2], "added": change["added"][:2],
                   "accepted": row["accepted"], "deltas": {
                       str(m["stage"]): m["delta"].get(metric) for m in row["metric_changes"] if m["stage"] >= stage}}
        examples[(stage, metric, row["operator"], tuple(example["removed"]), tuple(example["added"]))] = example
    examples = list(examples.values())
    kept = [item for item in examples if item["accepted"]]
    rejected = [item for item in examples if not item["accepted"]]
    return rejected[-2:] + kept[-1:]


def scenario_evidence(results):
    """同一任务内共享已执行的操作效果，保留来源情景。"""
    history = []
    for scenario, result in results.items():
        search = result.get("phased_strategy", {}).get("optimization", {})
        trace = search.get("trace", ())
        for revision in dict.fromkeys(r.get("layout_revision") for r in trace):
            for example in action_history(trace, revision):
                history.append({"scenario": scenario, **example})
    return history
