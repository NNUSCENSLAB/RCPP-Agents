"""由冻结布局确定权重转移及可检索的分阶段经验。"""
from collections import Counter
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from rcpp_core.planning_metrics import DIMENSIONS, SCENARIO_WEIGHTS, validate_weights
from rcpp_core.planning_tasks import quality_gaps
from rcpp_core.planning_repair import access_profile, rank_replacements

Operation = Literal["weights", "replace", "swap"]
Dimension = Literal["social", "traffic", "technical", "economic", "policy"]
Condition = Literal["concentrated_gap", "distributed_gap", "target_replacement",
                    "target_scheduled_later", "weight_moves_target", "weight_keeps_layout",
                    "weight_regresses_access"]
PROTECTED_METRIC_TOLERANCE = 0.01


class WeightTransfer(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    stage: int = Field(ge=1, le=3)
    source: Dimension
    target: Dimension
    amount: float = Field(gt=0, le=1)

    @model_validator(mode="after")
    def distinct_dimensions(self):
        if self.source == self.target:
            raise ValueError("权重转移须涉及两个不同维度")
        return self

    def apply(self, rows):
        updated = [list(row) for row in rows]
        row = updated[self.stage - 1]
        source, target = DIMENSIONS.index(self.source), DIMENSIONS.index(self.target)
        if row[source] < self.amount:
            return None
        row[source] -= self.amount
        row[target] += self.amount
        return validate_weights(updated)


class PlanningExperience(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    stage: int = Field(ge=1, le=3)
    conditions: tuple[Condition, ...] = Field(min_length=1, max_length=4)
    operation: Operation
    alternative: Operation
    reason: str = Field(min_length=1, max_length=160)
    weight_probe: WeightTransfer | None = None
    metric: Literal["dcr", "gravity_access", "normalized_service_effectiveness",
                    "demand_weighted_service_effectiveness", "mean_substation_distance_km"] | None = None
    excluded_conditions: tuple[Condition, ...] = ()

    @model_validator(mode="after")
    def consistent_comparison(self):
        if self.operation == self.alternative:
            raise ValueError("经验须对照不同操作")
        needs_probe = ("weights" in (self.operation, self.alternative)
                       or any(c.startswith("weight_") for c in self.conditions))
        if needs_probe and (self.weight_probe is None or self.weight_probe.stage != self.stage):
            raise ValueError("调权经验须提供同阶段的权重试探")
        if (len(set(self.conditions)) != len(self.conditions)
                or set(self.conditions).intersection(self.excluded_conditions)
                or {"concentrated_gap", "distributed_gap"}.issubset(self.conditions)
                or {"weight_moves_target", "weight_keeps_layout"}.issubset(self.conditions)):
            raise ValueError("经验条件重复或互斥")
        return self


class VerifiedExperience(PlanningExperience):
    evidence: list[dict] = Field(min_length=1)

    @property
    def key(self):
        scope = "/".join((*sorted(self.conditions), *("!" + c for c in sorted(self.excluded_conditions))))
        return f"{self.stage}/{self.operation}/{scope}" + (f"/{self.metric}" if self.metric else "")


class ScenarioRules(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    transfers: tuple[WeightTransfer, ...] = ()
    experiences: tuple[VerifiedExperience, ...] = ()

    @field_validator("transfers")
    @classmethod
    def distinct_transfers(cls, rows):
        if rows is not None and len({(r.stage, r.source, r.target) for r in rows}) != len(rows):
            raise ValueError("同阶段的权重转移不可重复")
        return rows

    @field_validator("experiences")
    @classmethod
    def distinct_experiences(cls, rows):
        if len({e.key for e in rows}) != len(rows):
            raise ValueError("同条件的操作经验不可重复")
        return rows


class ScenarioProposal(BaseModel):
    model_config = ConfigDict(extra="forbid")

    transfers: tuple[WeightTransfer, ...] | None = Field(default=None, max_length=6)
    experience: PlanningExperience | None = None
    revises_experience: str | None = None

    @model_validator(mode="after")
    def revision_requires_replacement(self):
        if self.revises_experience and self.experience is None:
            raise ValueError("经验修订须提供新的适用条件或操作偏好")
        return self

    @field_validator("transfers")
    @classmethod
    def distinct_transfers(cls, rows):
        return ScenarioRules.distinct_transfers(rows)


def scenario_rules(data):
    if set(data) - SCENARIO_WEIGHTS.keys():
        raise ValueError("策略包含未知情景")
    return {scenario: ScenarioRules.model_validate(rules).model_dump(mode="json") for scenario, rules in data.items()}


def rank_from_stage(context, plan, weights, stage):
    """保留目标阶段之前的布局，并按剩余名额重排。"""
    if context.locked_start:
        stage = max(2, stage)
    rows = [tuple(ids) for ids in plan[:stage - 1]]
    used = set().union(*map(set, rows))
    available = {rid: c for rid, c in context.candidate_index.items() if rid not in used and rid not in context.excluded_ids}
    for t in range(stage - 1, 3):
        selected = tuple(sorted(available, key=lambda rid: (
            -sum(v * w for v, w in zip(available[rid].features[t], weights[t])), rid))[:context.quotas[t]])
        rows.append(selected)
        for rid in selected:
            del available[rid]
    return tuple(rows)


def _grid_stalls(context, plan, stage):
    distances = context.substation_distances_km
    deployed = set().union(*map(set, plan))
    eligible = context.candidate_index.keys() - deployed - set(context.excluded_ids)
    later = (rid for phase in plan[stage:] for rid in phase)
    def ordered(ids):
        return min(ids, key=lambda rid: (distances[rid], rid), default=None)
    outgoing = max(plan[stage - 1], key=lambda rid: (distances[rid], rid), default=None)
    return outgoing, ordered(eligible), ordered(later)


def stage_conditions(context, plan, result, scenario, stage, *, available=None, targets=(), metric=None):
    row = result["stages"][stage - 1]
    served = row.get("zone_served_kwh", row["metrics"].get("zone_served_kwh", {}))
    unmet = {z: context.zone_demand_kwh[z] - served[z] for z in served}
    access = row.get("gravity_access_by_zone", {})
    low = result.get("low_access_zones", ())
    gap = next((item for item in quality_gaps(result, targets) if item["stage"] == stage), None)
    metric = metric or (gap["metric"] if gap else None)
    if metric is None and context.quality_crs:
        metric = ("gravity_access" if scenario == "equity_oriented" else "normalized_service_effectiveness"
                  if context.activity_weights else "dcr")
    if metric == "gravity_access" and low:
        upper = max(access[z] for z in low)
        unmet = {z: upper - access[z] for z in low}
        if not any(unmet.values()):
            unmet = {z: 20 * context.parameters.piles_per_stall - access[z] for z in low}
    elif metric == "mean_substation_distance_km":
        unmet = dict.fromkeys(context.zone_demand_kwh, 0.)
        reference = gap["value"] if gap and gap["metric"] == metric else row["metrics"][metric]
        for rid in plan[stage - 1]:
            unmet[context.candidate_index[rid].zone_id] += max(0., context.substation_distances_km[rid] - reference)
    elif row.get("zone_unserved_activity") and metric != "dcr":
        unmet = row["zone_unserved_activity"]
    positive = sorted((z for z in unmet if unmet[z] > 0), key=lambda z: (-unmet[z], z))
    target = positive[0] if positive else None
    if available is None:
        selected = set().union(*map(set, plan))
        available = Counter(c.zone_id for c in context.candidates if c.rps_id not in selected and c.rps_id not in context.excluded_ids)
    later = any(context.candidate_index[rid].zone_id == target for ids in plan[stage:] for rid in ids)
    # 过半缺口集中于一个分区时给出定向诊断。
    concentrated = bool(positive and unmet[target] >= sum(unmet[z] for z in positive) / 2)
    if metric == "mean_substation_distance_km":
        distance = context.substation_distances_km
        current_max = max((distance[rid] for rid in plan[stage - 1]), default=0)
        used = set().union(*map(set, plan), context.excluded_ids)
        available = {target: any(d < current_max for rid, d in distance.items() if rid not in used)}
        later = any(distance[rid] < current_max for ids in plan[stage:] for rid in ids)
    return {"target_zone": target, "metric": metric, "concentrated_gap": concentrated,
            "distributed_gap": bool(positive and not concentrated),
            "target_replacement": bool(plan[stage - 1] and available[target]),
            "target_scheduled_later": bool(plan[stage - 1] and later)}


def _matched_conditions(context, plan, weights, diagnostics, experience, baseline, *, replay):
    """只在经验触发条件涉及调权时核查历史调权的适用性。"""
    stage = experience.stage
    target = diagnostics["target_zone"]
    if (target is None or (experience.metric and experience.metric != diagnostics.get("metric"))
            or (stage == 1 and context.locked_start)):
        return None
    options = {}
    check_weights = replay or any(key.startswith("weight_") for key in
                                  (*experience.conditions, *experience.excluded_conditions))
    if check_weights and experience.weight_probe and (updated := experience.weight_probe.apply(weights)):
        changed = rank_from_stage(context, plan, updated, stage)
        before, after = (set(p[stage - 1]) for p in (plan, changed))
        diagnostics = {**diagnostics, "weight_keeps_layout": not any(
            set(a) != set(b) for a, b in zip(plan, changed)), "weight_moves_target": any(
            context.candidate_index[rid].zone_id == target for rid in after - before)}
        if context.quality_crs and "weight_regresses_access" in (
                *experience.conditions, *experience.excluded_conditions):
            prior = ([row["normalized_metrics"]["gravity_access"] for row in baseline["stages"]]
                     if baseline else access_profile(context, plan))
            updated_access = access_profile(context, changed)
            diagnostics["weight_regresses_access"] = any(
                new < old - PROTECTED_METRIC_TOLERANCE
                for old, new in zip(prior[stage - 1:], updated_access[stage - 1:]))
        options["weights"] = changed
    if (not all(diagnostics.get(condition, False) for condition in experience.conditions)
            or any(diagnostics.get(condition, False) for condition in experience.excluded_conditions)):
        return None
    return options


def matches_experience(context, plan, weights, diagnostics, experience, *, baseline=None):
    return _matched_conditions(context, plan, weights, diagnostics, experience, baseline, replay=False) is not None


def experience_options(context, plan, weights, diagnostics, experience, *, baseline=None):
    """仅供离线经验验证，从同一布局构造供比较的操作。"""
    options = _matched_conditions(context, plan, weights, diagnostics, experience, baseline, replay=True)
    if options is None:
        return {}
    stage = experience.stage
    target = diagnostics["target_zone"]
    if experience.metric == "mean_substation_distance_km":
        old, new, scheduled = _grid_stalls(context, plan, stage)
        if diagnostics["target_replacement"]:
            rows = [list(ids) for ids in plan]
            rows[stage - 1][rows[stage - 1].index(old)] = new
            options["replace"] = tuple(tuple(ids) for ids in rows)
        if diagnostics["target_scheduled_later"]:
            rows = [list(ids) for ids in plan]
            later = next(t for t in range(stage, 3) if scheduled in rows[t])
            rows[later][rows[later].index(scheduled)] = old
            rows[stage - 1][rows[stage - 1].index(old)] = scheduled
            options["swap"] = tuple(tuple(ids) for ids in rows)
        return options
    if (experience.metric == "gravity_access" and not diagnostics["target_replacement"]
            and baseline and "replace" in (experience.operation, experience.alternative)):
        used = set().union(*map(set, plan), context.excluded_ids)
        available = sorted(context.candidate_index.keys() - used)
        target_value = 20 * context.parameters.piles_per_stall
        ranked, _ = rank_replacements(context, plan, baseline,
            [{"metric": "gravity_access", "stage": stage, "value": target_value}],
            stage, sorted(plan[stage - 1]), available, limit=1)
        if ranked and ranked[0]["estimated_gap_reduction"] > 0:
            row = ranked[0]
            rows = [list(ids) for ids in plan]
            rows[stage - 1][rows[stage - 1].index(row["selected_id"])] = row["candidate_id"]
            options["replace"] = tuple(tuple(ids) for ids in rows)
    current = tuple(plan[stage - 1])
    outgoing = [rid for rid in current if context.candidate_index[rid].zone_id != target]
    if not outgoing:
        return options
    def score(rid):
        return sum(x * w for x, w in zip(context.candidate_index[rid].features[stage - 1], weights[stage - 1]))

    old = min(outgoing, key=lambda rid: (score(rid), rid))
    if diagnostics["target_replacement"]:
        used = set().union(*map(set, plan))
        new = max((c.rps_id for c in context.candidates if c.zone_id == target and c.rps_id not in used
                   and c.rps_id not in context.excluded_ids),
                  key=lambda rid: (score(rid), rid))
        rows = [list(ids) for ids in plan]
        rows[stage - 1][rows[stage - 1].index(old)] = new
        options["replace"] = tuple(tuple(ids) for ids in rows)
    if diagnostics["target_scheduled_later"]:
        later, new = next((i, rid) for i in range(stage, 3) for rid in plan[i]
                          if context.candidate_index[rid].zone_id == target)
        rows = [list(ids) for ids in plan]
        rows[stage - 1][rows[stage - 1].index(old)] = new
        rows[later][rows[later].index(new)] = old
        options["swap"] = tuple(tuple(ids) for ids in rows)
    return options


def initialize_scenario_policy(policy, context, scenario, ahp, result):
    """在该情景原始 AHP 权重上依次应用经验证的转移。"""
    from dataclasses import replace
    from rcpp_core.planning_metrics import evaluate_plan, ranked_plan

    weights = validate_weights(ahp)
    plan = ranked_plan(context, weights)
    rules = ScenarioRules.model_validate((policy.scenarios or {}).get(scenario, {}))
    applications = []
    for transfer in rules.transfers:
        diagnostics = stage_conditions(context, plan, result, scenario, transfer.stage)
        revised = transfer.apply(weights)
        proposal = rank_from_stage(context, plan, revised, transfer.stage) if revised else plan
        incoming = set(proposal[transfer.stage - 1]) - set(plan[transfer.stage - 1])
        applied = any(context.candidate_index[rid].zone_id == diagnostics["target_zone"] for rid in incoming)
        if applied:
            weights = revised
            plan = proposal
            result = evaluate_plan(context, plan, scenario)
        applications.append({**transfer.model_dump(mode="json"), "applied": applied,
                             "target_zone": diagnostics["target_zone"]})
    return replace(policy, weights=weights), applications
