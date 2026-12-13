"""分阶段规划的诊断、局部修改与按需协作工具。"""
from __future__ import annotations

from collections import Counter
from dataclasses import replace
from functools import cached_property
from math import exp
from typing import Literal

from pydantic import Field

from rcpp_core.agent_runtime import AgentRunner, AgentSpec, AgentTool, CallBudget, ToolInput, summarize_sessions
from rcpp_core.planning_experience import ScenarioRules, matches_experience, rank_from_stage, stage_conditions
from rcpp_core.planning_metrics import (
    DIMENSIONS, evaluate_plan, evaluation_weights, layout_key, ranked_plan, validate_plan, validate_weights,
)
from rcpp_core.planning_quality import stall_contributions
from rcpp_core.planning_repair import action_history
from rcpp_core.planning_search import candidate_feedback, layout_diagnostics
from rcpp_core.planning_tasks import quality_gaps
from rcpp_core.run_store import json_value


class EmptyInput(ToolInput):
    pass


class StageInput(ToolInput):
    stage: int = Field(ge=1, le=3)


class EvidenceInput(ToolInput):
    rps_id: str
    branch: Literal["scene", "semantic", "suitability"]
    fields: list[str] = Field(min_length=1, max_length=5)
    trace: bool = False
    decision_id: str | None = None


class ReplacementOptionsInput(StageInput):
    zone_id: str | None = Field(default=None, description="仅筛选可用车位所在分区")
    focus_zone: str | None = Field(default=None, description="计算距离和服务系数的评价分区，可跨区")
    offset: int = Field(default=0, ge=0)
    max_grid_distance_m: float | None = Field(default=None, ge=0)
    max_focus_distance_km: float | None = Field(default=None, ge=0, description="筛选距评价分区中心不超过该距离的可用车位")
    limit: int = Field(default=8, ge=1, le=24)


class SearchReason(ToolInput):
    reason: str | None = None


class SearchChange(SearchReason):
    experience_id: str | None = None
    role_advice_id: str | None = None


class WeightInput(SearchChange):
    weights: list[list[float]]


class SwapInput(SearchChange):
    stage_a: int = Field(ge=1, le=3)
    rps_a: str
    stage_b: int = Field(ge=1, le=3)
    rps_b: str


class Replacement(ToolInput):
    selected_id: str
    candidate_id: str


class ReplaceInput(SearchChange, Replacement):
    stage: int = Field(ge=1, le=3)
    additional: Replacement | None = None


class QuestionInput(ToolInput):
    question: str = Field(min_length=1)
    stage: int | None = Field(default=None, ge=1, le=3)


class PlanExplanation(ToolInput):
    reason: str


class PlanningAdvice(ToolInput):
    summary: str
    suggested_operation: Literal["weights", "swap", "replace", "finish"]
    experience_id: str | None = None
    selected_id: str | None = None
    candidate_id: str | None = None


class PlanningTools:
    """每轮产生一个候选，确定性评价最多执行一次。"""

    def __init__(self, context, policy, scenario, state, model, store, session_id, memory_scope=None, *,
                 layout_session=None, remaining_calls=None, remaining_tokens=None):
        self.context, self.policy, self.scenario = context, policy, scenario
        self.parent = state
        self.model, self.store, self.session_id = model, store, session_id
        self.memory_scope = memory_scope
        self.current = [list(row) for row in state["best_plan"]]
        self.index = context.candidate_index
        self._service = {}
        self.selected = set(r for row in self.current for r in row)
        self.unavailable = self.selected | set(context.excluded_ids)
        self.runner = AgentRunner(model, store)
        usage = summarize_sessions(store.entries("agent", session_id + "/"))
        self.budget = CallBudget(model_calls=usage["model_calls"], tool_calls=usage["tool_calls"],
                                 prompt_tokens=usage["prompt_tokens"], max_prompt_tokens=remaining_tokens)
        if remaining_calls is not None:
            self.budget.max_model_calls = min(self.budget.max_model_calls, remaining_calls)
        store.bind("proposal", session_id, {"plan": self.current, "policy": policy.to_dict(), "scenario": scenario})
        self.work = store.load("proposal", session_id) or {"delegations": {}}
        self.layout_session = layout_session
        if layout_session:
            store.bind("layout_diagnostics", layout_session,
                       {"plan": self.current, "scenario": scenario, "policy": policy.version})
        self.layout_cache = (store.load("layout_diagnostics", layout_session) if layout_session else {}) or {}

    def _save(self):
        self.store.save("proposal", self.session_id, self.work)

    def _save_layout(self):
        if self.layout_session:
            self.store.save("layout_diagnostics", self.layout_session, self.layout_cache)

    def _diagnostic_tool(self, tool):
        if self.layout_session is None:
            return tool

        def read(**arguments):
            # 同一布局保留一次针对具体缺口的补查结果，拒绝候选时继续复用。
            cached = self.layout_cache.get("supplement")
            if cached is not None:
                self.work["repeated_diagnostics"] = self.work.get("repeated_diagnostics", 0) + 1
                self._save()
                if cached["tool"] == tool.name and cached["arguments"] == arguments and "result" in cached:
                    return cached["result"]
                raise ValueError("本布局已有补查记录，请用现有摘要和合法操作推进")
            result = tool.execute(**arguments)
            self.layout_cache["supplement"] = {"tool": tool.name, "arguments": arguments, "result": result}
            self._save_layout()
            return result

        return replace(tool, execute=read)

    def _cumulative(self, stage):
        return [rid for row in self.current[:stage] for rid in row]

    def inspect_coverage(self, stage):
        if self.context.quality_crs:
            current = self.parent["best_result"]["stages"][stage - 1]
            access = current["gravity_access_by_zone"]
            zones = sorted(self.context.low_access_zones, key=lambda zone: (access[zone], zone))
            return {"stage": stage, "metrics": current["metrics"],
                    "low_access_zones": [{"zone_id": zone, "gravity_access": access[zone],
                                          "unselected_candidates": [c.rps_id for c in self.context.candidates
                                                                    if c.zone_id == zone and c.rps_id not in self.unavailable][:8]}
                                         for zone in zones[:8]]}
        ids = self._cumulative(stage)
        counts = Counter(poi for rid in ids for poi in self.index[rid].covered_pois)
        candidates = [self.index[rid] for rid in self.available_ids[:24]]
        return {"stage": stage, "covered_pois": len(counts), "total_pois": len(self.context.poi_ids),
                "selected": [{"rps_id": rid, "stage": next(i + 1 for i, row in enumerate(self.current) if rid in row),
                              "unique_covered_pois": sum(counts[p] == 1 for p in self.index[rid].covered_pois)}
                             for rid in sorted(ids)[:24]],
                "candidates": [{"rps_id": c.rps_id, "new_pois": sum(p not in counts for p in c.covered_pois),
                                "zone_id": c.zone_id} for c in candidates]}

    def inspect_demand(self, stage):
        current = self.parent["best_result"]["stages"][stage - 1]
        served = current.get("zone_served_kwh", current["metrics"].get("zone_served_kwh", {}))
        if not served and self.context.activity_weights:
            weights = self.context.activity_weights
            employment = self.context.activity_basis == "employment"
            weight_key = "employment_weight" if employment else "commuting_weight"
            rows = [{"zone_id": zone, weight_key: weights[zone], "unserved_activity_weight": gap}
                    for zone, gap in current["zone_unserved_activity"].items()]
            return {"stage": stage, "basis": "employment_activity" if employment else "commuting_activity",
                    "zones": sorted(rows, key=lambda row: (-row["unserved_activity_weight"], row["zone_id"]))[:24]}
        zones = sorted(self.context.zone_demand_kwh, key=lambda g: (
            -(self.context.zone_demand_kwh[g] - served.get(g, 0)), g))
        return {"stage": stage, "capacity_kwh_per_day": self.context.parameters.capacity,
                "zones": [{"zone_id": g, "demand_kwh": self.context.zone_demand_kwh[g],
                           "served_kwh": served.get(g, 0),
                           "unmet_kwh": self.context.zone_demand_kwh[g] - served.get(g, 0),
                           "candidates": [c.rps_id for c in self.context.candidates
                                          if c.zone_id == g and c.rps_id not in self.unavailable][:12]}
                          for g in zones[:24]]}

    def _grid_distance_m(self, candidate):
        if self.context.quality_crs:
            return self.context.substation_distances_km[candidate.rps_id] * 1000
        return candidate.grid_distance_m

    def inspect_grid(self, stage):
        selected = [self.index[rid] for rid in sorted(self._cumulative(stage))]
        available = [self.index[rid] for rid in self.available_ids]
        def rows(candidates):
            return [{"rps_id": c.rps_id, "zone_id": c.zone_id, "distance_m": self._grid_distance_m(c),
                     "stage": next((i + 1 for i, row in enumerate(self.current) if c.rps_id in row), None)}
                    for c in candidates[:24]]
        return {"stage": stage, "selected": rows(selected), "candidates": rows(available)}

    def _candidate(self, operator, plan, weights=None, *, reason=None, experience_id=None, role_advice_id=None):
        candidate = json_value({"operator": operator, "plan": plan,
            "weights": validate_weights(weights if weights is not None else self.parent["best_weights"])})
        if "candidate" in self.work:
            if self.work["candidate"] == candidate:
                return self.work["candidate"]
            raise ValueError("本轮已生成候选，请评价并提交；下一轮可继续修改")
        if self.work.get("finish"):
            raise ValueError("本轮已提交最佳方案")
        validate_plan(self.context, tuple(tuple(row) for row in plan))
        key = layout_key(plan)
        unchanged = key == layout_key(self.current)
        if unchanged or key in self.parent.get("evaluated_layouts", ()):
            reason = "布局未变化" if unchanged else "该分阶段布局已评价"
            if not unchanged and self.layout_session:
                self.work["duplicate_layout_proposals"] = self.work.get("duplicate_layout_proposals", 0) + 1
                self._save()
            if operator == "weights":
                trials = self.work.setdefault("ineffective_weights", [])
                feedback = candidate_feedback(operator, self.parent["best_weights"], weights, None,
                                              status="unchanged_layout" if unchanged else "duplicate_layout")
                if candidate["weights"] not in trials:
                    trials.append(candidate["weights"])
                self.work["last_weight_feedback"] = feedback
                if self.layout_session:
                    discarded = self.layout_cache.setdefault("ineffective_weights", [])
                    if candidate["weights"] not in discarded:
                        discarded.append(candidate["weights"])
                    self.layout_cache["last_weight_feedback"] = feedback
                    self._save_layout()
                self._save()
                action = "当前候选轮请改用车位替换或阶段交换" if self.weights_blocked() else "请结合反馈改用不同权重或调整车位"
                return {"error": f"{reason}，{action}", "feedback": feedback}
            raise ValueError(f"{reason}，请选择另一组车位或改用其他搜索操作")
        self.work["candidate"] = candidate
        if reason:
            self.work["decision_reason"] = reason
        self.work["cited_experience"] = experience_id
        self.work["cited_advice"] = role_advice_id
        self._save()
        return self.work["candidate"]

    def _has_layout_operations(self):
        return bool(self.swappable_stages or self.can_replace)

    def weights_blocked(self):
        trials = (self.layout_cache if self.layout_session else self.work).get("ineffective_weights", ())
        exhausted = (len(trials) >= 2
                     or self.work.get("repeated_weight_calls", 0) > 0)
        return exhausted and self._has_layout_operations()

    def omitted_search_tools(self):
        return ("adjust_weights",) if self.weights_blocked() else ()

    def adjust_weights(self, weights, reason=None, **references):
        weights = validate_weights(weights)
        trials = (self.layout_cache if self.layout_session else self.work).get("ineffective_weights", ())
        repeated = [list(row) for row in weights] in trials
        if self.weights_blocked() or repeated:
            feedback = self.work.get("last_weight_feedback") or self.layout_cache["last_weight_feedback"]
            if "candidate" not in self.work:
                self.work["repeated_weight_calls"] = self.work.get("repeated_weight_calls", 0) + 1
                if self.work["repeated_weight_calls"] >= 3:
                    self.work["stop_reason"] = "repeated_weight_proposal"
                    return {**self.finish_search(), "stop_reason": self.work["stop_reason"], "feedback": feedback}
                self._save()
            action = ("当前候选轮请切换到合法的车位替换或阶段交换，也可提交当前最佳方案"
                      if self.weights_blocked() else "这组权重已尝试，请提出不同权重")
            return {"error": action, "feedback": feedback}
        if self.layout_session:
            stage = next((i for i, (a, b) in enumerate(zip(self.parent["best_weights"], weights), 1)
                          if tuple(a) != tuple(b)), None)
            plan = rank_from_stage(self.context, self.current, weights, stage) if stage else self.current
        else:
            plan = ranked_plan(self.context, weights)
        return self._candidate("weights", plan, weights, reason=reason, **references)

    def _swap_plan(self, stage_a, rps_a, stage_b, rps_b):
        if stage_a == stage_b:
            raise ValueError("阶段交换须选择两个不同阶段")
        plan = [list(row) for row in self.current]
        a, b = stage_a - 1, stage_b - 1
        i, j = plan[a].index(rps_a), plan[b].index(rps_b)
        plan[a][i], plan[b][j] = plan[b][j], plan[a][i]
        return plan

    def swap_stages(self, stage_a, rps_a, stage_b, rps_b, reason=None, **references):
        return self._candidate("swap", self._swap_plan(stage_a, rps_a, stage_b, rps_b), reason=reason, **references)

    def replace_candidate(self, stage, selected_id, candidate_id, reason=None, additional=None, **references):
        pairs = [(selected_id, candidate_id)]
        if additional:
            pairs.append((additional["selected_id"], additional["candidate_id"]))
        plan = [list(row) for row in self.current]
        for old, new in pairs:
            if new in self.unavailable or new not in self.index:
                raise ValueError("替代点须属于未选适宜候选集，请使用 list_replacement_options 查询")
            if old not in self.current[stage - 1] or old not in plan[stage - 1]:
                raise ValueError("被替换车位须属于指定阶段，请使用 list_replacement_options 查询")
            plan[stage - 1][plan[stage - 1].index(old)] = new
        return self._candidate("replace", plan, reason=reason, **references)

    @cached_property
    def available_ids(self):
        return sorted(self.index.keys() - self.unavailable)

    @cached_property
    def open_stages(self):
        return [stage for stage, ids in enumerate(self.current, 1)
                if ids and not (stage == 1 and self.context.locked_start)]

    @property
    def can_replace(self):
        return bool("replace" in self.policy.operators and self.available_ids and self.open_stages)

    @cached_property
    def stall_columns(self):
        return {rid: i for i, rid in enumerate(self.index)}

    def list_replacement_options(self, stage, zone_id=None, limit=8, offset=0, focus_zone=None,
                                 max_grid_distance_m=None, max_focus_distance_km=None):
        """按编号分页提供独立车位事实，分区筛选只作用于可用车位。"""
        selected = sorted(self.current[stage - 1]) if stage in self.open_stages else []
        available = self.available_ids if selected and self.can_replace else []
        if zone_id is not None:
            available = [rid for rid in available if self.index[rid].zone_id == zone_id]
        if max_grid_distance_m is not None:
            available = [rid for rid in available if self._grid_distance_m(self.index[rid]) <= max_grid_distance_m]
        if focus_zone is None:
            focus_zone = zone_id
            if focus_zone is None and self.parent.get("best_result"):
                focus_zone = self.conditions[stage - 1]["target_zone"]
        distances = None
        if self.context.quality_crs and focus_zone is not None:
            zones = tuple(self.context.zone_demand_kwh)
            if focus_zone not in zones:
                raise ValueError("请选择评价范围内的分区")
            distances = self.context.quality_distances_km[zones.index(focus_zone)]
        if max_focus_distance_km is not None:
            if distances is None:
                raise ValueError("按服务距离筛选时需要指定有空间坐标的评价分区")
            available = [rid for rid in available if distances[self.stall_columns[rid]] <= max_focus_distance_km]
        end = offset + limit
        current = {}
        if selected[offset:end]:
            if stage not in self._service:
                self._service[stage] = stall_contributions(self.context, self._cumulative(stage))
            current = self._service[stage]

        def facts(rid):
            stall = self.index[rid]
            row = {"rps_id": rid, "zone_id": stall.zone_id, "coordinates": list(stall.coordinates)}
            if self.context.quality_crs:
                row["substation_distance_km"] = self.context.substation_distances_km[rid]
                if rid in current:
                    row["current_service"] = current[rid]
                if distances is not None:
                    d = float(distances[self.stall_columns[rid]])
                    row["focus_distance_km"] = round(d, 6)
                    row["focus_gravity_weight"] = round(self.context.parameters.piles_per_stall * exp(-.08 * d), 8)
                    row["focus_service_factor"] = round(exp(-d / 2.5), 8)
            else:
                row.update(grid_distance_m=stall.grid_distance_m, covered_poi_count=len(stall.covered_pois))
            return row

        return {"stage": stage, "focus_zone": focus_zone, "zone_id": zone_id,
                "selected": [facts(rid) for rid in selected[offset:end]],
                "available": [facts(rid) for rid in available[offset:end]],
                "selected_total": len(selected), "available_total": len(available),
                "next_offset": end if end < max(len(selected), len(available)) else None}

    @cached_property
    def conditions(self):
        cached = self.parent.get("operation_conditions")
        if cached:
            return cached
        if "conditions" not in self.layout_cache:
            available = Counter(c.zone_id for c in self.context.candidates if c.rps_id not in self.unavailable)
            self.layout_cache["conditions"] = [
                stage_conditions(self.context, self.current, self.parent["best_result"], self.scenario, stage,
                                 available=available, targets=self.parent.get("quality_targets", ()))
                for stage in (1, 2, 3)]
            self._save_layout()
        return self.layout_cache["conditions"]

    @cached_property
    def proposal_stages(self):
        stages = self.parent.get("layout_diagnostics")
        if stages is None:
            stages = layout_diagnostics(self.context, self.parent["best_result"])
        summary = []
        for row in stages:
            stage = row["stage"]
            signals = self.conditions[stage - 1]
            info = {**row, "target_zone": signals["target_zone"], "target_metric": signals["metric"]}
            if stage in self.open_stages and (self.can_replace or stage in self.swappable_stages):
                info["stall_evidence"] = self.list_replacement_options(stage, limit=3)
            summary.append(info)
        return summary

    @cached_property
    def matched_experiences(self):
        if not self.policy.scenarios:
            return []
        if "experience_matches" in self.layout_cache:
            return self.layout_cache["experience_matches"]
        rules = ScenarioRules.model_validate((self.policy.scenarios or {}).get(self.scenario, {}))
        matches = []
        for experience in rules.experiences:
            if experience.operation not in self.policy.operators:
                continue
            evidence = [item for item in experience.evidence if item.get("split") != "development"]
            if self.context.activity_basis:
                evidence = [item for item in evidence
                            if item.get("activity_basis") == self.context.activity_basis
                            and item.get("score_version") == self.parent["best_result"].get("score_version")]
            if not evidence:
                continue
            targets = self.parent.get("quality_targets", ())
            if targets and not any(g["stage"] == experience.stage and
                    (not experience.metric or g["metric"] == experience.metric)
                    for g in quality_gaps(self.parent["best_result"], targets)):
                continue
            diagnostics = self.conditions[experience.stage - 1]
            if experience.metric and experience.metric != diagnostics["metric"]:
                diagnostics = stage_conditions(self.context, self.current, self.parent["best_result"], self.scenario,
                                               experience.stage, targets=targets, metric=experience.metric)
            if experience.operation == "replace" and not self.can_replace:
                continue
            if experience.operation == "swap" and experience.stage not in self.swappable_stages:
                continue
            if not matches_experience(self.context, self.current, self.parent["best_weights"], diagnostics,
                                      experience, baseline=self.parent["best_result"]):
                continue
            scores = [item["stage_score_advantage"] for item in evidence]
            effects = {}
            for operation in (experience.operation, experience.alternative):
                deltas = [item["operator_deltas"][operation][experience.stage - 1].get(diagnostics["metric"])
                          for item in evidence if operation in item.get("operator_deltas", {})]
                observed = [v for v in deltas if v is not None]
                if observed:
                    effects[operation] = sum(observed) / len(observed)
            matches.append({"key": experience.key, "stage": experience.stage, "conditions": experience.conditions,
                            "operation": experience.operation, "alternative": experience.alternative,
                            "metric": diagnostics["metric"], "reason": experience.reason,
                            "target_zone": diagnostics["target_zone"], "support": len(scores),
                            "verified_stage_advantage": sum(scores) / len(scores),
                            "verified_metric_deltas": effects,
                            "alternative_access_regressions": sum(bool(item.get("alternative_violates_protection"))
                                                                   for item in evidence),
                            "evidence_reference": evidence[0]["task"],
                            "weight_probe": experience.weight_probe.model_dump() if experience.weight_probe else None})
        matches.sort(key=lambda row: (-row["support"], -row["verified_stage_advantage"], row["key"]))
        self.layout_cache["experience_matches"] = json_value(matches)
        self._save_layout()
        return self.layout_cache["experience_matches"]

    @cached_property
    def offered_experiences(self):
        tried = {key for row in self.parent.get("trace", ()) if row.get("layout_revision") ==
                 self.parent.get("layout_revision") for key in row.get("used_experiences", ())}
        matches = [row for row in self.matched_experiences if row["key"] not in tried
                   and not (row["operation"] == "weights" and self.weights_blocked())]
        if matches:
            first = matches[0]
            alternative = next((row for row in matches[1:] if (row["operation"], row["stage"]) !=
                                (first["operation"], first["stage"])), None)
            return [first, alternative] if alternative else [first]
        return []

    def applied_evidence(self):
        candidate = self.work["candidate"]
        before, after = self.current, candidate["plan"]
        changed = {t: (set(a) - set(b), set(b) - set(a))
                   for t, (a, b) in enumerate(zip(before, after), 1) if set(a) != set(b)}
        reference = self.work.get("cited_experience")
        reason = self.work.get("decision_reason", "")
        used = [row["key"] for row in self.offered_experiences if row["operation"] == candidate["operator"]
                and row["stage"] in changed and (reference == row["key"]
                                               or (reference is None and row["key"] in reason))]
        cited_advice = self.work.get("cited_advice")
        advice = self.work.get("advice_by_id", {}).get(cited_advice, {})
        stage = advice.get("stage")
        identified = stage in changed and advice.get("suggested_operation") == candidate["operator"]
        if identified:
            removed, added = changed[stage]
            identified = ((not advice.get("selected_id") or advice["selected_id"] in removed)
                          and (not advice.get("candidate_id") or advice["candidate_id"] in added))
        return {"cited_experience": reference, "cited_advice": cited_advice, "used_experiences": used,
                "used_role_advice": cited_advice if identified else None}

    @cached_property
    def swappable_stages(self):
        if "swap" not in self.policy.operators or len(self.open_stages) < 2:
            return []
        targets = self.parent.get("quality_targets", ())
        if targets and not any(self.open_stages[0] <= gap["stage"] < self.open_stages[-1]
                               for gap in quality_gaps(self.parent["best_result"], targets)):
            return []
        return self.open_stages

    def omitted_proposal_tools(self):
        omitted = list(self.omitted_search_tools())
        if not self.swappable_stages:
            omitted.append("swap_stages")
        if not self.can_replace:
            omitted.append("replace_candidate")
        if not self._has_layout_operations():
            omitted.append("list_replacement_options")
        if self.layout_cache.get("supplement"):
            omitted.extend(tool.name for tool in self.diagnostic_tools())
            omitted.extend(("consult_review", "consult_scenario"))
        return omitted

    def evaluate_candidate(self):
        candidate = self.work.get("candidate")
        if not candidate:
            raise ValueError("请先选择一个布局修改工具生成候选")
        if "evaluation" not in self.work:
            self.work["evaluation"] = evaluate_plan(self.context, candidate["plan"], self.scenario)
            self._save()
        feedback = candidate_feedback(candidate["operator"], self.parent["best_weights"], candidate["weights"],
                                      self.parent["best_result"], self.work["evaluation"],
                                      targets=self.parent.get("quality_targets", ()))
        return {"utility": self.work["evaluation"]["utility"],
                "delta": self.work["evaluation"]["utility"] - self.parent["best_result"]["utility"],
                "stages": self.work["evaluation"]["stages"], "feedback": feedback}

    def feedback_context(self):
        latest = self.parent.get("last_candidate_feedback")
        weighting = self.work.get("last_weight_feedback") or self.parent.get("last_weight_feedback")
        if evaluation := self.work.get("evaluation"):
            candidate = self.work["candidate"]
            latest = candidate_feedback(candidate["operator"], self.parent["best_weights"], candidate["weights"],
                                        self.parent["best_result"], evaluation, targets=self.parent.get("quality_targets", ()))
            if candidate["operator"] == "weights":
                weighting = latest
        context = {"current_weights": self.parent["best_weights"]}
        if self.parent.get("quality_targets"):
            trace = self.parent.get("trace", ())
            history = action_history(trace, self.parent.get("layout_revision", 0))
            revision = self.parent.get("layout_revision", 0)
            if revision:
                history = action_history(trace, revision - 1)[-1:] + history
            if history:
                context["trial_outcomes"] = history
            relevant = {(g["stage"], g["metric"]) for g in quality_gaps(
                self.parent["best_result"], self.parent["quality_targets"])}
            prior = [x for x in self.parent.get("scenario_evidence", ()) if (x["stage"], x["metric"]) in relevant]
            if prior:
                context["other_scenario_outcomes"] = prior[-2:]
            if trace and trace[-1].get("review"):
                context["review"] = trace[-1]["review"]
        if latest is not None:
            context["last_candidate_feedback"] = latest
        if weighting is not None and weighting != latest:
            context["last_weight_feedback"] = weighting
        return context

    def finish_search(self, reason=None):
        self.work["finish"] = True
        if reason:
            self.work["decision_reason"] = reason
        self._save()
        return {"finish": True, "best_utility": self.parent["best_result"]["utility"]}

    def diagnostic_tools(self):
        coverage = ("检查累计服务指标、低可达分区和可用车位" if self.context.quality_crs else
                    "检查累计覆盖、重复覆盖点与可补足覆盖的候选")
        tools = [AgentTool("inspect_coverage", coverage, StageInput, self.inspect_coverage),
                AgentTool("inspect_demand", "检查真实OD分区的未满足日需求与区内候选", StageInput, self.inspect_demand),
                AgentTool("inspect_grid", "查询累计建成车位和可用车位的接网距离", StageInput, self.inspect_grid)]
        if self.memory_scope:
            tools.append(AgentTool("read_planning_evidence",
                "按车位和分支读取至多五个字段。用 suitability 查判定状态，只有复核证据时传 trace=true。",
                EvidenceInput, self.read_evidence))
        return self.guided_tools(tools)

    def read_evidence(self, rps_id, branch, fields, trace=False, decision_id=None):
        from rcpp_core.postgis_memory import memory_repository

        if rps_id not in self.index:
            raise ValueError("车位不属于本轮冻结候选")
        area, run_id, *bindings = self.memory_scope
        if bindings:
            bound_id = bindings[0].get(rps_id)
            if not bound_id or (decision_id is not None and decision_id != bound_id):
                raise ValueError("证据查询须使用本轮绑定的评价版本")
            decision_id = bound_id
        store = memory_repository(namespace=bindings[1]) if len(bindings) > 1 and bindings[1] else memory_repository()
        return store.read_planning_evidence(
            area, run_id, rps_id, branch, fields, trace=trace, decision_id=decision_id)

    def guided_tools(self, tools):
        return [replace(tool, description=tool.description + "\n策略指导：" + self.policy.tool_guidance[tool.name])
                if tool.name in self.policy.tool_guidance else tool for tool in tools]

    def _remaining_budget(self):
        return {"model_calls": self.budget.max_model_calls - self.budget.model_calls,
                "tool_calls": self.budget.max_tool_calls - self.budget.tool_calls}

    def consult(self, role, question, stage=None, *, reserve=0):
        key = f"{role}:{stage}:{question}"
        if key not in self.work["delegations"]:
            self.work["delegations"][key] = len(self.work["delegations"]) + 1
            self._save()
        session = f"{self.session_id}/{role}-{self.work['delegations'][key]}"
        instructions = ("使用已给出的阶段摘要回答委派的问题，返回简洁的证据和推荐操作。"
                        "确有缺口时调用工具，并从场景摘要或工具结果中选取实际车位标识。"
                        "评价公式、候选集与阶段名额固定，所有数字使用工具计算结果。")
        instructions += ({
            "Review": "核验上次调整的具体损失和后续阶段风险，指出要避开的操作，并用不同的车位或策略修复。",
            "MultiScenarioEvaluation": "比较不同情景的操作效果，检查其他门槛余量。选择本情景修复方向并说明取舍，复核退回时改变原建议。",
        }[role])
        reference = {"scenario": self.scenario, "stage": stage, "plan_reference": self.session_id}
        task = {**reference, "question": question, "policy_version": self.policy.version,
                "quotas": self.context.quotas,
                "objective_weights": evaluation_weights(self.context, self.scenario),
                "allowed_operations": self.policy.operators,
                "stages": [row for row in self.proposal_stages if stage is None or row["stage"] == stage],
                "planning_experiences": [item for item in self.offered_experiences
                                         if stage is None or item["stage"] == stage],
                **self.feedback_context()}
        tools = (self.diagnostic_tools() if self.layout_session is None else
                 [tool for tool in self.diagnostic_tools() if tool.name == "read_planning_evidence"])
        if role == "MultiScenarioEvaluation":
            task.update(dimensions=DIMENSIONS, current_weights=self.parent["best_weights"])
        if reserve:
            tools = []
            task["quality_gaps"] = quality_gaps(self.parent["best_result"], self.parent["quality_targets"])
            task["swappable_stages"] = self.swappable_stages
            task["evaluations_left"] = self.parent["max_evaluations"] - self.parent["evaluations"]
            instructions += ("直接用证据给出建议。increase 表示需提高，decrease 表示需降低。"
                             "结合历史经验和评价反馈判断调整方式。车位按编号分别列出，换点建议由你自主组合。"
                             "若选用经验，请填写经验编号。")
        limit = min(1 if reserve else 4, self._remaining_budget()["model_calls"] - reserve)
        advice = self.runner.run(AgentSpec(role, instructions, PlanningAdvice, max_calls=limit,
                                          compact_evidence=True), task, tools, session, budget=self.budget,
                                 parent=self.session_id + "/PhasedDecisionMaking",
                                 context_progress=lambda: {"remaining_budget": self._remaining_budget()})
        evidence = [{"call_id": event["call_id"], "tool": event["tool"]}
                    for event in self.store.load("agent", session)["events"] if "error" not in event["result"]]
        advice = {**advice, **reference, "advice_id": f"{role}/{self.parent['attempt'] + 1}/{self.work['delegations'][key]}",
                  "evidence": evidence}
        self.work.setdefault("advice_by_id", {})[advice["advice_id"]] = advice
        self._save()
        return advice

    def triggered_advice(self):
        if "collaboration" in self.work:
            return self.work["collaboration"]
        targets = self.parent.get("quality_targets", ())
        gaps = quality_gaps(self.parent["best_result"], targets)
        if not gaps or not self.parent.get("role_feedback") or self._remaining_budget()["model_calls"] < 2:
            return None
        for gap in gaps:
            stage = gap["stage"]
            if (self.can_replace and stage in self.open_stages) or stage in self.swappable_stages:
                break
        else:
            return None
        # 每个问题只请求一次初始策略、一次反例复核和一次基于复核的改策。
        trace = self.parent.get("trace", ())
        review = (trace[-1].get("review") or {}) if trace else {}
        action = review.get("next_action", "diagnose")
        role = "Review" if action == "review" else "MultiScenarioEvaluation"
        zone = None if gap["metric"] == "mean_substation_distance_km" else self.conditions[stage - 1]["target_zone"]
        key = f"{action}:{stage}:{gap['metric']}:{zone}"
        if any((row.get("collaboration") or {}).get("trigger_key") == key for row in trace):
            return None
        trigger = {"stage": stage, "gap": gap, "reason": action}
        try:
            advice = self.consult(role, str(trigger), stage, reserve=1)
        except (RuntimeError, ValueError) as exc:
            advice = {"error": str(exc)}
        if advice.get("suggested_operation") == "replace" and (advice.get("selected_id") or advice.get("candidate_id")):
            old, new = advice.get("selected_id"), advice.get("candidate_id")
            valid = (self.can_replace and stage in self.open_stages and old in self.current[stage - 1]
                     and new in self.available_ids)
            if valid:
                proposed = [ids.copy() for ids in self.current]
                proposed[stage - 1][proposed[stage - 1].index(old)] = new
                valid = layout_key(proposed) not in self.parent.get("evaluated_layouts", ())
            if not valid:
                self.work.get("advice_by_id", {}).pop(advice["advice_id"], None)
                advice = {"error": "换点建议不在当前可选操作中", "discarded": advice}
        self.work["collaboration"] = {"trigger_key": key, "trigger": trigger, "role": role,
                                      "advice": advice, "reused": False}
        self._save()
        return self.work["collaboration"]

    def search_tools(self):
        operations = {
            "weights": AgentTool("adjust_weights", "设置三阶段权重，列顺序为social、traffic、technical、economic、policy，每行非负且和为1", WeightInput, self.adjust_weights),
            "swap": AgentTool("swap_stages", "交换两个阶段各一个已选车位，保持最终车位集合与各阶段名额", SwapInput, self.swap_stages),
            "replace": AgentTool("replace_candidate", "同阶段换点，可用 additional 再给一对不同车位共同提交一次评价", ReplaceInput, self.replace_candidate),
        }
        tools = [operations[op] for op in dict.fromkeys(self.policy.operators)]
        if self._has_layout_operations():
            tools.append(AgentTool(
                "list_replacement_options", "按阶段、分区和 offset 分页查看已选及可用车位的空间特征和服务贡献",
                ReplacementOptionsInput, self.list_replacement_options))
        return self.guided_tools(tools)

    def run(self):
        diagnostics = self.diagnostic_tools() + self.guided_tools([
            AgentTool("consult_review", "仅当已有摘要无法解释具体复核问题时，说明阶段和待补证据", QuestionInput,
                      lambda question, stage=None: self.consult("Review", question, stage)),
            AgentTool("consult_scenario", "仅当已有摘要无法解释情景取舍时，说明阶段和待补证据", QuestionInput,
                      lambda question, stage=None: self.consult("MultiScenarioEvaluation", question, stage))])
        if "quality_targets" in self.parent:
            diagnostics = [tool for tool in diagnostics if tool.name not in {"consult_review", "consult_scenario"}]
        tools = [self._diagnostic_tool(tool) for tool in diagnostics] + self.search_tools() + self.guided_tools([
            AgentTool("finish_search", "提交当前最佳方案并停止搜索", SearchReason, self.finish_search)])
        instructions = ("你是分阶段规划Agent。请结合历史经验、阶段缺口和已评分操作的实际效果，自主选择调整方式和具体车位。"
                        "在修改工具的reason中简述理由。候选提交后由程序评分，并在下一次候选任务中返回差值和采纳结果。"
                        "车位按编号分列，已选和可用车位之间没有配对关系。按需查询其他分区或翻页。"
                        "确有具体证据缺口时再查询或委派。选择finish_search可提交当前最佳方案。\n" + self.policy.guidance)
        policy = {key: value for key, value in self.policy.to_dict().items()
                  if key not in {"weights", "guidance", "tool_guidance", "scenarios"}}
        task = {"scenario": self.scenario, "policy": policy, "quotas": self.context.quotas,
                "plan_reference": self.session_id,
                "dimensions": DIMENSIONS, "objective_weights": evaluation_weights(self.context, self.scenario),
                "attempt": self.parent["attempt"] + 1, "stalled": self.parent["stalled"],
                "best_utility": self.parent["best_result"]["utility"],
                **self.feedback_context(),
                "stages": self.proposal_stages,
                "swappable_stages": self.swappable_stages}
        if "quality_targets" in self.parent:
            task.update(event={k: v for k, v in self.parent.get("event", {}).items() if k != "reference_plan"},
                        quality_gaps=quality_gaps(self.parent["best_result"], self.parent["quality_targets"]),
                        locked_stages=[1] if self.context.locked_start else [])
            if (advice := self.triggered_advice()) and "error" not in advice["advice"]:
                task["role_advice"] = advice
        matches = self.offered_experiences
        if self.layout_session:
            seen = self.parent.get("evaluated_layouts", ())
            self.work["matched_experiences"] = [row["key"] for row in matches]
            self._save()
            task["planning_experiences"] = matches
            task["evaluated_layout_count"] = len(seen)
            if self.parent.get("quality_targets"):
                task["evaluations_left"] = self.parent["max_evaluations"] - self.parent["evaluations"]
            instructions += ("\n采用经验时填写experience_id，采纳角色建议时填写role_advice_id，另选时说明原因。"
                             "increase 表示需提高，decrease 表示需降低。当前贡献按累计布局分摊，服务系数只描述车位到目标分区的距离衰减。"
                             "按已评分动作的实际变化调整方向，勿重复已否决操作。跨阶段交换不影响阶段三累计结果。")

        def completed_proposal():
            if self.work.get("candidate"):
                return {"reason": self.work.get("decision_reason", "已提交可行候选")}
            if self.work.get("finish"):
                return {"reason": self.work.get("decision_reason", "已提交当前最佳方案")}
            return None

        def require_operation(_):
            raise ValueError("请选择一个可执行的布局修改工具，或提交当前最佳布局")

        agent_error = None
        try:
            explanation = self.runner.run(AgentSpec("PhasedDecisionMaking", instructions, PlanExplanation,
                                                     compact_evidence=True), task, tools,
                                          self.session_id + "/PhasedDecisionMaking", budget=self.budget,
                                          omit_tools=self.omitted_proposal_tools,
                                          complete_from_tools=completed_proposal,
                                          accept_output=require_operation if "quality_targets" in self.parent else None,
                                          context_progress=lambda: {
                                              "pending_operation": (self.work.get("candidate") or {}).get("operator"),
                                              "candidate_evaluated": self.work.get("evaluation") is not None,
                                              "finish_requested": bool(self.work.get("finish")),
                                              "remaining_budget": self._remaining_budget(),
                                              "weights_blocked": self.weights_blocked(),
                                              **self.feedback_context(),
                                          })
        except Exception as exc:
            if "candidate" not in self.work and not self.work.get("finish"):
                raise
            agent_error = f"{type(exc).__name__}: {exc}"
            explanation = {"reason": "依据已执行工具生成的可行候选进行评价"}
        candidate = self.work.get("candidate")
        if candidate is None and not self.work.get("finish"):
            raise ValueError("规划Agent须执行布局修改或提交最佳方案")
        if candidate is not None:
            self.evaluate_candidate()
        return {**(candidate or {"operator": "finish", "plan": self.current,
                                "weights": self.parent["best_weights"]}),
                "reason": explanation["reason"], "finish": self.work.get("finish", False),
                "stop_reason": self.work.get("stop_reason"),
                "repair_possible": self._has_layout_operations(),
                "agent_error": agent_error,
                "evaluation": self.work.get("evaluation"), "matched_experiences": [row["key"] for row in matches],
                **(self.applied_evidence() if candidate else {}),
                "repeated_diagnostics": self.work.get("repeated_diagnostics", 0),
                "ineffective_weights": len(self.work.get("ineffective_weights", ()))}
