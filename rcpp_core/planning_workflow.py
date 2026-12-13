"""业务阶段调度与人工复核接口。"""
from __future__ import annotations

from typing import Any, Callable, Mapping
from rcpp_core.execution_journal import fingerprint
from rcpp_core.graph_memory_repository import assess_scene
from rcpp_core.run_store import AwaitingReview, RunStore, StageCoordinator

WORKFLOW_VERSION = 6


def validate_review(payload: Mapping[str, Any], pending: list[dict[str, Any]],
                    token: str) -> list[dict[str, Any]]:
    if not isinstance(payload, Mapping) or payload.get("review_token") != token:
        raise ValueError("review_token does not match the pending review")
    reviewer = payload.get("reviewer")
    if not isinstance(reviewer, str) or not reviewer.strip():
        raise ValueError("reviewer is required")
    decisions = payload.get("decisions")
    if not isinstance(decisions, list) or not all(isinstance(d, dict) for d in decisions):
        raise ValueError("decisions must be a list of objects")
    expected = {str(e["rps_id"]) for e in pending}
    ids = [str(d.get("rps_id") or "") for d in decisions]
    if len(ids) != len(set(ids)) or set(ids) != expected:
        raise ValueError("Provide exactly one decision for every pending RPS")
    for decision in decisions:
        if not isinstance(decision.get("note"), str) or not decision["note"].strip():
            raise ValueError("Every decision requires a note explaining its evidence")
        if decision.get("action") not in {"exclude", "correct_scene"}:
            raise ValueError("action must be exclude or correct_scene")
        if decision["action"] == "correct_scene":
            memory = decision.get("scene_memory")
            if not isinstance(memory, dict) or assess_scene(memory).state != "fresh":
                raise ValueError("correct_scene requires a complete and consistent Scene memory")
            images = decision.get("source_images")
            if not isinstance(images, list) or not images or not all(isinstance(x, str) and x.strip() for x in images):
                raise ValueError("correct_scene requires source_images")
    return decisions


def make_human_review_node(repository: Any):
    class HumanReview:
        def __call__(self, state):
            pending = state.get("pending_scene_reviews") or []
            if not pending:
                return {}
            instruction = state["global_instruction"]
            area = state["spatialite_context"]["area"]
            token = fingerprint({"run_id": instruction["run_id"], "area": area, "pending": pending})
            return AwaitingReview({"kind": "scene_review", "run_id": instruction["run_id"], "area": area,
                                   "review_token": token, "pending": pending,
                                   "actions": ["exclude", "correct_scene"]})

        def resume(self, state, payload):
            return apply_review(state, payload)

    def apply_review(state, payload):
        pending = state.get("pending_scene_reviews") or []
        if not pending:
            return {}
        instruction = state["global_instruction"]
        run_id = instruction["run_id"]
        area = state["spatialite_context"]["area"]
        token = fingerprint({"run_id": run_id, "area": area, "pending": pending})
        decisions = validate_review(payload, pending, token)
        # Validate the whole submission before performing any side effects.
        excluded = set(instruction.get("excluded_rps") or [])
        rows = []
        for decision in decisions:
            rid = decision["rps_id"]
            identity = fingerprint({"run_id": run_id, "decision": decision, "reviewer": payload["reviewer"]})
            if decision["action"] == "exclude":
                excluded.add(rid)
            else:
                repository.append_scene_memory(
                    area, rid, decision["scene_memory"], memory_id=f"manual-{identity}",
                    evidence_source=f"human_review:{payload['reviewer']}:{decision['note']}",
                    source_images=decision["source_images"], base_model="human_review", adapter_version="none",
                )
            rows.append({"area": area, "rps_id": rid, "decision_id": f"review-{identity}",
                         "outcome": decision["action"], "reason": f"{payload['reviewer']}: {decision['note']}",
                         "rules": ["manual_scene_review"], "fact_ids": [], "fact_kinds": ["scene"]})
        repository.append_decisions(run_id, rows)
        return {"global_instruction": {**instruction, "excluded_rps": sorted(excluded)},
                "pending_scene_reviews": [], "workflow_status": "scene_review_resolved"}
    return HumanReview()


def scenario_nodes(nodes):
    assess, review = nodes["SuitabilityAssessment"], nodes["Review"]

    def start(instruction, scenario):
        return {**instruction, "scenario": scenario, "run_id": f"{instruction['round_run_id']}.{scenario}"}

    def shared_assessment(state):
        patch = assess(state)
        instruction = state.get("global_instruction") or {}
        if scenarios := instruction.get("scenarios"):
            instruction = {**instruction, "round_run_id": instruction["run_id"]}
            patch.update(global_instruction=start(instruction, scenarios[0]), scenario=scenarios[0], scenario_results={})
        return patch

    def branch_review(state):
        patch = review(state)
        instruction = state.get("global_instruction") or {}
        scenarios = instruction.get("scenarios")
        patch["single_decision"] = None
        if not scenarios or patch.get("should_readjust_weights"):
            return patch
        current = state["scenario"]
        results = {**state["scenario_results"], current: {"status": patch.get("workflow_status"),
                   "phased_strategy": state["phased_strategy"], "review_result": patch.get("review_result")}}
        index = scenarios.index(current) + 1
        patch.update(scenario_results=results, has_next_scenario=index < len(scenarios))
        if patch["has_next_scenario"]:
            following = scenarios[index]
            context = {k: v for k, v in (state.get("planning_context") or {}).items() if k not in {"locked_start", "excluded_ids"}}
            patch.update(scenario=following, global_instruction=start(instruction, following), planning_context=context,
                         iteration_count=0, review_feedback="", should_readjust_weights=False,
                         scenario_mcda_weights={}, scenario_weighting={}, phased_strategy={}, review_result=None)
        return patch

    def metered(handler):
        def run(state):
            from rcpp_core.task_usage import usage_section
            with usage_section("planning"):
                return handler(state)
        return run

    planning = {name: metered(nodes[name]) for name in ("MultiScenarioEvaluation", "PhasedDecisionMaking", "MemoryUpdate")}
    return {**nodes, **planning, "SuitabilityAssessment": shared_assessment, "Review": metered(branch_review)}


def create_planning_coordinator(nodes: Mapping[str, Callable], *, store: RunStore | None = None, reducers=None):
    nodes = scenario_nodes(nodes)
    transitions = {
        "TaskOrchestration": "EnvironmentPerception",
        "EnvironmentPerception": lambda s: "HumanReview" if s.get("pending_scene_reviews") else "SuitabilityAssessment",
        "HumanReview": "EnvironmentPerception",
        "SuitabilityAssessment": "MultiScenarioEvaluation",
        "MultiScenarioEvaluation": "PhasedDecisionMaking",
        "PhasedDecisionMaking": "MemoryUpdate",
        "MemoryUpdate": "Review",
        "Review": lambda s: "MultiScenarioEvaluation" if s.get("should_readjust_weights") or s.get("has_next_scenario") else None,
    }
    return StageCoordinator(nodes, transitions, "TaskOrchestration", store or RunStore(),
                            definition={"runtime_version": WORKFLOW_VERSION}, reducers=reducers)
