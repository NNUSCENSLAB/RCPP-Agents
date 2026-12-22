"""RCPP-Agents 的业务协作、图记忆接入与持久运行入口。"""

from __future__ import annotations
from rcpp_core.runtime_events import emit

from dataclasses import replace
import json
import logging
import sys
import uuid
from pathlib import Path
from typing import Annotated, Any, Dict, List, Optional, TypedDict, cast, TYPE_CHECKING

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from configs.config import PlanningPhase
from configs.data_config import (
    RCPP_AGENT_MAX_WORKFLOW_ITERATIONS,
    default_checkpoint_db_path,
    path_output_multi_scenario_evaluation_agent,
    path_output_phased_decision_making_agent,
    path_output_review_agent,
    path_output_suitability_assessment_agent,
)

from rcpp_core.run_store import RunStore

from tools.rcpp_paths import default_poi_dir
from rcpp_core.graph_memory_repository import GraphMemoryRepository, decision_record_id
from rcpp_core.postgis_memory import PostGISMemoryRepository, memory_repository
from rcpp_core.execution_journal import exclusive_file, run_directory
from rcpp_core.planning_workflow import WORKFLOW_VERSION, create_planning_coordinator, make_human_review_node

if TYPE_CHECKING:
    from src.task_orchestration_agent import TaskOrchestrationAgent
    from src.environment_perception_agent import EnvironmentPerceptionAgent
    from src.suitability_assessment_agent import SuitabilityAssessmentAgent
    from src.multi_scenario_evaluation_agent import MultiScenarioEvaluationAgent
    from src.phased_decision_making_agent import PhasedDecisionMakingAgent
    from src.review_agent import ReviewAgent

logger = logging.getLogger(__name__)

_MEMORY_EVENTS_CLEAR_SOURCE = "__memory_events_clear__"
_PHASED_PRIORITY_SOURCE = "PhasedDecisionMakingAgent"
_PHASED_PRIORITY_FIELD = "priority_score"


def _area_slug(spatialite_context: Dict[str, Any]) -> str:
    area = str((spatialite_context or {}).get("area") or "").strip().lower()
    if not area:
        raise ValueError("spatialite_context['area'] is required")
    return area


def _load_progressive_memory(repository: GraphMemoryRepository, area: str,
                             excluded: List[str] | None = None, *, include_unready: bool = False) -> Dict[str, Any]:
    ids = [r["rps_id"] for r in repository.list_rps(area) if r["rps_id"] not in set(excluded or [])]
    if not ids:
        return {}
    memory, events = repository.load_progressive_context(area, ids)
    if include_unready:
        for event in events:
            rid = event["rps_id"]
            if rid in memory and event["action"] in {"refresh_scene", "refresh_semantic"}:
                memory[rid]["memory_node"].pop(f'{event["layer"]}_memory', None)
                memory[rid].get("memory_versions", {}).pop(event["layer"], None)
        return memory
    ready = {event["rps_id"] for event in events
             if event.get("layer") == "semantic" and event.get("action") == "reuse"}
    return {rps_id: record for rps_id, record in memory.items() if rps_id in ready}

# Memory update event schema
class MemoryUpdateEvent(TypedDict):
    rps_id: str
    source: str
    field: str
    value: Any


def _apply_memory_update_events_to_memory(
    memory: Dict[str, Any],
    events: List[MemoryUpdateEvent],
) -> int:
    """
    Merge update events into memory.
    """
    applied = 0
    for evt in events:
        rps_id = str(evt.get("rps_id") or "")
        if not rps_id:
            continue
        if rps_id not in memory:
            continue
        node_data = memory[rps_id]
        if not isinstance(node_data, dict):
            continue
        annotations = node_data.setdefault("agent_annotations", {})
        source = str(evt.get("source") or "")
        field = str(evt.get("field") or "")
        if not source or not field:
            continue
        annotations.setdefault(source, {})[field] = evt.get("value")
        applied += 1
    return applied


# Merge or clear memory update events using a reducer.
def _memory_update_events_reducer(
    existing: Optional[List[MemoryUpdateEvent]],
    update: Optional[List[MemoryUpdateEvent]],
) -> List[MemoryUpdateEvent]:
    left = existing or []
    if not update:
        return left
    if (
        len(update) == 1
        and str(update[0].get("source", "")) == _MEMORY_EVENTS_CLEAR_SOURCE
    ):
        return []
    return left + update


# 业务 Agent 共享的单次运行状态。
class RCPPAgentsState(TypedDict):

    # Task Orchestration Agent
    global_instruction: Dict[str, Any]
    spatialite_context: Dict[str, Any]
    scenario: str
    time_horizon: Any
    workspace_dir: Optional[str]
    year: int

    # Suitability Assessment Agent
    suitable_rps: List[Dict[str, Any]]
    suitability_evaluations: List[Any]
    suitability_summary: Dict[str, Any]
    suitability_reference: Dict[str, Any]
    retrieval_events: List[Dict[str, Any]]
    retrieval_summary: Dict[str, int]
    pending_scene_reviews: List[Dict[str, Any]]
    workflow_version: int

    # Multi-Scenario Evaluation Agent
    scenario_mcda_weights: Dict[str, float]
    scenario_weighting: Dict[str, Any]
    weight_reference: Dict[str, Any]

    # Phased Decision-Making Agent
    mcda_weights: Dict[str, float]
    phase_initial_weights: Dict[str, Dict[str, float]]
    phase_final_weights: Dict[str, Dict[str, float]]
    weight_initialization: Dict[str, Any]
    phased_strategy: Dict[str, Any]
    planning_context: Dict[str, Any]
    scored_candidates: List[Dict[str, Any]]

    # Review Agent
    review_result: Optional[Dict[str, Any]]
    final_output: Optional[Dict[str, Any]]

    # Structured review feedback into the next Multi-Scenario Evaluation Agent round.
    review_feedback: str | Dict[str, Any]

    # Memory update event channel: append via reducer; memory update node clears with sentinel.
    memory_update_events: Annotated[List[MemoryUpdateEvent], _memory_update_events_reducer]

    # Control flow
    iteration_count: int
    should_readjust_weights: bool
    workflow_status: str


# Partial state patch returned by graph nodes before merging into full state.
class RCPPAgentsStateUpdate(TypedDict, total=False):

    global_instruction: Dict[str, Any]
    spatialite_context: Dict[str, Any]
    scenario: str
    time_horizon: Any
    workspace_dir: Optional[str]
    year: int
    suitable_rps: List[Dict[str, Any]]
    suitability_evaluations: List[Any]
    suitability_summary: Dict[str, Any]
    suitability_reference: Dict[str, Any]
    retrieval_events: List[Dict[str, Any]]
    retrieval_summary: Dict[str, int]
    pending_scene_reviews: List[Dict[str, Any]]
    workflow_version: int
    scenario_mcda_weights: Dict[str, float]
    scenario_weighting: Dict[str, Any]
    weight_reference: Dict[str, Any]
    mcda_weights: Dict[str, float]
    phase_initial_weights: Dict[str, Dict[str, float]]
    phase_final_weights: Dict[str, Dict[str, float]]
    weight_initialization: Dict[str, Any]
    phased_strategy: Dict[str, Any]
    planning_context: Dict[str, Any]
    scored_candidates: List[Dict[str, Any]]
    review_result: Optional[Dict[str, Any]]
    final_output: Optional[Dict[str, Any]]
    review_feedback: str | Dict[str, Any]
    memory_update_events: List[MemoryUpdateEvent]
    iteration_count: int
    should_readjust_weights: bool
    workflow_status: str


# Build the Task Orchestration supervisor graph node callable.
def _make_task_orchestration_node(orchestrator: TaskOrchestrationAgent):
    """Parse and initialize once; explicit graph edges determine subsequent stages."""
    def node(state: RCPPAgentsState) -> RCPPAgentsStateUpdate:
        logger.info("--- [Node] Task Orchestration ---")
        status = state.get("workflow_status", "init")
        if status != "init":
            return {}

        global_instruction = state.get("global_instruction", {})
        orchestration_result = orchestrator.orchestrate(global_instruction)

        time_horizon = orchestration_result.get("time_horizon")
        year = global_instruction.get("year")
        if year is None and isinstance(time_horizon, (list, tuple)) and len(time_horizon) > 0:
            try:
                year = int(time_horizon[0])
            except (TypeError, ValueError):
                year = state.get("year", 2025)
        elif year is None:
            year = state.get("year", 2025)

        return {
            "spatialite_context": orchestration_result.get("spatialite_context", {}),
            "scenario": orchestration_result.get("scenario", state.get("scenario", "balance_oriented")),
            "time_horizon": time_horizon,
            "year": year,
            "workspace_dir": orchestration_result.get("workspace_dir")
            or global_instruction.get("workspace_dir"),
            "workflow_status": "task_orchestrated",
            "iteration_count": state.get("iteration_count", 0),
        }

    return node


# Build the Environment Perception graph node callable.
def _make_environment_perception_node(agent: EnvironmentPerceptionAgent, repository: GraphMemoryRepository):
    # Load or build scene-semantic memory from spatialite context and instruction.
    def node(state: RCPPAgentsState) -> RCPPAgentsStateUpdate:
        logger.info("--- [Node] Environment Perception Agent ---")
        spatialite_context = state.get("spatialite_context", {})
        global_instruction = state.get("global_instruction") or {}
        global_instruction = {**global_instruction,
                              "excluded_rps": global_instruction.get("excluded_rps", [])}
        if raw := global_instruction.get("comparison_raw_candidates"):
            area = _area_slug(spatialite_context)
            repository.ensure_schema()
            existing = repository.list_rps(area)
            if not existing:
                from rcpp_core.postgis_spatial import image_rows

                images = dict(image_rows(area))
                repository.upsert_rps(area, [
                    {"rps_id": row["rps_id"], "coordinates": row["coordinates"], "street_name": row.get("road"),
                     "source_images": [images[row["expected_image"]]]} for row in raw])
            elif {row["rps_id"] for row in existing} != {row["rps_id"] for row in raw}:
                raise ValueError("实验轮次的记忆范围与冻结原始车位不一致")
        return cast(
            RCPPAgentsStateUpdate,
            agent.perceive(spatialite_context, global_instruction, repository=repository),
        )

    return node


# Build the Suitability Assessment graph node callable.
def _make_suitability_assessment_node(agent: SuitabilityAssessmentAgent, repository: GraphMemoryRepository):
    # Filter RPS sites, emit suitability memory events, and set workflow status.
    def node(state: RCPPAgentsState) -> RCPPAgentsStateUpdate:
        logger.info("--- [Node] Suitability Assessment Agent ---")
        from src.suitability_assessment_agent import load_rps_gdf_for_export, export_suitability_shapefiles
        ctx = state.get("spatialite_context") or {}
        area = _area_slug(ctx)
        instruction = state.get("global_instruction") or {}
        run_id = str(instruction.get("run_id") or "unknown")
        memories = _load_progressive_memory(repository, area, instruction.get("excluded_rps"), include_unready=True)

        suitable_rps, evaluations = agent.assess_suitability(memories)
        reports = [ev.to_dict() for ev in evaluations]
        outcomes = {"suitable": "suitability_score", "unsuitable": "suitability_rejected",
                    "pending_review": "suitability_pending_review"}
        counts = dict.fromkeys(outcomes, 0)
        rule_counts = {rule: dict.fromkeys(("passed", "failed", "insufficient_evidence"), 0)
                       for rule in ("PS-1", "SE-1", "GR-1", "TF-1", "RL-1")}
        decisions = []
        for report in reports:
            status = report["status"]
            counts[status] += 1
            for rule, result in report["rule_results"].items():
                rule_counts[rule][result["status"]] += 1
            decision = {
                "area": area, "rps_id": report["rps_id"], "outcome": outcomes[status],
                "reason": status, "rules": list(report["rule_results"]),
                "memory_ids": list(report["memory_versions"].values()), "assessment": dict(report),
            }
            decision["decision_id"] = decision_record_id(run_id, decision)
            decisions.append(decision)
        eligible = {str(report["rps_id"]) for report in reports if report["status"] == "suitable"}
        candidate_ids = [str(row["id"]) for row in suitable_rps]
        if len(candidate_ids) != len(eligible) or set(candidate_ids) != eligible:
            raise ValueError("适宜候选与本轮评价记录不一致")
        repository.append_decisions(run_id, decisions)
        for report, decision in zip(reports, decisions):
            report["decision_id"] = decision["decision_id"]

        gdf = load_rps_gdf_for_export(ctx)
        if gdf is not None:
            try:
                export_suitability_shapefiles(
                    gdf,
                    evaluations,
                    path_output_suitability_assessment_agent(),
                    area,
                )
            except Exception as exc:
                logger.warning("Suitability shapefile export skipped: %s", exc)
        else:
            logger.warning(
                "RPS geometry unavailable (no usable rps_shp_path and no SpatiaLite rps layer); "
                "suitability SHP export skipped."
            )

        return {
            "suitable_rps": suitable_rps,
            "suitability_evaluations": reports,
            "suitability_summary": {"outcomes": counts, "rules": rule_counts},
            "suitability_reference": {"run_id": run_id, "area": area, "candidate_count": len(candidate_ids),
                                      "rule_versions": sorted({report["rule_version"] for report in reports})},
            "workflow_status": "suitability_assessed",
        }

    return node


# Build the Multi-Scenario Evaluation graph node callable.
def _make_multi_scenario_evaluation_node(agent: MultiScenarioEvaluationAgent, repository: GraphMemoryRepository):
    """
    Load scene-semantic store after suitability write; compute MCDA weights via LLM-AHP.
    """
    def node(state: RCPPAgentsState) -> RCPPAgentsStateUpdate:
        logger.info("--- [Node] Multi-Scenario Evaluation Agent ---")
        from src.phased_decision_making_agent import write_json_path
        from rcpp_core.planning_metrics import validate_weights
        scenario = state.get("scenario", "equity_oriented")
        iteration = state.get("iteration_count", 0)

        ctx = state.get("spatialite_context") or {}
        area = _area_slug(ctx)
        screening = state.get("suitability_summary", {})
        suitability_ref = state.get("suitability_reference")
        if suitability_ref or isinstance(repository, PostGISMemoryRepository):
            versions = (suitability_ref or {}).get("rule_versions", [])
            memory_context = {"memory_digest": json.dumps({"area": area, "screening": screening, "rule_versions": versions},
                                                           ensure_ascii=False, separators=(",", ":"))}
        else:
            memory_context = {"scene_semantic_memory": _load_progressive_memory(
                repository, area, (state.get("global_instruction") or {}).get("excluded_rps"))}

        review_fb = state.get("review_feedback", "")
        if state.get("should_readjust_weights") and review_fb:
            if isinstance(review_fb, dict):
                review_fb = json.dumps(review_fb, ensure_ascii=False, separators=(",", ":"))
            logger.info("Feeding review diagnostics into LLM-AHP weight revision (iteration %s).", iteration)
            revision_note = f"Round {iteration}. Review feedback: {review_fb}"
        else:
            revision_note = str(iteration) if iteration else ""

        weights_info = agent.determine_weights(
            scenario,
            weight_revision=iteration,
            revision_note=revision_note,
            **memory_context,
        )
        validate_weights([weights_info["scenario_mcda_weights"]] * 3)

        mse_dir = path_output_multi_scenario_evaluation_agent()
        mse_dir.mkdir(parents=True, exist_ok=True)
        try:
            write_json_path(
                mse_dir / f"llm_ahp_scenario_{scenario}_{area}_iter{iteration}.json",
                {
                    "scenario": scenario,
                    "area": area,
                    "iteration": iteration,
                    "revision_note": revision_note,
                    "llm_ahp_scenario": weights_info.get("llm_ahp_scenario"),
                },
            )
        except OSError as exc:
            logger.warning("Could not write llm_ahp_scenario JSON: %s", exc)

        return {
            "scenario_mcda_weights": weights_info["scenario_mcda_weights"],
            "scenario_weighting": weights_info["llm_ahp_scenario"],
            "weight_reference": {"scenario": scenario, "iteration": iteration, "suitability": suitability_ref},
            "workflow_status": "weights_calculated",
        }

    return node


def fixed_planning_context(state, repository):
    from rcpp_core.planning_data import context_from_runtime
    from rcpp_core.planning_metrics import FrozenPlanningContext

    instruction = state.get("global_instruction") or {}
    spatial = state.get("spatialite_context") or {}
    if state.get("planning_context"):
        context = FrozenPlanningContext.from_dict(state["planning_context"])
    else:
        suitable = state.get("suitable_rps", [])
        area = _area_slug(spatial)
        if state.get("suitability_reference") or isinstance(repository, PostGISMemoryRepository):
            memories = repository.load_bound_memories(area, state.get("suitability_evaluations", []),
                                                      (row["id"] for row in suitable))
        else:
            memories = _load_progressive_memory(repository, area, instruction.get("excluded_rps"))
        context = context_from_runtime(suitable, memories, spatial, state.get("workspace_dir"),
                                       substation_distances_path=instruction.get("substation_distances_path"),
                                       quality_inputs=instruction.get("quality_inputs"))
    if instruction.get("phase_quotas") is not None:
        if instruction.get("planning_method") != "optimize":
            raise ValueError("固定阶段配额适用于优化规划入口")
        context = replace(context, fixed_quotas=tuple(instruction["phase_quotas"]))
    return context


def planning_memory_scope(state, repository, context):
    ref = state.get("suitability_reference")
    if ref is None:
        return None
    bindings = {str(row["rps_id"]): row["decision_id"] for row in state["suitability_evaluations"]
                if row["status"] == "suitable"}
    if set(bindings) != set(context.candidate_index):
        raise ValueError("冻结候选集与本轮适宜性评价不一致")
    return ref["area"], ref["run_id"], bindings, getattr(repository, "namespace", "")


# Build the Phased Decision-Making graph node callable.
def _make_phased_decision_making_node(agent: PhasedDecisionMakingAgent, repository: GraphMemoryRepository):
    # Score candidates, select quota, emit priority memory events, and set status.
    def node(state: RCPPAgentsState) -> RCPPAgentsStateUpdate:
        logger.info("--- [Node] Phased Decision-Making Agent ---")
        from src.suitability_assessment_agent import load_rps_gdf_for_export, guess_rps_id_column
        from src.phased_decision_making_agent import write_json_path, export_phase_rps_shapefile
        suitable_rps = state.get("suitable_rps", [])
        ctx = state.get("spatialite_context") or {}
        area = _area_slug(ctx)
        scenario_mcda_weights = state.get("scenario_mcda_weights", {})
        scenario = state.get("scenario", "equity_oriented")
        time_horizon = state.get("time_horizon")
        year = int(state.get("year", 2025))
        planning_phase = (
            PlanningPhase.INITIAL_EXPLORATION
            if year <= 2026
            else PlanningPhase.RAPID_DEVELOPMENT
            if year <= 2028
            else PlanningPhase.MATURITY_OPTIMIZATION
        )
        logger.info(
            "Instruction year=%s -> planning_phase=%s. Formulating phase-by-phase plan.",
            year,
            planning_phase.value,
        )

        from rcpp_core.planning_metrics import validate_plan
        instruction = state.get("global_instruction") or {}
        run_id = str(instruction.get("run_id") or "unknown")
        iteration = state.get("iteration_count", 0)
        suitability_ref = state.get("suitability_reference")
        weight_ref = state.get("weight_reference")
        if weight_ref and weight_ref != {"scenario": scenario, "iteration": iteration, "suitability": suitability_ref}:
            raise ValueError("情景权重与当前情景或筛查版本不一致")
        if suitability_ref and (suitability_ref["run_id"], suitability_ref["area"]) != (instruction.get("round_run_id", run_id), area):
            raise ValueError("适宜性评价与当前任务或研究区不一致")
        evaluation_context = fixed_planning_context(state, repository)
        memories = {}
        if instruction.get("planning_method") == "optimize":
            from rcpp_core.planning_agent_adapter import run_optimized_decision
            memory_scope = planning_memory_scope(state, repository, evaluation_context)
            decision_result = state.get("single_decision") or run_optimized_decision(evaluation_context, scenario, instruction,
                agent=agent, scenario_weights=scenario_mcda_weights,
                scenario_weighting=state.get("scenario_weighting", {}), time_horizon=time_horizon,
                memory_scope=memory_scope, review_round=iteration, prior_scenarios=state.get("scenario_results"))
            strategy = decision_result["combined_phased_strategy"]
            validate_plan(evaluation_context, [phase["selected_rps_ids"] for phase in strategy["phases"]])
            strategy["plan_reference"] = {
                "run_id": run_id, "scenario": scenario, "iteration": iteration,
                "quotas": list(evaluation_context.quotas), "policy_version": strategy["policy_version"],
                "suitability": suitability_ref, "weights": weight_ref, "context_source": evaluation_context.source,
            }
        else:
            if suitability_ref or isinstance(repository, PostGISMemoryRepository):
                memories = repository.load_bound_memories(area, state.get("suitability_evaluations", []),
                                                          (row["id"] for row in suitable_rps))
            else:
                memories = _load_progressive_memory(repository, area, instruction.get("excluded_rps"))
            decision_result = agent.formulate_phase_planning(
                suitable_rps,
                memories,
                scenario_mcda_weights,
                scenario,
                time_horizon=time_horizon,
                spatialite_context=state.get("spatialite_context"),
                weight_revision=state.get("iteration_count", 0),
                instruction_year=year,
            )

        phased_dir = path_output_phased_decision_making_agent()
        phased_dir.mkdir(parents=True, exist_ok=True)
        iter_n = int(state.get("iteration_count", 0))
        try:
            write_json_path(
                phased_dir / f"scenario_mcda_weights_{scenario}_{area}.json",
                scenario_mcda_weights,
            )
        except OSError as exc:
            logger.warning("Could not write scenario_mcda_weights JSON: %s", exc)
        try:
            write_json_path(
                phased_dir / f"llm_ahp_phase_{scenario}_{area}_iter{iter_n}.json",
                {
                    "scenario": scenario,
                    "area": area,
                    "iteration": iter_n,
                    "phases": [
                        {
                            "phase_tag": p.get("phase_tag"),
                            "skipped": bool(
                                (p.get("phased_strategy") or {}).get("skipped")
                            ),
                            "llm_ahp_phase": p.get("llm_ahp_phase"),
                        }
                        for p in decision_result.get("phase_round", [])
                    ],
                },
            )
        except OSError as exc:
            logger.warning("Could not write llm_ahp_phase JSON: %s", exc)

        gdf = load_rps_gdf_for_export(ctx)
        id_col: Optional[str] = None
        if gdf is not None:
            id_col = guess_rps_id_column(gdf)
            if id_col is None:
                logger.warning(
                    "Could not guess RPS id column on RPS GeoDataFrame; phased SHP export may be skipped."
                )

        for pr in decision_result.get("phase_round", []):
            if pr.get("phased_strategy", {}).get("skipped"):
                continue
            tag = str(pr.get("phase_tag", "phase"))
            ids = pr.get("phased_strategy", {}).get("selected_rps_ids", [])
            if gdf is not None and id_col and ids:
                try:
                    export_phase_rps_shapefile(
                        gdf,
                        ids,
                        phased_dir / f"{scenario}_{tag}_{area}.shp",
                        id_column=id_col,
                        memories=memories,
                    )
                except Exception as exc:
                    logger.warning("Phase SHP export failed (%s): %s", tag, exc)

        cps = decision_result.get("combined_phased_strategy") or {}
        itag = str(cps.get("instruction_phase_tag", "phase1"))
        for pr in decision_result.get("phase_round", []):
            if pr.get("phase_tag") != itag or pr.get("phased_strategy", {}).get("skipped"):
                continue
            ids = pr.get("phased_strategy", {}).get("selected_rps_ids", [])
            if gdf is not None and id_col and ids:
                try:
                    export_phase_rps_shapefile(
                        gdf,
                        ids,
                        phased_dir / f"{scenario}_instruction_{itag}_{area}.shp",
                        id_column=id_col,
                        memories=memories,
                    )
                except Exception as exc:
                    logger.warning("Instruction-phase SHP export failed (%s): %s", itag, exc)
            break

        mem_cands = decision_result.get("scored_candidates_memory", [])
        events: List[MemoryUpdateEvent] = []
        for cand in mem_cands:
            events.append({
                "rps_id": cand["rps_id"],
                "source": "PhasedDecisionMakingAgent",
                "field": "priority_score",
                "value": cand.get("overall_priority_score", 0.0),
            })

        return {
            "phased_strategy": decision_result["combined_phased_strategy"],
            "planning_context": evaluation_context.to_dict(),
            "scored_candidates": mem_cands,
            "mcda_weights": decision_result.get("mcda_weights", {}),
            "phase_initial_weights": decision_result["phase_initial_weights"],
            "phase_final_weights": decision_result["phase_final_weights"],
            "weight_initialization": decision_result.get("weight_initialization", {}),
            "memory_update_events": events,
            "workflow_status": "decision_made",
        }

    return node


# Build the Memory Update graph node callable.
def _make_memory_update_node(repository: GraphMemoryRepository):
    """
    Updates phased priority score events to scene-semantic memory.
    """
    def node(state: RCPPAgentsState) -> RCPPAgentsStateUpdate:
        logger.info("--- [Node] Memory Update ---")
        raw = state.get("memory_update_events", [])
        events = [
            e
            for e in raw
            if str(e.get("source", "")) == _PHASED_PRIORITY_SOURCE
            and str(e.get("field", "")) == _PHASED_PRIORITY_FIELD
        ]
        if not events:
            state_patch: RCPPAgentsStateUpdate = {"workflow_status": "memory_updated"}
            if raw:
                logger.warning(
                    "Memory update: no phased priority_score events in channel (%s raw); clearing.",
                    len(raw),
                )
                state_patch["memory_update_events"] = [
                    {
                        "rps_id": "",
                        "source": _MEMORY_EVENTS_CLEAR_SOURCE,
                        "field": "",
                        "value": None,
                    }
                ]
            return state_patch

        ctx = state.get("spatialite_context") or {}
        area = _area_slug(ctx)
        run_id = str((state.get("global_instruction") or {}).get("run_id") or "unknown")
        repository.append_decisions(run_id, [
            {"area": area, "rps_id": event["rps_id"], "outcome": "priority_scored",
             "reason": str(event["value"]), "rules": ["phased_priority"], "fact_ids": []}
            for event in events
        ])
        logger.info("Memory update: persisted %s phased decisions (of %s raw).", len(events), len(raw))

        return {
            "memory_update_events": [
                {
                    "rps_id": "",
                    "source": _MEMORY_EVENTS_CLEAR_SOURCE,
                    "field": "",
                    "value": None,
                }
            ],
            "workflow_status": "memory_updated",
        }

    return node


# Build the Review graph node callable with iteration capacity for weight readjust.
def _make_review_node(agent: ReviewAgent, max_iterations: int, repository: GraphMemoryRepository):
    # Run metrics-based review, set retry flags, and bump iteration count.
    def node(state: RCPPAgentsState) -> RCPPAgentsStateUpdate:
        logger.info("--- [Node] Review Agent ---")
        from src.review_agent import write_review_metrics_json
        from rcpp_core.planning_metrics import FrozenPlanningContext, evaluation_weights, validate_plan
        strategy = state.get("phased_strategy", {})
        candidates = state.get("scored_candidates", [])
        iteration_count = state.get("iteration_count", 0)

        ctx = state.get("spatialite_context") or {}
        area = _area_slug(ctx)
        scenario = state.get("scenario", "equity_oriented")
        evaluation_context = FrozenPlanningContext.from_dict(state["planning_context"])
        ref = strategy.get("plan_reference")
        if ref:
            if ref["scenario"] != scenario or strategy["scenario"] != scenario:
                raise ValueError("复核方案与当前情景不一致")
            instruction = state.get("global_instruction") or {}
            if (ref["run_id"] != str(instruction.get("run_id") or "unknown")
                    or ref["iteration"] != iteration_count
                    or ref["suitability"] != state.get("suitability_reference")
                    or ref["weights"] != state.get("weight_reference")
                    or ref["policy_version"] != strategy["policy_version"]
                    or ref["context_source"] != evaluation_context.source
                    or ref["quotas"] != list(evaluation_context.quotas)):
                raise ValueError("复核方案与当前筛查、权重、搜索轮次或配额不一致")
            validate_plan(evaluation_context, [phase["selected_rps_ids"] for phase in strategy["phases"]])
        poi_raw = ctx.get("poi_dir")
        if poi_raw:
            poi_dir = Path(poi_raw)
        else:
            poi_dir = default_poi_dir(state.get("workspace_dir"))
        existing_rcp_raw = ctx.get("existing_rcp")
        existing_rcp = Path(existing_rcp_raw) if existing_rcp_raw else None
        review_result = agent.evaluate_outcomes(
            strategy,
            candidates,
            poi_dir=poi_dir,
            existing_rcp=existing_rcp,
            phased_planning_dir=path_output_phased_decision_making_agent(),
            phased_planning_area=area,
            review_attempt=iteration_count,
            max_readjust_rounds=max_iterations,
            evaluation_context=evaluation_context,
            task=((state.get("global_instruction") or {}).get("planning_tasks") or {}).get(scenario),
        )
        passed = review_result["passed"]
        should_retry = bool(review_result.get("readjust_scheduled")) and not passed and iteration_count < max_iterations
        metrics = review_result.get("metrics", {})
        feedback = {"plan_reference": ref, "status": "passed" if passed else "retry" if should_retry else "ended",
                    "score": float(review_result.get("comprehensive_score", 0.0)),
                    "threshold": review_result.get("threshold", 0.6),
                    "metrics": {key: metrics[key] for key in evaluation_weights(evaluation_context, scenario)
                                if key in metrics},
                    "issues": review_result.get("issues", []), "quality_gaps": review_result.get("quality_gaps", [])}
        if should_retry:
            feedback["target"] = "MultiScenarioEvaluation"
        emit("review.result", **{k: feedback[k] for k in ("status", "score", "metrics", "issues", "quality_gaps")})
        review_result.update(plan_reference=ref, handoff=feedback)
        try:
            rdir = path_output_review_agent()
            rdir.mkdir(parents=True, exist_ok=True)
            write_review_metrics_json(
                rdir / f"review_metrics_{scenario}_{area}_round{iteration_count + 1}.json",
                review_result,
            )
        except OSError as exc:
            logger.warning("Review metrics JSON export failed: %s", exc)

        return {
            "review_result": review_result,
            "review_feedback": feedback if should_retry else "",
            "should_readjust_weights": should_retry,
            "iteration_count": iteration_count + 1,
            "workflow_status": "review_completed" if passed or not should_retry else "review_failed_retry",
        }

    return node


# Graph construction
def create_rcpp_workflow(
    task_orchestration_agent: TaskOrchestrationAgent,
    environment_perception_agent: EnvironmentPerceptionAgent,
    suitability_assessment_agent: SuitabilityAssessmentAgent,
    multi_scenario_evaluation_agent: MultiScenarioEvaluationAgent,
    phased_decision_making_agent: PhasedDecisionMakingAgent,
    review_agent: ReviewAgent,
    max_iterations: int,
    repository: GraphMemoryRepository,
    store: RunStore | None = None,
) -> Any:
    """组织业务阶段、人工复核与规划反馈循环。"""
    return create_planning_coordinator({
        "TaskOrchestration": _make_task_orchestration_node(task_orchestration_agent),
        "EnvironmentPerception": _make_environment_perception_node(environment_perception_agent, repository),
        "HumanReview": make_human_review_node(repository),
        "SuitabilityAssessment": _make_suitability_assessment_node(suitability_assessment_agent, repository),
        "MultiScenarioEvaluation": _make_multi_scenario_evaluation_node(multi_scenario_evaluation_agent, repository),
        "PhasedDecisionMaking": _make_phased_decision_making_node(phased_decision_making_agent, repository),
        "MemoryUpdate": _make_memory_update_node(repository),
        "Review": _make_review_node(review_agent, max_iterations, repository),
    }, store=store, reducers={"memory_update_events": _memory_update_events_reducer})


# Public workflow runtime used by the CLI.
class RCPPAgents:

    def __init__(self, max_iterations: Optional[int] = None, store: RunStore | None = None, *, memory_namespace=""):
        from src.task_orchestration_agent import TaskOrchestrationAgent
        from src.environment_perception_agent import EnvironmentPerceptionAgent
        from src.suitability_assessment_agent import SuitabilityAssessmentAgent
        from src.multi_scenario_evaluation_agent import MultiScenarioEvaluationAgent
        from src.phased_decision_making_agent import PhasedDecisionMakingAgent
        from src.review_agent import ReviewAgent
        self._owns_store = store is None
        self._store = store if store is not None else RunStore(default_checkpoint_db_path())

        self.max_iterations = (
            max_iterations
            if max_iterations is not None
            else RCPP_AGENT_MAX_WORKFLOW_ITERATIONS
        )
        self.task_orchestration_agent = TaskOrchestrationAgent()
        self.environment_perception_agent = EnvironmentPerceptionAgent()
        self.suitability_assessment_agent = SuitabilityAssessmentAgent()
        self.multi_scenario_evaluation_agent = MultiScenarioEvaluationAgent()
        self.phased_decision_making_agent = PhasedDecisionMakingAgent()
        self.review_agent = ReviewAgent()
        self._memory_repository = memory_repository(namespace=memory_namespace) if memory_namespace else memory_repository()

        self.workflow = create_rcpp_workflow(
            self.task_orchestration_agent,
            self.environment_perception_agent,
            self.suitability_assessment_agent,
            self.multi_scenario_evaluation_agent,
            self.phased_decision_making_agent,
            self.review_agent,
            self.max_iterations,
            self._memory_repository,
            store=self._store,
        )
        logger.info("RCPP-Agents multi-agent architecture initialized.")

    def run(
        self,
        global_instruction: Optional[Dict[str, Any]] = None,
        thread_id: Optional[str] = None,
        review_response: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Execute the RCPP-Agents.

        If *thread_id* refers to an existing, non-terminal checkpoint the
        workflow resumes from where it left off.  Otherwise a
        fresh run is started from *global_instruction*.
        """
        tid = thread_id or uuid.uuid4().hex
        with exclusive_file(run_directory(tid) / "runtime.lock"):
            return self._run_locked(global_instruction, tid, review_response)

    def _run_locked(self, global_instruction, tid, review_response):
        def execute(architecture, initial=None):
            if architecture == "single-agent":
                from rcpp_core.single_agent import run_single
                return run_single(self, tid, initial, review_response)
            return self.workflow.run(tid, initial, review_response=review_response,
                                     max_steps=max(100, 20 * (self.max_iterations + 1)))

        existing = self.workflow.snapshot(tid)
        if existing:
            architecture = existing["state"]["global_instruction"].get("architecture", "rcpp-agents")
            if existing["status"] == "completed" and review_response is None:
                snapshot = existing
            else:
                if existing["state"].get("workflow_version") != WORKFLOW_VERSION:
                    raise ValueError("此任务使用旧版交接协议，请用该任务的原版本续跑")
                logger.info("Resuming RCPP-Agents from checkpoint; thread_id=%s", tid)
                snapshot = execute(architecture)
        else:
            if review_response is not None:
                raise ValueError("No pending workflow is available for this review response")
            if global_instruction is None:
                raise ValueError(
                    "global_instruction is required when starting a new run "
                    "(no resumable checkpoint found for thread_id=%s)." % tid
                )
            global_instruction = dict(global_instruction)
            global_instruction.setdefault("run_id", tid)
            architecture = global_instruction.get("architecture", "rcpp-agents")
            logger.info("Starting the RCPP-Agents; thread_id=%s instruction=%s", tid, global_instruction)

            initial_state = {
                "global_instruction": global_instruction,
                "scenario": global_instruction.get("scenario", "equity_oriented"),
                "time_horizon": global_instruction.get("time_horizon"),
                "workspace_dir": global_instruction.get("workspace_dir"),
                "spatialite_context": {},
                "year": global_instruction.get("year", 2025),
                "suitable_rps": [],
                "suitability_evaluations": [],
                "suitability_summary": {},
                "retrieval_events": [],
                "retrieval_summary": {},
                "scenario_mcda_weights": {},
                "scenario_weighting": {},
                "mcda_weights": {},
                "phase_initial_weights": {},
                "phase_final_weights": {},
                "weight_initialization": {},
                "phased_strategy": {},
                "scored_candidates": [],
                "review_result": None,
                "final_output": None,
                "review_feedback": "",
                "memory_update_events": [],
                "should_readjust_weights": False,
                "iteration_count": 0,
                "workflow_status": "init",
                "workflow_version": WORKFLOW_VERSION,
                "pending_scene_reviews": [],
            }
            snapshot = execute(architecture, initial_state)

        result_state = snapshot["state"]
        pending_interrupts = [snapshot["pending_review"]] if snapshot.get("pending_review") else []
        final_output = {
            "status": "awaiting_review" if pending_interrupts else
                      "paused" if snapshot["status"] == "running" else result_state.get("workflow_status"),
            "pending_reviews": pending_interrupts,
            "iterations": result_state.get("iteration_count"),
            "phased_strategy": result_state.get("phased_strategy"),
            "scored_candidates": result_state.get("scored_candidates"),
            "mcda_weights": result_state.get("mcda_weights"),
            "scenario_mcda_weights": result_state.get("scenario_mcda_weights", {}),
            "phase_initial_weights": result_state.get("phase_initial_weights", {}),
            "phase_final_weights": result_state.get("phase_final_weights", {}),
            "weight_initialization": result_state.get("weight_initialization", {}),
            "review_result": result_state.get("review_result"),
            "retrieval_events": result_state.get("retrieval_events", []),
            "retrieval_summary": result_state.get("retrieval_summary", {}),
            "suitability_evaluations": result_state.get("suitability_evaluations", []),
            "suitability_summary": result_state.get("suitability_summary", {}),
            "thread_id": tid,
            "runtime": architecture, "stage_trace": snapshot["events"],
            "scenario_results": result_state.get("scenario_results", {}),
            **({"planning_context": result_state.get("planning_context")}
               if result_state["global_instruction"].get("planning_tasks") else {}),
        }

        logger.info("RCPP-Agents finished.")
        return final_output

    def close(self):
        if getattr(self, "_owns_store", False):
            self._store.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def get_run_state(self, thread_id: str) -> Dict[str, Any]:
        """
        Return the latest checkpoint state for thread_id.
        """
        return self.workflow.snapshot(thread_id).get("state", {})

    def get_run_history(self, thread_id: str) -> List[Dict[str, Any]]:
        """
        Return all checkpoint snapshots for *thread_id*.
        """
        config = {"configurable": {"thread_id": thread_id}}
        return list(self.workflow.get_state_history(config))
