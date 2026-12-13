"""
Suitability Assessment Agent: aligns rules with the environment
and scores each RPS for RCP deployment suitability.
"""

import logging
import math
import re
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import geopandas as gpd
import pandas as pd

from configs.data_config import DEFAULT_SPATIALITE_TABLES
from rcpp_core.graph_memory_repository import normalize_scene

logger = logging.getLogger(__name__)

_GEO_IO_ENGINE = "pyogrio"
SUITABILITY_RULE_VERSION = "2026-12-07"
_RULE_SOURCES = {
    "PS-1": "研究设定：统一车位范围和街景可见条件",
    "SE-1": "研究设定：功能区类别和周边环境评分",
    "GR-1": "研究设定：接网距离评分；GB/T 51313—2018 第 5.2 节",
    "TF-1": "《南京市停车场建设和管理办法》第三十至三十二条；研究设定：通勤强度评分",
    "RL-1": "《南京市停车场建设和管理办法》第三十二条",
}
_GRID_LIMIT_M = 5000


# Metadata for one suitability rule and its evaluator method name on the RuleEnvironmentAlignment engine.
@dataclass
class Rule:
    rule_id: str
    dimension: str
    description: str
    evaluation_function: str

    # Serialize rule metadata for logging or downstream payloads.
    def to_dict(self) -> Dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "dimension": self.dimension,
            "description": self.description,
        }


# Outcome of applying one rule to extracted features for a single RPS.
@dataclass
class RuleEvaluationResult:
    """
    Per-rule decision, score, rationale, and evidence.
    """
    rule_id: str
    satisfied: bool | None
    score: float
    reasoning: str
    evidence: Dict[str, Any] = field(default_factory=dict)
    hard_constraint: bool = True

    @property
    def status(self) -> str:
        if self.satisfied is None:
            return "insufficient_evidence"
        return "passed" if self.satisfied else "failed"

    # Serialize one rule outcome including evidence snippets.
    def to_dict(self) -> Dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "satisfied": self.satisfied,
            "status": self.status,
            "rule_version": SUITABILITY_RULE_VERSION,
            "source": _RULE_SOURCES.get(self.rule_id),
            "constraint": self.hard_constraint,
            "score": self.score,
            "reasoning": self.reasoning,
            "evidence": self.evidence,
        }


# Assessment and scoring of environment-rule alignment for RPSs.
@dataclass
class SuitabilityEvaluationResult:
    """
    Comprehensive summary for a single RPS: applicable indicators, average score, rule mapping, and list of violations.
    """

    rps_id: str
    is_suitable: bool
    overall_score: float
    rule_results: Dict[str, RuleEvaluationResult]
    violated_rules: List[str]
    coordinates: List[float]
    street_view_images: List[str] = field(default_factory=list)
    timestamp: datetime = field(default_factory=datetime.now)
    memory_versions: Dict[str, str] = field(default_factory=dict)
    semantic_reasoning: Optional[str] = None

    @property
    def pending_rules(self) -> List[str]:
        return [key for key, rule in self.rule_results.items()
                if rule.hard_constraint and rule.satisfied is None]

    @property
    def status(self) -> str:
        if self.violated_rules:
            return "unsuitable"
        return "suitable" if self.is_suitable else "pending_review"

    # Serialize full per-RPS suitability result for checkpoints.
    def to_dict(self) -> Dict[str, Any]:
        return {
            "rps_id": self.rps_id,
            "is_suitable": self.is_suitable,
            "status": self.status,
            "rule_version": SUITABILITY_RULE_VERSION,
            "pending_rules": self.pending_rules,
            "memory_versions": self.memory_versions,
            "semantic_reasoning": self.semantic_reasoning,
            "overall_score": self.overall_score,
            "rule_results": {k: v.to_dict() for k, v in self.rule_results.items()},
            "violated_rules": self.violated_rules,
            "coordinates": self.coordinates,
            "street_view_images": list(self.street_view_images),
            "timestamp": self.timestamp.isoformat(),
        }


# Rule-based engine that maps scene-semantic features to scores per RPS.
class RuleEnvironmentAlignmentEngine:
    """
    Two-stage flow: extract compact features from memory, then run each rule
    evaluator and aggregate into a single SuitabilityEvaluationResult.
    """

    # Load the built-in rule table used for every evaluate call.
    def __init__(self) -> None:
        self.rules = self._initialize_rules()

    # Build the rule set.
    def _initialize_rules(self) -> Dict[str, Rule]:
        return {
            "PS-1": Rule(
                "PS-1",
                "Physical Space",
                "Ensuring sufficient width and length for equipment installation without obstructions.",
                "evaluate_physical_space",
            ),
            "SE-1": Rule(
                "SE-1",
                "Surrounding Environment",
                "Ensuring compatibility with surrounding building types (e.g., noise mitigation for residential, high density for commercial).",
                "evaluate_surrounding_environment",
            ),
            "GR-1": Rule(
                "GR-1",
                "Power Grid",
                "Ensuring reliable grid connection and voltage stability within permissible limits.",
                "evaluate_power_grid",
            ),
            "TF-1": Rule(
                "TF-1",
                "Traffic",
                "Ensuring ease of vehicle ingress/egress; equipment must not block evacuation routes.",
                "evaluate_traffic",
            ),
            "RL-1": Rule(
                "RL-1",
                "Regulation",
                "Adhering to zoning laws; strictly prohibited in restricted zones (e.g., school vicinities).",
                "evaluate_regulation",
            ),
        }

    def extract_features(self, memory: Dict[str, Any]) -> Dict[str, Any]:
        semantic = memory.get("semantic_memory") or {}
        facts = semantic.get("rule_facts") or {}
        return {
            "scene": normalize_scene(memory.get("scene_memory") or {}),
            "semantic": semantic,
            "labels": facts.get("labels") or {},
            "evidence": facts.get("evidence") or {},
            "images": list(memory.get("street_view_images") or []),
        }

    def evaluate_physical_space(self, features: Dict[str, Any]) -> RuleEvaluationResult:
        scene = features["scene"]
        clearance = scene.get("clearance_visual_assessment")
        flags = {name: scene.get(name) for name in (
            "has_ground_obstacle", "has_existing_RCP", "is_functional_zone"
        )}
        evidence = {**flags, "uniform_stall_footprint": True,
                    "clearance_visual_assessment": clearance, "images": features["images"],
                    "observation": scene.get("scene_reasoning")}
        if clearance is False or flags["has_existing_RCP"] is True or flags["is_functional_zone"] is True:
            return RuleEvaluationResult("PS-1", False, 0, "不满足场景部署条件。", evidence)
        if clearance is not True:
            return RuleEvaluationResult("PS-1", None, 0, "缺少车位净空的街景证据。", evidence)
        return RuleEvaluationResult("PS-1", True, 1, "可见净空满足统一车位范围假设。", evidence)

    def evaluate_surrounding_environment(self, features: Dict[str, Any]) -> RuleEvaluationResult:
        zone = features["labels"].get("functional_zone")
        legacy = str(features["semantic"].get("functional_zone_type") or "").lower()
        if not zone:
            if "commercial-oriented" in legacy:
                zone = "commercial_oriented"
            elif "residential" in legacy:
                zone = "residential_oriented"
            elif "mixed" in legacy:
                zone = "mixed_functional"
            elif "low density" in legacy:
                zone = "low_density"
        evidence = {"functional_zone": zone, "legacy_observation": legacy,
                    "residential_count_1km": features["evidence"].get("residential_count_1km"),
                    "commercial_count_1km": features["evidence"].get("commercial_count_1km")}
        if not zone:
            return RuleEvaluationResult("SE-1", None, 0, "缺少功能区分类证据。", evidence, hard_constraint=False)
        score = {"residential_oriented": 1.0, "commercial_oriented": 1.0,
                 "mixed_functional": 0.8, "low_density": 0.7}.get(zone, 0.7)
        return RuleEvaluationResult("SE-1", True, score, "按功能区类别评价周边环境。", evidence, hard_constraint=False)

    def evaluate_power_grid(self, features: Dict[str, Any]) -> RuleEvaluationResult:
        facts = features["evidence"]
        distance = facts.get("grid_distance_m")
        if "grid_distance_m" not in facts:
            legacy = str(features["semantic"].get("grid_accessibility") or "")
            match = re.search(r"\bDist[=:]?\s*(\d+(?:\.\d+)?)\s*m\b", legacy, re.IGNORECASE)
            distance = float(match.group(1)) if match else None
        valid = (isinstance(distance, (int, float)) and not isinstance(distance, bool)
                 and math.isfinite(distance) and distance >= 0)
        evidence = {"grid_distance_m": distance if valid else None, "unit": "m",
                    "study_limit_m": _GRID_LIMIT_M}
        if not valid:
            return RuleEvaluationResult("GR-1", None, 0, "缺少可核查的接网距离。", evidence)
        if distance > _GRID_LIMIT_M:
            return RuleEvaluationResult("GR-1", False, 0, "接网距离超过本研究采用的 5,000 米上限。", evidence)
        score = next((value for limit, value in ((500, 1.0), (1000, 0.9), (2000, 0.7))
                      if distance <= limit), 0.5)
        return RuleEvaluationResult("GR-1", True, score, "接网距离满足研究设定。", evidence)

    def evaluate_traffic(self, features: Dict[str, Any]) -> RuleEvaluationResult:
        flow = features["labels"].get("commuting_flow")
        legacy = str(features["semantic"].get("commuting_flow") or "").lower()
        if not flow:
            flow = next((level for level in ("high", "medium", "low") if level in legacy), None)
        observation = features["scene"].get("traffic_observation")
        evidence = {"commuting_flow": flow, "total_flow": features["evidence"].get("total_flow"),
                    "observation": observation, "images": features["images"],
                    "scene_reasoning": features["scene"].get("scene_reasoning")}
        if isinstance(observation, dict):
            grounded = observation.get("image") in features["images"] and bool(observation.get("observation"))
            if not grounded or observation.get("status") not in {"clear", "conflict"}:
                return RuleEvaluationResult("TF-1", None, 0, "通行观察需要可复核的街景依据。", evidence)
            if observation["status"] == "conflict":
                return RuleEvaluationResult("TF-1", False, 0, "车位与通行空间存在可见冲突。", evidence)
        evidence["traffic_conflict_checked"] = isinstance(observation, dict)
        score = {"high": 0.85, "medium": 1.0, "low": 0.9}.get(flow, 0.8)
        reason = "记录街景通行证据及通勤强度。" if flow in {"high", "medium", "low"} else "按街景观察核查通行，通勤强度未知。"
        return RuleEvaluationResult("TF-1", True, score, reason, evidence,
                                    hard_constraint=evidence["traffic_conflict_checked"])

    def evaluate_regulation(self, features: Dict[str, Any]) -> RuleEvaluationResult:
        facts = features["evidence"]
        count = facts.get("sensitive_count_100m")
        legacy = str(features["semantic"].get("sensitive_constraints") or "")
        observation = features["semantic"].get("restricted_facility_observation")
        evidence = {"sensitive_count_100m": count, "legacy_observation": legacy,
                    "facility_observation": observation}
        if isinstance(observation, dict):
            if not observation.get("source") or observation.get("status") not in {"clear", "conflict"}:
                return RuleEvaluationResult("RL-1", None, 0, "限制设施观察缺少可核查来源。", evidence)
            if observation["status"] == "conflict":
                if not observation.get("facility_type") or not observation.get("location_reference"):
                    return RuleEvaluationResult("RL-1", None, 0, "缺少限制设施类别或门前路段证据。", evidence)
                return RuleEvaluationResult("RL-1", False, 0, "设施与车位路段存在已核实的规则冲突。", evidence)
            return RuleEvaluationResult("RL-1", True, 1, "设施位置证据支持通过。", evidence)
        if count == 0 or ("sensitive_count_100m" not in facts
                          and re.match(r"^(?:no risk|none)\b", legacy, re.IGNORECASE)):
            return RuleEvaluationResult("RL-1", True, 1, "现有资料未检出需进一步核对的设施。", evidence)
        return RuleEvaluationResult("RL-1", None, 0, "需要核对限制设施类别与对应路段。", evidence)

    def align_rules_with_features(self, features: Dict[str, Any]) -> Dict[str, RuleEvaluationResult]:
        """
        Stage 2: Rule-environment alignment.
        """
        results: Dict[str, RuleEvaluationResult] = {}
        for rule_id, rule in self.rules.items():
            eval_func = getattr(self, rule.evaluation_function)
            results[rule_id] = eval_func(features)
        return results

    def evaluate(self, rps_id: str, coordinates: List[float], memory: Dict[str, Any]) -> SuitabilityEvaluationResult:
        """
        Execute suitability assessment for RPSs.
        """
        features = self.extract_features(memory)
        rule_results = self.align_rules_with_features(features)

        all_satisfied = all(res.satisfied is True for res in rule_results.values() if res.hard_constraint)
        overall_score = (
            sum(res.score for res in rule_results.values()) / len(rule_results) if rule_results else 0.0
        )
        violated_rules = [rid for rid, res in rule_results.items() if res.hard_constraint and res.satisfied is False]

        return SuitabilityEvaluationResult(
            rps_id=rps_id,
            is_suitable=all_satisfied,
            overall_score=overall_score,
            rule_results=rule_results,
            violated_rules=violated_rules,
            coordinates=coordinates,
            semantic_reasoning=features["semantic"].get("semantic_reasoning"),
        )


class SuitabilityAssessmentAgent:

    def __init__(self) -> None:
        self.engine = RuleEnvironmentAlignmentEngine()

    def assess_suitability(
        self, scene_semantic_memory: Dict[str, Any]
    ) -> Tuple[List[Dict[str, Any]], List[SuitabilityEvaluationResult]]:
        """
        Evaluate each RPS in the Environment Perception Agent's output.
        """
        print("Suitability Assessment Agent running...", flush=True)
        logger.info("Suitability Assessment Agent: evaluating %s RPSs.", len(scene_semantic_memory))

        suitable_rps: List[Dict[str, Any]] = []
        evaluations: List[SuitabilityEvaluationResult] = []

        for rps_id, memory_obj in scene_semantic_memory.items():
            coords = memory_obj.get("coordinates", [0.0, 0.0])
            memory_data = memory_obj.get("memory_node", {}) if "memory_node" in memory_obj else memory_obj

            imgs = memory_obj.get("street_view_images")
            if isinstance(imgs, list):
                sv = [str(x) for x in imgs]
            else:
                sv = []
            result = self.engine.evaluate(rps_id, coords, {**memory_data, "street_view_images": sv})
            result = replace(result, street_view_images=sv,
                             memory_versions=dict(memory_obj.get("memory_versions") or {}))
            evaluations.append(result)

            if result.is_suitable:
                suitable_rps.append(
                    {
                        "id": rps_id,
                        "coordinates": coords,
                        "suitability_score": result.overall_score,
                    }
                )

        logger.info(
            "Suitability assessment finished: %s RPS total, %s suitable for deployment.",
            len(scene_semantic_memory),
            len(suitable_rps),
        )
        return suitable_rps, evaluations


# Shapefile export
def resolve_rps_shp_path(spatialite_context: Dict[str, Any]) -> Optional[Path]:
    raw = spatialite_context.get("rps_shp_path")
    if raw:
        return Path(str(raw)).expanduser().resolve()
    return None


def resolve_spatialite_db_path(spatialite_context: Dict[str, Any]) -> Optional[Path]:
    """Absolute path to the SpatiaLite DB; resolves relative ``db_path`` against ``workspace_dir``."""
    raw = spatialite_context.get("db_path")
    if not raw:
        return None
    p = Path(str(raw)).expanduser()
    if not p.is_absolute():
        ws = spatialite_context.get("workspace_dir")
        if ws:
            p = Path(str(ws)) / p
    return p.resolve()


def load_rps_gdf_from_spatialite(spatialite_context: Dict[str, Any]) -> gpd.GeoDataFrame:
    """Read the RPS layer from SpatiaLite (same source as import_spatialite)."""
    db_path = resolve_spatialite_db_path(spatialite_context)
    if db_path is None or not db_path.is_file():
        raise FileNotFoundError(
            f"SpatiaLite database not found: {db_path}"
        )
    tables = spatialite_context.get("tables") or {}
    layer = str(tables.get("rps") or DEFAULT_SPATIALITE_TABLES["rps"])
    gdf = gpd.read_file(db_path, layer=layer, encoding="utf-8", engine=_GEO_IO_ENGINE)
    return gdf


def load_rps_gdf_for_export(spatialite_context: Dict[str, Any]) -> Optional[gpd.GeoDataFrame]:
    """
    RPS geometries for suitability / phased SHP export: use ``rps_shp_path`` when present on disk,
    otherwise the ``rps`` layer in ``spatialite_context``'s SpatiaLite DB.
    """
    from rcpp_core.postgis_spatial import configured, read_layer

    if configured():
        layer = (spatialite_context.get("tables") or {}).get("rps", "rps")
        data = read_layer(spatialite_context["area"], layer)
        if "rcpp_rps_id" in data:
            data["ID"] = data["rcpp_rps_id"]
        return data
    shp = resolve_rps_shp_path(spatialite_context)
    if shp is not None and shp.exists():
        try:
            gdf = load_merged_rps_gdf(shp)
            logger.info("RPS geometry source: shapefile %s (%s features)", shp, len(gdf))
            return gdf
        except Exception as exc:
            logger.warning(
                "RPS shapefile load failed (%s); using SpatiaLite rps layer.", exc
            )
    try:
        gdf = load_rps_gdf_from_spatialite(spatialite_context)
        dbp = resolve_spatialite_db_path(spatialite_context)
        tables = spatialite_context.get("tables") or {}
        layer = str(tables.get("rps") or DEFAULT_SPATIALITE_TABLES["rps"])
        logger.info(
            "RPS geometry source: SpatiaLite %s layer=%s (%s features)",
            dbp,
            layer,
            len(gdf),
        )
        return gdf
    except Exception as exc:
        logger.warning("Could not load RPS GeoDataFrame from SpatiaLite: %s", exc)
        return None


def load_merged_rps_gdf(shp_path: Union[str, Path]) -> gpd.GeoDataFrame:
    """Load one .shp file or merge all .shp in a directory."""
    p = Path(shp_path).expanduser().resolve()
    if not p.exists():
        raise FileNotFoundError(f"RPS shapefile path not found: {p}")
    if p.is_file():
        if p.suffix.lower() != ".shp":
            raise ValueError(f"Not a shapefile: {p}")
        return gpd.read_file(p)
    if not p.is_dir():
        raise ValueError(f"Invalid path: {p}")
    shps = sorted(p.glob("*.shp"))
    if not shps:
        raise ValueError(f"No .shp files under directory: {p}")
    frames = [gpd.read_file(f) for f in shps]
    return gpd.GeoDataFrame(pd.concat(frames, ignore_index=True))


def guess_rps_id_column(gdf: gpd.GeoDataFrame) -> Optional[str]:
    """Prefer ``Pic`` / ``pic`` (image filename) when present — primary join key per project data."""
    for name in ("Pic", "pic", "RPS_ID", "RPS_id", "rps_id", "RPSID"):
        if name in gdf.columns:
            return name
    return None


def _rule_field_prefix(rule_id: str) -> str:
    return rule_id.replace("-", "_")


def export_suitability_shapefiles(
    original_gdf: gpd.GeoDataFrame,
    evaluations: Sequence[SuitabilityEvaluationResult],
    output_dir: Union[str, Path],
    area_slug: str,
) -> Tuple[Optional[Path], Optional[Path]]:
    """
    Write suitable_rps_{area}.shp and unsuitable_rps_{area}.shp.
    If the GeoDataFrame has ``Pic``, join by first street-view image basename.
    Else join by RPS id column.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    crs = original_gdf.crs if getattr(original_gdf, "crs", None) else "EPSG:4326"
    by_rps_id: Dict[str, SuitabilityEvaluationResult] = {e.rps_id: e for e in evaluations}
    pic_map: Dict[str, SuitabilityEvaluationResult] = {}
    for ev in evaluations:
        imgs = getattr(ev, "street_view_images", None) or []
        if not imgs:
            continue
        pic_map[Path(str(imgs[0])).name.strip()] = ev

    id_col = guess_rps_id_column(original_gdf)
    pic_col = (
        "Pic"
        if "Pic" in original_gdf.columns
        else ("pic" if "pic" in original_gdf.columns else None)
    )

    suitable_rows: List[Dict[str, Any]] = []
    unsuitable_rows: List[Dict[str, Any]] = []

    for _, row in original_gdf.iterrows():
        base = row.to_dict()
        ev: Optional[SuitabilityEvaluationResult] = None
        if pic_col:
            raw = row.get(pic_col)
            if raw is None:
                pk = ""
            elif isinstance(raw, float) and math.isnan(raw):
                pk = ""
            else:
                pk = str(raw).strip()
            if pk:
                ev = pic_map.get(pk)
        if ev is None and id_col and id_col not in ("Pic", "pic"):
            raw = row.get(id_col)
            if raw is None:
                k = ""
            elif isinstance(raw, float) and math.isnan(raw):
                k = ""
            else:
                k = str(raw).strip()
            if k:
                ev = by_rps_id.get(k)
        if ev is None:
            base["Matched"] = False
            base["Suitable"] = False
            base["Score"] = 0.0
            unsuitable_rows.append(base)
            continue
        base["Matched"] = True
        base["RPS_ID"] = ev.rps_id
        base["Suitable"] = ev.is_suitable
        base["Status"] = ev.status
        base["NeedsRev"] = len(ev.pending_rules)
        base["Score"] = round(ev.overall_score, 6)
        for rid, rr in ev.rule_results.items():
            pfx = _rule_field_prefix(str(rid))
            base[f"{pfx}_ok"] = rr.satisfied
            base[f"{pfx}_stat"] = rr.status
            base[f"{pfx}_score"] = round(rr.score, 6)
        base["Violations"] = len(ev.violated_rules)
        (suitable_rows if ev.is_suitable else unsuitable_rows).append(base)

    sp: Optional[Path] = out / f"suitable_rps_{area_slug}.shp"
    up: Optional[Path] = out / f"unsuitable_rps_{area_slug}.shp"
    if suitable_rows:
        gpd.GeoDataFrame(suitable_rows, crs=crs).to_file(sp, encoding="utf-8")
        logger.info("Wrote %s (%s features)", sp, len(suitable_rows))
    else:
        logger.warning("No suitable RPS rows to export for area=%s", area_slug)
        sp = None
    if unsuitable_rows:
        gpd.GeoDataFrame(unsuitable_rows, crs=crs).to_file(up, encoding="utf-8")
        logger.info("Wrote %s (%s features)", up, len(unsuitable_rows))
    else:
        up = None
    return sp, up
