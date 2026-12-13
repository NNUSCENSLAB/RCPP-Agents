import unittest
from unittest.mock import patch

from rcpp_core.semantic_rules import deterministic_semantic_memory
from src.suitability_assessment_agent import SuitabilityAssessmentAgent


def record(*, distance=500, clearance=True, count=0, observation=None):
    return {
        "coordinates": [118.73, 32.05],
        "street_view_images": ["curb.jpg"],
        "memory_versions": {"scene": "scene-1", "semantic": "semantic-1"},
        "memory_node": {
            "scene_memory": {
                "clearance_visual_assessment": clearance,
                "scene_reasoning": "There is no obstruction to an emergency route.",
                "traffic_observation": observation,
            },
            "semantic_memory": {
                "grid_accessibility": "Excellent: Dist=10m",
                "semantic_reasoning": "Grid access may be straightforward.",
                "rule_facts": {
                    "labels": {"functional_zone": "residential_oriented", "commuting_flow": "low"},
                    "evidence": {"grid_distance_m": distance, "sensitive_count_100m": count},
                },
            },
        },
    }


class SuitabilityAssessmentTests(unittest.TestCase):
    def test_structured_facts_and_distinct_outcomes(self):
        agent = SuitabilityAssessmentAgent()
        candidates, evaluations = agent.assess_suitability({
            "ready": record(),
            "far": record(distance=6000),
            "missing": record(distance=None),
            "near": record(count=1),
            "blocked": record(clearance=False, distance=None),
        })
        self.assertEqual([row["id"] for row in candidates], ["ready"])
        reports = {row.rps_id: row.to_dict() for row in evaluations}
        self.assertEqual("unsuitable", reports["far"]["status"])
        self.assertEqual("pending_review", reports["missing"]["status"])
        self.assertEqual(["RL-1"], reports["near"]["pending_rules"])
        self.assertEqual(["PS-1"], reports["blocked"]["violated_rules"])
        self.assertEqual("unsuitable", reports["blocked"]["status"])
        ruled = reports["far"]["rule_results"]["GR-1"]
        self.assertEqual(6000, ruled["evidence"]["grid_distance_m"])
        self.assertTrue(ruled["rule_version"])
        self.assertEqual("scene-1", reports["ready"]["memory_versions"]["scene"])
        self.assertEqual(["curb.jpg"], reports["ready"]["rule_results"]["PS-1"]["evidence"]["images"])

    def test_only_grounded_traffic_observations_trigger_review_or_rejection(self):
        agent = SuitabilityAssessmentAgent()
        _, results = agent.assess_suitability({
            "blocked": record(observation={"status": "conflict", "observation": "Exit blocked",
                                           "image": "curb.jpg"}),
            "unverified": record(observation={"status": "conflict", "observation": "Exit blocked",
                                              "image": "another.jpg"}),
        })
        self.assertEqual(["TF-1"], results[0].violated_rules)
        self.assertEqual(["TF-1"], results[1].pending_rules)

    def test_runtime_records_blocked_and_unready_car_parks(self):
        from rcpp_core.graph_memory_repository import GraphMemoryRepository
        from rcpp_core.runtime import _make_suitability_assessment_node

        class Repository(GraphMemoryRepository):
            def __init__(self):
                self.writes = []

            def list_rps(self, area):
                return [{"rps_id": rid} for rid in ("blocked", "unready")]

            def load_progressive_context(self, area, ids):
                return {
                    "blocked": record(clearance=False),
                    "unready": record(),
                }, [
                    {"rps_id": "blocked", "layer": "scene", "action": "stop"},
                    {"rps_id": "unready", "layer": "semantic", "action": "refresh_semantic"},
                ]

            def append_decisions(self, run_id, decisions):
                self.writes.extend(decisions)

        repository = Repository()
        node = _make_suitability_assessment_node(SuitabilityAssessmentAgent(), repository)
        with patch("src.suitability_assessment_agent.load_rps_gdf_for_export", return_value=None):
            result = node({"spatialite_context": {"area": "gulou"}, "global_instruction": {"run_id": "unit"}})
        self.assertEqual({"suitable": 0, "unsuitable": 1, "pending_review": 1},
                         result["suitability_summary"]["outcomes"])
        self.assertEqual(["PS-1"], repository.writes[0]["assessment"]["violated_rules"])
        self.assertEqual(["scene-1"], repository.writes[1]["memory_ids"])
        self.assertEqual("insufficient_evidence", repository.writes[1]["assessment"]["rule_results"]["GR-1"]["status"])

    def test_one_documented_restricted_facility_is_enough_to_record_a_conflict(self):
        candidate = record(count=1)
        observation = {"status": "conflict", "source": "entrance-survey",
                       "facility_type": "school", "location_reference": "school entrance segment"}
        candidate["memory_node"]["semantic_memory"]["restricted_facility_observation"] = observation
        _, assessments = SuitabilityAssessmentAgent().assess_suitability({"candidate": candidate})
        result = assessments[0]
        self.assertEqual(["RL-1"], result.violated_rules)
        self.assertEqual(observation, result.rule_results["RL-1"].evidence["facility_observation"])

    def test_missing_sensitive_facility_data_is_distinct_from_zero(self):
        candidate = record()
        semantic = deterministic_semantic_memory({"rps_id": "candidate", "infrastructure_dist": {"grid_distance_km": 1}})
        semantic["sensitive_constraints"] = "No Risk"
        candidate["memory_node"]["semantic_memory"] = semantic
        _, results = SuitabilityAssessmentAgent().assess_suitability({"candidate": candidate})
        self.assertIsNone(semantic["rule_facts"]["evidence"]["sensitive_count_100m"])
        self.assertEqual(["RL-1"], results[0].pending_rules)
