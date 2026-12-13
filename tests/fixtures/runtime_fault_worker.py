"""验证进程中断后阶段恢复与感知回执复用。"""
from pathlib import Path
from contextlib import closing
import os
import sqlite3
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
directory = Path(sys.argv[1])
os.environ["RCPP_RUN_ROOT"] = str(directory / "runs")
os.environ["RCPP_ROUTING_PROFILES"] = ""
os.environ["RCPPAGENT_WORKSPACE"] = str(directory)

from rcpp_core.run_store import RunStore
from rcpp_core.runtime import RCPPAgentsState
from rcpp_core.planning_workflow import create_planning_coordinator, make_human_review_node
from src.environment_perception_agent import EnvironmentPerceptionAgent
from runtime_support import FakeRepository

repo = FakeRepository(directory / "fake_domain.sqlite", crash=sys.argv[2] == "crash")
agent = EnvironmentPerceptionAgent(scene_refresher=repo.worker("scene"), semantic_refresher=repo.worker("semantic"))
nodes = {name: (lambda state: {}) for name in (
    "SuitabilityAssessment", "MultiScenarioEvaluation", "PhasedDecisionMaking", "MemoryUpdate")}
nodes.update({
    "TaskOrchestration": lambda state: {"spatialite_context": {"area": "test"}},
    "EnvironmentPerception": lambda state: agent.perceive(state["spatialite_context"], state["global_instruction"], repository=repo),
    "HumanReview": make_human_review_node(repo),
    "Review": lambda state: {"should_readjust_weights": False, "workflow_status": "review_completed"},
})
with RunStore(directory / "checkpoints.sqlite") as store:
    workflow = create_planning_coordinator(nodes, store=store)
    state = workflow.snapshot("fault-test")
    initial = None if state else {"global_instruction": {"run_id": "fault-test"}}
    result = workflow.run("fault-test", initial)["state"]
    assert result["workflow_status"] == "review_completed"
