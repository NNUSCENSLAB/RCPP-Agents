"""用运行事件驱动进度、证据、差异和地图。"""
from collections import deque
from rcpp_core.planning_metrics import DIMENSIONS
from .map import SiteMap

GREY, WHITE, GREEN, ORANGE, RED = "#9a9a9b", "#e9e9ea", "#74ca8a", "#e89869", "#ef8e88"
AGENTS = {"TaskOrchestration": "Coordinate planning tasks", "EnvironmentPerception": "Read site observations",
          "SuitabilityAssessment": "Assess deployment suitability", "MultiScenarioEvaluation": "Set scenario weights",
          "PhasedDecisionMaking": "Plan phased deployment", "Review": "Review cumulative layouts",
          "MemoryUpdate": "Save decision evidence", "HumanReview": "Request human review"}
SCENARIOS = {"equity_oriented": "Equity", "efficiency_oriented": "Efficiency", "balance_oriented": "Balance",
             "all": "All scenarios"}
OPERATIONS = {"weights": "Adjust weights", "swap": "Swap phases", "replace": "Replace a site",
              "finish": "Finish search", "proposal_failed": "Check proposal"}
SOURCES = {"合成数据 / 本地策略搜索": "synthetic run", "合成候选集 / 三个规划 Agent": "synthetic run",
           "历史车位坐标及路网": "site archive"}
REASONS = {"budget_exhausted": "Search budget used", "no_effective_improvement": "No further gain",
           "agent_finished": "Search complete", "quality_target_met": "Target reached",
           "planning_budget_exhausted": "Model budget used", "validation_stalled": "Validation stalled"}


def format_value(value):
    if isinstance(value, float):
        return f"{value:.5f}"
    if isinstance(value, dict):
        return "   ".join(f"{k} {format_value(v)}" for k, v in value.items())
    if isinstance(value, (list, tuple)):
        return "  ".join(map(format_value, value))
    return str(value)


def weight_lines(weights):
    rows = weights.values() if isinstance(weights, dict) else weights
    for i, row in enumerate(rows or [], 1):
        if isinstance(row, dict):
            row = [row[k] for k in DIMENSIONS] if set(row) == set(DIMENSIONS) else row.values()
        yield f"P{i}  " + "  ".join(f"{v:5.1%}" for v in row)


class Trace:
    def __init__(self):
        self.map = SiteMap()
        self.panels = {k: deque(maxlen=350) for k in "alpre"}
        self.status = "ready"
        self.scenario = self.area = self.current = self.budget = self.source = self.period = ""
        self.activity = self.result = self.memory_store = ""
        self.archived = False
        self.weights = self.preview = self.seed = self.initial = None
        self.evidence = {}
        self.suggested = "l"
        self.times = {}
        self.policies = {}
        self.diff = []
        self.grid = ""
        self.grid_site = None

    def add(self, key, message, color=WHITE):
        for line in str(message).splitlines() or [""]:
            self.panels[key].append((line, color))
            if key not in ("a", "l"):
                self.panels["l"].append((line, color))

    def step(self, label, detail="", color=GREEN):
        self.add("a", label, color)
        if detail:
            self.add("a", detail, GREY)

    @property
    def map_heading(self):
        source = "Archived site memory" if self.archived else self.memory_store or "Site map"
        return f"> {source}   /   {len(self.map.points):,} sites"

    def inspect(self, rid):
        self.map.reset()
        self.map.focus = rid
        if rid in self.map.points:
            self.map.zoom = 3.2
        self.add("e", f"> inspect({rid})", ORANGE)
        for line in self.evidence.get(rid, []):
            self.add("e", line)
        self.add("e", f"Coordinates  {self.map.points.get(rid, 'unknown')}", GREY)

    def apply(self, event):
        _, ts, name, d = event
        self.map.apply(name, d)
        add = self.add
        if d.get("scenario"):
            self.scenario = SCENARIOS.get(d["scenario"], d["scenario"])
        agent = d.get("agent", "")
        label = AGENTS.get(agent, agent)
        if name == "run.started":
            self.status, self.activity = "running", "Reading events..."
            self.source = SOURCES.get(d.get("source"), d.get("source", ""))
            add("l", f"> {'resume' if d['resume'] else 'run'}  {d['run_id']}")
        elif name == "task.bound":
            self.area = d["area"]
            self.period = f"{d['period'][0]}–{d['period'][1]}"
            add("l", f"  {self.area}   {self.scenario}   {self.period}", GREY)
        elif name == "run.ended":
            self.status, self.current, self.activity = d["status"], "", ""
            if self.status != "completed":
                self.step(self.status.replace("_", " ").capitalize(), d.get("error", ""), RED)
            add("l", self.status, GREEN if self.status == "completed" else ORANGE)
        elif name == "agent.started":
            self.current = label
            self.times[agent] = ts
            self.suggested = {"EnvironmentPerception": "m", "SuitabilityAssessment": "m",
                              "MultiScenarioEvaluation": "p", "Review": "r"}.get(agent, "l")
            add("l", f"*  {agent}()", ORANGE)
        elif name == "agent.completed":
            self.current = ""
            self.step(label, f"{agent}   /   {ts - self.times.get(agent, ts):.2f}s")
        elif name == "agent.delegated":
            self.step("Delegate to " + agent, d["parent"], ORANGE)
            add("l", f"{d['parent']} -> {agent}")
        elif name == "tool.started":
            self.activity = d["tool"] + "()"
            add("l", f"> {agent} / {self.activity}", ORANGE)
        elif name == "tool.completed":
            color = RED if d["failed"] else GREEN
            self.step(d["tool"] + "()", "Failed" if d["failed"] else "", color)
            add("l", d["tool"] + "  " + format_value(d["summary"]), color)
        elif name.startswith("model."):
            add("l", f"{agent}  {name}  {d.get('tokens') or d.get('number') or ''}", GREY)
        elif name == "sites.loaded":
            self.area = d.get("area") or self.area
            self.archived = bool(d.get("archive"))
            self.memory_store = d.get("memory_store", "")
            self.suggested = "m"
            self.activity = "Reading site memory..."
            self.step("Read archived site observations" if self.archived else "Load site coordinates",
                      f"{len(d['points']):,} parking spaces")
        elif name == "archive.clearance":
            self.step("Check visual clearance", f"{len(d['clear']):,} clear    {len(d['blocked']):,} failed clearance")
            self.activity = "Filtering sites..."
            for key in ("clear", "blocked"):
                for rid in d[key]:
                    self.evidence[rid] = ["Visual clearance: " + key]
        elif name == "site.focused":
            rid = d["id"]
            self.evidence.setdefault(rid, []).extend(d["evidence"])
            self.inspect(rid)
            self.step("Inspect " + rid, d["scene"])
            self.activity = "Reading context..."
        elif name == "site.context":
            self.grid_site = d.get("id", self.map.focus)
            self.grid = d.get("grid", "")
            self.step("Read semantic evidence", d["detail"])
            self.result = d["summary"]
        elif name == "memory.layer":
            add("e", f"{d['layer']}   Refresh {d['targets']} sites", ORANGE)
        elif name == "memory.batch":
            add("e", f"{d['layer']}  {d['model'] or 'rules'}   {d['count']}/{d['total']}")
        elif name == "memory.retrieved":
            self.evidence.clear()
            for rid, layer, action, reasons in d["evidence"]:
                self.evidence.setdefault(rid, []).append(f"{layer}  {action}  {format_value(reasons)}")
            for key, value in d["summary"].items():
                add("e", f"{key:<24} {value}")
            self.step("Retrieve site memory", f"Reused   Scene {d['summary']['scene_reused']}   Semantic {d['summary']['semantic_reused']}")
        elif name == "site.assessed":
            self.step("Check planning rules", f"{len(d['ids']):,} suitable sites")
            add("e", format_value(d["summary"]))
            for rid, status, rules, versions in d.get("assessments", []):
                details = self.evidence.setdefault(rid, [])
                details.append(f"Suitability  {status}")
                if rules:
                    details.append("Rules  " + format_value(rules))
                if versions:
                    details.append("Memory versions  " + format_value(versions))
        elif name == "weights.scenario":
            add("p", f"*  Scenario weights  /  {self.scenario}", ORANGE)
            add("p", format_value(d["weights"]))
        elif name == "plan.initialized":
            self.result = ""
            self.suggested = "m" if self.map.points else "p"
            self.activity = "Searching..."
            self.budget = f"{d.get('attempts', d.get('evaluations', 0))}/{d['budget']}"
            self.limit = d["budget"]
            self.initial = d["utility"]
            self.weights, self.preview = d["weights"], None
            self.step(f"Apply {d['policy']} to the {self.scenario.lower()} scenario",
                      "Stage quotas    " + " / ".join(str(len(p)) for p in d["plan"]))
            add("p", "")
            add("p", f"*  optimize_plan({d['scenario']})", ORANGE)
            add("p", f"   initial score     {self.initial:.5f}", GREY)
            if self.weights:
                add("p", "      Social Traffic   Tech    Econ  Policy", GREY)
                for line in weight_lines(self.weights):
                    add("p", "   " + line)
        elif name == "candidate.proposed":
            self.preview = d["weights"]
            self.diff = [(i, row) for i, row in enumerate(d["changes"], 1) if row["add"] or row["remove"]]
            stages = ", ".join(str(i) for i, _ in self.diff)
            add("p", f"   {d['attempt']:02}  {d['operator']:<13}" + ("phase " + stages if stages else "same layout"))
            for i, diff in self.diff:
                for field, mark, color in (("remove", "-", RED), ("add", "+", GREEN)):
                    ids = diff[field]
                    if ids:
                        suffix = f"  ({len(ids)} sites)" if len(ids) > 4 else ""
                        add("p", f"{mark}  phase_{i} = {ids[:4]}" + suffix, color)
            if self.preview and self.weights:
                for old, new in zip(weight_lines(self.weights), weight_lines(self.preview)):
                    if old != new:
                        add("p", "-  " + old, RED)
                        add("p", "+  " + new, GREEN)
        elif name == "candidate.evaluated":
            self.budget = f"{d['attempt']}/{getattr(self, 'limit', '?')}"
            if d["accepted"] and self.preview:
                self.weights = self.preview
            self.preview = None
            color = GREEN if d["accepted"] else GREY
            result = "Accepted" if d["accepted"] else "Invalid proposal" if d["invalid"] else "No gain, keep current plan"
            delta = f"{d['delta']:+.5f}" if d.get("delta") is not None else ""
            action = OPERATIONS.get(d["operator"], d["operator"])
            detail = f"{result}   {delta}"
            if d["accepted"] and d["operator"] == "replace" and self.diff:
                phase, diff = self.diff[0]
                action += f" in phase {phase}"
                detail = f"{', '.join(diff['remove'][:2])}  ->  {', '.join(diff['add'][:2])}   {delta}"
            self.step(action, detail, RED if d["invalid"] else GREEN)
            if d["accepted"]:
                add("p", f"   score             {d['best_utility']:.5f}   ({delta})", WHITE)
            else:
                add("p", f"   {delta:<15}  " + ("invalid" if d["invalid"] else "no gain"), GREY)
            if d.get("experiences"):
                add("p", "   Applied  " + format_value(d["experiences"]), GREEN)
            if d.get("stage_deltas"):
                add("r", f"#{d['attempt']}   {action}   {delta}   {result}", color)
                for row in d["stage_deltas"]:
                    add("r", f"  P{row['stage']}  {row['score']:+.5f}  " + format_value(row["metrics"]))
            if d.get("review"):
                add("r", format_value(d["review"]))
        elif name == "search.ended":
            reason = REASONS.get(d["reason"], d["reason"].replace("_", " "))
            self.step(reason, f"{d['attempts']} attempts   /   score {d['utility']:.5f}")
            add("p", "")
            add("p", f"✓  {reason}    {d['utility']:.5f}", GREEN)
            if self.initial is not None:
                gain = d["utility"] - self.initial
                prefix = "Plan score improved by" if gain > 0 else "Plan score changed by"
                self.result = f"{prefix}\n{gain:.5f} with the budget fixed at {sum(map(len, self.map.plan))} sites."
            self.activity = "Reviewing..."
        elif name == "plan.final":
            self.weights = d.get("weights")
            add("p", "   Final phase weights", GREY)
            for line in weight_lines(self.weights):
                add("p", "   " + line)
        elif name == "experiment.result":
            result = "Model required" if d["status"] == "requires_model" else f"vs baseline {d['delta']:+.5f}"
            add("r", f"{self.scenario}  Method {d['method']}  {result}")
            self.step("Method " + d["method"], result)
            self.suggested = "r"
        elif name == "experiment.seed":
            self.seed = d["seed"]
            self.suggested = "p"
            add("p", f"   seed {self.seed}   budget {d['budget']}   rounds {d['rounds']}", GREY)
            add("p", "")
        elif name == "experiment.method":
            self.suggested = "p"
            self.step(f"{self.scenario}  /  Method {d['method']}", "Cached" if d["cached"] else "Start")
        elif name.startswith("policy."):
            self.suggested = "p"
            self.activity = "Validating..."
            version = d["version"]
            if name == "policy.proposed":
                if d.get("round") != getattr(self, "round", None) or not self.policies:
                    self.round = d.get("round")
                    self.policies.clear()
                    self.step("Read search history", f"Round {self.round}")
                    add("p", "*  optimize_policy()", ORANGE)
                    add("p", "   policy       development     validation", GREY)
                self.policies[version] = d.get("operators", [])
                add("l", f"   {version}    " + " -> ".join(self.policies[version]), GREY)
                if d.get("transfers"):
                    add("p", format_value(d["transfers"]))
            elif name == "policy.validated" and "development" in d:
                add("p", f"   {version:<13}{d['development']:7.5f}        {d['validation']:7.5f}")
            elif name == "policy.selected":
                verb = "Selected" if d["accepted"] else "Retained"
                self.step("Validate on held-out planning tasks", f"{verb} {version}   {format_value(d.get('validation', ''))}")
                for i, (line, _) in enumerate(self.panels["p"]):
                    if line.startswith(f"   {version} "):
                        self.panels["p"][i] = (line, GREEN)
                add("p", f"   {verb} {version}   " + " -> ".join(self.policies.get(version, [])), GREEN)
            else:
                self.step(name.replace(".", " ").capitalize(), version)
                add("p", f"{name}  " + format_value({k:v for k,v in d.items() if k != "weights"}), ORANGE)
        elif name == "review.result":
            add("r", f"{self.scenario}   {d['status']}   score {d['score']:.5f}", ORANGE)
            for k, v in d["metrics"].items():
                add("r", f"  {k}   {format_value(v)}")
            for key in ("issues", "quality_gaps"):
                if d.get(key):
                    add("r", f"{key}  {format_value(d[key])}")
            self.result = f"Review {d['status']}. Plan score {d['score']:.5f}."
