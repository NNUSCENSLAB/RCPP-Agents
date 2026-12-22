"""双栏终端的运行事件、地图、研究区域和时间范围。"""
from datetime import date
from types import SimpleNamespace

import pytest

from configs.data_config import districts, default_district_import_base
from rcpp_cli.app import _structured_instruction, build_parser
from rcpp_cli.tui.session import Session
from rcpp_cli.tui.trace import Trace
from rcpp_core.periods import phase_years, horizon
from rcpp_core.planning_search import optimize_plan, optimize_policy
from rcpp_core.runtime_events import emit, read_events, recording, stage_result
from test_planning_optimization import fixture


class Observer(Session):
    def __init__(self, root, argv=None):
        self.setup(root, argv, build_parser().parse_args(argv) if argv else None)

    def focus_input(self):
        self.focus = "input"

    def focus_details(self):
        self.focus = "details"

    def paint(self):
        pass


def panel(trace, key):
    return "\n".join(text for text, _ in trace.panels[key])


def test_dynamic_instruction(tmp_path, monkeypatch):
    monkeypatch.delenv("RCPPAGENT_RAW_DATA_BASE", raising=False)
    area = tmp_path / "data" / "region"
    (area / "RPS").mkdir(parents=True)
    (area / "roads").mkdir()
    (area / "roads" / "east_roads.shp").touch()
    args = build_parser().parse_args(["plan", "run", "--workspace", str(tmp_path)])
    task = _structured_instruction(args)
    assert task["area"] == "east"
    assert task["time_horizon"] == [date.today().year, date.today().year + 5]
    assert default_district_import_base("east", tmp_path) == area
    (tmp_path / "data" / "north" / "RPS").mkdir(parents=True)
    with pytest.raises(ValueError, match="east, north"):
        _structured_instruction(args)
    args.area, args.start_year, args.end_year = "north", 2041, 2047
    assert _structured_instruction(args)["area"] == "north"
    assert phase_years(_structured_instruction(args)["time_horizon"]) == (2041, 2044, 2046)
    with pytest.raises(ValueError):
        horizon(2040, 2041)


def test_search_replay_preserves_best_plan_after_resume(tmp_path):
    context = fixture()
    reference = optimize_plan(context, max_evaluations=6)
    checkpoint = tmp_path / "search.sqlite"
    with recording(tmp_path):
        optimize_plan(context, max_evaluations=6, checkpoint_path=checkpoint, max_steps=4)
        first = read_events(tmp_path)
    with recording(tmp_path):
        actual = optimize_plan(context, max_evaluations=6, checkpoint_path=checkpoint)
    following = read_events(tmp_path, first[-1][0])
    assert following[0][3]["evaluations"] == 2
    trace = Trace()
    for event in first + following:
        trace.apply(event)
    assert actual["plan"] == reference["plan"]
    assert trace.map.plan == list(map(set, actual["plan"]))
    assert trace.weights == [list(row) for row in actual["weights"]]
    assert trace.map.pending == []


def test_policy_decisions_are_visible(tmp_path):
    with recording(tmp_path):
        result = optimize_policy({"dev": (fixture("a"), "equity_oriented")},
                                 {"val": (fixture("b"), "equity_oriented")},
                                 max_evaluations=2, rounds=1)
    events = read_events(tmp_path)
    trace = Trace()
    for event in events:
        trace.apply(event)
    assert sum(name == "policy.validated" for _, _, name, _ in events) == 2
    assert events[-1][3]["version"] == result["policy"]["version"]
    assert "Validate on held-out planning tasks" in panel(trace, "a")


def test_site_evidence_and_map(tmp_path):
    with recording(tmp_path):
        emit("sites.loaded", area="east", points={"A": [120, 32], "B": [120.01, 32], "C": [120, 32.01]})
        emit("map.roads", lines=[[[120, 32], [120.01, 32]]])
        stage_result("SuitabilityAssessment", {"suitable_rps": [{"id": "A"}],
            "suitability_evaluations": [{"rps_id": "B", "status": "unsuitable",
                                         "violated_rules": ["PS-1"], "memory_versions": {"scene": "s2"}}]})
    t = Trace()
    for event in read_events(tmp_path):
        t.apply(event)
    assert "PS-1" in str(t.evidence["B"]) and "s2" in str(t.evidence["B"])
    assert t.map.screened["A"] != t.map.screened["B"]
    t.map.apply("plan.initialized", {"plan": [["A"], [], []], "points": {}})
    t.map.apply("candidate.proposed", {"changes": [{"add": ["C"], "remove": ["A"]}]})
    assert t.map.pending == [{"add": ["C"], "remove": ["A"]}]
    t.map.apply("candidate.evaluated", {"accepted": False})
    assert t.map.plan[0] == {"A"} and not t.map.pending
    assert sum(map(len, t.map.plan)) == 1
    t.map.apply("sites.loaded", {"points": {"D": [110, 32]}})
    assert set(t.map.points) == {"D"} and not t.map.plan and not t.map.roads


def test_terminal_replay_is_read_only(tmp_path):
    folder = tmp_path / "history"
    with recording(folder):
        emit("run.started", run_id="history", resume=False)
        emit("task.bound", area="west", period=[2010, 2015], scenario="equity_oriented")
        emit("sites.loaded", area="west", points={"A": [100, 31]})
        emit("run.ended", status="completed")
    before = read_events(folder)

    app = Observer(tmp_path, ["replay", "history", "--speed", "50"])
    app.last_tick -= 1
    app.tick()
    assert "2010–2015" in app.subtitle
    assert app.finished and app.trace.area == "west"
    for key in ("m", "1", "f", "space"):
        app.navigate(key)
    assert app.expanded and app.paused and app.trace.map.phase == 1
    for key in ("f", "space", "p", "r", "e"):
        app.navigate(key)
    assert app.tab == "e" and not app.follow
    app.submit("/site A")
    assert app.trace.map.focus == "A"
    assert read_events(folder) == before


def test_terminal_selects_one_of_multiple_areas(tmp_path, monkeypatch):
    monkeypatch.delenv("RCPPAGENT_RAW_DATA_BASE", raising=False)
    for name in ("east", "west"):
        (tmp_path / "data" / name / "RPS").mkdir(parents=True)
    assert len(districts(tmp_path)) == 2
    calls = []
    def launch(argv, folder):
        calls.append(argv)
        return SimpleNamespace(poll=lambda: None)
    monkeypatch.setattr("rcpp_cli.tui.session.background", launch)

    app = Observer(tmp_path, ["plan", "run", "--workspace", str(tmp_path)])
    assert app.choices and not calls
    app.submit("2")
    assert calls[0][calls[0].index("--area")+1] == "west"


def test_scene_filter_and_policy_updates_use_separate_events(tmp_path):
    from rcpp_core.run_store import RunStore, StageCoordinator
    from rcpp_core.planning_metrics import DIMENSIONS
    from rcpp_cli.tui.trace import weight_lines
    weights = {name: (i+1)/15 for i, name in enumerate(DIMENSIONS)}
    nodes = {
        "SuitabilityAssessment": lambda _: {"suitable_rps": [{"id": "N"}]},
        "MultiScenarioEvaluation": lambda _: {"scenario_mcda_weights": weights},
        "PhasedDecisionMaking": lambda _: {
            "phased_strategy": {"phases": [{"selected_rps_ids": x} for x in (["N"], [], [])]},
            "phase_final_weights": {f"phase{n}": weights for n in (1, 2, 3)}},
    }
    transitions = dict(zip(nodes, [*list(nodes)[1:], None]))
    with RunStore() as store, recording(tmp_path):
        runner = StageCoordinator(nodes, transitions, "SuitabilityAssessment", store)
        runner.run("demo", {"scenario": "equity_oriented"})
    events = read_events(tmp_path)
    assert [d["agent"] for _, _, name, d in events if name == "agent.completed"] == list(nodes)
    view = Trace()
    for event in events:
        view.apply(event)
    assert view.map.plan == [{"N"}, set(), set()]
    assert "Scenario weights" in panel(view, "p")
    assert list(weight_lines([weights])) == list(weight_lines([dict(reversed(list(weights.items())))]))


def test_explicit_area_and_period_override_parsed_values(monkeypatch, tmp_path):
    from src.task_orchestration_agent import TaskOrchestrationAgent
    monkeypatch.setattr(TaskOrchestrationAgent, "parse_natural_language_to_global_instruction",
                        lambda *_a, **_k: {"area": "east", "time_horizon": [2030, 2035],
                                          "scenario": "efficiency_oriented"})
    argv = ["plan", "run", "--workspace", str(tmp_path), "--instruction", "按效率优先规划"]
    task = _structured_instruction(build_parser().parse_args(argv))
    assert task["area"] == "east" and task["time_horizon"] == [2030, 2035]
    task = _structured_instruction(build_parser().parse_args(argv + ["--area", "west", "--start-year", "2040"]))
    assert task["area"] == "west" and task["time_horizon"] == [2040, 2045]
    assert task["scenario"] == "efficiency_oriented"


def test_watch_follows_new_events_and_pause_keeps_writer_running(tmp_path):
    with recording(tmp_path / "live"):
        emit("run.started", run_id="live", resume=False)
        app = Observer(tmp_path, ["plan", "watch", "live"])
        app.tick()
        app.navigate("space")
        emit("agent.started", agent="Review")
        assert len(read_events(app.folder)) == 2
        app.tick()
        assert app.seq == 1
        app.navigate("space")
        app.tick()
        assert app.seq == 2 and app.tab == "r"
        emit("run.ended", status="completed")
    assert read_events(tmp_path / "live")[-1][3]["status"] == "completed"


def test_default_window_dispatch(monkeypatch, tmp_path):
    from rcpp_cli.app import main

    monkeypatch.setenv("RCPP_RUN_ROOT", str(tmp_path))
    monkeypatch.setattr("sys.stdout.isatty", lambda: True)
    with recording(tmp_path / "example"):
        emit("run.started", run_id="example", resume=False)
    launched = []
    monkeypatch.setattr("rcpp_cli.tui.app.launch",
                        lambda argv, args, root: launched.append(args) or 0)
    assert main([]) == 0
    assert main(["plan", "run", "--area", "east"]) == 0
    assert main(["replay", "example"]) == 0
    assert main(["plan", "watch", "example"]) == 0
    assert main(["experiment", "planning", "run", "--context", "a", "--output", "b"]) == 0
    assert [a.group if a else None for a in launched] == [None, "plan", "replay", "plan", "experiment"]
    assert launched[1].area == "east"
    for option in ("--window", "--tui"):
        with pytest.raises(SystemExit):
            main(["plan", "run", option])


def test_window_worker_runs_once(monkeypatch, tmp_path):
    from rcpp_cli.app import main
    calls = []
    monkeypatch.setattr("rcpp_cli.tui.session.background", lambda argv, folder: calls.append(argv))
    session = Observer(tmp_path)
    session.submit("/run --area lake --start-year 2042")
    assert len(calls) == 1
    assert calls[0][:6] == ["plan", "run", "--area", "lake", "--start-year", "2042"]
    assert session.focus == "details"
    monkeypatch.setattr("sys.stdout.isatty", lambda: False)
    ran = []
    monkeypatch.setattr("rcpp_cli.app.observed_run", lambda args: ran.append(args.run_id) or 0)
    assert main(calls[0]) == 0
    assert ran == [session.folder.name]


def test_site_count_follows_mapped_sites():
    t = Trace()
    t.apply((1, 0, "sites.loaded", {"points": {"A": [118, 32], "B": [119, 32], "C": [None, None]},
                                    "memory_store": "PostGIS"}))
    assert t.map_heading == "> PostGIS   /   2 sites"
    t.apply((2, 0, "sites.loaded", {"points": {str(i): [110, 32] for i in range(1234)},
                                    "memory_store": "PostGIS"}))
    assert t.map_heading == "> PostGIS   /   1,234 sites"


def test_english_archive_and_focus():
    t = Trace()
    t.apply((1, 0, "sites.loaded", {"area": "north", "archive": "north.json",
                                   "points": {"N1": [12, 31], "N2": [13, 32]}}))
    t.apply((2, 0, "archive.clearance", {"clear": ["N1"], "blocked": ["N2"]}))
    t.apply((3, 0, "site.focused", {"id": "N1", "scene": "No obstacle", "evidence": ["Grid: 100 m"]}))
    assert t.map_heading == "> Archived site memory   /   2 sites"
    assert t.map.focus == "N1" and t.map.zoom > 1
    assert t.map.screened["N1"] != t.map.screened["N2"]
    assert "Visual clearance: clear" in panel(t, "e")
    assert "Grid: 100 m" in panel(t, "e")
    assert "Check visual clearance" in panel(t, "a")
    assert t.map.navigate("0") and t.map.focus is None


def test_replay_shows_accepted_site_change():
    t = Trace()
    t.apply((1, 0, "plan.initialized", {"scenario": "balance_oriented", "budget": 1, "utility": .3,
        "weights": None, "plan": [["old"], [], []], "policy": "initial", "points": {}}))
    t.apply((2, 0, "candidate.proposed", {"attempt": 1, "operator": "replace", "weights": None,
        "changes": [{"add": ["new"], "remove": ["old"]}]}))
    assert t.map.plan[0] == {"old"}
    t.apply((3, 0, "candidate.evaluated", {"attempt": 1, "operator": "replace", "accepted": True,
        "best_utility": .35, "invalid": False, "delta": .05, "evaluations": 1}))
    t.apply((4, 0, "search.ended", {"attempts": 1, "utility": .35, "reason": "budget_exhausted"}))
    assert t.map.plan[0] == {"new"}
    assert "-  phase_1" in panel(t, "p") and "+  phase_1" in panel(t, "p")
    assert "old  ->  new" in panel(t, "a")
    assert "0.05000" in t.result


def test_search_budget_counts_attempts_including_unscored_proposals():
    t = Trace()
    t.apply((1, 0, "plan.initialized", {"scenario": "balance_oriented", "budget": 50,
        "attempts": 49, "evaluations": 44, "utility": .3, "weights": None,
        "plan": [[], [], []], "policy": "initial", "points": {}}))
    assert t.budget == "49/50"
    t.apply((2, 0, "candidate.evaluated", {"attempt": 50, "operator": "swap",
        "accepted": False, "invalid": False, "delta": 0, "evaluations": 45}))
    assert t.budget == "50/50"
