"""规划进程独立运行。终端只消费已提交的事件。"""
from __future__ import annotations

from collections import deque
import contextlib
import io
import math
import os
from pathlib import Path
import shlex
import sqlite3
import subprocess
import sys
from time import monotonic
import uuid

from configs.data_config import districts
from rcpp_core.execution_journal import run_directory
from rcpp_core.runtime_events import read_events
from .trace import Trace, GREY, ORANGE, RED

TABS = {"l": "Execution log", "m": "Spatial trace", "p": "Planner trace", "r": "Review",
        "e": "Site evidence"}
REPLAY_DWELL = {"run.started": .35, "agent.started": .5, "candidate.proposed": .55, "candidate.evaluated": .5,
                "plan.initialized": .65, "policy.proposed": .45, "policy.validated": .65,
                "policy.selected": .7, "search.ended": .4, "review.result": .5,
                "archive.clearance": 1.2, "site.focused": 1.3, "sites.loaded": .8, "site.context": .9}

def background(argv, folder):
    folder.mkdir(parents=True, exist_ok=True)
    options = {"start_new_session": True}
    if os.name == "nt":
        options = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW}
    with (folder / "terminal.log").open("ab") as log:
        return subprocess.Popen([sys.executable, "-m", "rcpp_cli", *argv], stdin=subprocess.DEVNULL,
                                stdout=log, stderr=log, env={**os.environ, "PYTHONUTF8": "1"}, **options)


class Session:
    """管理规划窗口的任务进程和事件游标。"""

    def setup(self, root, argv=None, args=None):
        self.root, self.argv, self.args = Path(root), argv or [], args
        self.trace = Trace()
        self.tab, self.follow, self.expanded = "l", True, False
        self.job = self.folder = self.choices = None
        self.replay = self.paused = False
        self.seq = self.elapsed = 0
        self.pending = deque()
        self.dirty = True
        self.speed = 1
        self.origin = None
        self.next_step = 0
        self.finished = False

        self.last_tick = monotonic()
        self.request = ""
        self.topic = "Planning"
        self.offsets = {}
        if self.args:
            try:
                self.connect(self.argv, self.args)
            except (ValueError, OSError) as exc:
                self.trace.add("a", str(exc), RED)
                self.focus_input()
        else:
            self.focus_input()

    def help_text(self):
        self.trace.add("a", "/run [--area name] [--workspace path]\n/watch <id>    /replay <id> [--speed 2]\n/site <id>     /help\n/experiment --context file --output folder\nEnter  type a command    Esc  observe\nL  log   M  map   P  policy   R  review   E  evidence\nA  follow   F  expand   Tab  switch panes\nSpace  pause display   Q  detach\nMap: +/- zoom, arrows pan, 1-3 phases, 0 reset", GREY)

    def connect(self, argv, args):
        from rcpp_cli.app import command_plan_run, command_plan_watch
        run_id = args.run_id or uuid.uuid4().hex
        run_directory(run_id)
        folder = self.root / run_id
        replay = args.group == "replay"
        observe = replay or args.func == command_plan_watch
        if observe and not (folder / "events.sqlite").is_file():
            raise ValueError("No event log. Use rcpp plan watch <id> --once for older snapshots.")
        if not observe:
            if folder.exists() and any(folder.iterdir()):
                raise ValueError("Run already exists. Use /watch <id> or choose another ID.")
            if args.func == command_plan_run and not args.area:
                areas = list(districts(args.workspace))
                if len(areas) != 1 and not args.instruction:
                    self.choices = (argv, areas)
                    self.trace.add("a", "Select a study area by number or name" if areas else "Enter an imported area name or /run --workspace <path>", ORANGE)
                    for i, area in enumerate(areas, 1):
                        self.trace.add("a", f"  {i}   {area}")
                    self.focus_input()
                    self.dirty = True
                    return
                if len(areas) == 1 and not args.instruction:
                    argv = [*argv, "--area", areas[0]]
            child_args = list(argv)
            if not args.run_id:
                child_args.extend(["--run-id", run_id])
            self.job = background(child_args, folder)
        else:
            self.job = None
        self.folder, self.replay = folder, replay
        self.speed = args.speed if replay else 1
        self.seq = self.elapsed = 0
        self.origin = None
        self.next_step = 0
        self.finished = False
        self.last_tick = monotonic()
        self.pending.clear()
        self.paused, self.follow = False, True
        self.trace = Trace()
        self.trace.status = "Starting" if not observe else "Reading"
        self.request = getattr(args, "instruction", None) or "rcpp " + shlex.join(argv if observe else child_args)
        self.offsets.clear()
        self.topic = "Planning"
        self.tab, self.dirty = "l", True
        self.focus_details()

    def submit(self, value):
        from rcpp_cli.app import build_parser
        value = value.strip()
        if not value:
            return
        try:
            if self.choices and not value.startswith("/"):
                argv, areas = self.choices
                area = areas[int(value)-1] if value.isdigit() and 1 <= int(value) <= len(areas) else value
                if areas and area not in areas:
                    raise ValueError("Enter a number or name from the list.")
                argv = [*argv, "--area", area]
                self.choices = None
            elif value.startswith("/site "):
                rid = value.split(maxsplit=1)[1]
                t = self.trace
                if rid not in t.evidence and rid not in t.map.points:
                    raise ValueError("Site not found in this run.")
                t.inspect(rid)
                self.request = value
                self.tab, self.follow = "e", False
                self.focus_details()
                return
            elif value.startswith("/"):
                self.choices = None
                cmd, _, rest = value.partition(" ")
                actions = {"/run": ["plan", "run"], "/watch": ["plan", "watch"],
                           "/experiment": ["experiment", "planning", "run"], "/replay": ["replay"]}
                if cmd not in actions:
                    self.help_text()
                    return
                argv = actions[cmd] + [s.strip('"') for s in shlex.split(rest, posix=False)]
            else:
                argv = ["plan", "run", "--instruction", value]
            errors = io.StringIO()
            with contextlib.redirect_stderr(errors), contextlib.redirect_stdout(errors):
                try:
                    args = build_parser().parse_args(argv)
                except SystemExit:
                    raise ValueError(errors.getvalue().strip().splitlines()[-1]) from None
            check_options(args)
            self.connect(argv, args)
        except (OSError, ValueError) as exc:
            self.trace.add("a", str(exc), RED)
        finally:
            self.dirty = True

    def tick(self):
        now = monotonic()
        dt, self.last_tick = now-self.last_tick, now
        if self.folder and not self.paused and not self.finished:
            if not self.pending:
                try:
                    self.pending.extend(read_events(self.folder, self.seq))
                except sqlite3.OperationalError as exc:
                    if "locked" not in str(exc):
                        self.trace.add("a", str(exc), RED)
                        self.folder = None
                        self.dirty = True
            if self.pending and self.origin is None:
                self.origin = self.pending[0][1]
            self.elapsed += dt * self.speed
            while self.pending:
                evt = self.pending[0]
                if self.replay and max(evt[1]-self.origin, self.next_step) > self.elapsed:
                    break
                self.pending.popleft()
                self.trace.apply(evt)
                if evt[2] == "run.started" and self.replay and evt[3].get("title"):
                    self.request = evt[3]["title"]
                if evt[2] == "sites.loaded":
                    self.topic = "Memory"
                if evt[2] in ("weights.scenario", "plan.initialized", "experiment.seed"):
                    self.topic = "Planning"
                self.seq, self.dirty = evt[0], True
                if self.follow:
                    self.tab = self.trace.suggested
                if not self.replay and self.job and evt[2] == "candidate.proposed" and len(self.pending) < 10:
                    break
                if self.replay:
                    delay = REPLAY_DWELL.get(evt[2], 0)
                    self.next_step = max(self.next_step, evt[1] - self.origin) + delay
                if evt[2] == "run.ended" and self.replay and not self.pending:
                    self.finished = not read_events(self.folder, self.seq, limit=1)
            if self.job and self.job.poll() is not None and not self.pending and self.folder:
                if self.job.returncode:
                    self.trace.add("a", "Run failed. See " + str(self.folder / "terminal.log"), RED)
                    self.trace.status = "failed"
                self.job, self.dirty = None, True
        if self.dirty:
            self.paint()
            self.dirty = False

    def navigate(self, key):
        if key in TABS:
            self.tab, self.follow = key, False
        elif key == "a":
            self.follow, self.tab = True, self.trace.suggested
        elif key == "space":
            self.paused = not self.paused
        elif key == "f":
            self.expanded = not self.expanded
            self.focus_details()
        elif self.tab == "m":
            if not self.trace.map.navigate(key):
                return False
        else:
            return False
        self.offsets.clear()
        self.dirty = True
        return True

    @property
    def activity(self):
        if self.paused:
            return "Paused"
        if self.finished or self.trace.status in ("completed", "failed", "interrupted"):
            return ""
        return self.trace.current or self.trace.activity

    @property
    def footer(self):
        if self.paused:
            return "space to resume"
        if self.trace.status == "completed":
            return "done"
        if self.trace.status in ("failed", "interrupted", "awaiting_review", "paused"):
            return self.trace.status.replace("_", " ")
        return "space to pause" if self.folder else "/help for commands"

    @property
    def left_title(self):
        if self.topic == "Memory":
            return f"{self.trace.area.title()} / site memory" if self.trace.area else "Site memory"
        return f"{self.trace.scenario} / rollout" if self.trace.scenario else "Planning"

    @property
    def right_title(self):
        return "Planner trace" if self.follow and self.tab == "l" else TABS[self.tab]

    @property
    def run_type(self):
        return ("memory" if self.topic == "Memory" else "policy") + (" replay" if self.replay else " session")

    @property
    def status_line(self):
        parts = ["offline" if self.replay else "live" if self.folder else "ready"]
        if self.replay and self.speed != 1:
            parts.append(f"{self.speed:g}x")
        if self.trace.source == "synthetic run":
            parts.append("synthetic")
        if self.trace.source == "site archive":
            parts.append("historical data")
        if self.trace.budget:
            parts.append(self.trace.budget)
        return "   /   ".join(parts)

    @property
    def subtitle(self):
        t = self.trace
        return "   /   ".join(filter(None, [t.area.title(), t.source, t.scenario, t.period,
                                    f"seed {t.seed}" if t.seed is not None else ""])) or "Long-horizon planning"


def check_options(args):
    if args.group == "replay" and (not math.isfinite(args.speed) or args.speed <= 0):
        raise ValueError("Replay speed must be positive.")
    if getattr(args, "command", None) == "watch" and (not args.run_id or args.batch_dir or args.once or args.format != "text"):
        raise ValueError("Use /watch <run-id> to follow a single run.")
