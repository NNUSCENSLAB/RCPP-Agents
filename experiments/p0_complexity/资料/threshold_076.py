"""对 6.1 的六类扩展任务统一放宽 0.76% 的质量门槛。"""
import argparse
from decimal import Decimal
import gzip
import json
from pathlib import Path

from complexity_design import ARMS, LEVELS, ROADS, SCENARIO, load_inputs, save, setup
from rcpp_core.planning_metrics import evaluate_plan
from rcpp_core.planning_tasks import quality_gaps
from summarize_complexity import LABEL, load, report, write_table


RATE = Decimal("0.0076")
AXES = tuple(axis for axis in LEVELS if axis != "base")


def relax(target):
    direction = 1 if target["metric"] == "mean_substation_distance_km" else -1
    value = Decimal(str(target["value"])) * (1 + direction * RATE)
    return {**target, "value": float(value)}


def relaxed_design(original):
    tasks = [{**spec, "targets": [relax(t) for t in spec["targets"]]}
             for spec in original["tasks"] if spec["axis"] in AXES]
    return {**original, "relaxation": float(RATE), "tasks": tasks}


def replay(ctx, case, spec, directory=None):
    """按通知顺序复算共同补位或旧规划布局的全程达标情况。"""
    plan = None
    passed = True
    for i in range(len(spec["waves"])):
        _, _, con, plan = setup(ctx, case, spec, i, plan)
        if directory is not None:
            with gzip.open(directory / f"planning-{i+1}.json.gz", "rt", encoding="utf-8") as f:
                plan = json.load(f)["final"]
        if quality_gaps(evaluate_plan(con, plan, SCENARIO), spec["targets"]):
            passed = False
    return int(passed)


def performance(runs):
    passed = sum(r["passed"] for r in runs)
    seconds = round(sum(r["elapsed_s"] for r in runs), 3)
    totals = [sum(r[k] for r in runs) for k in ("total_tokens", "calls", "tool_calls", "evaluations", "accepted")]
    return [f"{passed / len(runs):.2%}", f"{passed}/{len(runs)}", "—", seconds, "—", *totals]


def compare(original, output, design, r3, optimized, dest):
    if load(output / "design.json") != design or load(optimized / "design.json") != load(original / "design.json"):
        raise ValueError("各批次任务条件与预期不符")
    pairs = report(output, r3, dest, axes=AXES)
    labels = ["任务通过率", "情景达标数", "端到端耗时", "规划耗时（秒）", "端到端 Token", "规划 Token",
              "模型调用次数", "工具调用次数", "实际评分的新布局", "最终采纳的布局调整"]
    columns = [performance(runs) for runs in zip(*pairs.values())]
    write_table(dest / "Performance.csv", ["Performance", *LABEL.values()], zip(labels, *columns))

    ctx, cases, _ = load_inputs(r3)
    rows = []
    for spec in design["tasks"]:
        road, axis = spec["road"], spec["axis"]
        case = cases[road]
        before, rescored = [], []
        for arm, root in zip(ARMS, (original, optimized)):
            uid = f"{spec['id']}-{arm}"
            before.append(int(load(root / "runs" / f"{uid}.json")["passed"]))
            rescored.append(replay(ctx, case, spec, root / "traces" / uid))
        rerun = [int(r["passed"]) for r in pairs[road, axis]]
        rows.append([ROADS[road], LEVELS[axis], replay(ctx, case, spec), *before, *rescored, *rerun])
    write_table(dest / "阈值对照.csv", ["道路", "复杂度", "新门槛共同补位", "原门槛单组", "原门槛多组",
                "旧方案重评单组", "旧方案重评多组", "重新规划单组", "重新规划多组"], rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path, help="原版 6.1 批次目录")
    parser.add_argument("output", type=Path, help="新的规划批次目录")
    parser.add_argument("--report", type=Path, nargs=3, metavar=("R3", "OPTIMIZED", "DEST"),
                        help="规划完成后，指定 R3 输入、原门槛优化版批次和结果目录进行复核")
    args = parser.parse_args()
    design = relaxed_design(load(args.original / "design.json"))
    if args.report:
        compare(args.original, args.output, design, *args.report)
    else:
        args.output.mkdir(parents=True)
        save(args.output / "design.json", design)
