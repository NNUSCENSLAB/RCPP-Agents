"""空间敏感性分析。沿用跨区事件，使初始相对缺口和同一道路基准相等。"""
import argparse
import json
import math
from pathlib import Path

from complexity_design import ROADS, load_inputs, prove_feasible, save, setup
from rcpp_core.planning_metrics import evaluate_plan
from rcpp_core.planning_tasks import gap_cost, quality_gaps


def matched_design(context, cases, matrix):
    index = {(s["axis"], s["road"]): s for s in matrix["tasks"]}
    tasks, proofs = [], {}
    for road in ROADS:
        baseline, space = (index[k, road] for k in ("base", "space"))
        _, _, con, plan = setup(context, cases[road], baseline)
        cost = gap_cost(quality_gaps(evaluate_plan(con, plan), baseline["targets"]))
        _, _, con, plan = setup(context, cases[road], space)
        start = evaluate_plan(con, plan)
        target, = space["targets"]
        metric = target["metric"]
        row = start["stages"][target["stage"]-1]
        actual = row[metric] if metric == "normalized_service_effectiveness" else row["metrics"][metric]
        denom = 1 + cost if metric == "mean_substation_distance_km" else 1 - cost
        spec = {**space, "id": road + "-matched", "targets": [{**target, "value": actual / denom}]}
        gap = quality_gaps(start, spec["targets"])
        if not math.isclose(gap_cost(gap), cost, abs_tol=1e-10):
            raise ValueError("相对缺口与同路基准不一致")
        moves = prove_feasible(con, plan, spec["targets"], matrix["budget"]["evaluations"])
        tasks.append(spec)
        proofs[spec["id"]] = {"initial_gaps": gap, "base_cost": cost, "moves": moves}
    return {**matrix, "tasks": tasks}, proofs


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("r3", type=Path)
    p.add_argument("batch", type=Path)
    args = p.parse_args()
    ctx, cases, _ = load_inputs(args.r3)
    original = json.loads((args.batch/"design.json").read_text(encoding="utf-8"))
    matrix, proofs = matched_design(ctx, cases, original)
    save(args.batch/"matched"/"design.json", matrix)
    save(args.batch/"matched"/"feasibility.json", proofs)
