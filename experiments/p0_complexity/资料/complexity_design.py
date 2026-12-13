"""鼓楼规划复杂度实验。冻结任务时只读取空间数据和共同草案。"""
from collections import defaultdict
from dataclasses import replace
import gzip
import json
from pathlib import Path
import random
from statistics import mean

from rcpp_core.planning_metrics import FrozenPlanningContext, evaluate_plan, validate_plan
from rcpp_core.planning_repair import rank_replacements
from rcpp_core.planning_tasks import gap_cost, prepare_search, quality_gaps, validate_targets

SCENARIO = "balance_oriented"
ROADS = {"hanjiang": "汉江路", "matai": "马台街", "baoyan-middle": "宝燕中路"}
PRIMARY = {"hanjiang": "gravity_access", "matai": "mean_substation_distance_km",
           "baoyan-middle": "normalized_service_effectiveness"}
ARMS = ("single-agent", "rcpp-agents")
LEVELS = {"base": "共同基准", "information": "信息", "constraints": "约束", "objectives": "目标",
          "space": "空间", "dynamic": "动态", "decision": "决策"}
BUDGET = {"calls": 12, "tokens": 98304, "evaluations": 4}
SEED = 42


def save(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def load_inputs(root):
    matrix = json.loads((root / "formal-matrix-frozen.json").read_text(encoding="utf-8"))
    with gzip.open(root / "context-both.json.gz") as f:
        data = json.load(f)
    a, b = (data[name] for name in ARMS)
    def clean(row):
        return {k: v for k, v in row["context"].items() if k not in ("locked_start", "excluded_ids")}
    if clean(a) != clean(b) or a["suitable"] != b["suitable"]:
        raise ValueError("两组的冻结空间输入存在差异")
    context = FrozenPlanningContext.from_dict(clean(b))
    cases = {t["base_task_id"]: t["scenarios"][SCENARIO] for t in matrix["tasks"]
             if t["difficulty"] == "complex" and t["repetition"] == 1}
    return context, cases, matrix["engine"]["planning_experience_release"]["policy"]


def ids(plan):
    return {r for phase in plan for r in phase}


def available(context, plan):
    return sorted(context.candidate_index.keys() - ids(plan) - set(context.excluded_ids))


def evidence(context):
    """各分区的静态供给与活动资料。各组共用同一原始空间底图。"""
    groups = defaultdict(list)
    for c in context.candidates:
        groups[c.zone_id].append(c)
    return {"列": ["分区", "就业权重", "适宜车位数", "关联POI去重数", "平均接网距离km"],
            "行": [[zone, round(weight, 7), len(groups[zone]),
                     len({p for c in groups[zone] for p in c.covered_pois}),
                     round(mean(context.substation_distances_km[c.rps_id] for c in groups[zone]), 4)
                     if groups[zone] else None] for zone, weight in sorted(context.activity_weights.items())]}


def setup(context, case, spec, wave=0, previous=None):
    """每波接续已提交布局，保留早先的封闭路段，按共同的等权规则补位。"""
    blocked = set(spec["blocked"])
    if blocked:
        context = replace(context, candidates=tuple(c for c in context.candidates if c.rps_id not in blocked))
    plan = case["reference_plan"] if previous is None else previous
    withdrawn = [rid for batch in spec["waves"][:wave + 1] for rid in batch]
    task = {"reference_plan": plan, "targets": spec["targets"]}
    if set(withdrawn).intersection(plan[1]):
        task["event"] = {"stage": 2, "withdrawn_ids": withdrawn,
                         "reason": f"受控施工，第{wave + 1}次通知，累计退出{len(withdrawn)}个车位"}
    elif not set(withdrawn).intersection(ids(plan)):
        context = replace(context, candidates=tuple(c for c in context.candidates if c.rps_id not in set(withdrawn)))
    else:
        raise ValueError("施工通知仅影响第三期，超出扩张期事件的定义")
    validate_targets(task["targets"], context)
    constrained, start, _ = prepare_search(context, task, None)
    return context, task, constrained, start


def prove_feasible(con, start, targets, budget):
    """用既有边际估计提出换位，并交原评价器逐步复核。验证记录与模型输入分开。"""
    plan = [list(p) for p in start]
    moves = []
    for _ in range(budget + 1):
        result = evaluate_plan(con, plan, SCENARIO)
        gaps = quality_gaps(result, targets)
        if not gaps:
            return moves
        if len(moves) == budget:
            break
        stage = gaps[0]["stage"]
        opts, _ = rank_replacements(con, plan, result, targets, stage, list(plan[stage-1]),
                                    available(con, plan), limit=1)
        if not opts or opts[0]["estimated_gap_reduction"] <= 0:
            break
        old, new = opts[0]["selected_id"], opts[0]["candidate_id"]
        plan[stage-1][plan[stage-1].index(old)] = new
        moves.append([stage, old, new])
    raise ValueError(f"给定评价次数内未找到可行方案 {gaps}")


def dispersed(context, case, spec, rng):
    """在模型推理前按初始缺口匹配，控制分散施工与原路段的冲击强度。"""
    _, _, con, start = setup(context, case, spec)
    target = gap_cost(quality_gaps(evaluate_plan(con, start), spec["targets"]))
    original = spec["waves"][0]
    zones = {context.candidate_index[r].zone_id for r in original}
    alternatives = defaultdict(list)
    for rid in case["reference_plan"][1]:
        zone = context.candidate_index[rid].zone_id
        if zone not in zones:
            alternatives[zone].append(rid)
    choices = []
    for _ in range(12):
        other = [rng.choice(alternatives[z]) for z in rng.sample(sorted(alternatives), 3)]
        group = sorted(rng.sample(original, len(original)-len(other)) + other)
        _, _, con, start = setup(context, case, {**spec, "waves": [group]})
        cost = gap_cost(quality_gaps(evaluate_plan(con, start), spec["targets"]))
        if cost > 0:
            choices.append((abs(cost-target), group))
    return min(choices)[1]


def design(context, cases):
    rng = random.Random(SEED)
    specs, certificates = [], {}
    for road, name in ROADS.items():
        case = cases[road]
        exits = case["event"]["withdrawn_ids"]
        primary = [t for t in case["targets"] if t["metric"] == PRIMARY[road]]
        baseline = {"road": road, "waves": [exits], "targets": [t for t in primary if t["stage"] == 2],
                    "blocked": [], "extra_evidence": False}
        _, _, con, start = setup(context, case, baseline)
        pool = sorted(available(con, start), key=lambda rid: (con.substation_distances_km[rid], rid))
        n = len(exits) // 2
        changes = {"base": {}, "information": {"extra_evidence": True},
                   "constraints": {"blocked": pool[(len(pool)+1)//2:]},
                   "objectives": {"targets": [t for t in case["targets"] if t["stage"] == 2]},
                   "space": {"waves": [dispersed(context, case, baseline, random.Random(SEED))]},
                   "dynamic": {"waves": [exits[:n], exits[n:]]}, "decision": {"targets": primary}}
        for axis, change in changes.items():
            key = f"{road}-{axis}"
            spec = {**baseline, **change, "axis": axis, "id": key}
            prior = None
            cert = []
            for wave in range(len(spec["waves"])):
                _, _, constrained, seed = setup(context, case, spec, wave, prior)
                validate_plan(constrained, seed)
                if axis in ("information", "objectives", "constraints", "decision") and start != seed:
                    raise ValueError(f"{key} 改变了共同起点")
                initial = evaluate_plan(constrained, seed)
                gaps = quality_gaps(initial, spec["targets"])
                if not gaps and axis != "dynamic":
                    raise ValueError(f"{key} 初始方案直接达标")
                moves = prove_feasible(constrained, seed, spec["targets"], BUDGET["evaluations"]//len(spec["waves"]))
                prior = [list(phase) for phase in seed]
                for stage, old, new in moves:
                    prior[stage-1][prior[stage-1].index(old)] = new
                validate_plan(constrained, prior)
                cert.append({"initial_gaps": gaps, "pool_size": len(available(constrained, seed)), "moves": moves})
            certificates[key] = cert
            spec["exit_zones"] = sorted({context.candidate_index[r].zone_id for x in spec["waves"] for r in x})
            specs.append(spec)
    rng.shuffle(specs)
    for i, spec in enumerate(specs):
        spec["order"] = list(ARMS[::1 if i % 2 == 0 else -1])
    return {"seed": SEED, "budget": BUDGET, "scenario": SCENARIO, "tasks": specs}, certificates


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("r3", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    ctx, cases, policy = load_inputs(args.r3)
    matrix, proofs = design(ctx, cases)
    save(args.output / "design.json", matrix)
    save(args.output / "feasibility.json", proofs)
    print(len(matrix["tasks"]), "对任务可行，策略版本", policy["version"])
