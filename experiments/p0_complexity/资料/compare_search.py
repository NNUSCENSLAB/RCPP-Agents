"""复算冻结任务中的单 Agent、原版多 Agent 与优化版多 Agent，分别汇总主实验和空间补充。"""
import argparse
from pathlib import Path
from statistics import mean

from complexity_design import ARMS, LEVELS, ROADS, load_inputs
from rcpp_core.planning_metrics import layout_key
from summarize_complexity import check_run, load, write_table


GROUPS = ("单 Agent", "原版多 Agent", "优化版多 Agent")


def paired_runs(ctx, cases, original, optimized):
    design = load(original / "design.json")
    if design != load(optimized / "design.json"):
        raise ValueError("优化前后使用了不同任务矩阵")
    for spec in design["tasks"]:
        runs = []
        for root, arm in ((original, ARMS[0]), (original, ARMS[1]), (optimized, ARMS[1])):
            run = load(root / "runs" / f"{spec['id']}-{arm}.json")
            if run["arm"] != arm or run["seed"] != design["seed"]:
                raise ValueError(spec["id"] + " 架构或种子与任务矩阵不一致")
            _, counts, final, _ = check_run(ctx, cases[spec["road"]], spec, run, root, design["budget"])
            runs.append({**run, **counts, "layout": layout_key(final)})
        if len({(r["model"], r["policy"]) for r in runs}) != 1:
            raise ValueError(spec["id"] + " 模型或经验策略不同")
        yield runs


def performance(label, group, summary):
    for name, runs in zip(GROUPS, zip(*group)):
        totals = [sum(r[k] for r in runs) for k in (
            "passed", "elapsed_s", "total_tokens", "calls", "tool_calls", "evaluations",
            "accepted", "roles", "duplicates", "tokens", "output_tokens")]
        totals[1] = round(totals[1], 3)
        gains = [r["gap_reduction"] for r in runs if r["gap_reduction"] is not None]
        summary.append([label, name, len(runs), *totals, sum(x > 0 for x in gains), mean(gains) if gains else None])


def compare(r3, original, optimized, dest):
    ctx, cases, _ = load_inputs(r3)
    main = list(paired_runs(ctx, cases, original, optimized))
    matched = list(paired_runs(ctx, cases, original / "matched", optimized / "matched"))
    summary, pairs = [], []
    performance("六类扩展", [g for g in main if g[0]["axis"] != "base"], summary)
    performance("全部主实验", main, summary)
    for axis, name in LEVELS.items():
        performance(name, [g for g in main if g[0]["axis"] == axis], summary)
    performance("等缺口空间补充", matched, summary)
    for batch, group in (("主实验", main), ("等缺口空间补充", matched)):
        for single, old, new in group:
            pairs.append([batch, ROADS[new["road"]], LEVELS[new["axis"]],
                          single["total_tokens"], old["total_tokens"], new["total_tokens"],
                          old["total_tokens"] - new["total_tokens"],
                          single["gap_reduction"], old["gap_reduction"], new["gap_reduction"],
                          int(old["layout"] == new["layout"]), int(old["passed"]), int(new["passed"]),
                          old["evaluations"], new["evaluations"], old["accepted"], new["accepted"],
                          " / ".join(w["stop"] for w in new["waves"])])
    dest.mkdir(parents=True, exist_ok=True)
    write_table(dest / "三组指标.csv", ["范围", "架构", "任务数", "通过数", "累计规划秒数", "规划总Token",
        "模型调用", "工具调用", "评分布局", "采纳调整", "角色调用", "重复布局提案", "输入Token", "输出Token",
        "质量改善任务数", "平均缺口消减比例"], summary)
    write_table(dest / "逐项对比.csv", ["批次", "道路", "复杂度", "单组Token", "原多组Token", "新多组Token",
        "优化节省Token", "单组缺口消减比例", "原多组缺口消减比例", "新多组缺口消减比例", "优化前后最终分期布局一致",
        "原多组通过", "新多组通过", "原多组评分数", "新多组评分数", "原多组采纳数", "新多组采纳数", "新多组停止原因"], pairs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("r3", "original", "optimized", "dest"):
        parser.add_argument(name, type=Path)
    compare(**vars(parser.parse_args()))
