#!/usr/bin/env bash
# 在 R3 同级的新目录中构建多 Agent 对照，保留原版的全部输入和单 Agent 实测记录。
set -eu
repo="$(cd "$(dirname "$0")" && pwd)"
baseline="$(cd "$1" && pwd)"
out="$2"
r3="$(dirname "$out")/p0-gulou-repair-20261212-r3"
mkdir "$out"
cp "$repo"/{complexity_design.py,run_complexity.py,run_worker.sh,summarize_complexity.py} "$out/"
cp -R "$r3/source/rcpp_core" "$out/"
cp "$repo/search_budget.py" "$out/rcpp_core/"
patch -d "$out" -p1 < "$repo/planning_search.patch"
for part in . matched; do
    data="$baseline/$part"
    dest="$out/$part"
    mkdir -p "$dest/runs" "$dest/traces"
    cp "$data"/{design,feasibility}.json "$dest/"
    cp "$data"/runs/*-single-agent.json "$dest/runs/"
    cp -R "$data"/traces/*-single-agent "$dest/traces/"
done
