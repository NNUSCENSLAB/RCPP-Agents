#!/usr/bin/env bash
set -eu
out="$(cd "$(dirname "$0")" && pwd)"
base="$(dirname "$out")"
r3="$base/p0-gulou-repair-20261212-r3"
source "$r3/runtime-env.sh"
cd "$out"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
exec "$py" -u run_complexity.py "$r3" "${out}/${3:-.}" --model "$RCPP_SEMANTIC_QWEN3_BASE" --worker "$1" --workers "$2"
