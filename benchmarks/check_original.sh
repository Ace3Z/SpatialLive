#!/bin/bash
# Our Qwen-3D code against the original release (github.com/ll220/qwen3d at bf91573, the code ours starts from) on the
# same sentences, both through Qwen-3D's own evaluation (qwen3d_top5.sh): ours reuses the prepared scene between the
# queries of a scene, the original runs its plain forward per query (QWEN3D_CODE, run_eval.py), both with the
# determinism switch on. Prints whether the top-five masks, scores and subsets are equal bit for bit
# (compare_runs.py static) and each code's time per query as detectron2's evaluator gives it (pure compute time per
# query, its first 5 queries left out), with their ratio. Times depend on the GPU.
# Run in the qwen3d environment, one GPU; git and network for the clone (OUT/qwen3d_bf91573, kept for later runs).
# usage: bash check_original.sh DATA WEIGHTS OUT SCENES
set -eu
DATA=$1 WEIGHTS=$2 OUT=$3 SCENES=$4
HERE=$(cd "$(dirname "$0")" && pwd)
ORIG=$OUT/qwen3d_bf91573
mkdir -p "$OUT"
[ -d "$ORIG" ] || { git clone -q https://github.com/ll220/qwen3d "$ORIG" && git -C "$ORIG" checkout -q bf91573; }
bash "$HERE/qwen3d_top5.sh" "$DATA" "$WEIGHTS" "$OUT/ours" "$SCENES" > "$OUT/ours.log" 2>&1
QWEN3D_CODE=$ORIG bash "$HERE/qwen3d_top5.sh" "$DATA" "$WEIGHTS" "$OUT/original" "$SCENES" > "$OUT/original.log" 2>&1
python -I "$HERE/compare_runs.py" static "$OUT/ours" "$OUT/original"
per_query() { grep -h 'Total inference pure compute time' "$OUT/$1/run/all/log.txt" | tail -1 | sed 's/.*(\([0-9.]*\) s \/ iter.*/\1/'; }
A=$(per_query ours) B=$(per_query original)
awk -v a="$A" -v b="$B" 'BEGIN { printf "s per query: ours %.2f, original %.2f (%.1fx)\n", a, b, b / a }'
