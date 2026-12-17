#!/usr/bin/env bash
# Unattended Quest experiment run: plans -> main run -> report.
# Usage (in tmux): bash tools/quest/run_all.sh [gpu] [out dir]   ; logs in <out>/logs, done marker ALL_DONE.
#   gpu      CUDA device to use (default 1, so that GPU 0 can host the SAM 3 server)
#   out dir  experiment folder, relative to qwen3d_turbo/ (default outputs/quest_exp)
# Env: QWEN3D_PY (default .venv/bin/python), QUEST_DATA (required: the dataset root of tools/quest_dataset.py export).
# Expects Qwen-3D's weights in ckpts/qwen3d_3b.pth and CUDA 13 in /usr/local/cuda-13.0 (else change the two lines below).
set -uo pipefail
cd "$(dirname "$0")/../.."
export CUDA_VISIBLE_DEVICES="${1:-1}"
export PATH=/usr/local/cuda-13.0/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda-13.0/lib64:${LD_LIBRARY_PATH:-}
export TOKENIZERS_PARALLELISM=false PYTHONPATH=. HF_HUB_OFFLINE=1
PY=${QWEN3D_PY:-.venv/bin/python}
D=${QUEST_DATA:?set QUEST_DATA to the Quest dataset root}
E=${2:-outputs/quest_exp}
mkdir -p $E/logs
rm -f $E/ALL_DONE
$PY tools/quest/make_plan.py $E
echo "$(date -Is) main" | tee -a $E/logs/progress.log
$PY tools/quest_experiments.py --data $D --out $E --plan $E/plan_main.json --tag reference > $E/logs/reference.log 2>&1
rc=$?; echo "$(date -Is) main exit $rc" | tee -a $E/logs/progress.log
$PY tools/quest/report.py --data $D --exp $E --out $E/report > $E/logs/report.log 2>&1
rc=$?; echo "$(date -Is) report exit $rc" | tee -a $E/logs/progress.log
date -Is > $E/ALL_DONE
