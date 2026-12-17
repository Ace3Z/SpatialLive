#!/bin/bash
# Qwen-3D's top 5 for every Locate 3D sentence of a data root (common.py: ScanNet++ prepared as Qwen-3D prepares it, or
# ARKitScenes after arkitscenes/convert.py): Qwen-3D's own evaluation (train.py --eval-only, batch 1, its views, its KNN
# point subset, the gold target words of the annotation) through run_eval.py, which records the top 5 (capture.py).
# Run in the qwen3d environment, one GPU. SCENES (comma list, default all) and TAG (default all) split a run over GPUs:
# one TAG per run, same OUT. NW: data-loader workers (default 2; 0 needs less /dev/shm and gives the same outputs).
# WORDS=spacy: spaCy's target words instead of the annotation's (capture.py), as in the app. QWEN3D_CODE: another Qwen-3D
# checkout to run instead (run_eval.py; check_original.sh).
# usage: bash qwen3d_top5.sh DATA WEIGHTS OUT [SCENES] [TAG]
set -u
mkdir -p "$3"
DATA=$(realpath "$1") WEIGHTS=$(realpath "$2") OUT=$(realpath "$3") SCENES=${4:-} TAG=${5:-all}
HERE=$(cd "$(dirname "$0")" && pwd)
export DETECTRON2_DATASETS=$DATA/SEMSEG_100k LOCATE3D_DATASET=$DATA/locate3d OUTPUT_DIR_PREFIX=$OUT
export CAPTURE_OUT=$OUT CAPTURE_TAG=$TAG CAPTURE_SCENES=$SCENES CAPTURE_WORDS=${WORDS:-annotation}
export WANDB_MODE=disabled TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python -I "$HERE/run_eval.py" --dist-url="tcp://127.0.0.1:$((19801 + RANDOM % 3000))" --num-gpus 1 --num-machines 1 \
  --config-file qwen3d/configs/qwen_3d.yaml --eval-only --resume \
  OUTPUT_DIR "$OUT/run/$TAG" SOLVER.IMS_PER_BATCH 1 SOLVER.CHECKPOINT_PERIOD 8000 TEST.EVAL_PERIOD 16000 \
  INPUT.FRAME_LEFT 7 INPUT.FRAME_RIGHT 7 INPUT.SAMPLING_FRAME_NUM 15 SOLVER.TEST_IMS_PER_BATCH 1 \
  DATALOADER.NUM_WORKERS 2 DATALOADER.TEST_NUM_WORKERS "${NW:-2}" \
  SCANNETPP_DATA_DIR "$DATA/mask3d_processed/scannetpp/validation_database.yaml" USE_SCAN_ALIGN_MATRIX False \
  SLURM_JOB_ID '""' SLURM_SUBMIT_DIR '""' SOLVER.IMS_PER_BATCH_2D 1 SOLVER.IMS_PER_BATCH_3D 1 \
  VISUALIZE_LOG_DIR "$OUT/run/$TAG/viz_ref" TEST_RESULT_EXPORT_PATH "$OUT/run/$TAG/test_results" BREAKPOINT_ON_ERROR False \
  GENERATION False USE_AUTO_NOUN_DETECTION False MODEL.WEIGHTS "$WEIGHTS" \
  DATASETS.TEST "('locate3d_ref_scannetpp_val_single_batched',)" USE_WANDB False
rc=$?
[ $rc = 0 ] && touch "$OUT/DONE_$TAG"
exit $rc
