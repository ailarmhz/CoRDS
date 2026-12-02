#!/bin/bash
# Cross-layer cascade (Table 15):
#   bash scripts/run_cascade.sh [GPU_ID] [CASCADE_CONFIG] [DATASET] [DATA_PATH?]
# e.g. bash scripts/run_cascade.sh 0 configs/cascade/abl3_3anchor.json mlvu
CASCADE_CONFIG=$2
DATASET=$3
DATA_PATH=${4:-}
MODEL_PATH=${OVU_MODEL_PATH:-Qwen/Qwen2-VL-7B-Instruct}
EXP_TAG=${OVU_EXP_TAG:-cascade_$(basename "$CASCADE_CONFIG" .json)_${DATASET}}
DATA_ARG=""
[ -n "$DATA_PATH" ] && DATA_ARG="--data_path $DATA_PATH"
SUBSET_ARG=""
case "$DATASET" in
  mlvu)     SUBSET_ARG="--eval_indices_path configs/subsets/mlvu_n200.json" ;;
  videomme) SUBSET_ARG="--eval_indices_path configs/subsets/videomme_n500.json" ;;
esac

if [ -z "${HF_HOME:-}" ] && [ -z "${HF_HUB_CACHE:-}" ]; then
  if [ -n "${SCRATCH:-}" ]; then
    export HF_HOME="${SCRATCH}/.cache/huggingface"
  else
    export HF_HOME="$(cd "$(dirname "$0")/.." && pwd)/.hf_cache/huggingface"
  fi
  export HF_HUB_CACHE="${HF_HOME}/hub"
fi
mkdir -p "${HF_HUB_CACHE:-$HF_HOME/hub}" 2>/dev/null || true

PYTHON="${PYTHON:-python3}"
export PYTHONNOUSERSITE="${PYTHONNOUSERSITE:-1}"
CUDA_VISIBLE_DEVICES=$1 "$PYTHON" inference.py \
    --dataset $DATASET \
    $DATA_ARG \
    $SUBSET_ARG \
    --output_dir results/cascade \
    --exp_tag $EXP_TAG \
    --use_block_processing \
    --block_size 32 \
    --compress_frame_num 24 \
    --model_path $MODEL_PATH \
    --load_dumped \
    --compression_method cords \
    --cascade_policy_json $CASCADE_CONFIG \
    --max_frames_num 768 \
    --coreset_bicriteria_alpha 0.25 \
    --coreset_orthbonus_lambda 0.25 \
    --coreset_orthbonus_eta 0.25 \
    --coreset_orthbonus_mode maxcos \
    --coreset_orthbonus_beta 0.15 \
    --coreset_orthbonus_score_norm minmax \
    ${EXTRA_PY_ARGS:-}
