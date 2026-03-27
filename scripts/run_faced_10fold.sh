#!/usr/bin/env bash

set -euo pipefail

if [ "$#" -lt 4 ]; then
  echo "Usage: bash scripts/run_faced_10fold.sh <data_root> <output_root> <log_root> <checkpoint> [epochs] [batch_size] [learning_rate]"
  exit 1
fi

DATA_ROOT="$1"
OUTPUT_ROOT="$2"
LOG_ROOT="$3"
CHECKPOINT="$4"
EPOCHS="${5:-50}"
BATCH_SIZE="${6:-32}"
LEARNING_RATE="${7:-1e-4}"

for fold in $(seq 0 9); do
  FOLD_OUTPUT="${OUTPUT_ROOT}/faced_fold${fold}"
  FOLD_LOG="${LOG_ROOT}/faced_fold${fold}"

  mkdir -p "${FOLD_OUTPUT}" "${FOLD_LOG}"

  python run_class_finetuning.py \
    --output_dir "${FOLD_OUTPUT}" \
    --log_dir "${FOLD_LOG}" \
    --model labram_base_patch200_200 \
    --finetune "${CHECKPOINT}" \
    --data_path "${DATA_ROOT}" \
    --dataset FACED \
    --fold "${fold}" \
    --n_folds 10 \
    --val_fold_offset 1 \
    --input_size 1600 \
    --batch_size "${BATCH_SIZE}" \
    --lr "${LEARNING_RATE}" \
    --weight_decay 0.05 \
    --epochs "${EPOCHS}" \
    --warmup_epochs 5 \
    --layer_decay 0.65 \
    --drop_path 0.1 \
    --disable_rel_pos_bias \
    --abs_pos_emb \
    --disable_qkv_bias \
    --seed 0
done
