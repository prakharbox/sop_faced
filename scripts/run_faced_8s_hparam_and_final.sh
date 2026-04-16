#!/usr/bin/env bash

set -euo pipefail

if [ "$#" -lt 3 ]; then
  echo "Usage: bash scripts/run_faced_8s_hparam_and_final.sh <prepared_8s_data_path> <output_root> <checkpoint> [extra pipeline args]"
  exit 1
fi

DATA_PATH="$1"
OUTPUT_ROOT="$2"
CHECKPOINT="$3"
shift 3

python scripts/faced_8s_hparam_pipeline.py \
  --data_path "${DATA_PATH}" \
  --output_root "${OUTPUT_ROOT}" \
  --checkpoint "${CHECKPOINT}" \
  "$@"
