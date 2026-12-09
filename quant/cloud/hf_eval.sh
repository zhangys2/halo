#!/usr/bin/env bash
# Set EVAL_DATA to a public Hub dataset spec or a referenced JSONL under /data.
# Set HF_MODEL_ID to evaluate a merged checkpoint; it defaults to base Gemma.
# EVAL_SEED and EVAL_BATCH_SIZE default to 42 and 8.
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/hf_job.sh"

allow_dataset=false parse_job_options "$@"
: "${EVAL_DATA:?Set EVAL_DATA to the scored evaluation dataset}"
require_data_volume "$EVAL_DATA"
model=${HF_MODEL_ID:-google/gemma-4-26B-A4B-it}
seed=${EVAL_SEED:-42}
run_hf_job halo-quant-eval h200 4h \
    python quant/eval.py --backend hf --model "$model" --seed "$seed" \
    --eval_data "$EVAL_DATA" --batch_size "${EVAL_BATCH_SIZE:-8}" \
    --output_dir "/outputs/eval/${model//\//-}/seed-$seed"
