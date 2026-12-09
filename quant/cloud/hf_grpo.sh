#!/usr/bin/env bash
# Set HF_MERGED_MODEL to the previous stage's merged org/model ID, not an adapter.
# For round 2, set GRPO_OUTPUT_DIR to a fresh /outputs directory and pass --dataset.
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/hf_job.sh"

allow_dataset=true parse_job_options "$@"
: "${HF_MERGED_MODEL:?Set HF_MERGED_MODEL to the merged Hub model ID}"
if [[ ! $HF_MERGED_MODEL =~ ^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$ ]]; then
    printf 'HF_MERGED_MODEL must be a Hub model ID (org/model), not a checkpoint path.\n' >&2
    exit 2
fi
require_data_volume "${dataset_override:-/data/offline_grpo_r1.jsonl}"
run_hf_job halo-quant-grpo h200 4h \
    bash quant/cloud/train_in_job.sh scripts/training/grpo/offline.py \
    quant/configs/offline-grpo-gemma4-26b-lora.yaml "$dataset_override" \
    "--model_name_or_path=$HF_MERGED_MODEL" \
    "--output_dir=${GRPO_OUTPUT_DIR:-/outputs/offline-grpo-r1-gemma4-26b-lora}"
