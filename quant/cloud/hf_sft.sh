#!/usr/bin/env bash
# HF_USER and HF_DATA_VOLUME are needed for the default /data/sft_train.jsonl.
# Or pass --dataset=org/dataset@train. Set SFT_OUTPUT_DIR for a separate run.
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/hf_job.sh"

allow_dataset=true parse_job_options "$@"
require_data_volume "${dataset_override:-/data/sft_train.jsonl}"
run_hf_job halo-quant-sft h200 4h \
    bash quant/cloud/train_in_job.sh scripts/training/sft.py \
    quant/configs/sft-gemma4-26b-lora.yaml "$dataset_override" \
    "--output_dir=${SFT_OUTPUT_DIR:-/outputs/sft-gemma4-26b-lora}"
