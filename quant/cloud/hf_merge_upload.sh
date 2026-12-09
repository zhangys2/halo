#!/usr/bin/env bash
# Set ADAPTER_DIR to the chosen /outputs/.../checkpoint-N in this job's bucket.
# Set HF_MERGED_MODEL to a fresh private org/model ID for this stage.
set -euo pipefail

if [[ ${1:-} == --in-job ]]; then
    adapter=${2:?Missing adapter directory}
    repo=${3:?Missing merged Hub model ID}
    if [[ ! -s $adapter/adapter_config.json || ! -s $adapter/adapter_model.safetensors ]]; then
        printf 'No complete LoRA adapter in %s\n' "$adapter" >&2
        exit 2
    fi
    merged=$(mktemp -d "$TMPDIR/halo-merged.XXXXXXXX")
    python scripts/after_training/merge_peft_adapters.py \
        --adapter_dir "$adapter" --output_dir "$merged" --streaming
    python - "$repo" "$merged" <<'PY'
import json
import sys
from pathlib import Path

from huggingface_hub import HfApi

repo, merged = sys.argv[1:]
folder = Path(merged)
index = folder / "model.safetensors.index.json"
if index.is_file():
    shards = set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values())
else:
    shards = {"model.safetensors"}
if not shards or not all((folder / name).is_file() and (folder / name).stat().st_size for name in shards):
    raise SystemExit("Streaming merge did not produce every model shard")

api = HfApi(token=True)
api.create_repo(repo, private=True, exist_ok=True, repo_type="model")
if not api.model_info(repo).private:
    raise SystemExit(f"Refusing to upload to public model repository {repo}")
api.upload_large_folder(repo_id=repo, folder_path=folder, repo_type="model")
expected = shards | {"config.json"}
if index.is_file():
    expected.add(index.name)
if missing := expected.difference(api.list_repo_files(repo, repo_type="model")):
    raise SystemExit(f"Missing files in {repo} after upload: {sorted(missing)}")
print(f"Uploaded {repo}")
PY
    exit
fi

source "$(dirname -- "${BASH_SOURCE[0]}")/hf_job.sh"
allow_dataset=false parse_job_options "$@"
: "${ADAPTER_DIR:?Set ADAPTER_DIR to the adapter checkpoint under /outputs}"
: "${HF_MERGED_MODEL:?Set HF_MERGED_MODEL to the destination model ID}"
if [[ $ADAPTER_DIR != /outputs/* || ! $HF_MERGED_MODEL =~ ^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$ ]]; then
    printf 'Use an adapter under /outputs and a destination Hub model ID (org/model).\n' >&2
    exit 2
fi
run_hf_job halo-quant-merge cpu-performance 4h \
    bash quant/cloud/hf_merge_upload.sh --in-job "$ADAPTER_DIR" "$HF_MERGED_MODEL"
