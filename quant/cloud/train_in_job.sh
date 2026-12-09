#!/usr/bin/env bash
set -euo pipefail

script=$1 config=$2 dataset=$3
shift 3

if [[ -n $dataset ]]; then
    # Halo 1.3.0 does not CLI-cast dataset's str | list[str] type.
    generated=$(mktemp --suffix=.yaml)
    trap 'rm -f -- "$generated"' EXIT
    python - "$config" "$generated" "$dataset" <<'PY'
import sys
from pathlib import Path

import yaml

source, dest, dataset = sys.argv[1:]
config = yaml.safe_load(Path(source).read_text(encoding="utf-8"))
config["dataset"] = [dataset]
Path(dest).write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
PY
    config=$generated
fi

torchrun --nproc_per_node=1 "$script" "$config" "$@"
