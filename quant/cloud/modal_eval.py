"""Run the judged eval via modal run, or preview it with Python --dry-run."""

import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path

if __name__ != "__main__":
    import modal

IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
QUANT_DIR = Path(__file__).resolve().parents[1]
WORKSPACE = "/workspace"
OUTPUTS = "/outputs"
DEFAULT_MODEL = "google/gemma-4-26B-A4B-it"


def _eval_command(model: str, data: str, seed: int, batch_size: int) -> list[str]:
    return [
        "python",
        "quant/eval.py",
        "--backend",
        "hf",
        "--model",
        model,
        "--seed",
        str(seed),
        "--eval_data",
        data,
        "--batch_size",
        str(batch_size),
        "--output_dir",
        f"{OUTPUTS}/eval/{model.replace('/', '-')}/seed-{seed}",
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", required=True)
    parser.parse_args()
    data = os.environ.get("EVAL_DATA")
    if not data:
        parser.error("Set EVAL_DATA to the scored evaluation dataset")
    model = os.environ.get("HF_MODEL_ID") or DEFAULT_MODEL
    seed = int(os.environ.get("EVAL_SEED", "42"))
    batch_size = int(os.environ.get("EVAL_BATCH_SIZE", "8"))
    volume_name = os.environ.get("MODAL_OUTPUT_VOLUME") or "halo-quant-runs"
    secret_name = os.environ.get("MODAL_HF_SECRET")
    launcher = [
        "env",
        f"MODAL_OUTPUT_VOLUME={volume_name}",
        f"MODAL_HF_SECRET={secret_name or ''}",
        "modal",
        "run",
        str(Path(__file__).resolve()),
        "--model",
        model,
        "--eval-data",
        data,
        "--seed",
        str(seed),
        "--batch-size",
        str(batch_size),
    ]
    job_command = _eval_command(model, data, seed, batch_size)
    sys.stdout.write(f"{shlex.join(launcher)}\n# H200 on {IMAGE}: {shlex.join(job_command)}\n")
    raise SystemExit(0)

# Use Modal Image Builder 2025.06 or newer to keep its SDK apart from Halo's dependencies.
app = modal.App("halo-quant-eval")
image = (
    modal.Image.from_registry(IMAGE)
    .entrypoint([])
    .env(
        {
            "HF_HOME": "/root/tmp/hf",
            "TMPDIR": "/root/tmp",
            "PYTHONPATH": WORKSPACE,
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
    )
    .add_local_dir(QUANT_DIR, f"{WORKSPACE}/quant", ignore=["**/.*", "**/__pycache__", "**/*.pyc"])
)
volume = modal.Volume.from_name(
    os.environ.get("MODAL_OUTPUT_VOLUME") or "halo-quant-runs", create_if_missing=True, version=2
)
# Name of an existing Modal secret holding HF_TOKEN, needed only for private checkpoints.
secret_name = os.environ.get("MODAL_HF_SECRET")
secrets = [modal.Secret.from_name(secret_name)] if secret_name else []


@app.function(image=image, gpu="H200", volumes={OUTPUTS: volume}, secrets=secrets, timeout=4 * 3600)
def run(command: list[str]) -> None:
    Path(os.environ["TMPDIR"]).mkdir(parents=True, exist_ok=True)
    subprocess.run(command, cwd=WORKSPACE, check=True)
    volume.commit()


@app.local_entrypoint()
def main(model: str = "", eval_data: str = "", seed: int = -1, batch_size: int = 0) -> None:
    """Evaluate public Hub data or JSONL staged on the output volume or in quant/."""
    data = eval_data or os.environ.get("EVAL_DATA")
    if not data:
        raise SystemExit("Set EVAL_DATA or pass --eval-data")
    run.remote(
        _eval_command(
            model or os.environ.get("HF_MODEL_ID") or DEFAULT_MODEL,
            data,
            seed if seed != -1 else int(os.environ.get("EVAL_SEED", "42")),
            batch_size or int(os.environ.get("EVAL_BATCH_SIZE", "8")),
        )
    )
