"""Run the frozen judged evaluation without Hub credentials or a committed eval file.

The 200 held-out items are regenerated from the public seed ranges in quant/schema.py (Task A 20000-20059, Task B
10000-10139) with quant.gen and quant.attach_reference, which need only numpy and scipy. The generated parameters
must be byte-identical to the frozen set (PARAMS_SHA256) before any model runs. Reference solutions are computed
locally; the SVI optimizer's output depends on the numerics libraries, so the full file matches REFERENCE_SHA256
only on some of them.
"""

import argparse
import os
import subprocess
import sys
from hashlib import file_digest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = "google/gemma-4-26B-A4B-it"
BASE_REVISION = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
PARAMS_SHA256 = "98f21d8463ebc98de14801402a0615a55884a8654b8377b1eea987b9c4252931"
# Parameters plus reference solutions, as used for the reported scores (numpy 2.5.5, scipy 1.18.1).
REFERENCE_SHA256 = "9ebaf0c740d737c875c69d5aca206cc72587996cb61a6cb064b719bf821935e7"
# (task, rows, first seed): Task A heldout is 60 rows from 20000, Task B heldout is 140 rows from 10000.
HELDOUT_PARTS = (("task_a", 60, 20000), ("task_b", 140, 10000))


def regenerate_eval_data(directory):
    """Write the 200-item eval JSONL into directory after checking that its parameters are the frozen ones."""
    directory.mkdir(parents=True, exist_ok=True)
    parts = []
    for task, count, first_seed in HELDOUT_PARTS:
        part = directory / f"{task}_params.jsonl"
        subprocess.run(
            [sys.executable, "-m", "quant.gen", "--task", task, "--split", "heldout", "--n", str(count),
             "--first-seed", str(first_seed), "--difficulty", "mixed", "--out", str(part)],
            cwd=ROOT, check=True,
        )
        parts.append(part)
    params = directory / "heldout_params.jsonl"
    params.write_bytes(b"".join(part.read_bytes() for part in parts))
    with params.open("rb") as source:
        if file_digest(source, "sha256").hexdigest() != PARAMS_SHA256:
            raise ValueError(f"Regenerated eval parameters are not the frozen 200-item set: {params}")
    result = directory / "heldout_200.jsonl"
    subprocess.run(
        [sys.executable, "-m", "quant.attach_reference", "--records", str(params), "--out", str(result),
         "--workers", "4"],
        cwd=ROOT, check=True,
    )
    with result.open("rb") as source:
        digest = file_digest(source, "sha256").hexdigest()
    if digest != REFERENCE_SHA256:
        print(f"Note: the reference file differs from the reported run's (sha256 {digest}); see SUBMISSION.md.",
              flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--seed", type=int, choices=(42, 43, 44), required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--allow-unsandboxed", action="store_true",
        help="On a host without Landlock, run model-written code with no file or network isolation. "
             "Use only in a disposable container.",
    )
    args = parser.parse_args()
    local_model = Path(args.model)
    model = str(local_model.resolve()) if local_model.exists() else args.model
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    os.environ["QUANT_SANDBOX"] = "auto" if args.allow_unsandboxed else "strict"
    work = Path(os.environ.setdefault("TMPDIR", str(Path.home() / "tmp"))).resolve()
    work.mkdir(parents=True, exist_ok=True)
    for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACEHUB_API_TOKEN"):
        os.environ.pop(key, None)
    sys.path.insert(0, str(ROOT))
    from quant.verify import sandbox_level

    if sandbox_level() != "hardened" and not args.allow_unsandboxed:
        raise RuntimeError("The judged evaluator requires Landlock")
    eval_data = regenerate_eval_data(work / "halo-judged-eval" / "data")
    if model == BASE:
        from huggingface_hub import snapshot_download

        model = snapshot_download(BASE, revision=BASE_REVISION, token=False)
    command = [
        sys.executable, str(ROOT / "quant/eval.py"), "--model", model, "--seed", str(args.seed),
        "--eval_data", str(eval_data), "--backend", "hf", "--batch_size", "32",
        "--max_new_tokens", "1536", "--temperature", "0.6", "--top_p", "0.95", "--verify_workers", "4",
    ]
    output = args.output_dir or work / "halo-judged-eval" / Path(model).name / f"seed-{args.seed}"
    command.extend(("--output_dir", str(output.resolve())))
    os.chdir(ROOT)
    os.execv(sys.executable, command)


if __name__ == "__main__":
    main()
