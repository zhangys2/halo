"""Offline checks for the training recipes and cloud command previews."""

import shlex
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
CLOUD = ROOT / "quant" / "cloud"
IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
SFT = "sft-gemma4-26b-lora.yaml"
GRPO = "offline-grpo-gemma4-26b-lora.yaml"


def _load_config(filename):
    return yaml.safe_load((ROOT / "quant" / "configs" / filename).read_text(encoding="utf-8"))


@pytest.mark.parametrize(("filename", "dataset", "lr"), [(SFT, "sft_train", 1e-4), (GRPO, "offline_grpo_r1", 3e-6)])
def test_training_config_keeps_gemma_lora_and_bf16(filename, dataset, lr):
    config = _load_config(filename)
    assert config["dataset"] == [f"/data/{dataset}.jsonl"]
    assert config["learning_rate"] == lr
    assert config["num_train_epochs"] == 1
    assert config["use_peft"] and config["save_only_model"]
    assert set(config["lora_target_modules"]) == {"q_proj", "k_proj", "v_proj", "o_proj"}
    assert config["bf16"] is True and not config.get("fp16")
    assert config["fp32_experts"] is False
    assert config["attn_implementation"] == "sdpa"
    assert config["chat_template"] == "quant/gemma4-nothink.jinja"
    assert config["force_chat_template"] is True
    assert config["report_to"] == "none"
    if filename == SFT:
        assert "use_chunked_grpo_logprobs" not in config
        assert config["assistant_message_template"] == "<|turn>model\n<|channel>thought\n<channel|>"
        assert config["train_on_completions_only"] and config["packing"]
        assert config["max_length"] == 4096
    else:
        assert "assistant_message_template" not in config
        assert config["use_chunked_grpo_logprobs"] is True
        assert (config["max_prompt_length"], config["max_completion_length"]) == (1152, 1056)
        assert config["kl_beta"] == 0.03


@pytest.fixture
def job_env(tmp_path):
    tool = tmp_path / "hf"
    tool.write_text("#!/bin/bash\nexit 97\n", encoding="utf-8")
    tool.chmod(0o700)
    return {
        "PATH": f"{tmp_path}:/usr/bin:/bin",
        "HF_TOKEN": "synthetic-token-must-not-be-printed",
        "HF_USER": "test-team",
        "HF_OUTPUT_BUCKET": "test-runs",
        "HF_MERGED_MODEL": "test-team/merged",
        "HF_MODEL_ID": "test-team/final",
        "ADAPTER_DIR": "/outputs/sft/checkpoint-100",
        "EVAL_DATA": "/data/heldout.jsonl",
        "EVAL_SEED": "43",
        "EVAL_BATCH_SIZE": "4",
        "HF_DATA_VOLUME": str(tmp_path / "data with spaces"),
    }


@pytest.mark.parametrize(
    ("launcher", "flavor", "payload"),
    [
        (
            "sft",
            "h200",
            [
                "bash",
                "quant/cloud/train_in_job.sh",
                "scripts/training/sft.py",
                f"quant/configs/{SFT}",
                "test-team/data@train[:64]",
                "--output_dir=/outputs/sft-gemma4-26b-lora",
            ],
        ),
        (
            "grpo",
            "h200",
            [
                "bash",
                "quant/cloud/train_in_job.sh",
                "scripts/training/grpo/offline.py",
                f"quant/configs/{GRPO}",
                "",
                "--model_name_or_path=test-team/merged",
                "--output_dir=/outputs/offline-grpo-r1-gemma4-26b-lora",
            ],
        ),
        (
            "merge_upload",
            "cpu-performance",
            ["bash", "quant/cloud/hf_merge_upload.sh", "--in-job", "/outputs/sft/checkpoint-100", "test-team/merged"],
        ),
        (
            "eval",
            "h200",
            [
                "python",
                "quant/eval.py",
                "--backend",
                "hf",
                "--model",
                "test-team/final",
                "--seed",
                "43",
                "--eval_data",
                "/data/heldout.jsonl",
                "--batch_size",
                "4",
                "--output_dir",
                "/outputs/eval/test-team-final/seed-43",
            ],
        ),
    ],
)
def test_hf_preview_has_the_exact_job_arguments(job_env, launcher, flavor, payload):
    args = ["bash", str(CLOUD / f"hf_{launcher}.sh"), "--dry-run"]
    if launcher == "sft":
        args.append("--dataset=test-team/data@train[:64]")
    result = subprocess.run(args, env=job_env, text=True, capture_output=True, check=True)
    assert job_env["HF_TOKEN"] not in result.stdout + result.stderr
    argv = shlex.split(result.stdout)
    image_index = argv.index(IMAGE)
    assert argv[:3] == ["hf", "jobs", "run"]
    assert argv[argv.index("--secrets") + 1] == "HF_TOKEN"
    assert argv[argv.index("--flavor") + 1] == flavor
    assert argv[argv.index("--namespace") + 1] == "test-team"
    assert "HF_HOME=/root/tmp/hf" in argv
    assert f"{ROOT / 'quant'}:/workspace/quant:ro" in argv
    assert f"{job_env['HF_DATA_VOLUME']}:/data:ro" in argv
    assert "hf://buckets/test-team/test-runs:/outputs" in argv
    assert argv[image_index + 1 : image_index + 6] == ["--", "bash", "-ec", 'mkdir -p -- "$TMPDIR"; exec "$@"', "bash"]
    assert argv[image_index + 6 :] == payload


def test_training_override_reaches_halo_as_yaml(tmp_path):
    tool = tmp_path / "torchrun"
    tool.write_text(
        '#!/bin/bash\nset -euo pipefail\n[[ $1 == --nproc_per_node=1 && $2 == scripts/training/sft.py ]]\ncat "$3"\n',
        encoding="utf-8",
    )
    tool.chmod(0o700)
    source = "test-team/data:custom@train[:64]"
    result = subprocess.run(
        ["bash", str(CLOUD / "train_in_job.sh"), "scripts/training/sft.py", f"quant/configs/{SFT}", source],
        cwd=ROOT,
        env={"PATH": f"{tmp_path}:{Path(sys.executable).parent}:/usr/bin:/bin", "TMPDIR": str(tmp_path)},
        text=True,
        capture_output=True,
        check=True,
    )
    assert yaml.safe_load(result.stdout) == _load_config(SFT) | {"dataset": [source]}


def test_sft_accepts_a_hub_dataset_without_mounting_data(job_env):
    del job_env["HF_DATA_VOLUME"]
    args = ["bash", str(CLOUD / "hf_sft.sh"), "--dry-run"]
    missing = subprocess.run(args, env=job_env, text=True, capture_output=True)
    assert missing.returncode == 2 and "HF_DATA_VOLUME" in missing.stderr
    hub = subprocess.run([*args, "--dataset=test-team/data@train"], env=job_env, capture_output=True, check=True)
    argv = shlex.split(hub.stdout.decode())
    assert "test-team/data@train" in argv
    assert not any(arg.endswith(":/data:ro") for arg in argv)


@pytest.mark.parametrize("script", sorted(CLOUD.glob("*.sh")), ids=lambda path: path.name)
def test_shell_syntax(script):
    subprocess.run(["bash", "-n", str(script)], check=True, capture_output=True)


def test_modal_preview_keeps_the_secret_value_out_of_both_commands(job_env):
    env = job_env | {
        "MODAL_HF_SECRET": "test-hf-secret",
        "MODAL_OUTPUT_VOLUME": "test-volume",
        "EVAL_DATA": "/outputs/heldout.jsonl",
    }
    launch, remote = subprocess.run(
        [sys.executable, str(CLOUD / "modal_eval.py"), "--dry-run"],
        env=env,
        text=True,
        capture_output=True,
        check=True,
    ).stdout.splitlines()
    assert env["HF_TOKEN"] not in launch + remote
    assert shlex.split(launch) == [
        "env",
        "MODAL_OUTPUT_VOLUME=test-volume",
        "MODAL_HF_SECRET=test-hf-secret",
        "modal",
        "run",
        str(CLOUD / "modal_eval.py"),
        "--model",
        "test-team/final",
        "--eval-data",
        "/outputs/heldout.jsonl",
        "--seed",
        "43",
        "--batch-size",
        "4",
    ]
    assert remote.startswith(f"# H200 on {IMAGE}: python quant/eval.py --backend hf ")
    assert remote.endswith("--output_dir /outputs/eval/test-team-final/seed-43")
