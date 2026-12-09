"""CPU unit tests for quant/eval.py: CLI parsing, template guard, summary math, batching, fake verifier and vLLM."""

from __future__ import annotations

import http.server
import json
import subprocess
import sys
import threading
import time
import types
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from quant.eval import (
    BatchStat,
    GenerationResult,
    HFGenerator,
    TextGenerator,
    VLLMGenerator,
    _count_generated_tokens,
    compute_metrics,
    load_eval_records,
    parse_args,
    resolve_chat_template,
    resolve_output_dir,
    resolve_record_prompt,
    run_eval,
)
from quant.schema import VerifyResult


class _RecordingGenerator(TextGenerator):
    """Deterministic fake generator that records every batch call and returns synthetic completions."""

    def __init__(self, tokens_per_item: int = 25) -> None:
        self.calls: list[dict[str, Any]] = []
        self._tokens_per_item = tokens_per_item

    def generate_all(
        self,
        prompts: Sequence[str],
        *,
        batch_size: int,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        seed: int,
    ) -> GenerationResult:
        self.calls.append(
            {
                "num_prompts": len(prompts),
                "batch_size": batch_size,
                "max_new_tokens": max_new_tokens,
                "temperature": temperature,
                "top_p": top_p,
                "seed": seed,
            }
        )
        completions: list[str] = []
        token_counts: list[int] = []
        batch_stats: list[BatchStat] = []
        for batch_idx, start in enumerate(range(0, len(prompts), batch_size)):
            chunk = prompts[start : start + batch_size]
            dt = 0.01 * len(chunk)
            toks = self._tokens_per_item * len(chunk)
            batch_stats.append(
                BatchStat(
                    batch_index=batch_idx,
                    batch_size=len(chunk),
                    wall_seconds=dt,
                    generated_tokens=toks,
                    tokens_per_sec=toks / dt,
                )
            )
            for offset in range(len(chunk)):
                idx = start + offset
                completions.append(f"```python\nprint({idx})\n```")
                token_counts.append(self._tokens_per_item)
        return GenerationResult(
            completions=completions,
            generated_tokens=token_counts,
            batch_stats=batch_stats,
            wall_seconds=sum(stat.wall_seconds for stat in batch_stats),
        )


def _write_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> Path:
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    return path


def test_eval_module_imports_without_torch_transformers_or_halo():
    """Importing quant.eval on a plain CPU host must not pull in torch, transformers, or halo."""
    code = (
        "import sys; import quant.eval; "
        "bad = [m for m in ('torch', 'transformers', 'halo', 'datasets') if m in sys.modules]; "
        "assert not bad, f'unexpected heavy imports: {bad}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], check=False, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


def test_parse_args_defaults_and_validation():
    args = parse_args(["--model", "google/gemma-4-26B-A4B-it", "--seed", "42"])
    assert args.backend == "hf"
    assert args.batch_size == 8
    assert args.batch_sizes_list is None
    assert args.max_new_tokens == 1024
    assert args.temperature == 0.6
    assert args.top_p == 0.95
    assert args.use_hub_nothink_template is False

    sweep = parse_args(["--model", "m", "--seed", "7", "--batch_sizes", "4, 8,16,32", "--limit", "12"])
    assert sweep.batch_sizes_list == [4, 8, 16, 32]
    assert sweep.limit == 12

    with pytest.raises(ValueError, match="batch_size"):
        parse_args(["--model", "m", "--seed", "1", "--batch_size", "0"])
    with pytest.raises(ValueError, match="batch_sizes"):
        parse_args(["--model", "m", "--seed", "1", "--batch_sizes", "4,0"])
    with pytest.raises(ValueError, match="top_p"):
        parse_args(["--model", "m", "--seed", "1", "--top_p", "1.5"])
    with pytest.raises(ValueError, match="temperature"):
        parse_args(["--model", "m", "--seed", "1", "--temperature", "-0.1"])
    with pytest.raises(ValueError, match="limit"):
        parse_args(["--model", "m", "--seed", "1", "--limit", "0"])


def test_chat_template_fails_loud_unless_smoke_flag_given(tmp_path: Path):
    missing = tmp_path / "does-not-exist.jinja"
    with pytest.raises(FileNotFoundError, match="use_hub_nothink_template"):
        resolve_chat_template(missing, use_hub_nothink_template=False, repo_root=tmp_path)

    text, use_hub = resolve_chat_template(missing, use_hub_nothink_template=True, repo_root=tmp_path)
    assert text is None
    assert use_hub is True

    present = tmp_path / "gemma4-nothink.jinja"
    present.write_text("{{ messages[0]['content'] }}", encoding="utf-8")
    text, use_hub = resolve_chat_template(present, use_hub_nothink_template=False, repo_root=tmp_path)
    assert text == "{{ messages[0]['content'] }}"
    assert use_hub is False


def test_output_dir_refuses_path_inside_repo(tmp_path: Path):
    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()
    outside = tmp_path / "outside-out"
    assert resolve_output_dir(outside, repo_root=repo_dir) == outside.resolve()
    with pytest.raises(ValueError, match="inside the repository tree"):
        resolve_output_dir(repo_dir / "logs", repo_root=repo_dir)


def test_count_generated_tokens_stops_at_eos_and_excludes_padding():
    assert _count_generated_tokens([10, 11, 106, 0, 0], pad_token_id=0, eos_ids={1, 106}) == 3
    assert _count_generated_tokens([10, 11, 12], pad_token_id=0, eos_ids={1, 106}) == 3
    assert _count_generated_tokens([0, 0], pad_token_id=0, eos_ids={1, 106}) == 0


def test_compute_metrics_overall_and_per_task():
    records = [
        {"id": "b1", "task": "task_b"},
        {"id": "b2", "task": "task_b"},
        {"id": "a1", "task": "task_a"},
        {"id": "a2", "task": "task_a"},
    ]
    results: list[VerifyResult] = [
        {"reward": 1.0, "passed": True, "status": "ok", "detail": {}},
        {"reward": 0.05, "passed": False, "status": "ok", "detail": {}},
        {"reward": 0.0, "passed": False, "status": "arbitrage", "detail": {}},
        {"reward": 0.0, "passed": False, "status": "crash", "detail": {}},
    ]
    metrics = compute_metrics(records, results)
    assert metrics["verified"] is True
    assert metrics["overall_pass_rate"] == pytest.approx(0.25)
    assert metrics["overall_mean_reward"] == pytest.approx(1.05 / 4.0)
    assert metrics["runnable_rate"] == pytest.approx(0.75)
    assert metrics["task_b_pass_rate"] == pytest.approx(0.5)
    assert metrics["task_b_mean_reward"] == pytest.approx(0.525)
    assert metrics["task_a_pass_rate"] == pytest.approx(0.0)
    assert metrics["task_a_mean_reward"] == pytest.approx(0.0)
    assert metrics["per_task"]["task_b"]["count"] == 2
    assert metrics["per_task"]["task_a"]["runnable_rate"] == pytest.approx(0.5)


def test_run_eval_with_fake_verifier_and_batching(tmp_path: Path):
    eval_file = _write_jsonl(
        tmp_path / "heldout.jsonl",
        [
            {"id": "b0", "task": "task_b", "prompt": "Price option 0", "reference": {"price": 1.0, "delta": 0.5}},
            {"id": "b1", "task": "task_b", "prompt": "Price option 1", "reference": {"price": 2.0, "delta": 0.4}},
            {"id": "a0", "task": "task_a", "prompt": "Fit SVI 0", "reference": {"ref_rmse": 1e-4}},
            {"id": "a1", "task": "task_a", "prompt": "Fit SVI 1", "reference": {"ref_rmse": 2e-4}},
            {"id": "b2", "task": "task_b", "prompt": "Price option 2", "reference": {"price": 3.0, "delta": 0.3}},
        ],
    )
    out_dir = tmp_path / "outputs"
    fake_gen = _RecordingGenerator(tokens_per_item=40)
    seen_pairs: list[tuple[dict[str, Any], str]] = []

    def fake_verifier(pairs: list[tuple[dict[str, Any], str]], workers: int | None) -> list[VerifyResult]:
        assert workers == 2
        seen_pairs.extend(pairs)
        verdicts: list[VerifyResult] = []
        for idx, (rec, comp) in enumerate(pairs):
            assert f"print({idx})" in comp
            if rec["task"] == "task_b":
                verdicts.append({"reward": 1.0 if idx == 0 else 0.5, "passed": idx == 0, "status": "ok", "detail": {}})
            else:
                verdicts.append({"reward": 0.0, "passed": False, "status": "crash", "detail": {}})
        return verdicts

    args = parse_args(
        [
            "--model",
            "google/gemma-4-26B-A4B-it",
            "--seed",
            "42",
            "--eval_data",
            str(eval_file),
            "--batch_size",
            "2",
            "--limit",
            "4",
            "--verify_workers",
            "2",
            "--output_dir",
            str(out_dir),
        ]
    )
    summary = run_eval(args, generator=fake_gen, verifier=fake_verifier, repo_root=tmp_path / "repo")

    assert len(seen_pairs) == 4
    assert fake_gen.calls == [
        {"num_prompts": 4, "batch_size": 2, "max_new_tokens": 1024, "temperature": 0.6, "top_p": 0.95, "seed": 42}
    ]
    assert summary["num_items"] == 4
    assert summary["verified"] is True
    assert summary["overall_pass_rate"] == pytest.approx(0.25)
    assert summary["overall_mean_reward"] == pytest.approx(1.5 / 4.0)
    assert summary["runnable_rate"] == pytest.approx(0.5)
    assert summary["task_b_pass_rate"] == pytest.approx(0.5)
    assert summary["task_a_pass_rate"] == pytest.approx(0.0)
    assert summary["total_generated_tokens"] == 160
    assert len(summary["batch_stats"]) == 2
    assert Path(summary["output_file"]).is_file()
    assert Path(summary["summary_file"]).is_file()
    logged_rows = [json.loads(line) for line in Path(summary["output_file"]).read_text(encoding="utf-8").splitlines()]
    assert len(logged_rows) == 4
    assert logged_rows[0]["verify"]["passed"] is True


def test_run_eval_batch_size_sweep_and_unreferenced_fixture(tmp_path: Path):
    """Batch-size sweep reuses one generator across sizes and runs cleanly on prompt-only fixtures (S4)."""
    records = load_eval_records("quant/fixtures/task_b_prompts.jsonl", limit=6)
    assert len(records) == 6
    assert all(resolve_record_prompt(r) for r in records)

    out_dir = tmp_path / "sweep-out"
    fake_gen = _RecordingGenerator(tokens_per_item=32)
    args = parse_args(
        [
            "--model",
            "google/gemma-4-26B-A4B-it",
            "--seed",
            "42",
            "--eval_data",
            "quant/fixtures/task_b_prompts.jsonl",
            "--limit",
            "6",
            "--batch_sizes",
            "2,4",
            "--output_dir",
            str(out_dir),
        ]
    )
    summary = run_eval(args, generator=fake_gen)

    assert [call["batch_size"] for call in fake_gen.calls] == [2, 4]
    assert [entry["batch_size"] for entry in summary["sweep"]] == [2, 4]
    assert all(entry["items_per_sec"] > 0 and entry["tokens_per_sec"] > 0 for entry in summary["sweep"])
    assert all(entry["overall_pass_rate"] is None for entry in summary["sweep"])
    assert Path(summary["summary_file"]).is_file()


def test_partial_reference_dataset_fails_loud(tmp_path: Path):
    eval_file = _write_jsonl(
        tmp_path / "mixed.jsonl",
        [
            {"id": "x0", "task": "task_b", "prompt": "p0", "reference": {"price": 1.0}},
            {"id": "x1", "task": "task_b", "prompt": "p1"},
        ],
    )
    args = parse_args(
        [
            "--model",
            "m",
            "--seed",
            "1",
            "--eval_data",
            str(eval_file),
            "--output_dir",
            str(tmp_path / "out"),
        ]
    )
    with pytest.raises(ValueError, match="mixes referenced and unreferenced"):
        run_eval(args, generator=_RecordingGenerator(), repo_root=tmp_path / "repo")


def test_vllm_backend_against_fake_local_server(tmp_path: Path):
    """Exercise VLLMGenerator end-to-end against a real local HTTP server on 127.0.0.1:0."""
    received: list[dict[str, Any]] = []
    lock = threading.Lock()

    class _Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            with lock:
                received.append(body)
            time.sleep(0.005)
            prompt_text = body["messages"][0]["content"]
            reply = {
                "id": "cmpl-test",
                "object": "chat.completion",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": f"```python\n# {prompt_text}\nprint(1)\n```"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 12, "completion_tokens": 19, "total_tokens": 31},
            }
            encoded = json.dumps(reply).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, format: str, *args: Any) -> None:
            return

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        eval_file = _write_jsonl(
            tmp_path / "vllm_eval.jsonl",
            [
                {"id": "v0", "task": "task_b", "prompt": "item zero", "reference": {"price": 1.0, "delta": 0.5}},
                {"id": "v1", "task": "task_b", "prompt": "item one", "reference": {"price": 1.0, "delta": 0.5}},
                {"id": "v2", "task": "task_b", "prompt": "item two", "reference": {"price": 1.0, "delta": 0.5}},
            ],
        )
        args = parse_args(
            [
                "--model",
                "google/gemma-4-26B-A4B-it",
                "--seed",
                "123",
                "--backend",
                "vllm",
                "--base_url",
                f"http://127.0.0.1:{port}/v1",
                "--eval_data",
                str(eval_file),
                "--batch_size",
                "2",
                "--max_new_tokens",
                "512",
                "--use_hub_nothink_template",
                "--output_dir",
                str(tmp_path / "vllm-out"),
            ]
        )

        def fake_verifier(pairs: list[tuple[dict[str, Any], str]], workers: int | None) -> list[VerifyResult]:
            return [{"reward": 1.0, "passed": True, "status": "ok", "detail": {}} for _ in pairs]

        summary = run_eval(args, verifier=fake_verifier, repo_root=tmp_path / "repo")
    finally:
        server.shutdown()
        server.server_close()

    assert len(received) == 3
    assert all(req["model"] == "google/gemma-4-26B-A4B-it" for req in received)
    assert all(req["max_tokens"] == 512 and req["seed"] == 123 for req in received)
    assert all(req["chat_template_kwargs"] == {"enable_thinking": False} for req in received)
    assert summary["overall_pass_rate"] == pytest.approx(1.0)
    assert summary["total_generated_tokens"] == 57
    assert summary["mean_completion_tokens"] == pytest.approx(19.0)
    assert summary["truncated_rate"] == pytest.approx(0.0)
    assert [stat["batch_size"] for stat in summary["batch_stats"]] == [3]


def test_vllm_backend_retries_500_forever_and_fails_with_status_only():
    """HTTP 500 forever retries max_retries times and fails loud with status only (no response body)."""
    attempts = 0
    lock = threading.Lock()

    class _ErrHandler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            nonlocal attempts
            with lock:
                attempts += 1
            self.send_response(500)
            self.end_headers()
            self.wfile.write(b"SECRET_INTERNAL_ERROR_BODY_DO_NOT_LEAK")

        def log_message(self, format: str, *args: Any) -> None:
            return

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _ErrHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        gen = VLLMGenerator(
            "m",
            base_url=f"http://127.0.0.1:{port}/v1",
            use_hub_nothink=False,
            max_retries=5,
            backoff_base=0.001,
            backoff_cap=0.005,
        )
        with pytest.raises(RuntimeError, match="HTTP 500") as exc_info:
            gen.generate_all(["hello"], batch_size=1, max_new_tokens=16, temperature=0.0, top_p=1.0, seed=1)
        assert "SECRET_INTERNAL_ERROR_BODY_DO_NOT_LEAK" not in str(exc_info.value)
    finally:
        server.shutdown()
        server.server_close()
    assert attempts == 6


def test_cli_direct_invocation_without_pythonpath(tmp_path: Path):
    """Running `python quant/eval.py ...` directly from repo root works without PYTHONPATH."""
    repo_root = Path(__file__).resolve().parent.parent.parent

    class _Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            _ = json.loads(self.rfile.read(length).decode("utf-8"))
            reply = {
                "choices": [{"message": {"role": "assistant", "content": "```python\nprint(1)\n```"}}],
                "usage": {"completion_tokens": 11},
            }
            encoded = json.dumps(reply).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, format: str, *args: Any) -> None:
            return

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        out_dir = tmp_path / "cli-out"
        env = {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path)}
        proc = subprocess.run(
            [
                sys.executable,
                "quant/eval.py",
                "--model",
                "google/gemma-4-26B-A4B-it",
                "--seed",
                "42",
                "--backend",
                "vllm",
                "--base_url",
                f"http://127.0.0.1:{port}/v1",
                "--eval_data",
                "quant/fixtures/task_b_prompts.jsonl",
                "--limit",
                "2",
                "--batch_sizes",
                "1,2",
                "--output_dir",
                str(out_dir),
            ],
            cwd=repo_root,
            env=env,
            check=False,
            capture_output=True,
            text=True,
        )
    finally:
        server.shutdown()
        server.server_close()

    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["num_items"] == 2
    assert [row["batch_size"] for row in payload["sweep"]] == [1, 2]
    assert all(row["total_generated_tokens"] == 22 for row in payload["sweep"])


def test_hf_generator_wiring_with_mocked_runtime(monkeypatch: pytest.MonkeyPatch):
    """Verify HFGenerator calls patch_sdpa_for_wide_heads, loads bf16/sdpa, left-pads, and keeps EOS list."""
    events: dict[str, Any] = {"patched_sdpa": False, "template_calls": [], "generate_calls": []}

    class _FakeTensor:
        def __init__(self, rows: list[list[int]]) -> None:
            self._rows = rows
            self.shape = (len(rows), len(rows[0]) if rows else 0)

        def to(self, _device: Any) -> _FakeTensor:
            return self

        def detach(self) -> _FakeTensor:
            return self

        def cpu(self) -> _FakeTensor:
            return self

        def __getitem__(self, item: Any) -> _FakeTensor:
            row_slice, col_slice = item
            sliced = [row[col_slice] for row in self._rows[row_slice]]
            return _FakeTensor(sliced)

        def __iter__(self):
            for row in self._rows:
                yield _FakeRow(row)

    class _FakeRow:
        def __init__(self, values: list[int]) -> None:
            self._values = values

        def tolist(self) -> list[int]:
            return list(self._values)

    class _NoGrad:
        def __enter__(self) -> None:
            return None

        def __exit__(self, *exc: Any) -> None:
            return None

    fake_torch = types.ModuleType("torch")
    fake_torch.bfloat16 = "bf16-sentinel"
    fake_torch.manual_seed = lambda seed: events.setdefault("torch_seed", seed)
    fake_torch.inference_mode = _NoGrad
    fake_cuda = types.SimpleNamespace(is_available=lambda: False, manual_seed_all=lambda _s: None)
    fake_torch.cuda = fake_cuda

    class _FakeTokenizer:
        def __init__(self) -> None:
            self.padding_side = "right"
            self.pad_token: str | None = None
            self.eos_token_id = 1
            self.chat_template: str | None = None

        @property
        def pad_token_id(self) -> int | None:
            return 0 if self.pad_token == "<pad>" else None

        def get_vocab(self) -> dict[str, int]:
            return {"<pad>": 0, "<eos>": 1, "<turn|>": 106}

        def apply_chat_template(self, messages: list[dict[str, str]], **kwargs: Any) -> str:
            events["template_calls"].append(kwargs)
            return f"<bos><|turn>user\n{messages[0]['content']}<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"

        def __call__(self, texts: list[str], **kwargs: Any) -> dict[str, _FakeTensor]:
            events["tokenize_kwargs"] = kwargs
            return {"input_ids": _FakeTensor([[2, 3, 4] for _ in texts])}

        def batch_decode(self, token_ids: _FakeTensor, *, skip_special_tokens: bool) -> list[str]:
            assert skip_special_tokens is True
            return [f"decoded_{len(row.tolist())}" for row in token_ids]

    fake_tokenizer = _FakeTokenizer()

    class _FakeModel:
        def __init__(self) -> None:
            self.device = types.SimpleNamespace(type="cpu")
            self.generation_config = types.SimpleNamespace(eos_token_id=[1, 106])
            self.eval_called = False

        def eval(self) -> None:
            self.eval_called = True

        def generate(self, **kwargs: Any) -> _FakeTensor:
            events["generate_calls"].append(kwargs)
            batch_n = kwargs["input_ids"].shape[0]
            # 3 prompt tokens + 4 generated slots (3 real incl. <turn|>=106, 1 trailing <pad>=0)
            return _FakeTensor([[2, 3, 4, 20, 21, 106, 0] for _ in range(batch_n)])

    fake_model = _FakeModel()

    class _FakeProcessorCls:
        @staticmethod
        def from_pretrained(model_id: str) -> Any:
            events["processor_model"] = model_id
            return types.SimpleNamespace(tokenizer=fake_tokenizer)

    class _FakeModelCls:
        @staticmethod
        def from_pretrained(model_id: str, **kwargs: Any) -> _FakeModel:
            events["model_load"] = (model_id, kwargs)
            return fake_model

    fake_transformers = types.ModuleType("transformers")
    fake_transformers.AutoProcessor = _FakeProcessorCls
    fake_transformers.AutoModelForImageTextToText = _FakeModelCls

    fake_halo = types.ModuleType("halo")
    fake_halo_models = types.ModuleType("halo.models")
    fake_halo_attn = types.ModuleType("halo.models.attention")
    fake_backend_setup = types.ModuleType("halo.models.attention.backend_setup")
    fake_backend_setup.patch_sdpa_for_wide_heads = lambda: events.__setitem__("patched_sdpa", True)

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    monkeypatch.setitem(sys.modules, "halo", fake_halo)
    monkeypatch.setitem(sys.modules, "halo.models", fake_halo_models)
    monkeypatch.setitem(sys.modules, "halo.models.attention", fake_halo_attn)
    monkeypatch.setitem(sys.modules, "halo.models.attention.backend_setup", fake_backend_setup)

    gen = HFGenerator("google/gemma-4-26B-A4B-it", template_text=None, use_hub_nothink=True)
    result = gen.generate_all(
        ["p0", "p1", "p2"], batch_size=2, max_new_tokens=64, temperature=0.6, top_p=0.95, seed=42
    )

    assert events["patched_sdpa"] is True
    assert events["model_load"] == (
        "google/gemma-4-26B-A4B-it",
        {"dtype": "bf16-sentinel", "attn_implementation": "sdpa", "device_map": "auto"},
    )
    assert fake_model.eval_called is True
    assert fake_tokenizer.padding_side == "left"
    assert fake_tokenizer.pad_token == "<pad>"
    assert events["tokenize_kwargs"]["add_special_tokens"] is False
    assert all(
        call["enable_thinking"] is False and call["add_generation_prompt"] is True for call in events["template_calls"]
    )
    assert len(events["generate_calls"]) == 2
    assert events["generate_calls"][0]["eos_token_id"] == [1, 106]
    assert events["generate_calls"][0]["pad_token_id"] == 0
    assert events["generate_calls"][0]["do_sample"] is True
    assert result.generated_tokens == [3, 3, 3]
    assert result.finish_reasons == ["stop", "stop", "stop"]
    assert result.truncated == [False, False, False]
    assert [stat.batch_size for stat in result.batch_stats] == [2, 1]


def test_vllm_null_content_reasoning_usage_truncation_and_per_difficulty(tmp_path: Path):
    """Reasoning models returning content=null or missing content degrade to '', record usage/truncation and score 0."""

    class _ReasoningHandler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            prompt = body["messages"][0]["content"]
            if prompt == "p_null":
                reply = {
                    "choices": [
                        {
                            "message": {"role": "assistant", "content": None, "reasoning": "thinking until budget"},
                            "finish_reason": "length",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 50,
                        "completion_tokens": 1024,
                        "completion_tokens_details": {"reasoning_tokens": 1024},
                    },
                }
            elif prompt == "p_missing":
                reply = {
                    "choices": [{"message": {"role": "assistant"}, "finish_reason": "length"}],
                    "usage": {"prompt_tokens": 40, "completion_tokens": 512, "reasoning_tokens": 512},
                }
            else:
                reply = {
                    "choices": [
                        {
                            "message": {"role": "assistant", "content": "```python\nprint(1)\n```"},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 45, "completion_tokens": 200, "reasoning_tokens": 50},
                }
            encoded = json.dumps(reply).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, format: str, *args: Any) -> None:
            return

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _ReasoningHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        eval_file = _write_jsonl(
            tmp_path / "reasoning_eval.jsonl",
            [
                {
                    "id": "r0",
                    "task": "task_b",
                    "difficulty": "hard",
                    "prompt": "p_null",
                    "reference": {"price": 1.0, "delta": 0.5},
                },
                {
                    "id": "r1",
                    "task": "task_b",
                    "difficulty": "hard",
                    "prompt": "p_missing",
                    "reference": {"price": 1.0, "delta": 0.5},
                },
                {
                    "id": "r2",
                    "task": "task_b",
                    "difficulty": "easy",
                    "prompt": "p_ok",
                    "reference": {"price": 1.0, "delta": 0.5},
                },
            ],
        )
        args = parse_args(
            [
                "--model",
                "deepseek/deepseek-v4.1-flash-1017",
                "--seed",
                "42",
                "--backend",
                "vllm",
                "--base_url",
                f"http://127.0.0.1:{port}/v1",
                "--eval_data",
                str(eval_file),
                "--concurrency",
                "3",
                "--output_dir",
                str(tmp_path / "out"),
            ]
        )

        def fake_verifier(pairs: list[tuple[dict[str, Any], str]], workers: int | None) -> list[VerifyResult]:
            out: list[VerifyResult] = []
            for _, comp in pairs:
                if comp == "":
                    out.append({"reward": 0.0, "passed": False, "status": "no_code", "detail": {}})
                else:
                    out.append({"reward": 1.0, "passed": True, "status": "ok", "detail": {}})
            return out

        summary = run_eval(args, verifier=fake_verifier, repo_root=tmp_path / "repo")
    finally:
        server.shutdown()
        server.server_close()

    assert summary["overall_pass_rate"] == pytest.approx(1.0 / 3.0)
    assert summary["truncated_rate"] == pytest.approx(2.0 / 3.0)
    assert summary["mean_completion_tokens"] == pytest.approx((1024 + 512 + 200) / 3.0)
    assert summary["per_difficulty"]["easy"]["pass_rate"] == pytest.approx(1.0)
    assert summary["per_difficulty"]["easy"]["count"] == 1
    assert summary["per_difficulty"]["hard"]["pass_rate"] == pytest.approx(0.0)
    assert summary["per_difficulty"]["hard"]["mean_reward"] == pytest.approx(0.0)
    assert summary["per_difficulty"]["hard"]["count"] == 2

    rows = [json.loads(line) for line in Path(summary["output_file"]).read_text(encoding="utf-8").splitlines()]
    assert [row["completion"] for row in rows] == ["", "", "```python\nprint(1)\n```"]
    assert [row["finish_reason"] for row in rows] == ["length", "length", "stop"]
    assert [row["truncated"] for row in rows] == [True, True, False]
    assert rows[0]["usage"] == {"prompt_tokens": 50, "completion_tokens": 1024, "reasoning_tokens": 1024}
    assert rows[1]["usage"] == {"prompt_tokens": 40, "completion_tokens": 512, "reasoning_tokens": 512}
    assert rows[2]["usage"] == {"prompt_tokens": 45, "completion_tokens": 200, "reasoning_tokens": 50}


def test_vllm_extra_body_json_no_chat_template_kwargs_and_auth_header(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """--extra_body_json merges into payload, --no_chat_template_kwargs omits chat_template_kwargs, auth uses env."""
    captured: list[tuple[dict[str, Any], str | None]] = []

    class _InspectHandler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            captured.append((body, self.headers.get("Authorization")))
            reply = {
                "choices": [{"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 2},
            }
            encoded = json.dumps(reply).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, format: str, *args: Any) -> None:
            return

    monkeypatch.setenv("OPENAI_API_KEY", "test-secret-do-not-print")
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _InspectHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        eval_file = _write_jsonl(tmp_path / "one.jsonl", [{"id": "i0", "task": "task_b", "prompt": "hi"}])
        args = parse_args(
            [
                "--model",
                "deepseek/deepseek-v4.1-flash-1017",
                "--seed",
                "9",
                "--backend",
                "vllm",
                "--base_url",
                f"http://127.0.0.1:{port}/v1",
                "--eval_data",
                str(eval_file),
                "--use_hub_nothink_template",
                "--no_chat_template_kwargs",
                "--extra_body_json",
                '{"reasoning":{"effort":"low"},"provider":{"order":["deepinfra"]}}',
                "--output_dir",
                str(tmp_path / "out"),
            ]
        )
        summary = run_eval(args, repo_root=tmp_path / "repo")
    finally:
        server.shutdown()
        server.server_close()

    assert len(captured) == 1
    payload, auth = captured[0]
    assert auth == "Bearer test-secret-do-not-print"
    assert "chat_template_kwargs" not in payload
    assert payload["reasoning"] == {"effort": "low"}
    assert payload["provider"] == {"order": ["deepinfra"]}
    assert "test-secret-do-not-print" not in json.dumps(summary)

    with pytest.raises(ValueError, match="extra_body_json"):
        parse_args(["--model", "m", "--seed", "1", "--extra_body_json", "not-json"])
    with pytest.raises(ValueError, match="JSON object"):
        parse_args(["--model", "m", "--seed", "1", "--extra_body_json", "[1, 2]"])
    with pytest.raises(ValueError, match="concurrency"):
        parse_args(["--model", "m", "--seed", "1", "--concurrency", "0"])


def test_vllm_retries_429_then_200_and_fails_fast_on_401():
    """HTTP 429 retries with backoff and succeeds; non-retryable 401 fails on first attempt without body."""
    state = {"calls": 0}
    lock = threading.Lock()

    class _RetryHandler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            prompt = body["messages"][0]["content"]
            with lock:
                state["calls"] += 1
                call_num = state["calls"]
            if prompt == "auth_fail":
                self.send_response(401)
                self.end_headers()
                self.wfile.write(b"INVALID_API_KEY_BODY")
                return
            if call_num <= 2:
                self.send_response(429)
                self.end_headers()
                self.wfile.write(b"rate limited")
                return
            reply = {
                "choices": [{"message": {"role": "assistant", "content": "recovered"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 7},
            }
            encoded = json.dumps(reply).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, format: str, *args: Any) -> None:
            return

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _RetryHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        gen = VLLMGenerator(
            "m",
            base_url=f"http://127.0.0.1:{port}/v1",
            use_hub_nothink=False,
            max_retries=5,
            backoff_base=0.001,
            backoff_cap=0.01,
        )
        res = gen.generate_all(["ok_after_429"], batch_size=1, max_new_tokens=32, temperature=0.0, top_p=1.0, seed=1)
        assert res.completions == ["recovered"]
        assert state["calls"] == 3

        before = state["calls"]
        with pytest.raises(RuntimeError, match="HTTP 401") as exc_info:
            gen.generate_all(["auth_fail"], batch_size=1, max_new_tokens=32, temperature=0.0, top_p=1.0, seed=1)
        assert "INVALID_API_KEY_BODY" not in str(exc_info.value)
        assert state["calls"] == before + 1
    finally:
        server.shutdown()
        server.server_close()


def test_vllm_global_concurrency_preserves_deterministic_order():
    """Slow item 0 does not block fast items 1..3 in the global pool, and output order stays deterministic."""

    class _DelayHandler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            prompt = body["messages"][0]["content"]
            if prompt == "item_0":
                time.sleep(0.12)
            else:
                time.sleep(0.005)
            reply = {
                "choices": [{"message": {"role": "assistant", "content": f"reply_{prompt}"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 4, "completion_tokens": 3},
            }
            encoded = json.dumps(reply).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, format: str, *args: Any) -> None:
            return

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _DelayHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        gen = VLLMGenerator(
            "m",
            base_url=f"http://127.0.0.1:{port}/v1",
            use_hub_nothink=False,
            concurrency=4,
        )
        prompts = [f"item_{i}" for i in range(4)]
        res = gen.generate_all(prompts, batch_size=1, max_new_tokens=32, temperature=0.0, top_p=1.0, seed=1)
    finally:
        server.shutdown()
        server.server_close()

    assert res.completions == [f"reply_item_{i}" for i in range(4)]
    assert res.wall_seconds < 0.35


def test_eval_integrates_with_real_quant_verify_on_null_and_passing_candidates(tmp_path: Path):
    """End-to-end check with real quant.verify.verify_batch: empty null-content completion scores 0."""
    eval_file = _write_jsonl(
        tmp_path / "verify_e2e.jsonl",
        [
            {
                "id": "b_ok",
                "task": "task_b",
                "difficulty": "easy",
                "prompt": "dummy",
                "params": {
                    "option_type": "call",
                    "S0": 100.0,
                    "K": 100.0,
                    "T": 1.0,
                    "r": 0.05,
                    "sigma": 0.2,
                    "dividends": [],
                },
                "reference": {
                    "price": 10.4506,
                    "delta": 0.6368,
                    "price_err": 1e-5,
                    "delta_err": 1e-5,
                    "delta_bump": 0.6368,
                    "obs_order": 2.0,
                    "richardson_applied": True,
                    "method": "test",
                },
            },
            {
                "id": "b_null",
                "task": "task_b",
                "difficulty": "hard",
                "prompt": "dummy",
                "params": {
                    "option_type": "call",
                    "S0": 100.0,
                    "K": 100.0,
                    "T": 1.0,
                    "r": 0.05,
                    "sigma": 0.2,
                    "dividends": [],
                },
                "reference": {
                    "price": 10.4506,
                    "delta": 0.6368,
                    "price_err": 1e-5,
                    "delta_err": 1e-5,
                    "delta_bump": 0.6368,
                    "obs_order": 2.0,
                    "richardson_applied": True,
                    "method": "test",
                },
            },
        ],
    )

    class _TwoItemGen(TextGenerator):
        def generate_all(self, prompts, *, batch_size, max_new_tokens, temperature, top_p, seed):
            return GenerationResult(
                completions=[
                    '```python\nimport json\nprint(json.dumps({"price": 10.4506, "delta": 0.6368}))\n```',
                    "",
                ],
                generated_tokens=[20, 1024],
                batch_stats=[BatchStat(0, 2, 0.02, 1044, 52200.0)],
                wall_seconds=0.02,
                finish_reasons=["stop", "length"],
                truncated=[False, True],
                usages=[{"completion_tokens": 20}, {"completion_tokens": 1024, "reasoning_tokens": 1024}],
            )

    args = parse_args(
        [
            "--model",
            "test-model",
            "--seed",
            "42",
            "--eval_data",
            str(eval_file),
            "--verify_workers",
            "1",
            "--output_dir",
            str(tmp_path / "real-verify-out"),
        ]
    )
    summary = run_eval(args, generator=_TwoItemGen(), repo_root=tmp_path / "repo")
    assert summary["overall_pass_rate"] == pytest.approx(0.5)
    assert summary["truncated_rate"] == pytest.approx(0.5)
    assert summary["per_difficulty"]["easy"]["pass_rate"] == pytest.approx(1.0)
    assert summary["per_difficulty"]["hard"]["pass_rate"] == pytest.approx(0.0)
