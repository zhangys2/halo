"""Evaluate Gemma 4 checkpoints on quant tasks via transformers generate (judged) or vLLM (dev).

Judged path uses transformers AutoModelForImageTextToText inside the public Halo image with no extra
installs or tokens, writing per-item logs and summary JSON outside the repository tree.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import http.client
import json
import logging
import math
import os
import random
import re
import sys
import tempfile
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if __package__ in (None, "") and str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from quant.prompts import render_prompt  # noqa: E402
from quant.schema import VerifyResult  # noqa: E402

logger = logging.getLogger(__name__)

DEFAULT_EVAL_DATA = "quant/fixtures/task_b_params.jsonl"
DEFAULT_CHAT_TEMPLATE = "quant/gemma4-nothink.jinja"
DEFAULT_BASE_URL = "http://localhost:8000/v1"
DEFAULT_BATCH_SIZE = 8
DEFAULT_MAX_NEW_TOKENS = 1024
DEFAULT_TEMPERATURE = 0.6
DEFAULT_TOP_P = 0.95
DEFAULT_REQUEST_TIMEOUT = 300.0
VLLM_MAX_RETRIES = 5
VLLM_BACKOFF_BASE_SECONDS = 1.0
VLLM_BACKOFF_CAP_SECONDS = 16.0
VLLM_RETRYABLE_STATUSES = frozenset({408, 429})
RUNNABLE_STATUSES = frozenset({"ok", "domain", "arbitrage"})

VerifierFn = Callable[[list[tuple[dict[str, Any], str]], int | None], list[VerifyResult]]


@dataclass(frozen=True)
class BatchStat:
    """Timing and token-throughput record for one generation batch or pooled run."""

    batch_index: int
    batch_size: int
    wall_seconds: float
    generated_tokens: int
    tokens_per_sec: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_index": self.batch_index,
            "batch_size": self.batch_size,
            "wall_seconds": round(self.wall_seconds, 6),
            "generated_tokens": self.generated_tokens,
            "tokens_per_sec": round(self.tokens_per_sec, 4),
        }


@dataclass(frozen=True)
class GenerationResult:
    """Completions, token counts, truncation/usage metadata, and timing from one evaluation pass."""

    completions: list[str]
    generated_tokens: list[int]
    batch_stats: list[BatchStat]
    wall_seconds: float
    finish_reasons: list[str | None] = field(default_factory=list)
    truncated: list[bool] = field(default_factory=list)
    usages: list[dict[str, int] | None] = field(default_factory=list)


class TextGenerator:
    """Protocol-style base class for batched completion backends."""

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
        raise NotImplementedError


def _sanitize_name(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("_")
    return cleaned or "model"


def _parse_batch_sizes(raw: str) -> list[int]:
    parts = [part.strip() for part in raw.split(",") if part.strip()]
    if not parts:
        raise ValueError(f"--batch_sizes must contain at least one positive integer, got {raw!r}")
    sizes: list[int] = []
    for part in parts:
        try:
            size = int(part)
        except ValueError as exc:
            raise ValueError(f"--batch_sizes contains non-integer entry {part!r}") from exc
        if size < 1:
            raise ValueError(f"--batch_sizes entries must be >= 1, got {size}")
        sizes.append(size)
    return sizes


def _parse_extra_body_json(raw: str) -> dict[str, Any]:
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"--extra_body_json is not valid JSON: {exc.msg}") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"--extra_body_json must decode to a JSON object, got {type(parsed).__name__}")
    return parsed


def build_arg_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser matching the pipeline-template-eval spec."""
    parser = argparse.ArgumentParser(description="Evaluate a Gemma 4 model on quant tasks.")
    parser.add_argument("--model", required=True, help="HuggingFace Hub model ID or local checkpoint path.")
    parser.add_argument("--seed", required=True, type=int, help="Random seed for deterministic sampling.")
    parser.add_argument(
        "--eval_data",
        default=DEFAULT_EVAL_DATA,
        help="Path to a local JSONL file or a HuggingFace dataset spec (repo[:config][@split]).",
    )
    parser.add_argument(
        "--backend",
        choices=("hf", "vllm"),
        default="hf",
        help="Generation backend: 'hf' (judged transformers generate) or 'vllm' (dev OpenAI server).",
    )
    parser.add_argument("--base_url", default=DEFAULT_BASE_URL, help="OpenAI-compatible vLLM base URL.")
    parser.add_argument("--batch_size", type=int, default=DEFAULT_BATCH_SIZE, help="Generation batch size.")
    parser.add_argument(
        "--batch_sizes",
        default=None,
        help="Comma-separated batch sizes for a sweep over the same items (e.g. '4,8,16,32').",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=None,
        help="Global ThreadPool concurrency across all items for the vLLM backend (default: batch_size).",
    )
    parser.add_argument("--max_new_tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS, help="Max tokens to generate.")
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE, help="Sampling temperature.")
    parser.add_argument("--top_p", type=float, default=DEFAULT_TOP_P, help="Nucleus sampling top_p.")
    parser.add_argument(
        "--output_dir",
        default=None,
        help="Directory for per-item logs and summary JSON (must be outside the repository tree).",
    )
    parser.add_argument("--limit", type=int, default=None, help="Evaluate only the first N items.")
    parser.add_argument(
        "--chat_template",
        default=DEFAULT_CHAT_TEMPLATE,
        help="Path to the project Jinja chat template (default: quant/gemma4-nothink.jinja).",
    )
    parser.add_argument(
        "--use_hub_nothink_template",
        action="store_true",
        help="Smoke-only fallback when quant/gemma4-nothink.jinja is absent: use hub enable_thinking=False.",
    )
    parser.add_argument(
        "--extra_body_json",
        default=None,
        help="JSON object merged into each vLLM/OpenRouter request payload (dev vllm backend only).",
    )
    parser.add_argument(
        "--no_chat_template_kwargs",
        action="store_true",
        help="Omit chat_template_kwargs from vLLM/OpenRouter request payloads (for providers that reject it).",
    )
    parser.add_argument("--verify_workers", type=int, default=None, help="CPU worker count for verify_batch.")
    parser.add_argument(
        "--skip_verify",
        action="store_true",
        help="Skip code verification even when records carry a reference (timing sweeps only).",
    )
    parser.add_argument(
        "--request_timeout",
        type=float,
        default=DEFAULT_REQUEST_TIMEOUT,
        help="Per-request HTTP timeout in seconds for the vLLM backend.",
    )
    return parser


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse and validate CLI arguments, failing loud on invalid numeric bounds or JSON."""
    args = build_arg_parser().parse_args(argv)
    if args.batch_size < 1:
        raise ValueError(f"--batch_size must be >= 1, got {args.batch_size}")
    if args.batch_sizes is not None:
        args.batch_sizes_list = _parse_batch_sizes(args.batch_sizes)
    else:
        args.batch_sizes_list = None
    if args.concurrency is not None and args.concurrency < 1:
        raise ValueError(f"--concurrency must be >= 1, got {args.concurrency}")
    if args.extra_body_json is not None:
        args.extra_body = _parse_extra_body_json(args.extra_body_json)
    else:
        args.extra_body = None
    if args.max_new_tokens < 1:
        raise ValueError(f"--max_new_tokens must be >= 1, got {args.max_new_tokens}")
    if not math.isfinite(args.temperature) or args.temperature < 0.0:
        raise ValueError(f"--temperature must be finite and >= 0, got {args.temperature}")
    if not math.isfinite(args.top_p) or not (0.0 < args.top_p <= 1.0):
        raise ValueError(f"--top_p must be in (0, 1], got {args.top_p}")
    if args.limit is not None and args.limit < 1:
        raise ValueError(f"--limit must be >= 1, got {args.limit}")
    if args.verify_workers is not None and args.verify_workers < 1:
        raise ValueError(f"--verify_workers must be >= 1, got {args.verify_workers}")
    if not math.isfinite(args.request_timeout) or args.request_timeout <= 0.0:
        raise ValueError(f"--request_timeout must be > 0, got {args.request_timeout}")
    return args


def resolve_output_dir(output_dir: str | Path | None, *, repo_root: Path = REPO_ROOT) -> Path:
    """Resolve the output directory and refuse any path inside the repository tree."""
    if output_dir is not None:
        resolved = Path(output_dir).expanduser().resolve()
    elif os.environ.get("HALO_EVAL_OUTPUT_DIR"):
        resolved = Path(os.environ["HALO_EVAL_OUTPUT_DIR"]).expanduser().resolve()
    elif os.environ.get("TMPDIR"):
        resolved = (Path(os.environ["TMPDIR"]).expanduser() / "quant-eval").resolve()
    else:
        home_tmp = Path.home() / "tmp"
        base = home_tmp if home_tmp.is_dir() else Path(tempfile.gettempdir())
        resolved = (base / "quant-eval").resolve()

    repo_resolved = repo_root.resolve()
    try:
        resolved.relative_to(repo_resolved)
    except ValueError:
        return resolved
    raise ValueError(
        f"output_dir ({resolved}) lies inside the repository tree ({repo_resolved}); "
        "pass --output_dir outside the repository (for example ~/tmp/quant-eval or $TMPDIR/quant-eval)."
    )


def resolve_chat_template(
    chat_template_path: str | Path,
    *,
    use_hub_nothink_template: bool,
    repo_root: Path = REPO_ROOT,
) -> tuple[str | None, bool]:
    """Load the project Jinja template or fail loud unless the smoke-only hub fallback is enabled."""
    candidate = Path(chat_template_path)
    if not candidate.is_file() and not candidate.is_absolute():
        alt = repo_root / candidate
        if alt.is_file():
            candidate = alt
    if candidate.is_file():
        return candidate.read_text(encoding="utf-8"), False
    if use_hub_nothink_template:
        logger.warning(
            "Chat template %s not found; using hub template with enable_thinking=False (smoke use only).",
            chat_template_path,
        )
        return None, True
    raise FileNotFoundError(
        f"Required project chat template not found: {chat_template_path}. "
        "Create quant/gemma4-nothink.jinja first, or pass --use_hub_nothink_template for smoke tests only."
    )


def _parse_hf_dataset_spec(spec: str) -> tuple[str, str | None, str]:
    split = "test"
    main = spec
    if "@" in main:
        main, split = main.rsplit("@", 1)
    config: str | None = None
    if ":" in main:
        main, config = main.split(":", 1)
    return main, config, split


def load_eval_records(eval_data: str | Path, *, limit: int | None = None, repo_root: Path = REPO_ROOT) -> list[dict]:
    """Load evaluation rows from a local JSONL file or a public HuggingFace dataset."""
    candidate = Path(eval_data)
    if not candidate.is_file() and not candidate.is_absolute():
        alt = repo_root / candidate
        if alt.is_file():
            candidate = alt

    if candidate.is_file():
        lines = [line for line in candidate.read_text(encoding="utf-8").splitlines() if line.strip()]
        records = [json.loads(line) for line in lines]
    else:
        from datasets import load_dataset  # noqa: PLC0415

        repo_id, config_name, split = _parse_hf_dataset_spec(str(eval_data))
        ds = load_dataset(repo_id, config_name, split=split, token=False)
        records = [dict(row) for row in ds]

    if not records:
        raise ValueError(f"Evaluation dataset is empty: {eval_data}")
    if limit is not None:
        records = records[:limit]
    return records


def resolve_record_prompt(record: dict[str, Any]) -> str:
    """Return the prompt string for an eval row, rendering from params when not pre-rendered."""
    prompt = record.get("prompt")
    if isinstance(prompt, str) and prompt.strip():
        return prompt
    if "task" in record and "params" in record:
        return render_prompt(record)  # type: ignore[arg-type]
    raise ValueError(f"Eval record {record.get('id', '<unknown>')} has neither 'prompt' nor ('task', 'params').")


def _chunk_indices(total: int, batch_size: int) -> list[tuple[int, int]]:
    return [(start, min(start + batch_size, total)) for start in range(0, total, batch_size)]


def _inspect_generated_tokens(
    token_row: Sequence[int],
    *,
    pad_token_id: int | None,
    eos_ids: set[int],
) -> tuple[int, bool]:
    """Return (token_count, hit_eos) up to and including the first EOS token, excluding padding."""
    count = 0
    for token_id in token_row:
        if pad_token_id is not None and token_id == pad_token_id and token_id not in eos_ids:
            break
        count += 1
        if token_id in eos_ids:
            return count, True
    return count, False


def _count_generated_tokens(token_row: Sequence[int], *, pad_token_id: int | None, eos_ids: set[int]) -> int:
    """Count generated tokens up to and including the first EOS token, excluding padding."""
    count, _ = _inspect_generated_tokens(token_row, pad_token_id=pad_token_id, eos_ids=eos_ids)
    return count


def _normalize_eos_ids(eos_token_id: int | Sequence[int] | None) -> set[int]:
    if eos_token_id is None:
        return set()
    if isinstance(eos_token_id, int):
        return {eos_token_id}
    return {int(x) for x in eos_token_id}


def _seed_everything(seed: int, *, with_torch: bool) -> None:
    random.seed(seed)
    try:
        import numpy as np  # noqa: PLC0415

        np.random.seed(seed)
    except ImportError:
        pass
    if with_torch:
        import torch  # noqa: PLC0415

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


def _extract_usage(raw_usage: Any) -> dict[str, int] | None:
    """Extract prompt, completion, and reasoning token counts from an OpenAI/OpenRouter usage dict."""
    if not isinstance(raw_usage, dict):
        return None
    extracted: dict[str, int] = {}
    for key in ("prompt_tokens", "completion_tokens"):
        val = raw_usage.get(key)
        if isinstance(val, int) and not isinstance(val, bool):
            extracted[key] = val
    reasoning = raw_usage.get("reasoning_tokens")
    if not (isinstance(reasoning, int) and not isinstance(reasoning, bool)):
        details = raw_usage.get("completion_tokens_details")
        if isinstance(details, dict):
            nested = details.get("reasoning_tokens")
            if isinstance(nested, int) and not isinstance(nested, bool):
                reasoning = nested
    if isinstance(reasoning, int) and not isinstance(reasoning, bool):
        extracted["reasoning_tokens"] = reasoning
    return extracted or None


def _is_retryable_http_status(code: int) -> bool:
    return code in VLLM_RETRYABLE_STATUSES or (500 <= code <= 599)


class HFGenerator(TextGenerator):
    """Judged transformers generate() backend for Gemma 4 inside the public Halo image."""

    def __init__(self, model_id: str, *, template_text: str | None, use_hub_nothink: bool) -> None:
        import torch  # noqa: PLC0415
        from transformers import AutoModelForImageTextToText, AutoProcessor  # noqa: PLC0415

        from halo.models.attention.backend_setup import patch_sdpa_for_wide_heads  # noqa: PLC0415

        patch_sdpa_for_wide_heads()
        processor = AutoProcessor.from_pretrained(model_id)
        tokenizer = getattr(processor, "tokenizer", processor)
        tokenizer.padding_side = "left"
        vocab = tokenizer.get_vocab() if hasattr(tokenizer, "get_vocab") else {}
        if "<pad>" in vocab:
            tokenizer.pad_token = "<pad>"
        elif tokenizer.pad_token is None or tokenizer.pad_token_id == tokenizer.eos_token_id:
            raise ValueError(
                f"Tokenizer for {model_id} lacks '<pad>' and has no distinct pad_token (pad={tokenizer.pad_token!r})."
            )
        if tokenizer.pad_token_id is None:
            raise ValueError(f"Tokenizer for {model_id} resolved pad_token={tokenizer.pad_token!r} with no id.")

        if template_text is not None:
            tokenizer.chat_template = template_text

        model = AutoModelForImageTextToText.from_pretrained(
            model_id,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            device_map="auto",
        )
        model.eval()

        self._torch = torch
        self._tokenizer = tokenizer
        self._model = model
        self._use_hub_nothink = use_hub_nothink
        self._eos_token_id = model.generation_config.eos_token_id
        self._eos_id_set = _normalize_eos_ids(self._eos_token_id)

    def _render_prompt(self, user_prompt: str) -> str:
        messages = [{"role": "user", "content": user_prompt}]
        kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
        if self._use_hub_nothink:
            kwargs["enable_thinking"] = False
        return self._tokenizer.apply_chat_template(messages, **kwargs)

    def _input_device(self) -> Any:
        device = getattr(self._model, "device", None)
        if device is not None and getattr(device, "type", None) != "meta":
            return device
        return next(self._model.parameters()).device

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
        _seed_everything(seed, with_torch=True)
        torch = self._torch
        rendered = [self._render_prompt(prompt) for prompt in prompts]
        device = self._input_device()

        completions: list[str] = []
        token_counts: list[int] = []
        finish_reasons: list[str | None] = []
        truncated_flags: list[bool] = []
        usages: list[dict[str, int] | None] = []
        batch_stats: list[BatchStat] = []
        total_start = time.perf_counter()

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "pad_token_id": self._tokenizer.pad_token_id,
            "eos_token_id": self._eos_token_id,
        }
        if temperature > 0.0:
            gen_kwargs.update({"do_sample": True, "temperature": temperature, "top_p": top_p})
        else:
            gen_kwargs["do_sample"] = False

        with torch.inference_mode():
            for batch_index, (start, end) in enumerate(_chunk_indices(len(rendered), batch_size)):
                batch_texts = rendered[start:end]
                inputs = self._tokenizer(
                    batch_texts,
                    return_tensors="pt",
                    padding=True,
                    add_special_tokens=False,
                )
                inputs = {key: value.to(device) for key, value in inputs.items()}
                prompt_width = int(inputs["input_ids"].shape[1])

                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                output_ids = self._model.generate(**inputs, **gen_kwargs)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                dt = time.perf_counter() - t0

                new_ids = output_ids[:, prompt_width:].detach().cpu()
                inspected = [
                    _inspect_generated_tokens(
                        row.tolist(),
                        pad_token_id=self._tokenizer.pad_token_id,
                        eos_ids=self._eos_id_set,
                    )
                    for row in new_ids
                ]
                batch_counts = [count for count, _ in inspected]
                batch_truncated = [(not hit_eos) and (count >= max_new_tokens) for count, hit_eos in inspected]
                batch_reasons: list[str | None] = ["length" if trunc else "stop" for trunc in batch_truncated]
                batch_usages: list[dict[str, int] | None] = [
                    {"prompt_tokens": prompt_width, "completion_tokens": count} for count in batch_counts
                ]
                decoded = self._tokenizer.batch_decode(new_ids, skip_special_tokens=True)

                batch_tokens = sum(batch_counts)
                tps = batch_tokens / dt if dt > 0.0 else 0.0
                stat = BatchStat(
                    batch_index=batch_index,
                    batch_size=len(batch_texts),
                    wall_seconds=dt,
                    generated_tokens=batch_tokens,
                    tokens_per_sec=tps,
                )
                batch_stats.append(stat)
                completions.extend(decoded)
                token_counts.extend(batch_counts)
                finish_reasons.extend(batch_reasons)
                truncated_flags.extend(batch_truncated)
                usages.extend(batch_usages)
                logger.info(
                    "hf batch=%d size=%d tokens=%d wall=%.3fs tok/s=%.1f",
                    batch_index,
                    len(batch_texts),
                    batch_tokens,
                    dt,
                    tps,
                )

        total_wall = time.perf_counter() - total_start
        return GenerationResult(
            completions=completions,
            generated_tokens=token_counts,
            batch_stats=batch_stats,
            wall_seconds=total_wall,
            finish_reasons=finish_reasons,
            truncated=truncated_flags,
            usages=usages,
        )


@dataclass(frozen=True)
class _VLLMItemResult:
    content: str
    tokens: int
    finish_reason: str | None
    truncated: bool
    usage: dict[str, int] | None


class VLLMGenerator(TextGenerator):
    """Development-only OpenAI-compatible client against local vLLM or OpenRouter."""

    def __init__(
        self,
        model_id: str,
        *,
        base_url: str,
        use_hub_nothink: bool,
        request_timeout: float = DEFAULT_REQUEST_TIMEOUT,
        extra_body: dict[str, Any] | None = None,
        no_chat_template_kwargs: bool = False,
        concurrency: int | None = None,
        max_retries: int = VLLM_MAX_RETRIES,
        backoff_base: float = VLLM_BACKOFF_BASE_SECONDS,
        backoff_cap: float = VLLM_BACKOFF_CAP_SECONDS,
    ) -> None:
        self._model_id = model_id
        self._endpoint = f"{base_url.rstrip('/')}/chat/completions"
        self._use_hub_nothink = use_hub_nothink
        self._request_timeout = request_timeout
        self._extra_body = dict(extra_body) if extra_body is not None else None
        self._no_chat_template_kwargs = no_chat_template_kwargs
        self._concurrency = concurrency
        self._max_retries = max_retries
        self._backoff_base = backoff_base
        self._backoff_cap = backoff_cap

    def _build_payload(
        self,
        prompt: str,
        *,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        seed: int,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self._model_id,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_new_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "seed": seed,
        }
        if self._use_hub_nothink and not self._no_chat_template_kwargs:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        if self._extra_body:
            payload.update(self._extra_body)
        if self._no_chat_template_kwargs:
            payload.pop("chat_template_kwargs", None)
        return payload

    def _post_with_retries(self, body: bytes) -> str:
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY') or 'EMPTY'}",
        }
        for attempt in range(self._max_retries + 1):
            request = urllib.request.Request(self._endpoint, data=body, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(request, timeout=self._request_timeout) as response:
                    return response.read().decode("utf-8")
            except urllib.error.HTTPError as exc:
                code = exc.code
                if _is_retryable_http_status(code) and attempt < self._max_retries:
                    delay = min(self._backoff_base * (2**attempt), self._backoff_cap)
                    logger.warning(
                        "vLLM HTTP %d (attempt %d/%d); retrying in %.2fs",
                        code,
                        attempt + 1,
                        self._max_retries + 1,
                        delay,
                    )
                    time.sleep(delay)
                    continue
                raise RuntimeError(f"vLLM HTTP {code} after {attempt + 1} attempt(s)") from None
            except (urllib.error.URLError, TimeoutError, http.client.HTTPException, OSError) as exc:
                if attempt < self._max_retries:
                    delay = min(self._backoff_base * (2**attempt), self._backoff_cap)
                    logger.warning(
                        "vLLM connection error %s (attempt %d/%d); retrying in %.2fs",
                        type(exc).__name__,
                        attempt + 1,
                        self._max_retries + 1,
                        delay,
                    )
                    time.sleep(delay)
                    continue
                raise RuntimeError(
                    f"vLLM connection error after {attempt + 1} attempt(s): {type(exc).__name__}"
                ) from exc
        raise RuntimeError("vLLM retry loop terminated unexpectedly")

    def _call_one(
        self,
        prompt: str,
        *,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        seed: int,
    ) -> _VLLMItemResult:
        payload = self._build_payload(
            prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            seed=seed,
        )
        raw = self._post_with_retries(json.dumps(payload).encode("utf-8"))
        data = json.loads(raw)
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise ValueError("vLLM response missing non-empty 'choices' list")
        choice = choices[0]
        message = choice.get("message")
        if not isinstance(message, dict):
            raise ValueError("vLLM response missing 'choices[0].message' object")

        raw_content = message.get("content")
        if raw_content is None:
            content = ""
        elif isinstance(raw_content, str):
            content = raw_content
        else:
            raise ValueError(
                f"vLLM response has unsupported choices[0].message.content type: {type(raw_content).__name__}"
            )

        raw_finish = choice.get("finish_reason")
        finish_reason = raw_finish if isinstance(raw_finish, str) else None
        truncated = finish_reason == "length"
        usage = _extract_usage(data.get("usage"))
        if usage is not None and "completion_tokens" in usage:
            tokens = usage["completion_tokens"]
        else:
            tokens = len(content.split())
        return _VLLMItemResult(
            content=content,
            tokens=tokens,
            finish_reason=finish_reason,
            truncated=truncated,
            usage=usage,
        )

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
        _seed_everything(seed, with_torch=False)
        n_items = len(prompts)
        workers = max(1, min(n_items, self._concurrency if self._concurrency is not None else batch_size))
        total_start = time.perf_counter()

        if workers == 1 or n_items <= 1:
            results = [
                self._call_one(
                    prompt,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    seed=seed,
                )
                for prompt in prompts
            ]
        else:
            # Single global ThreadPool across all items prevents slow requests from stalling a batch;
            # collecting futures in submission order keeps outputs deterministic.
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [
                    pool.submit(
                        self._call_one,
                        prompt,
                        max_new_tokens=max_new_tokens,
                        temperature=temperature,
                        top_p=top_p,
                        seed=seed,
                    )
                    for prompt in prompts
                ]
                results = [future.result() for future in futures]

        total_wall = time.perf_counter() - total_start
        completions = [item.content for item in results]
        token_counts = [item.tokens for item in results]
        finish_reasons = [item.finish_reason for item in results]
        truncated_flags = [item.truncated for item in results]
        usages = [item.usage for item in results]
        total_tokens = sum(token_counts)
        tps = total_tokens / total_wall if total_wall > 0.0 else 0.0
        stat = BatchStat(
            batch_index=0,
            batch_size=n_items,
            wall_seconds=total_wall,
            generated_tokens=total_tokens,
            tokens_per_sec=tps,
        )
        logger.info(
            "vllm items=%d concurrency=%d tokens=%d wall=%.3fs tok/s=%.1f",
            n_items,
            workers,
            total_tokens,
            total_wall,
            tps,
        )
        return GenerationResult(
            completions=completions,
            generated_tokens=token_counts,
            batch_stats=[stat],
            wall_seconds=total_wall,
            finish_reasons=finish_reasons,
            truncated=truncated_flags,
            usages=usages,
        )


def _default_verify_batch(pairs: list[tuple[dict[str, Any], str]], workers: int | None) -> list[VerifyResult]:
    from quant.verify import verify_batch  # noqa: PLC0415

    resolved_workers = (os.cpu_count() or 1) if workers is None else workers
    return verify_batch(pairs, resolved_workers)  # type: ignore[arg-type]


def _should_verify(records: Sequence[dict[str, Any]], *, skip_verify: bool) -> bool:
    if skip_verify:
        return False
    has_ref = ["reference" in record and record["reference"] is not None for record in records]
    if all(has_ref):
        return True
    if not any(has_ref):
        logger.warning("No records contain 'reference'; skipping verification (timing-only run).")
        return False
    missing_ids = [
        record.get("id", f"index_{i}") for i, (record, ok) in enumerate(zip(records, has_ref, strict=True)) if not ok
    ]
    raise ValueError(
        f"Eval dataset mixes referenced and unreferenced records; missing 'reference' on {missing_ids[:5]}. "
        "Pass --skip_verify for timing-only runs or provide references for every item."
    )


def _summarize_group(items: Sequence[VerifyResult]) -> dict[str, Any]:
    count = len(items)
    return {
        "count": count,
        "pass_rate": sum(1 for r in items if r["passed"]) / count,
        "mean_reward": sum(float(r["reward"]) for r in items) / count,
        "runnable_rate": sum(1 for r in items if r["status"] in RUNNABLE_STATUSES) / count,
    }


def compute_metrics(
    records: Sequence[dict[str, Any]],
    verify_results: Sequence[VerifyResult] | None,
) -> dict[str, Any]:
    """Compute overall, per-task, and per-difficulty pass rate, mean reward, and runnable rate."""
    if verify_results is None:
        return {
            "verified": False,
            "overall_pass_rate": None,
            "overall_mean_reward": None,
            "runnable_rate": None,
            "task_b_pass_rate": None,
            "task_b_mean_reward": None,
            "task_a_pass_rate": None,
            "task_a_mean_reward": None,
            "per_task": {},
            "per_difficulty": {},
        }

    if len(records) != len(verify_results):
        raise ValueError(f"Record count ({len(records)}) does not match verify result count ({len(verify_results)}).")
    if not records:
        raise ValueError("Cannot compute metrics on an empty record list.")

    overall = _summarize_group(verify_results)

    grouped_task: dict[str, list[VerifyResult]] = {}
    grouped_diff: dict[str, list[VerifyResult]] = {}
    for record, result in zip(records, verify_results, strict=True):
        task_name = str(record.get("task", "unknown"))
        grouped_task.setdefault(task_name, []).append(result)
        diff = record.get("difficulty")
        if isinstance(diff, str) and diff.strip():
            grouped_diff.setdefault(diff.strip(), []).append(result)

    per_task = {name: _summarize_group(grouped_task[name]) for name in sorted(grouped_task)}
    per_difficulty = {name: _summarize_group(grouped_diff[name]) for name in sorted(grouped_diff)}

    task_b = per_task.get("task_b")
    task_a = per_task.get("task_a")
    return {
        "verified": True,
        "overall_pass_rate": overall["pass_rate"],
        "overall_mean_reward": overall["mean_reward"],
        "runnable_rate": overall["runnable_rate"],
        "task_b_pass_rate": task_b["pass_rate"] if task_b else None,
        "task_b_mean_reward": task_b["mean_reward"] if task_b else None,
        "task_a_pass_rate": task_a["pass_rate"] if task_a else None,
        "task_a_mean_reward": task_a["mean_reward"] if task_a else None,
        "per_task": per_task,
        "per_difficulty": per_difficulty,
    }


def evaluate_once(
    records: Sequence[dict[str, Any]],
    prompts: Sequence[str],
    generator: TextGenerator,
    *,
    model: str,
    seed: int,
    backend: str,
    batch_size: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    eval_data: str,
    output_dir: Path,
    skip_verify: bool = False,
    verify_workers: int | None = None,
    verifier: VerifierFn | None = None,
) -> dict[str, Any]:
    """Run one evaluation pass, write per-item JSONL and summary JSON, and return the summary."""
    gen = generator.generate_all(
        prompts,
        batch_size=batch_size,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        seed=seed,
    )

    num_items = len(records)
    finish_reasons = gen.finish_reasons if len(gen.finish_reasons) == num_items else [None] * num_items
    truncated_flags = gen.truncated if len(gen.truncated) == num_items else [False] * num_items
    usages = gen.usages if len(gen.usages) == num_items else [None] * num_items

    verify_results: list[VerifyResult] | None = None
    if _should_verify(records, skip_verify=skip_verify):
        verify_fn = _default_verify_batch if verifier is None else verifier
        pairs = list(zip(records, gen.completions, strict=True))
        verify_results = verify_fn(pairs, verify_workers)

    metrics = compute_metrics(records, verify_results)
    total_tokens = sum(gen.generated_tokens)
    items_per_sec = num_items / gen.wall_seconds if gen.wall_seconds > 0.0 else 0.0
    tokens_per_sec = total_tokens / gen.wall_seconds if gen.wall_seconds > 0.0 else 0.0
    truncated_rate = sum(1 for flag in truncated_flags if flag) / num_items if num_items > 0 else 0.0
    mean_completion_tokens = total_tokens / num_items if num_items > 0 else 0.0

    output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{_sanitize_name(model)}_seed{seed}_{backend}_bs{batch_size}"
    items_path = output_dir / f"items_{stem}.jsonl"
    summary_path = output_dir / f"summary_{stem}.json"

    with items_path.open("w", encoding="utf-8") as fh:
        for idx, (record, prompt, completion, n_tok, finish_reason, is_trunc, usage) in enumerate(
            zip(
                records,
                prompts,
                gen.completions,
                gen.generated_tokens,
                finish_reasons,
                truncated_flags,
                usages,
                strict=True,
            )
        ):
            row: dict[str, Any] = {
                "id": record.get("id", f"item_{idx:05d}"),
                "task": record.get("task", "unknown"),
                "prompt": prompt,
                "completion": completion,
                "generated_tokens": n_tok,
                "finish_reason": finish_reason,
                "truncated": is_trunc,
                "usage": usage,
            }
            if "difficulty" in record:
                row["difficulty"] = record["difficulty"]
            if verify_results is not None:
                row["verify"] = verify_results[idx]
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary: dict[str, Any] = {
        **metrics,
        "model": model,
        "seed": seed,
        "num_items": num_items,
        "backend": backend,
        "batch_size": batch_size,
        "max_new_tokens": max_new_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "wall_seconds": round(gen.wall_seconds, 6),
        "total_generated_tokens": total_tokens,
        "mean_completion_tokens": round(mean_completion_tokens, 4),
        "truncated_rate": round(truncated_rate, 6),
        "items_per_sec": round(items_per_sec, 4),
        "tokens_per_sec": round(tokens_per_sec, 4),
        "batch_stats": [stat.to_dict() for stat in gen.batch_stats],
        "eval_data": eval_data,
        "output_file": str(items_path),
        "summary_file": str(summary_path),
    }
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary


def run_eval(
    args: argparse.Namespace,
    *,
    generator: TextGenerator | None = None,
    verifier: VerifierFn | None = None,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """End-to-end driver for single-batch evaluation or --batch_sizes sweep."""
    output_dir = resolve_output_dir(args.output_dir, repo_root=repo_root)
    records = load_eval_records(args.eval_data, limit=args.limit, repo_root=repo_root)
    prompts = [resolve_record_prompt(record) for record in records]

    if generator is None:
        if args.backend == "hf":
            template_text, use_hub_nothink = resolve_chat_template(
                args.chat_template,
                use_hub_nothink_template=args.use_hub_nothink_template,
                repo_root=repo_root,
            )
            generator = HFGenerator(args.model, template_text=template_text, use_hub_nothink=use_hub_nothink)
        else:
            generator = VLLMGenerator(
                args.model,
                base_url=args.base_url,
                use_hub_nothink=args.use_hub_nothink_template,
                request_timeout=args.request_timeout,
                extra_body=args.extra_body,
                no_chat_template_kwargs=args.no_chat_template_kwargs,
                concurrency=args.concurrency,
            )

    if args.batch_sizes_list is None:
        return evaluate_once(
            records,
            prompts,
            generator,
            model=args.model,
            seed=args.seed,
            backend=args.backend,
            batch_size=args.batch_size,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            eval_data=str(args.eval_data),
            output_dir=output_dir,
            skip_verify=args.skip_verify,
            verify_workers=args.verify_workers,
            verifier=verifier,
        )

    sweep_runs: list[dict[str, Any]] = []
    for bs in args.batch_sizes_list:
        run_summary = evaluate_once(
            records,
            prompts,
            generator,
            model=args.model,
            seed=args.seed,
            backend=args.backend,
            batch_size=bs,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            eval_data=str(args.eval_data),
            output_dir=output_dir,
            skip_verify=args.skip_verify,
            verify_workers=args.verify_workers,
            verifier=verifier,
        )
        sweep_runs.append(run_summary)

    output_dir.mkdir(parents=True, exist_ok=True)
    sweep_path = output_dir / f"sweep_{_sanitize_name(args.model)}_seed{args.seed}_{args.backend}.json"
    sweep_summary: dict[str, Any] = {
        "model": args.model,
        "seed": args.seed,
        "num_items": len(records),
        "backend": args.backend,
        "max_new_tokens": args.max_new_tokens,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "eval_data": str(args.eval_data),
        "batch_sizes": args.batch_sizes_list,
        "sweep": [
            {
                "batch_size": run["batch_size"],
                "wall_seconds": run["wall_seconds"],
                "total_generated_tokens": run["total_generated_tokens"],
                "mean_completion_tokens": run["mean_completion_tokens"],
                "truncated_rate": run["truncated_rate"],
                "items_per_sec": run["items_per_sec"],
                "tokens_per_sec": run["tokens_per_sec"],
                "overall_pass_rate": run["overall_pass_rate"],
                "overall_mean_reward": run["overall_mean_reward"],
                "output_file": run["output_file"],
                "summary_file": run["summary_file"],
            }
            for run in sweep_runs
        ],
        "runs": sweep_runs,
        "summary_file": str(sweep_path),
    }
    sweep_path.write_text(json.dumps(sweep_summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return sweep_summary


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point: run evaluation and print deterministic JSON summary to stdout."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    summary = run_eval(args)
    sys.stdout.write(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
