"""Build verified SFT rows and a raw sample log from records JSONL."""

import argparse
import json
import math
import re
from collections.abc import Callable, Iterable, Sequence
from importlib import import_module
from pathlib import Path
from typing import TextIO, TypedDict

from quant.prompts import render_prompt
from quant.schema import Record, VerifyResult
from quant.teachers import OPENROUTER_BASE_URL, TEACHERS, OpenAIBackend

_RETRY_SAMPLES = 8
_RATIONALE_WORDS = 60
_THOUGHT = re.compile(r"\A\s*<think\b[^>]*>.*?(?:</think\s*>|\Z)", re.IGNORECASE | re.DOTALL)
_FENCE = re.compile(r"^[ \t]*```([^`\n]*)\n(.*?)^[ \t]*```[ \t]*(?=\n|\Z)", re.MULTILINE | re.DOTALL)


class Sample(TypedDict):
    prompt: str
    completion: str
    reward: float
    passed: bool
    truncated: bool
    model: str
    seed: int


def _clean_completion(text: str) -> str:
    text = text.replace("\r\n", "\n").strip()
    while thought := _THOUGHT.match(text):
        text = text[thought.end() :].lstrip()
    blocks = list(_FENCE.finditer(text))
    for block in reversed(blocks):
        if block[1].strip().lower() not in ("python", ""):
            continue
        rationale = text[: blocks[0].start()].strip()
        words = list(re.finditer(r"\S+", rationale))
        if len(words) > _RATIONALE_WORDS:
            rationale = rationale[: words[_RATIONALE_WORDS - 1].end()] + "…"
        code = f"```python\n{block[2]}```"
        return f"{rationale}\n\n{code}" if rationale else code
    return text


def _write_row(out: TextIO, row: dict) -> None:
    out.write(json.dumps(row, allow_nan=False, ensure_ascii=False) + "\n")


def _tolerance_ratio(result: VerifyResult) -> float:
    ratio = result["detail"].get("tolerance_ratio")
    if ratio is None or not math.isfinite(ratio) or ratio < 0:
        raise ValueError(
            "Passing verify() results need a finite nonnegative detail['tolerance_ratio'] for SFT ranking"
        )
    return ratio


def sample_records(
    records: Iterable[Record],
    backend: OpenAIBackend,
    verify: Callable[[Record, str], VerifyResult],
    *,
    k: int,
    sft: TextIO,
    raw: TextIO,
) -> None:
    """Verify each completion; rank passes by normalized error, then character length."""
    if k < 1:
        raise ValueError("Initial sample count k must be positive")
    for record in records:
        prompt = render_prompt(record)
        seed = record["seed"]
        first_seed = seed * (k + _RETRY_SAMPLES)
        passing = []
        for offset, count in ((0, k), (k, _RETRY_SAMPLES)):
            seeds = range(first_seed + offset, first_seed + offset + count)
            for generation in backend.generate(prompt, seeds):
                completion = _clean_completion(generation.content)
                result = verify(record, completion)
                passed = result["passed"] and not generation.truncated
                row: Sample = {
                    "prompt": prompt,
                    "completion": completion,
                    "reward": 0.0 if generation.truncated else result["reward"],
                    "passed": passed,
                    "truncated": generation.truncated,
                    "model": backend.model,
                    "seed": seed,
                }
                _write_row(raw, row)
                if passed:
                    passing.append((_tolerance_ratio(result), len(completion), completion))
            if passing:
                break
        passing.sort(key=lambda item: (item[0], item[1]))
        for _, _, completion in passing[:2]:
            _write_row(
                sft,
                {
                    "messages": [
                        {"role": "user", "content": prompt},
                        {"role": "assistant", "content": completion},
                    ]
                },
            )


def _read_records(path: Path) -> Iterable[Record]:
    with path.open(encoding="utf-8") as source:
        for line in source:
            if line.strip():
                yield json.loads(line)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True, help="Input records JSONL")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for new SFT and raw JSONL files")
    parser.add_argument("--model", choices=TEACHERS, required=True, help="Exact teacher slug")
    parser.add_argument("--base-url", default=OPENROUTER_BASE_URL, help="API root ending in /v1")
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--backoff", type=float, default=1.0, help="Initial retry delay in seconds")
    parser.add_argument("--timeout", type=float, default=60.0, help="Socket timeout in seconds per request attempt")
    args = parser.parse_args(argv)
    try:
        backend = OpenAIBackend(
            args.model,
            base_url=args.base_url,
            concurrency=args.concurrency,
            max_tokens=args.max_tokens,
            retries=args.retries,
            backoff=args.backoff,
            timeout=args.timeout,
        )
    except ValueError as exc:
        parser.error(str(exc))
    if args.k < 1:
        parser.error("--k must be positive")
    if not args.records.is_file():
        parser.error("--records must name an existing file")
    verify = import_module("quant.verify").verify
    args.output_dir.mkdir(parents=True, exist_ok=True)
    sft_path = args.output_dir / "sft_train.jsonl"
    raw_path = args.output_dir / "raw_samples.jsonl"
    if sft_path.exists() or raw_path.exists():
        parser.error("Output JSONL already exists; use a fresh output directory")
    with sft_path.open("x", encoding="utf-8") as sft, raw_path.open("x", encoding="utf-8") as raw:
        sample_records(_read_records(args.records), backend, verify, k=args.k, sft=sft, raw=raw)


if __name__ == "__main__":
    main()
