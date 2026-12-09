"""Sample and verify quant solutions through Antigravity or Cursor."""

import argparse
import fcntl
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections import deque
from collections.abc import Iterable, Sequence
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
from functools import partial
from itertools import islice
from pathlib import Path
from threading import Condition
from typing import BinaryIO, NamedTuple, TypedDict

from quant.prompts import render_prompt
from quant.sampling import _clean_completion, _read_records, _tolerance_ratio
from quant.schema import Record
from quant.verify import verify

PREFIX = (
    "Answer directly in this chat. Do NOT use any tools, do NOT create or read files, do NOT write plans. "
    "Think briefly, then reply with ONE short explanation sentence and the final program in a single "
    "```python code block. The program must be COMPACT: no comments, no docstrings, no unused helpers, short names, at most about 2400 characters.\n\n"
)
DEFAULT_MODEL = "Gemini 4 Hydrogen (Medium)"
_CURSOR_MODEL = "grok-4.7-low-fast"
_MAX_ATTEMPTS = 3
_PROCESS_TIMEOUT = 600
_RETRY_DELAY = 1.0
_QUOTA_DELAY = 15.0
_RATE_WINDOW = 60.0
_QUOTA_ERROR = re.compile(r"\b429\b|\bquota\b|exhausted|rate[ _-]?limit|usage[ _-]?limit|too many requests", re.I)
_LOCAL_ENV = (
    "HOME",
    "USER",
    "LOGNAME",
    "PATH",
    "LANG",
    "LC_ALL",
    "XDG_CONFIG_HOME",
    "XDG_DATA_HOME",
    "XDG_CACHE_HOME",
)


class _RawSample(TypedDict):
    id: str
    seed: int
    prompt: str
    completion: str
    raw_response_chars: int
    reward: float
    passed: bool
    truncated: bool
    eligible: bool
    model: str
    output_tokens: int
    thinking_tokens: int
    duration_seconds: float
    status: str


class _Sample(NamedTuple):
    row: _RawSample
    ratio: float | None


@dataclass(frozen=True)
class _Reply:
    status: str
    seconds: float
    text: str = ""
    output_tokens: int = 0
    thinking_tokens: int = 0


class _CallGate:
    """Count subprocess starts, including retries, in one sliding window."""

    def __init__(self, calls_per_minute: int):
        self._limit = calls_per_minute
        self._condition = Condition()
        self._starts: deque[float] = deque()
        self._quota_errors: deque[float] = deque()
        self._cooldown = 0.0
        self._stopped = False
        self.quota_stopped = False
        self.attempts = 0

    def acquire(self, delay: float) -> bool:
        earliest = time.monotonic() + delay
        with self._condition:
            while not self._stopped:
                now = time.monotonic()
                while self._starts and self._starts[0] + _RATE_WINDOW <= now:
                    self._starts.popleft()
                ready = max(earliest, self._cooldown)
                if len(self._starts) >= self._limit:
                    ready = max(ready, self._starts[0] + _RATE_WINDOW)
                if ready <= now:
                    self._starts.append(now)
                    self.attempts += 1
                    return True
                self._condition.wait(ready - now)
            return False

    def record_quota_error(self) -> None:
        with self._condition:
            now = time.monotonic()
            while self._quota_errors and self._quota_errors[0] + _RATE_WINDOW <= now:
                self._quota_errors.popleft()
            self._quota_errors.append(now)
            if len(self._quota_errors) >= _MAX_ATTEMPTS:
                self._stopped = self.quota_stopped = True
            else:
                self._cooldown = now + _QUOTA_DELAY * len(self._quota_errors)
            self._condition.notify_all()

    def stop(self) -> None:
        with self._condition:
            self._stopped = True
            self._condition.notify_all()


def _token_count(usage: dict, key: str) -> int:
    count = usage.get(key)
    return count if type(count) is int and count >= 0 else 0


def _invoke(backend: str, command: list[str], scratch: Path, env: dict[str, str]) -> _Reply:
    start = time.monotonic()
    try:
        with tempfile.TemporaryDirectory(dir=scratch) as cwd:
            result = subprocess.run(
                command,
                cwd=cwd,
                env=env,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                encoding="utf-8",
                errors="replace",
                timeout=_PROCESS_TIMEOUT,
            )
    except subprocess.TimeoutExpired:
        return _Reply(f"{backend}_timeout", time.monotonic() - start)
    elapsed = time.monotonic() - start
    try:
        payload = json.loads(result.stdout)
    except (ValueError, RecursionError):
        payload = None
    if not isinstance(payload, dict):
        payload = {}
        status = f"{backend}_invalid_json"
    else:
        status = f"{backend}_error"
    if backend == "cursor":
        response = payload.get("result")
        success = (
            payload.get("type") == "result"
            and payload.get("subtype") == "success"
            and payload.get("is_error") is False
        )
        duration, scale = payload.get("duration_ms"), 1000
        output_key, thinking_key = "outputTokens", "reasoningTokens"
    else:
        response = payload.get("response")
        success = payload.get("status") == "SUCCESS"
        duration, scale = payload.get("duration_seconds"), 1
        output_key, thinking_key = "output_tokens", "thinking_tokens"
    text = response if isinstance(response, str) else ""
    if result.returncode == 0 and success:
        status = "ok" if text.strip() else f"{backend}_empty"
    if status != "ok" and (_QUOTA_ERROR.search(result.stderr) or _QUOTA_ERROR.search(result.stdout)):
        status = f"{backend}_quota"
    if type(duration) in (int, float) and 0 <= duration < math.inf:
        elapsed = duration / scale
    usage = payload.get("usage")
    if not isinstance(usage, dict):
        usage = {}
    return _Reply(status, elapsed, text, _token_count(usage, output_key), _token_count(usage, thinking_key))


class _Teacher:
    def __init__(self, backend: str, model: str, gate: _CallGate, max_chars: int):
        binary = "agent" if backend == "cursor" else "agy"
        executable = shutil.which(binary)
        if executable is None:
            raise ValueError(f"{binary} is not on PATH")
        self._executable = str(Path(executable).absolute())
        self._backend = backend
        self._model = model
        self._gate = gate
        self._max_chars = max_chars
        home_tmp = Path.home() / "tmp"
        self._scratch = (home_tmp / "agy-teacher-cwd").resolve()
        if not self._scratch.is_relative_to(home_tmp) or any(
            (directory / ".git").exists() for directory in (self._scratch, *self._scratch.parents)
        ):
            raise ValueError("Teacher scratch must be a directory under ~/tmp outside any git worktree")
        self._scratch.mkdir(parents=True, exist_ok=True)
        self._env = {key: value for key in _LOCAL_ENV if (value := os.environ.get(key)) is not None}
        self._env["TMPDIR"] = str(home_tmp)

    def _command(self, prompt: str) -> list[str]:
        if self._backend == "cursor":
            return [
                self._executable,
                "-p",
                "--trust",
                "--mode",
                "ask",
                "--model",
                self._model,
                "--output-format",
                "json",
                PREFIX + prompt,
            ]
        return [
            self._executable,
            "-p",
            PREFIX + prompt,
            "--model",
            self._model,
            "--output-format",
            "json",
            "--print-timeout",
            "580s",
            "--mode",
            "auto",
            "--disable-slash-commands",
        ]

    def sample(self, record: Record, prompt: str) -> _Sample | None:
        command = self._command(prompt)
        for attempt in range(_MAX_ATTEMPTS):
            if not self._gate.acquire(_RETRY_DELAY * 2 ** (attempt - 1) if attempt else 0):
                return None
            reply = _invoke(self._backend, command, self._scratch, self._env)
            if reply.status == "ok":
                break
            if reply.status == f"{self._backend}_quota":
                self._gate.record_quota_error()
                if self._gate.quota_stopped:
                    return None

        completion = _clean_completion(reply.text) if reply.status == "ok" else ""
        score = verify(record, completion) if reply.status == "ok" else None
        passed = score is not None and score["passed"]
        eligible = passed and len(completion) <= self._max_chars
        row = _RawSample(
            id=record["id"],
            seed=record["seed"],
            prompt=prompt,
            completion=completion,
            raw_response_chars=len(reply.text),
            reward=score["reward"] if score is not None else 0.0,
            passed=passed,
            truncated=False,
            eligible=eligible,
            model=f"{self._backend}:{self._model}",
            output_tokens=reply.output_tokens,
            thinking_tokens=reply.thinking_tokens,
            duration_seconds=reply.seconds,
            status=score["status"] if score is not None else reply.status,
        )
        return _Sample(row, _tolerance_ratio(score) if score is not None and eligible else None)


def _read_samples(
    log: BinaryIO, inputs: dict[str, tuple[Record, str]], args: argparse.Namespace
) -> dict[str, list[_Sample]]:
    samples: dict[str, list[_Sample]] = {record_id: [] for record_id in inputs}
    log.seek(0)
    for line_no, line in enumerate(log, 1):
        if not line.endswith(b"\n"):
            # The writer commits whole lines; an interrupted final write has no newline.
            log.truncate(log.tell() - len(line))
            break
        row = json.loads(line)
        record_id = row["id"]
        if record_id not in inputs:
            raise ValueError(f"raw_samples.jsonl line {line_no} is outside the selected input records")
        record, prompt = inputs[record_id]
        if (row["seed"], row["prompt"]) != (record["seed"], prompt):
            raise ValueError(f"raw_samples.jsonl line {line_no} does not match the input")
        if row["eligible"] != (row["passed"] and len(row["completion"]) <= args.max_completion_chars):
            raise ValueError("Resume with the original --max-completion-chars")
        if len(samples[record_id]) >= args.k:
            raise ValueError("Resume with --k at least as large as the stored sample count per record")
        samples[record_id].append(_Sample(row, None))
    return samples


def _collect_samples(
    log: BinaryIO,
    inputs: dict[str, tuple[Record, str]],
    samples: dict[str, list[_Sample]],
    gate: _CallGate,
    args: argparse.Namespace,
) -> None:
    if all(len(group) == args.k for group in samples.values()):
        return
    teacher = _Teacher(args.backend, args.model, gate, args.max_completion_chars)
    work = (inputs[record_id] for record_id, group in samples.items() for _ in range(args.k - len(group)))
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        pending = {pool.submit(teacher.sample, *job) for job in islice(work, args.concurrency)}
        try:
            while pending:
                done, pending = wait(pending, return_when=FIRST_COMPLETED)
                for future in done:
                    if (sample := future.result()) is None:
                        continue
                    log.write((json.dumps(sample.row, ensure_ascii=False, allow_nan=False) + "\n").encode())
                    log.flush()
                    samples[sample.row["id"]].append(sample)
                if not gate.quota_stopped:
                    pending.update(pool.submit(teacher.sample, *job) for job in islice(work, len(done)))
        finally:
            gate.stop()


def _rank(record: Record, sample: _Sample) -> tuple[float, int, str]:
    completion = sample.row["completion"]
    ratio = sample.ratio if sample.ratio is not None else _tolerance_ratio(verify(record, completion))
    return ratio, len(completion), completion


def _sft_rows(inputs: dict[str, tuple[Record, str]], samples: dict[str, list[_Sample]]) -> Iterable[dict]:
    for record_id, (record, prompt) in inputs.items():
        eligible = [sample for sample in samples[record_id] if sample.row["eligible"]]
        if len(eligible) > 1:
            eligible.sort(key=partial(_rank, record))
        for sample in eligible[:2]:
            yield {
                "messages": [
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": sample.row["completion"]},
                ]
            }


def _replace_jsonl(path: Path, rows: Iterable[dict]) -> None:
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as temp:
        staging = Path(temp.name)
        try:
            for row in rows:
                temp.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            temp.flush()
            staging.replace(path)
        finally:
            staging.unlink(missing_ok=True)


def _run(args: argparse.Namespace) -> dict:
    inputs = {}
    for record in islice(_read_records(args.records), args.limit):
        if record["id"] in inputs:
            raise ValueError("Input record IDs must be unique")
        if "reference" not in record:
            raise ValueError("All selected records must carry reference results before sampling")
        if record["split"] == "heldout" and not args.no_sft:
            raise ValueError("Use --no-sft for held-out benchmarks")
        inputs[record["id"]] = record, render_prompt(record)
    if not inputs:
        raise ValueError("No input records selected")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    gate = _CallGate(args.max_calls_per_minute)
    start = time.monotonic()
    with (args.out_dir / "raw_samples.jsonl").open("a+b") as log:
        try:
            fcntl.flock(log, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("Another teacher process is writing this output directory") from exc
        samples = _read_samples(log, inputs, args)
        _collect_samples(log, inputs, samples, gate, args)
        if not args.no_sft:
            _replace_jsonl(args.out_dir / "sft_train.jsonl", _sft_rows(inputs, samples))
        rows = [sample.row for group in samples.values() for sample in group]
        durations = sorted(row["duration_seconds"] for row in rows)
        count = len(rows)
        mean = math.fsum(durations) / count if count else None
        summary = {
            "n_records": len(inputs),
            "records_completed": sum(len(group) == args.k for group in samples.values()),
            "calls": count,
            "attempts_this_run": gate.attempts,
            "failures": sum(row["status"].startswith(("agy_", "cursor_")) for row in rows),
            "pass_rate": sum(row["passed"] for row in rows) / count if count else None,
            "eligible_rate": sum(row["eligible"] for row in rows) / count if count else None,
            "mean_duration_seconds": mean,
            "p95_duration_seconds": durations[math.ceil(count * 0.95) - 1] if count else None,
            "output_tokens": sum(row["output_tokens"] for row in rows),
            "thinking_tokens": sum(row["thinking_tokens"] for row in rows),
            "estimated_wall_seconds_per_1000_calls": (
                1000 * max(mean / args.concurrency, _RATE_WINDOW / args.max_calls_per_minute)
                if mean is not None
                else None
            ),
            "wall_seconds_this_run": time.monotonic() - start,
            "stopped_for_quota": gate.quota_stopped,
        }
        _replace_jsonl(args.out_dir / "summary.json", [summary])
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--k", type=int, default=2)
    parser.add_argument("--backend", choices=("agy", "cursor"), default="agy")
    parser.add_argument("--concurrency", type=int, help="Parallel calls (default: agy 12, Cursor 8)")
    parser.add_argument("--model", help="agy model name with effort, or a grok-4.7-* ID from agent --list-models")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--no-sft", action="store_true")
    parser.add_argument("--max-completion-chars", type=int, default=3200)
    parser.add_argument("--max-calls-per-minute", type=int, default=60)
    args = parser.parse_args(argv)
    cursor = args.backend == "cursor"
    if args.model is None:
        args.model = _CURSOR_MODEL if cursor else DEFAULT_MODEL
    if args.concurrency is None:
        args.concurrency = 8 if cursor else 12
    limits = (args.k, args.concurrency, args.max_completion_chars, args.max_calls_per_minute)
    if min(limits) < 1 or (args.limit is not None and args.limit < 1):
        parser.error("counts and limits must be positive")
    if not args.model.strip():
        parser.error("--model must not be empty")
    if cursor and re.fullmatch(r"grok-4\.7-(?:low|medium|high|xhigh)(?:-fast)?", args.model) is None:
        parser.error("Cursor requires a grok-4.7-* model ID from agent --list-models")
    try:
        summary = _run(args)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    sys.stdout.write(json.dumps(summary, allow_nan=False) + "\n")
    if summary["stopped_for_quota"]:
        sys.stderr.write(f"{args.backend} quota or rate-limit errors repeated; stopped. Resume later.\n")
        return 75
    return 0


if __name__ == "__main__":
    home_tmp = Path.home() / "tmp"
    home_tmp.mkdir(exist_ok=True)
    if not Path(tempfile.gettempdir()).resolve().is_relative_to(home_tmp):
        tempfile.tempdir = str(home_tmp)
    raise SystemExit(main())
