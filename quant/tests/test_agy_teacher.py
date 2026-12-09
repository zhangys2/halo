"""Exercise both teacher backends offline with fake executables and the real verifier."""

import json
import os
import sys
import tempfile
from pathlib import Path

import pytest

from quant import agy_teacher
from quant.agy_teacher import main
from quant.prompts import render_prompt

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "task_b_params.jsonl"
FAKE_TEACHER = r"""
import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path

root = Path(__file__).resolve().parent
plan = json.loads((root / "plan.json").read_text())
cwd = Path.cwd()
requests = root / "requests.jsonl"
entry = {
    "binary": Path(sys.argv[0]).name, "argv": sys.argv[1:], "cwd": str(cwd), "empty": not any(cwd.iterdir()),
    "in_git": subprocess.run(["git", "rev-parse", "--is-inside-work-tree"], capture_output=True).returncode == 0,
    "has_token": "HF_TOKEN" in os.environ,
    "started": time.monotonic(),
}
with requests.open("a+") as stream:
    fcntl.flock(stream, fcntl.LOCK_EX)
    stream.seek(0)
    index = sum(1 for _ in stream)
    stream.write(json.dumps(entry) + "\n")
reply = plan[min(index, len(plan) - 1)]
if "await_calls" in reply:
    deadline = time.monotonic() + 3
    while len(requests.read_text().splitlines()) < reply["await_calls"]:
        if time.monotonic() >= deadline:
            sys.exit(19)
        time.sleep(0.01)
if "delay" in reply:
    time.sleep(reply["delay"])
if "stderr" in reply:
    print(reply["stderr"], file=sys.stderr)
if "stdout" in reply:
    print(reply["stdout"])
else:
    print(json.dumps(reply))
"""


def _jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _answer(body, *, duration=2.0):
    return {
        "status": "SUCCESS",
        "response": body,
        "error": None,
        "duration_seconds": duration,
        "usage": {"input_tokens": 300, "output_tokens": 40, "thinking_tokens": 50},
        "finished_reason": "STOP",
    }


def _cursor_answer(body, *, duration_ms=1250):
    return {
        "type": "result",
        "subtype": "success",
        "is_error": False,
        "duration_ms": duration_ms,
        "result": body,
        "usage": {"inputTokens": 300, "outputTokens": 41, "reasoningTokens": 51},
    }


def _code(price=10.0, extra=""):
    payload = json.dumps({"price": price, "delta": 0.4})
    return f"```python\n{extra}print({payload!r})\n```"


@pytest.fixture
def teacher(tmp_path, monkeypatch):
    home = tmp_path / "home"
    scratch = home / "tmp"
    scratch.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")
    monkeypatch.setenv("HF_TOKEN", "synthetic-credential-unused-by-agy")
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))
    monkeypatch.setattr(agy_teacher, "_RETRY_DELAY", 0.01)
    monkeypatch.setattr(agy_teacher, "_QUOTA_DELAY", 0.01)
    for binary in ("agy", "agent"):
        fake = tmp_path / binary
        fake.write_text(f"#!{sys.executable}\n{FAKE_TEACHER}", encoding="utf-8")
        fake.chmod(0o700)
    records = _jsonl(FIXTURE)[:2]
    for record in records:
        record["reference"] = {"price": 10.0, "delta": 0.4, "price_err": 1e-6, "delta_err": 1e-6, "delta_bump": 0.4}
    data = tmp_path / "records.jsonl"
    data.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
    return tmp_path, scratch / "agy-teacher-cwd", records


def _run(teacher, responses, *args):
    root, _, _ = teacher
    (root / "plan.json").write_text(json.dumps(responses), encoding="utf-8")
    return main(["--records", str(root / "records.jsonl"), "--out-dir", str(root / "out"), *args])


def test_clean_rank_and_cap_verified_samples(teacher, capsys):
    root, scratch, records = teacher
    rationale = " ".join(["rationale"] * 65)
    best = _code(extra="# brief\n")
    shorter = _code()
    worse = _code(10.00001)
    too_long = _code(extra="#" + "x" * 800 + "\n")
    replies = [
        _answer(worse),
        _answer(f"<think>private trace</think>\n{rationale}\n{_code(99)}\n{best}\nnot included"),
        _answer(too_long),
        _answer(shorter),
        _answer(_code(99)),
    ]
    assert (
        _run(teacher, replies, "--limit", "1", "--k", "5", "--concurrency", "1", "--max-completion-chars", "750") == 0
    )
    out = root / "out"
    raw = _jsonl(out / "raw_samples.jsonl")
    assert len(raw) == 5
    assert raw[1]["passed"] and "private trace" not in raw[1]["completion"]
    assert raw[1]["completion"].endswith(best) and raw[1]["completion"].count("```python") == 1
    assert len(raw[1]["completion"].split("\n\n")[0].split()) == 60
    assert raw[1]["raw_response_chars"] == len(replies[1]["response"])
    prompt = render_prompt(records[0])
    assert all(row["prompt"] == prompt for row in raw)

    rows = _jsonl(out / "sft_train.jsonl")
    assert [row["messages"][1]["content"] for row in rows] == [shorter, raw[1]["completion"]]
    assert all(row["messages"][0] == {"role": "user", "content": prompt} for row in rows)
    summary = json.loads(capsys.readouterr().out)
    assert summary == json.loads((out / "summary.json").read_text())
    assert (summary["calls"], summary["failures"], summary["pass_rate"]) == (5, 0, 0.8)
    assert (summary["output_tokens"], summary["thinking_tokens"], summary["p95_duration_seconds"]) == (200, 250, 2.0)
    requests = _jsonl(root / "requests.jsonl")
    assert not list(scratch.iterdir())
    assert len({request["cwd"] for request in requests}) == 5
    for request in requests:
        assert request["empty"] and not request["in_git"] and not request["has_token"]
        assert Path(request["cwd"]).parent == scratch
        assert request["argv"] == [
            "-p",
            agy_teacher.PREFIX + prompt,
            "--model",
            "Gemini 4 Hydrogen (Medium)",
            "--output-format",
            "json",
            "--print-timeout",
            "580s",
            "--mode",
            "auto",
            "--disable-slash-commands",
        ]


def test_error_and_empty_response_retry_then_pass(teacher, capsys):
    root, _, _ = teacher
    replies = [
        {"status": "ERROR", "error": "synthetic-provider-error-should-not-leak"},
        _answer("   "),
        _answer(_code(), duration=1.25),
    ]
    assert _run(teacher, replies, "--limit", "1", "--k", "1", "--no-sft", "--model", "Gemini 4 Hydrogen (Medium)") == 0
    capture = capsys.readouterr()
    assert "synthetic-provider-error" not in capture.out + capture.err
    summary = json.loads(capture.out)
    assert (summary["attempts_this_run"], summary["calls"], summary["failures"]) == (3, 1, 0)
    (row,) = _jsonl(root / "out" / "raw_samples.jsonl")
    assert row["model"] == "agy:Gemini 4 Hydrogen (Medium)"
    assert row["duration_seconds"] == 1.25 and row["passed"] and not row["truncated"]
    assert not (root / "out" / "sft_train.jsonl").exists()


def test_oversize_completion_cannot_enter_sft(teacher, capsys):
    root, _, _ = teacher
    replies = [_answer(_code(extra="#" + "x" * 200 + "\n")), _answer(_code())]
    assert (
        _run(teacher, replies, "--limit", "1", "--k", "2", "--concurrency", "1", "--max-completion-chars", "110") == 0
    )
    large, small = _jsonl(root / "out" / "raw_samples.jsonl")
    assert large["passed"] and not large["eligible"]
    assert small["eligible"]
    (row,) = _jsonl(root / "out" / "sft_train.jsonl")
    assert row["messages"][1]["content"] == _code()
    assert json.loads(capsys.readouterr().out)["eligible_rate"] == 0.5


def test_resume_keeps_complete_rows_and_retries_only_missing_slots(teacher, capsys):
    root, _, records = teacher
    replies = [_answer(_code(10.00001)), _answer(_code())]
    args = ("--limit", "1", "--concurrency", "1")
    assert _run(teacher, replies, *args, "--k", "1") == 0
    log = root / "out" / "raw_samples.jsonl"
    first = log.read_bytes()
    log.write_bytes(first + b'{"id":')
    assert _run(teacher, replies, *args, "--k", "2") == 0
    completed = log.read_bytes()
    assert completed.startswith(first)
    assert len(_jsonl(root / "requests.jsonl")) == 2
    assert _run(teacher, replies, *args, "--k", "2") == 0
    assert log.read_bytes() == completed
    assert _run(teacher, replies, "--k", "2", "--concurrency", "1") == 0
    assert log.read_bytes().startswith(completed)
    assert [row["id"] for row in _jsonl(log)] == [record["id"] for record in records for _ in range(2)]
    assert len(_jsonl(root / "requests.jsonl")) == 4
    assert [json.loads(line)["attempts_this_run"] for line in capsys.readouterr().out.splitlines()] == [1, 1, 0, 2]
    assert _jsonl(root / "out" / "sft_train.jsonl")[0]["messages"][1]["content"] == _code()


def test_heldout_records_cannot_be_used_for_sft(teacher, capsys):
    root, _, records = teacher
    heldout = records[0] | {"split": "heldout"}
    (root / "records.jsonl").write_text(json.dumps(heldout) + "\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="2"):
        _run(teacher, [_answer(_code())], "--k", "1")
    assert "--no-sft" in capsys.readouterr().err
    assert not (root / "requests.jsonl").exists()


def test_slow_call_does_not_block_the_next_process(teacher, capsys):
    root, _, _ = teacher
    replies = [_answer(_code(), duration=4.0) | {"await_calls": 2}, _answer(_code(), duration=1.0)]
    assert _run(teacher, replies, "--k", "1", "--concurrency", "2", "--no-sft") == 0
    summary = json.loads(capsys.readouterr().out)
    assert (summary["calls"], summary["attempts_this_run"], summary["failures"]) == (2, 2, 0)
    assert summary["mean_duration_seconds"] == 2.5
    assert len(_jsonl(root / "requests.jsonl")) == 2


def test_invalid_stdout_records_failure_after_three_attempts(teacher, capsys):
    root, _, _ = teacher
    assert _run(teacher, [{"stdout": "synthetic-unstructured-stdout"}], "--limit", "1", "--k", "1", "--no-sft") == 0
    capture = capsys.readouterr()
    assert "synthetic-unstructured-stdout" not in capture.out + capture.err
    summary = json.loads(capture.out)
    assert (summary["attempts_this_run"], summary["calls"], summary["failures"]) == (3, 1, 1)
    (row,) = _jsonl(root / "out" / "raw_samples.jsonl")
    assert (row["status"], row["reward"], row["completion"], row["eligible"]) == ("agy_invalid_json", 0, "", False)


def test_repeated_quota_errors_stop_without_discarding_completed_rows(teacher, capsys):
    root, _, _ = teacher
    replies = [_answer(_code()), {"status": "ERROR", "error": "HTTP 429 synthetic-quota-marker"}]
    args = ("--k", "1", "--concurrency", "1", "--no-sft")
    assert _run(teacher, replies, *args) == 75
    capture = capsys.readouterr()
    assert "stopped" in capture.err and "synthetic-quota-marker" not in capture.err
    summary = json.loads(capture.out)
    assert summary["stopped_for_quota"] and summary["records_completed"] == 1
    assert (summary["attempts_this_run"], summary["calls"]) == (4, 1)
    assert _run(teacher, [_answer(_code())], *args) == 0
    assert len(_jsonl(root / "out" / "raw_samples.jsonl")) == 2


def test_rate_window_counts_every_attempt(teacher, monkeypatch):
    root, _, _ = teacher
    monkeypatch.setattr(agy_teacher, "_RATE_WINDOW", 0.2)
    replies = [{"status": "ERROR"}, _answer(_code())]
    args = ("--limit", "1", "--k", "1", "--max-calls-per-minute", "1", "--no-sft")
    assert _run(teacher, replies, *args) == 0
    first, second = _jsonl(root / "requests.jsonl")
    assert second["started"] - first["started"] >= 0.15


def test_cursor_retries_error_and_empty_results_then_maps_output(teacher, capsys):
    root, scratch, records = teacher
    error = _cursor_answer(_code()) | {"is_error": True}
    replies = [error, _cursor_answer(" "), _cursor_answer(f"Use a grid.\n{_code()}")]
    assert _run(teacher, replies, "--backend", "cursor", "--limit", "1", "--k", "1") == 0
    summary = json.loads(capsys.readouterr().out)
    assert (summary["attempts_this_run"], summary["calls"], summary["failures"]) == (3, 1, 0)
    (row,) = _jsonl(root / "out" / "raw_samples.jsonl")
    prompt = render_prompt(records[0])
    assert row["prompt"] == prompt and row["eligible"]
    assert row["model"] == "cursor:grok-4.7-low-fast"
    assert (row["duration_seconds"], row["output_tokens"], row["thinking_tokens"]) == (1.25, 41, 51)
    assert _jsonl(root / "out" / "sft_train.jsonl") == [
        {"messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": row["completion"]}]}
    ]
    assert not list(scratch.iterdir())
    for request in _jsonl(root / "requests.jsonl"):
        assert request["binary"] == "agent" and request["empty"] and not request["in_git"] and not request["has_token"]
        assert request["argv"] == [
            "-p",
            "--trust",
            "--mode",
            "ask",
            "--model",
            "grok-4.7-low-fast",
            "--output-format",
            "json",
            agy_teacher.PREFIX + prompt,
        ]


def test_cursor_default_concurrency_does_not_block_on_a_slow_call(teacher, capsys):
    root, _, _ = teacher
    replies = [_cursor_answer(_code(), duration_ms=4000) | {"await_calls": 2}, _cursor_answer(_code())]
    assert _run(teacher, replies, "--backend", "cursor", "--k", "1", "--no-sft") == 0
    summary = json.loads(capsys.readouterr().out)
    assert (summary["calls"], summary["failures"], summary["mean_duration_seconds"]) == (2, 0, 2.625)
    assert len(_jsonl(root / "requests.jsonl")) == 2


def test_cursor_subtype_failure_counts_as_failed_call(teacher, capsys):
    root, _, _ = teacher
    reply = _cursor_answer(_code()) | {"subtype": "failure"}
    assert _run(teacher, [reply], "--backend", "cursor", "--limit", "1", "--k", "1") == 0
    summary = json.loads(capsys.readouterr().out)
    assert (summary["attempts_this_run"], summary["calls"], summary["failures"]) == (3, 1, 1)
    (row,) = _jsonl(root / "out" / "raw_samples.jsonl")
    assert row["status"] == "cursor_error" and not row["passed"] and not row["eligible"]


def test_cursor_quota_errors_from_stderr_and_json_stop_collection(teacher, capsys):
    root, _, _ = teacher
    replies = [
        {"stdout": "", "stderr": "HTTP 429 synthetic-quota-marker"},
        {"type": "result", "subtype": "failure", "is_error": True, "result": "Usage limit"},
        {"type": "result", "subtype": "failure", "is_error": True, "error": "Subscription exhausted"},
        _cursor_answer(_code()),
    ]
    assert _run(teacher, replies, "--backend", "cursor", "--k", "1", "--concurrency", "1") == 75
    capture = capsys.readouterr()
    assert "cursor quota" in capture.err and "synthetic-quota-marker" not in capture.err
    assert json.loads(capture.out)["stopped_for_quota"]
    assert len(_jsonl(root / "requests.jsonl")) == 3


def test_resume_mixes_teacher_models_without_replacing_completed_samples(teacher, capsys):
    root, _, records = teacher
    assert _run(teacher, [_answer(_code(10.00001))], "--limit", "1", "--k", "1") == 0
    log = root / "out" / "raw_samples.jsonl"
    first = log.read_bytes()
    args = ("--backend", "cursor", "--model", "grok-4.7-medium-fast", "--k", "1")
    assert _run(teacher, [_cursor_answer(_code())], *args) == 0
    assert log.read_bytes().startswith(first)
    raw = _jsonl(log)
    assert [row["id"] for row in raw] == [record["id"] for record in records]
    assert [row["model"] for row in raw] == ["agy:Gemini 4 Hydrogen (Medium)", "cursor:grok-4.7-medium-fast"]
    assert _run(teacher, [_cursor_answer(_code())], *args) == 0
    assert [row["binary"] for row in _jsonl(root / "requests.jsonl")] == ["agy", "agent"]
    assert [json.loads(line)["attempts_this_run"] for line in capsys.readouterr().out.splitlines()] == [1, 1, 0]


@pytest.mark.parametrize("model", ["auto", "grok-4.7-typo"])
def test_cursor_refuses_unlisted_model_ids(teacher, capsys, model):
    root, _, _ = teacher
    with pytest.raises(SystemExit, match="2"):
        _run(teacher, [], "--backend", "cursor", "--model", model)
    assert "grok-4.7-*" in capsys.readouterr().err
    assert not (root / "requests.jsonl").exists()
