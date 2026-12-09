"""Offline rejection-sampling and teacher API tests."""

import json
import sys
from collections import Counter
from contextlib import suppress
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Barrier, Event, Thread
from types import SimpleNamespace

import pytest

from quant import teachers
from quant.prompts import render_prompt
from quant.sampling import main
from quant.teachers import OpenAIBackend, TeacherError

MODEL = "qwen/qwen3-32b"
FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "task_b_params.jsonl"


def chat(content, finish="stop"):
    return {"choices": [{"message": {"content": content, "reasoning_content": "hidden"}, "finish_reason": finish}]}


def code(label):
    return f"```python\n{label}\n```"


@pytest.fixture
def serve():
    servers = []

    def start(respond):
        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                status, payload = respond(self.path, request, self.headers["Authorization"])
                body = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                with suppress(BrokenPipeError, ConnectionResetError):
                    self.wfile.write(body)

            def log_message(self, *args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()
        servers.append((server, thread))
        return f"http://127.0.0.1:{server.server_port}/v1"

    yield start
    for server, thread in servers:
        server.shutdown()
        server.server_close()
        thread.join()


def test_cli_ranks_passes_and_resamples_only_unsolved(serve, tmp_path, monkeypatch):
    first, second, third = [json.loads(line) for line in FIXTURE.read_text().splitlines()[:3]]
    prompts = {render_prompt(record): record["seed"] for record in (first, second, third)}
    path = tmp_path / "records.jsonl"
    path.write_text("".join(json.dumps(record) + "\n" for record in (first, second, third)), encoding="utf-8")
    calls = []
    labels = ["worse", "ok", "equally good but longer", "best match to the reference", "truncated"]

    def respond(endpoint, request, auth):
        assert endpoint == "/v1/chat/completions"
        assert request["model"] == MODEL
        assert request["max_tokens"] == 128
        assert request["chat_template_kwargs"] == {"enable_thinking": False}
        assert auth == "Bearer local"
        seed = prompts[request["messages"][0]["content"]]
        ordinal = request["seed"] - seed * 13
        calls.append((seed, ordinal))
        if seed == first["seed"]:
            label = labels[ordinal]
        elif seed == second["seed"]:
            label = "recovered" if ordinal == 5 else "truncated" if ordinal < 5 else "wrong"
        else:
            label = "wrong"
        content = f"<think>inline trace</think>\nUse a grid.\n{code('earlier')}\n{code(label)}\ntrailing text"
        return 200, chat(content, "length" if label == "truncated" else "stop")

    errors = dict(zip(labels, (0.9, 0.5, 0.5, 0.1, 0.0), strict=True)) | {"recovered": 0.4}
    verified = Counter()

    def verify(record, completion):
        assert completion.startswith("Use a grid.\n\n```python\n")
        label = completion.splitlines()[-2]
        assert completion == f"Use a grid.\n\n{code(label)}"
        verified[record["seed"], label] += 1
        return {
            "reward": 1.0 if label in errors else 0.05,
            "passed": label in errors,
            "status": "ok",
            "detail": {"tolerance_ratio": errors[label]} if label in errors else {},
        }

    monkeypatch.setitem(sys.modules, "quant.verify", SimpleNamespace(verify=verify))
    output = tmp_path / "output"
    main(
        [
            "--records",
            str(path),
            "--output-dir",
            str(output),
            "--model",
            MODEL,
            "--base-url",
            serve(respond),
            "--k",
            "5",
            "--max-tokens",
            "128",
        ]
    )
    sft = [json.loads(line) for line in (output / "sft_train.jsonl").read_text().splitlines()]
    raw = [json.loads(line) for line in (output / "raw_samples.jsonl").read_text().splitlines()]
    expected = [(first, labels[3]), (first, "ok"), (second, "recovered")]
    assert sft == [
        {
            "messages": [
                {"role": "user", "content": render_prompt(record)},
                {"role": "assistant", "content": f"Use a grid.\n\n{code(label)}"},
            ]
        }
        for record, label in expected
    ]
    assert sorted(calls) == sorted(
        (record["seed"], i) for record, count in ((first, 5), (second, 13), (third, 13)) for i in range(count)
    )
    assert sum(verified.values()) == len(raw) == 31
    assert sum(row["passed"] for row in raw) == 5
    assert sum(row["truncated"] for row in raw) == 6
    for row in raw:
        assert set(row) == {"prompt", "completion", "reward", "passed", "truncated", "model", "seed"}
        assert row["model"] == MODEL
        assert prompts[row["prompt"]] == row["seed"]
        if row["truncated"]:
            assert (row["passed"], row["reward"]) == (False, 0.0)
        elif not row["passed"]:
            assert row["reward"] == 0.05


def test_backend_retries_concurrently_without_changing_request(serve, monkeypatch):
    attempts = Counter()
    requests = {}
    barrier = Barrier(2, timeout=5)
    monkeypatch.setenv("OPENROUTER_API_KEY", "unused-test-value")

    def respond(endpoint, request, auth):
        seed = request["seed"]
        assert auth == "Bearer local"
        attempts[seed] += 1
        if attempts[seed] == 1:
            requests[seed] = request
            barrier.wait()
            return 429, {"error": "retry"}
        assert request == requests[seed]
        return 200, chat(str(seed))

    backend = OpenAIBackend(MODEL, base_url=serve(respond), retries=1, backoff=0)
    assert [sample.content for sample in backend.generate("prompt", [4, 3])] == ["4", "3"]
    assert attempts == {3: 2, 4: 2}


def test_backend_timeout_is_bounded_and_retried(serve):
    release = Event()
    attempts = []

    def respond(endpoint, request, auth):
        attempts.append(request["seed"])
        release.wait(5)
        return 200, chat("too late")

    backend = OpenAIBackend(MODEL, base_url=serve(respond), timeout=0.2, retries=1, backoff=0)
    try:
        with pytest.raises(TeacherError, match="2 attempts"):
            backend.generate("prompt", [7])
        assert attempts == [7, 7]
    finally:
        release.set()


def test_backend_rejects_unknown_slug_before_network():
    with pytest.raises(ValueError, match="allowlist"):
        OpenAIBackend("qwen/qwen3-32b:free", base_url="http://127.0.0.1:1/v1")


@pytest.mark.parametrize(
    ("model", "reasoning"),
    [
        (MODEL, {"effort": "none", "exclude": True}),
        ("openai/gpt-oss-120b", {"effort": "low", "exclude": True}),
        ("deepseek/deepseek-chat-v3-0324", None),
    ],
)
def test_hosted_thinking_settings(serve, monkeypatch, model, reasoning):
    def respond(endpoint, request, auth):
        assert auth == "Bearer unused-test-value"
        assert request["model"] == model
        assert request.get("reasoning") == reasoning
        assert "chat_template_kwargs" not in request
        return 200, chat("answer")

    base_url = serve(respond)
    monkeypatch.setattr(teachers, "OPENROUTER_BASE_URL", base_url)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
        OpenAIBackend(model, base_url=base_url)
    monkeypatch.setenv("OPENROUTER_API_KEY", "unused-test-value")
    (result,) = OpenAIBackend(model, base_url=base_url).generate("prompt", [9])
    assert result.content == "answer"
    assert not result.truncated


def test_backend_does_not_retry_or_reveal_error_body(serve):
    attempts = []

    def respond(endpoint, request, auth):
        attempts.append(request["seed"])
        return 401, {"error": "do not echo this"}

    backend = OpenAIBackend(MODEL, base_url=serve(respond), retries=2, backoff=0)
    with pytest.raises(TeacherError, match="HTTP 401") as exc:
        backend.generate("prompt", [9])
    assert attempts == [9]
    assert "do not echo this" not in str(exc.value)
