"""Offline GRPO group selection, artifact schema and Gemma token budgets."""

import json

import pytest

from quant import to_offline_grpo as grpo


@pytest.fixture
def tokenizer():
    class FakeTokenizer:
        def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
            assert not tokenize and not add_generation_prompt
            return "BOS " + "".join(f"{m['role']} {m['content']} END " for m in messages)

        def encode(self, text, *, add_special_tokens):
            assert not add_special_tokens
            return text.split()

    return FakeTokenizer()


def sample(seed, reward, passed, *, prompt="Question?", completion="an answer", truncated=False, **extra):
    return dict(
        seed=seed,
        reward=reward,
        passed=passed,
        prompt=prompt,
        completion=completion,
        truncated=truncated,
        model="test-model",
        **extra,
    )


def record(seed, difficulty="easy"):
    return {"seed": seed, "id": f"record-{seed}", "difficulty": difficulty}


def test_cli_writes_halo_rows_and_stats(tmp_path, tokenizer, monkeypatch):
    raw, records, out = (tmp_path / name for name in ("raw.jsonl", "records.jsonl", "train.jsonl"))
    rows = [
        sample(10, 0.05, False, verifier_rewards=0.2),
        sample(11, 1, True),
        sample(10, 0.8, True, completion="best answer", verifier_rewards=0.9),
        sample(10, 1, True, truncated=True, completion="cut off"),
    ]
    for path, values in ((raw, rows), (records, [record(10), record(11, "hard")])):
        path.write_text("".join(json.dumps(row) + "\n" for row in values), encoding="utf-8")
    monkeypatch.setattr(grpo, "load_tokenizer", lambda: tokenizer)
    grpo.main(["--raw", str(raw), "--records", str(records), "--out", str(out)])
    assert [json.loads(line) for line in out.read_text().splitlines()] == [
        {
            "prompt": [{"role": "user", "content": "Question?"}],
            "completions": [
                [{"role": "assistant", "content": "an answer"}],
                [{"role": "assistant", "content": "best answer"}],
            ],
            "rewards": [0.05, 0.8],
            "verifier_rewards": [0.2, 0.9],
        }
    ]
    stats = json.loads(out.with_suffix(".stats.json").read_text())
    assert stats["groups_kept"] == 1
    assert stats["groups_dropped"]["too_few_completions"] == 1
    assert stats["truncated_completions_dropped"] == 1
    assert stats["pass_rate_histogram"]["50-59%"] == 1
    assert stats["per_difficulty"] == {"easy": {"kept": 1, "dropped": 0}, "hard": {"kept": 0, "dropped": 1}}
    assert stats["max_rendered_prompt_tokens"] == 4
    assert stats["max_rendered_completion_tokens"] == 4


@pytest.mark.parametrize(
    ("passed", "total", "kept"),
    [(0, 10, False), (1, 11, False), (1, 10, True), (9, 10, True), (10, 11, False), (10, 10, False)],
)
def test_pass_band_uses_flags_not_reward(tokenizer, passed, total, kept):
    samples = [sample(1, 0.6, i < passed) for i in range(total)]
    rows, stats = grpo.build_dataset(samples, [record(1)], tokenizer)
    assert bool(rows) == kept
    assert stats["groups_dropped"]["pass_rate"] == int(not kept)


def test_reward_floor_and_truncated_passes_do_not_qualify(tokenizer):
    samples = [
        sample(1, 0.49, True),
        sample(1, 0.05, False),
        sample(1, 1, True, truncated=True),
        sample(2, 0.05, False),
        sample(2, 0, False),
        sample(2, 1, True, truncated=True),
    ]
    rows, stats = grpo.build_dataset(samples, [record(1), record(2)], tokenizer)
    assert not rows
    assert stats["groups_dropped"]["max_reward"] == stats["groups_dropped"]["pass_rate"] == 1


def test_reward_floor_is_inclusive_and_tracks_each_completion(tokenizer):
    rows, _ = grpo.build_dataset([sample(1, 0.5, True), sample(1, 0, False)], [record(1)], tokenizer)
    assert len(rows[0]["completions"]) == len(rows[0]["rewards"]) == 2
    assert rows[0]["rewards"] == [0.5, 0]


@pytest.mark.parametrize("reward", [float("nan"), float("inf"), -0.01, 1.01, True, "0.5", 10**400])
def test_invalid_reward_fails_loudly(tokenizer, reward):
    with pytest.raises(ValueError, match="record-1.*reward.*finite"):
        grpo.build_dataset([sample(1, reward, True)], [record(1)], tokenizer)


@pytest.mark.parametrize("field", ["prompt", "completion"])
def test_token_cap_is_strict_and_includes_template_tokens(tokenizer, field):
    samples = [sample(1, 1, True), sample(1, 0, False)]
    with pytest.raises(ValueError, match=rf"record-1.*{field}.*4"):
        grpo.build_dataset(samples, [record(1)], tokenizer, **{f"max_{field}_length": 4})
    rows, _ = grpo.build_dataset(samples, [record(1)], tokenizer, max_prompt_length=5, max_completion_length=5)
    assert len(rows) == 1


def test_eval_logs_group_by_problem_id(tokenizer):
    samples = [
        {
            "id": "record-9",
            "prompt": "Q",
            "completion": text,
            "truncated": False,
            "verify": {"passed": passed, "reward": reward, "status": "ok", "detail": {}},
        }
        for text, passed, reward in (("yes", True, 1), ("no", False, 0))
    ]
    rows, _ = grpo.build_dataset(samples, [record(9)], tokenizer)
    assert rows[0]["rewards"] == [1, 0]
    assert "verifier_rewards" not in rows[0]


def test_inconsistent_group_prompt_fails(tokenizer):
    with pytest.raises(ValueError, match="record-1.*prompt"):
        grpo.build_dataset([sample(1, 1, True), sample(1, 0, False, prompt="Other")], [record(1)], tokenizer)


def test_partial_verifier_stream_fails(tokenizer):
    with pytest.raises(ValueError, match="record-1.*verifier_rewards"):
        grpo.build_dataset([sample(1, 1, True, verifier_rewards=0.3), sample(1, 0, False)], [record(1)], tokenizer)


def test_cli_does_not_write_when_later_completion_exceeds_cap(tmp_path, tokenizer, monkeypatch):
    raw, records, out = (tmp_path / name for name in ("raw.jsonl", "records.jsonl", "train.jsonl"))
    raw.write_text(
        "".join(
            json.dumps(row) + "\n"
            for row in (
                sample(1, 1, True),
                sample(1, 0, False, completion="an answer one word longer"),
            )
        ),
        encoding="utf-8",
    )
    records.write_text(json.dumps(record(1)) + "\n", encoding="utf-8")
    monkeypatch.setattr(grpo, "load_tokenizer", lambda: tokenizer)
    with pytest.raises(ValueError, match="completion 2 has 7 tokens"):
        grpo.main(["--raw", str(raw), "--records", str(records), "--out", str(out), "--max_completion_length", "5"])
    assert not out.exists()
    assert not out.with_suffix(".stats.json").exists()


def test_unknown_problem_seed_fails(tokenizer):
    with pytest.raises(ValueError, match="no record matches"):
        grpo.build_dataset([sample(2, 1, True)], [record(1)], tokenizer)


def test_real_gemma_tokenizer_if_cached():
    pytest.importorskip("transformers")
    pytest.importorskip("jinja2")
    try:
        tokenizer = grpo.load_tokenizer(local_files_only=True)
    except OSError as exc:
        pytest.skip(f"Gemma 4 tokenizer files are not cached: {exc}")
    rows, stats = grpo.build_dataset([sample(1, 1, True), sample(1, 0, False)], [record(1)], tokenizer)
    row = rows[0]
    prompt = tokenizer.apply_chat_template(row["prompt"], tokenize=False, add_generation_prompt=False)
    suffix = "<|turn>model\n<|channel>thought\n<channel|>an answer<turn|>\n"
    full = tokenizer.apply_chat_template(row["prompt"] + row["completions"][0], tokenize=False)
    assert full == prompt + suffix
    assert stats["max_rendered_prompt_tokens"] == len(tokenizer.encode(prompt, add_special_tokens=False))
    assert stats["max_rendered_completion_tokens"] == len(tokenizer.encode(suffix, add_special_tokens=False))
