"""Build length-checked Halo Offline GRPO groups from verified quant samples."""

import argparse
import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

try:
    from transformers import GemmaTokenizer
except ModuleNotFoundError as exc:
    if exc.name != "transformers":
        raise
    GemmaTokenizer = None

GEMMA_MODEL = "google/gemma-4-26B-A4B-it"
GEMMA_REVISION = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
CHAT_TEMPLATE = Path(__file__).with_name("gemma4-nothink.jinja")
DEFAULT_MAX_PROMPT_LENGTH = 1152
DEFAULT_MAX_COMPLETION_LENGTH = 1024 + 32
DROP_REASONS = ("too_few_completions", "pass_rate", "max_reward")


class Tokenizer(Protocol):
    def apply_chat_template(
        self, messages: list[dict[str, str]], *, tokenize: bool, add_generation_prompt: bool
    ) -> str: ...

    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]: ...


@dataclass(frozen=True)
class Problem:
    id: str
    difficulty: str


def load_tokenizer(*, local_files_only: bool = False):
    """Load the pinned public tokenizer (not model weights) and the project template."""
    if GemmaTokenizer is None:
        raise RuntimeError("Install transformers to run the Gemma 4 token-length gate")
    tokenizer = GemmaTokenizer.from_pretrained(
        GEMMA_MODEL, revision=GEMMA_REVISION, token=False, local_files_only=local_files_only
    )
    tokenizer.chat_template = CHAT_TEMPLATE.read_text(encoding="utf-8")
    return tokenizer


def _index_records(records: Iterable[dict]) -> tuple[dict[str, Problem], dict[int, Problem]]:
    by_id: dict[str, Problem] = {}
    by_seed: dict[int, Problem] = {}
    for row in records:
        problem_id, seed, difficulty = row.get("id"), row.get("seed"), row.get("difficulty")
        if not isinstance(problem_id, str) or not problem_id or type(seed) is not int:
            raise ValueError("Every record needs a nonempty string id and an integer seed")
        if not isinstance(difficulty, str) or not difficulty:
            raise ValueError(f"{problem_id}: record needs a nonempty string difficulty")
        if problem_id in by_id or seed in by_seed:
            raise ValueError(f"{problem_id}: duplicate record id or seed ({seed})")
        by_id[problem_id] = by_seed[seed] = Problem(problem_id, difficulty)
    return by_id, by_seed


def _group_samples(samples: Iterable[dict], records: Iterable[dict]) -> dict[Problem, list[dict]]:
    by_id, by_seed = _index_records(records)
    groups: dict[Problem, list[dict]] = {}
    for index, row in enumerate(samples, 1):
        if "id" in row:  # Eval logs carry the problem id, not the problem seed.
            key = row["id"]
            problem = by_id.get(key) if isinstance(key, str) else None
            result = row.get("verify")
        else:
            key = row.get("seed")
            problem = by_seed.get(key) if type(key) is int else None
            result = row
        if problem is None:
            raise ValueError(f"Sample {index}: no record matches its problem id or seed ({key!r})")
        prompt, completion, truncated = row.get("prompt"), row.get("completion"), row.get("truncated")
        if not isinstance(prompt, str) or not prompt.strip() or not isinstance(completion, str):
            raise ValueError(f"{problem.id}: sample {index} needs a nonempty prompt and a string completion")
        if not isinstance(result, dict) or type(result.get("passed")) is not bool or type(truncated) is not bool:
            raise ValueError(f"{problem.id}: sample {index} needs boolean passed and truncated flags")
        reward = result.get("reward")
        if type(reward) not in (int, float) or not 0 <= reward <= 1:
            raise ValueError(f"{problem.id}: sample {index} reward must be a finite number in [0, 1]")
        group = groups.setdefault(problem, [])
        if group and group[0]["prompt"] != prompt:
            raise ValueError(f"{problem.id}: inconsistent prompt across samples")
        group.append({**row, "passed": result["passed"], "reward": float(reward)})
    return groups


def _token_counts(
    row: dict, tokenizer: Tokenizer, problem_id: str, max_prompt_length: int, max_completion_length: int
) -> tuple[int, int]:
    prompt = row["prompt"]
    prompt_text = tokenizer.apply_chat_template(prompt, tokenize=False, add_generation_prompt=False)
    prompt_tokens = len(tokenizer.encode(prompt_text, add_special_tokens=False))
    if not 0 < prompt_tokens < max_prompt_length:
        raise ValueError(
            f"{problem_id}: rendered prompt has {prompt_tokens} tokens; need 0 < length < {max_prompt_length}"
        )

    max_tokens = 0
    # Halo splits the conversation before the assistant header, then tokenizes each side separately.
    for index, completion in enumerate(row["completions"], 1):
        full_text = tokenizer.apply_chat_template(prompt + completion, tokenize=False, add_generation_prompt=False)
        if not full_text.startswith(prompt_text):
            raise ValueError(f"{problem_id}: chat template changed the prompt prefix for completion {index}")
        tokens = len(tokenizer.encode(full_text[len(prompt_text) :], add_special_tokens=False))
        if not 0 < tokens < max_completion_length:
            raise ValueError(
                f"{problem_id}: rendered completion {index} has {tokens} tokens; need 0 < length < {max_completion_length}"
            )
        max_tokens = max(max_tokens, tokens)
    return prompt_tokens, max_tokens


def build_dataset(
    samples: Iterable[dict],
    records: Iterable[dict],
    tokenizer: Tokenizer,
    *,
    max_prompt_length: int = DEFAULT_MAX_PROMPT_LENGTH,
    max_completion_length: int = DEFAULT_MAX_COMPLETION_LENGTH,
) -> tuple[list[dict], dict]:
    """Filter ineligible groups; raise on malformed input or a token cap violation.

    Histogram counts use non-truncated samples in every group with at least one survivor.
    Token maxima cover emitted rows only. Optional verifier scores stay aligned to survivors.
    """
    if min(max_prompt_length, max_completion_length) < 1:
        raise ValueError("Token caps must be positive")
    bins = [f"{i}-{i + 9}%" for i in range(0, 100, 10)] + ["100%"]
    stats = {
        "groups_kept": 0,
        "groups_dropped": dict.fromkeys(DROP_REASONS, 0),
        "truncated_completions_dropped": 0,
        "pass_rate_histogram": dict.fromkeys(bins, 0),
        "max_rendered_prompt_tokens": 0,
        "max_rendered_completion_tokens": 0,
        "per_difficulty": {},
    }
    rows = []
    for problem, group in _group_samples(samples, records).items():
        kept = [sample for sample in group if not sample["truncated"]]
        size = len(kept)
        passes = sum(sample["passed"] for sample in kept)
        stats["truncated_completions_dropped"] += len(group) - size
        if size:
            stats["pass_rate_histogram"][bins[10 * passes // size]] += 1
        difficulty = stats["per_difficulty"].setdefault(problem.difficulty, {"kept": 0, "dropped": 0})
        rewards = [sample["reward"] for sample in kept]
        reason = None
        if size < 2:
            reason = "too_few_completions"
        elif not size <= 10 * passes <= 9 * size:
            reason = "pass_rate"
        elif max(rewards) < 0.5:
            reason = "max_reward"
        if reason is not None:
            stats["groups_dropped"][reason] += 1
            difficulty["dropped"] += 1
            continue

        row = {
            "prompt": [{"role": "user", "content": kept[0]["prompt"]}],
            "completions": [[{"role": "assistant", "content": sample["completion"]}] for sample in kept],
            "rewards": rewards,
        }
        assert len(row["completions"]) == len(rewards) >= 2, problem.id
        verifier_rewards = [sample["verifier_rewards"] for sample in kept if "verifier_rewards" in sample]
        if verifier_rewards:
            if len(verifier_rewards) != size:
                raise ValueError(f"{problem.id}: verifier_rewards must be present for all or no retained samples")
            row["verifier_rewards"] = verifier_rewards
        prompt_tokens, completion_tokens = _token_counts(
            row, tokenizer, problem.id, max_prompt_length, max_completion_length
        )
        stats["max_rendered_prompt_tokens"] = max(stats["max_rendered_prompt_tokens"], prompt_tokens)
        stats["max_rendered_completion_tokens"] = max(stats["max_rendered_completion_tokens"], completion_tokens)
        stats["groups_kept"] += 1
        difficulty["kept"] += 1
        rows.append(row)
    return rows, stats


def _read_jsonl(path: Path) -> Iterable[dict]:
    with path.open(encoding="utf-8") as source:
        for number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{number}: {exc.msg}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{number}: expected a JSON object")
            yield row


def main(argv: Sequence[str] | None = None) -> None:
    """Write JSONL and its sibling .stats.json after validating the entire dataset."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw", type=Path, required=True, help="Sampling JSONL or concatenated verified eval item logs"
    )
    parser.add_argument("--records", type=Path, required=True, help="Records JSONL with id, seed and difficulty")
    parser.add_argument("--out", type=Path, required=True, help="New output JSONL path")
    parser.add_argument("--max_prompt_length", type=int, default=DEFAULT_MAX_PROMPT_LENGTH)
    parser.add_argument(
        "--max_completion_length",
        type=int,
        default=DEFAULT_MAX_COMPLETION_LENGTH,
        help="Exclusive cap; set to the sampling token budget plus 32 (default: %(default)s)",
    )
    args = parser.parse_args(argv)
    stats_path = args.out.with_suffix(".stats.json")
    if args.out == stats_path or args.out.exists() or stats_path.exists():
        parser.error("Use a fresh output path; neither the output nor its .stats.json sibling may exist")
    rows, stats = build_dataset(
        _read_jsonl(args.raw),
        _read_jsonl(args.records),
        load_tokenizer(),
        max_prompt_length=args.max_prompt_length,
        max_completion_length=args.max_completion_length,
    )
    encoded = [json.dumps(row, ensure_ascii=False, allow_nan=False) for row in rows]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as out:
        out.writelines(line + "\n" for line in encoded)
    with stats_path.open("x", encoding="utf-8") as out:
        out.write(json.dumps(stats, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
