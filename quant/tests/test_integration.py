"""End to end: a program that prints the reference answer must score 1.0 through the sandboxed verifier."""

import json
from pathlib import Path

import pytest

from quant.gen import build_records
from quant.reference import solve
from quant.verify import verify

FIXTURES = Path(__file__).parent.parent / "fixtures"
PRINT_PROGRAM = "```python\nimport json\nprint(json.dumps({answer}))\n```"


def _score_reference(record: dict) -> dict:
    reference = solve(record)
    keys = ("price", "delta") if record["task"] == "task_b" else ("a", "b", "rho", "m", "sigma")
    answer = {key: reference[key] for key in keys}
    scored = {**record, "reference": reference}
    return verify(scored, PRINT_PROGRAM.format(answer=json.dumps(answer)))


@pytest.mark.parametrize("index", [0, 6, 13])
def test_task_b_reference_answer_scores_one(index):
    record = json.loads((FIXTURES / "task_b_params.jsonl").read_text().splitlines()[index])
    result = _score_reference(record)
    assert result["passed"] and result["reward"] == 1.0


def test_task_a_reference_answer_scores_one():
    record = build_records("task_a", "heldout", 1, "medium", 20_000)[0]
    result = _score_reference(record)
    assert result["passed"] and result["reward"] == pytest.approx(1.0, abs=1e-9)
