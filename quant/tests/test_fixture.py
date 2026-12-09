import json
from pathlib import Path

from quant.prompts import render_prompt

FIXTURES = Path(__file__).parent.parent / "fixtures"


def load_records() -> list[dict]:
    return [json.loads(line) for line in (FIXTURES / "task_b_params.jsonl").read_text().splitlines()]


def test_fixture_respects_task_b_ranges():
    records = load_records()
    assert len(records) == 30
    assert {r["params"]["option_type"] for r in records} == {"call", "put"}
    assert {len(r["params"]["dividends"]) for r in records} == set(range(7))
    for r in records:
        p = r["params"]
        assert 0.25 <= p["T"] <= 2.5
        assert p["T"] == round(p["T"], 4)
        assert 0.75 <= p["K"] / p["S0"] <= 1.31
        assert sum(d["amount"] for d in p["dividends"]) <= 0.151 * p["S0"]
        times = [d["t"] for d in p["dividends"]]
        assert times == [round(t, 4) for t in times]
        if times:
            assert times[0] >= 0.04 and p["T"] - times[-1] >= 0.04
            assert all(b - a >= 0.08 for a, b in zip(times, times[1:]))


def test_prompts_state_every_convention_and_hide_the_reference():
    for r in load_records():
        prompt = render_prompt(r)
        for needle in ("max(S - D_i, 0)", "American", "delta = dV/dS", "numpy and scipy", "10 seconds", '"price"', "```python"):
            assert needle in prompt
        assert "reference" not in prompt and "price_err" not in prompt
