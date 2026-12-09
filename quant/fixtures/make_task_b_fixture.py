"""Write the shared Task B fixture: 30 seeded draft-range records; times are year fractions rounded to 4 decimals.

Used by the QuantLib oracle, the reference convergence tests and the S4 timing smoke. The real generator is quant/gen.py.
Run: python quant/fixtures/make_task_b_fixture.py
"""

import json
import random
from pathlib import Path

from quant.prompts import render_prompt
from quant.schema import DAYS_PER_YEAR, SEED_RANGES

HERE = Path(__file__).parent
FIRST_SEED = SEED_RANGES[("task_b", "draft")][0]
COUNT = 30
MIN_FIRST_DAYS, MIN_GAP_DAYS, MIN_LAST_DAYS = 15, 30, 15


def pick_ex_dates(rng: random.Random, maturity_days: int, count: int) -> list[int]:
    for _ in range(1000):
        days = sorted(rng.sample(range(MIN_FIRST_DAYS, maturity_days - MIN_LAST_DAYS + 1), count))
        gaps_ok = all(b - a >= MIN_GAP_DAYS for a, b in zip(days, days[1:]))
        if days[0] >= MIN_FIRST_DAYS and days[-1] <= maturity_days - MIN_LAST_DAYS and gaps_ok:
            return days
    raise RuntimeError(f"no ex-date placement for {count} dividends in {maturity_days} days")


def make_record(index: int) -> dict:
    seed = FIRST_SEED + index
    rng = random.Random(seed)
    spot = round(rng.uniform(25.0, 250.0), 2)
    count = index % 7
    maturity_days = rng.randint(max(91, 60 * count + 60), 912)
    ex_days = pick_ex_dates(rng, maturity_days, count) if count else []
    weights = [rng.uniform(0.005, 0.05) for _ in ex_days]
    cap = 0.15 / max(sum(weights), 1e-9)
    amounts = [round(spot * w * min(1.0, cap), 2) for w in weights]
    params = {
        "option_type": "call" if index % 2 == 0 else "put",
        "S0": spot,
        "K": round(spot * round(rng.uniform(0.75, 1.30), 2), 2),
        "T": round(maturity_days / DAYS_PER_YEAR, 4),
        "r": round(rng.uniform(0.01, 0.08), 3),
        "sigma": round(rng.uniform(0.12, 0.55), 3),
        "dividends": [{"t": round(d / DAYS_PER_YEAR, 4), "amount": a} for d, a in zip(ex_days, amounts)],
    }
    record = {
        "id": f"task_b_fixture_{index:03d}",
        "task": "task_b",
        "split": "draft",
        "seed": seed,
        "difficulty": "hard" if count >= 3 else "medium" if count else "easy",
        "params": params,
    }
    return record


def main() -> None:
    records = [make_record(i) for i in range(COUNT)]
    with open(HERE / "task_b_params.jsonl", "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    with open(HERE / "task_b_prompts.jsonl", "w") as f:
        for r in records:
            f.write(json.dumps({"id": r["id"], "prompt": render_prompt(r)}) + "\n")


if __name__ == "__main__":
    main()
