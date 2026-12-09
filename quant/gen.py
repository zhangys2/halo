"""Seeded Task A and Task B records with train/held-out overlap rejection."""

import argparse
import json
import math
import random
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple, get_args

import numpy as np
from scipy.optimize import least_squares

from quant.schema import SEED_RANGES, Record, Split, Task, TaskAParams, TaskBParams

DIFFICULTIES = ("easy", "medium", "hard")
MAX_NEAR_DISTANCE = 0.02
MIN_EX_EDGE, MIN_EX_GAP = 400, 800
YEAR_TICKS = 10_000
SVI_DOMAIN = (-1.5, 1.5)
SVI_GRID = np.linspace(*SVI_DOMAIN, 2001)
SVI_RANGES = ((-0.85, 0.30), (-0.25, 0.25), (0.05, 0.45), (0.02, 0.50))
SVI_MATURITY = (0.10, 2.0)


def _spaced_ex_dates(rng: random.Random, count: int, first: int, last: int) -> list[int]:
    gap = MIN_EX_GAP - 1
    picks = sorted(rng.sample(range(first, last - (count - 1) * gap + 1), count))
    return [t + i * gap for i, t in enumerate(picks)]


def _sample_task_b(rng: random.Random, difficulty: str) -> TaskBParams:
    count = 1 if difficulty == "easy" else 2 if difficulty == "medium" else rng.randint(3, 6)
    maturity = rng.randint(max(2500, 2 * MIN_EX_EDGE + (count - 1) * MIN_EX_GAP), 25000)
    last = maturity - MIN_EX_EDGE
    if difficulty == "hard":
        near = rng.randint(MIN_EX_EDGE, min(1000, last - (count - 1) * MIN_EX_GAP))
        dates = [near, *_spaced_ex_dates(rng, count - 1, near + MIN_EX_GAP, last)]
        if rng.getrandbits(1):
            dates = [maturity - t for t in reversed(dates)]
    else:
        dates = _spaced_ex_dates(rng, count, MIN_EX_EDGE, last)

    spot = rng.randint(2500, 25000)
    strike = (spot * rng.randint(75, 130) + 50) // 100
    strike = min(max(strike, (75 * spot + 99) // 100), 130 * spot // 100)
    remaining = 15 * spot // 100
    minimum = (spot + 199) // 200
    amounts = []
    for left in reversed(range(count)):
        amount = rng.randint(minimum, min(spot // 20, remaining - left * minimum))
        amounts.append(amount)
        remaining -= amount
    rng.shuffle(amounts)
    return {
        "option_type": "call" if rng.getrandbits(1) else "put",
        "S0": spot / 100,
        "K": strike / 100,
        "T": maturity / YEAR_TICKS,
        "r": rng.randint(100, 800) / YEAR_TICKS,
        "sigma": rng.randint(1200, 5500) / YEAR_TICKS,
        "dividends": [{"t": t / YEAR_TICKS, "amount": d / 100} for t, d in zip(dates, amounts, strict=True)],
    }


class _SVISlice(NamedTuple):
    T: float
    a: float
    b: float
    rho: float
    m: float
    sigma: float


def _svi_variance(k, a, b, rho, m, sigma):
    x = k - m
    return a + b * (rho * x + np.hypot(x, sigma))


def _min_butterfly(a, b, rho, m, sigma) -> float:
    x = SVI_GRID - m
    root = np.hypot(x, sigma)
    w = a + b * (rho * x + root)
    if np.any(w <= 0) or np.any(root == 0):
        return math.nan
    first = b * (rho + x / root)
    second = b * sigma**2 / root**3
    return float(np.min((1 - SVI_GRID * first / (2 * w)) ** 2 - first**2 / 4 * (1 / w + 0.25) + second / 2))


def _sample_svi(rng: random.Random) -> _SVISlice:
    maturity = round(rng.uniform(*SVI_MATURITY), 4)
    for _ in range(1000):
        rho, m, sigma, b = (rng.uniform(*bounds) for bounds in SVI_RANGES)
        atm_variance = maturity * rng.uniform(0.12, 0.60) ** 2
        a = atm_variance - b * (-rho * m + math.hypot(m, sigma))
        if (
            b * (1 + abs(rho)) <= 1.9
            and a + b * sigma * math.sqrt(1 - rho**2) > 0
            and _min_butterfly(a, b, rho, m, sigma) >= 0.01
        ):
            return _SVISlice(maturity, a, b, rho, m, sigma)
    raise RuntimeError(f"Could not sample an arbitrage-free SVI slice at T={maturity}")


def _fit_butterfly(k, quotes, svi: _SVISlice) -> float:
    market_variance = svi.T * quotes**2

    def design(center, log_width):
        x = k - center
        return np.column_stack((np.ones_like(x), x, np.hypot(x, np.exp(log_width))))

    def residual(shape):
        matrix = design(*shape)
        weights = np.linalg.lstsq(matrix, market_variance, rcond=None)[0]
        return matrix @ weights - market_variance

    # For fixed m and sigma, total variance is linear in a, b*rho and b.
    # Profile those out; the two fit bounds limit the search, not arbitrage.
    fit = least_squares(
        residual,
        (svi.m, math.log(svi.sigma)),
        bounds=((-1.5, -8.0), (1.5, 2.0)),
        max_nfev=40,
    )
    if not fit.success:
        return math.nan
    a, skew, b = np.linalg.lstsq(design(*fit.x), market_variance, rcond=None)[0]
    return _min_butterfly(a, b, skew / b, fit.x[0], math.exp(fit.x[1])) if b != 0 else math.nan


def _outlier_quotes(rng, k, vols, noise, svi):
    proposal = vols.copy()
    for i in rng.sample(range(1, len(vols) - 1), rng.randint(1, 2)):
        proposal[i] += rng.choice((-1, 1)) * rng.uniform(1.5, 2.5) * noise
    proposal = np.round(np.maximum(proposal, 1e-6), 6)

    if _fit_butterfly(k, proposal, svi) < 0 <= _fit_butterfly(k, vols, svi):
        return proposal
    return vols


def _sample_task_a(rng: random.Random, difficulty: str, svi: _SVISlice) -> TaskAParams:
    forward = rng.randint(5000, 50000) / 100
    if difficulty == "hard":
        count = rng.randint(9, 13)
        sparse = rng.randint(1, 2)
        if rng.getrandbits(1):
            left, right = sparse, count - 1 - sparse
            lo, hi = -rng.uniform(0.20, 0.32), rng.uniform(0.40, 0.4999)
        else:
            left, right = count - 1 - sparse, sparse
            lo, hi = -rng.uniform(0.46, 0.5999), rng.uniform(0.18, 0.30)
        noise = rng.uniform(0.008, 0.015)
    else:
        count = rng.randint(19, 25) if difficulty == "easy" else rng.randint(14, 18)
        left, right = count // 2, (count - 1) // 2
        lo, hi = -0.5999, 0.4999
        noise = rng.uniform(0.002, 0.005) if difficulty == "easy" else rng.uniform(0.005, 0.009)
    k = np.concatenate((np.linspace(lo, 0.0, left + 1)[:-1], np.linspace(0.0, hi, right + 1)))
    strikes = np.round(forward * np.exp(k), 4)
    k = np.log(strikes / forward)
    clean = np.sqrt(_svi_variance(k, *svi[1:]) / svi.T)
    errors = [rng.gauss(0, noise) for _ in range(count)]
    vols = np.round(np.maximum(clean + errors, 1e-6), 6)
    if difficulty == "hard" and rng.random() < 0.5:
        vols = _outlier_quotes(rng, k, vols, noise, svi)
    return {
        "F": forward,
        "T": svi.T,
        "strikes": strikes.tolist(),
        "implied_vols": vols.tolist(),
        "domain": list(SVI_DOMAIN),
    }


def _b_key(p: TaskBParams) -> tuple[tuple[str, int], tuple[float, ...]]:
    spot, maturity, dividends = p["S0"], p["T"], p["dividends"]
    times = sorted(d["t"] / maturity for d in dividends)
    amounts = sorted(d["amount"] / spot for d in dividends)
    return (p["option_type"], len(dividends)), (p["K"] / spot, maturity, p["r"], p["sigma"], *times, *amounts)


def _a_key(record: Record, svi: _SVISlice | None) -> tuple[float, ...]:
    # Raw SVI parameters are latent; replay the seed instead of storing them with the quotes.
    if svi is None:
        svi = _sample_svi(random.Random(record["seed"]))
    values = (record["params"]["T"], svi.rho, svi.m, svi.sigma, svi.b)
    bounds = (SVI_MATURITY, *SVI_RANGES)
    return tuple((v - lo) / (hi - lo) for v, (lo, hi) in zip(values, bounds, strict=True))


def _a_quote_key(p: TaskAParams) -> tuple:
    return p["F"], p["T"], tuple(p["strikes"]), tuple(p["implied_vols"]), tuple(p["domain"])


class _HeldOutIndex:
    def __init__(self, records: Sequence[Record]):
        self._a_exact: dict[tuple, str] = {}
        self._a: list[tuple[tuple[float, ...], str]] = []
        self._b: dict[tuple[str, int], list[tuple[tuple[float, ...], str]]] = defaultdict(list)
        for row in records:
            if row["task"] == "task_a":
                self._a_exact[_a_quote_key(row["params"])] = row["id"]
                self._a.append((_a_key(row, None), row["id"]))
            else:
                group, coords = _b_key(row["params"])
                self._b[group].append((coords, row["id"]))

    def find(self, row: Record, svi: _SVISlice | None = None) -> str | None:
        if row["task"] == "task_a":
            if (exact := self._a_exact.get(_a_quote_key(row["params"]))) is not None:
                return exact
            if not self._a:
                return None
            coords, candidates = _a_key(row, svi), self._a
        else:
            group, coords = _b_key(row["params"])
            candidates = self._b.get(group, ())
        return next(
            (
                row_id
                for other, row_id in candidates
                if all(abs(a - b) < MAX_NEAR_DISTANCE for a, b in zip(coords, other, strict=True))
            ),
            None,
        )


def find_near_duplicates(records: Sequence[Record], held_out: Sequence[Record]) -> list[tuple[str, str]]:
    """Return (candidate ID, matching held-out ID) for each exact or near match."""
    index = _HeldOutIndex(held_out)
    return [(row["id"], match) for row in records if (match := index.find(row)) is not None]


def build_records(
    task: Task,
    split: Split,
    n: int,
    difficulty: str,
    first_seed: int,
    *,
    held_out: Sequence[Record] = (),
) -> list[Record]:
    """Generate parameter-only records; training requires its held-out rows and skips rejected seeds."""
    if (task, split) not in SEED_RANGES:
        raise ValueError(f"No seed range for {task} split {split}")
    lo, hi = SEED_RANGES[(task, split)]
    if not lo <= first_seed <= hi or n < 0 or first_seed + n - 1 > hi:
        raise ValueError(f"Cannot draw {n} records from seed {first_seed} in [{lo}, {hi}]")
    if difficulty not in (*DIFFICULTIES, "mixed"):
        raise ValueError(f"Invalid difficulty: {difficulty}")
    if split == "train" and n and not any(r["task"] == task for r in held_out):
        raise ValueError(f"Training requires held-out records for {task}")
    if any(r["split"] != "heldout" for r in held_out):
        raise ValueError("held_out must contain only held-out records")
    index = _HeldOutIndex(held_out) if split == "train" else None
    records = []
    seed = first_seed
    while len(records) < n and seed <= hi:
        tier = DIFFICULTIES[(seed - lo) % len(DIFFICULTIES)] if difficulty == "mixed" else difficulty
        rng = random.Random(seed)
        svi = _sample_svi(rng) if task == "task_a" else None
        params = _sample_task_a(rng, tier, svi) if svi is not None else _sample_task_b(rng, tier)
        row = Record(id=f"{task}_{seed:06d}", task=task, split=split, seed=seed, difficulty=tier, params=params)
        if index is None or index.find(row, svi) is None:
            records.append(row)
        seed += 1
    if len(records) != n:
        raise ValueError(f"Exhausted {task} {split} seed range: accepted {len(records)} of {n} records")
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=get_args(Task), required=True)
    parser.add_argument("--split", choices=get_args(Split), required=True)
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--difficulty", choices=(*DIFFICULTIES, "mixed"), default="mixed")
    parser.add_argument("--first-seed", type=int)
    parser.add_argument("--held-out", type=Path, help="Held-out record JSONL, required when generating training rows")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if (args.task, args.split) not in SEED_RANGES:
        parser.error(f"No seed range for {args.task} split {args.split}")
    first_seed = args.first_seed if args.first_seed is not None else SEED_RANGES[(args.task, args.split)][0]
    held_out = []
    if args.held_out is not None:
        with args.held_out.open(encoding="utf-8") as lines:
            held_out = [json.loads(line) for line in lines]
    try:
        rows = build_records(args.task, args.split, args.n, args.difficulty, first_seed, held_out=held_out)
    except ValueError as exc:
        parser.error(str(exc))
    with args.out.open("w", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
