"""Record generation, prompt fidelity, and train/held-out separation."""

import json
import math
import random
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from quant import gen
from quant.gen import _sample_svi, build_records, find_near_duplicates
from quant.prompts import render_prompt
from quant.schema import SEED_RANGES

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"


@pytest.mark.parametrize(("difficulty", "lo", "hi"), [("easy", 1, 1), ("medium", 2, 2), ("hard", 3, 6)])
def test_task_b_rounded_parameters_and_dates(difficulty, lo, hi):
    records = build_records("task_b", "draft", 100, difficulty, 1000)
    assert {row["params"]["option_type"] for row in records} == {"call", "put"}
    assert {len(row["params"]["dividends"]) for row in records} == set(range(lo, hi + 1))
    for row in records:
        p = row["params"]
        times = [d["t"] for d in p["dividends"]]
        assert 25 <= p["S0"] <= 250 and round(p["S0"], 2) == p["S0"]
        assert 0.75 - 1e-12 <= p["K"] / p["S0"] <= 1.30 + 1e-12
        assert 0.25 <= p["T"] <= 2.5 and round(p["T"], 4) == p["T"]
        assert 0.01 <= p["r"] <= 0.08 and 0.12 <= p["sigma"] <= 0.55
        assert all(round(t, 4) == t for t in times)
        assert min(times[0], round(p["T"] - times[-1], 4)) >= 0.04
        assert all(round(b - a, 4) >= 0.08 for a, b in zip(times, times[1:], strict=False))
        assert all(0.005 - 1e-12 <= d["amount"] / p["S0"] <= 0.05 + 1e-12 for d in p["dividends"])
        assert math.fsum(d["amount"] for d in p["dividends"]) <= 0.15 * p["S0"] + 1e-12
        if difficulty == "hard":
            assert min(times[0], round(p["T"] - times[-1], 4)) <= 0.10


@pytest.mark.parametrize(("difficulty", "lo", "hi"), [("easy", 19, 25), ("medium", 14, 18), ("hard", 9, 13)])
def test_task_a_quotes_come_from_a_feasible_noisy_slice(difficulty, lo, hi):
    domain = np.linspace(-1.5, 1.5, 2001)
    for row in build_records("task_a", "heldout", 20, difficulty, 20000):
        p = row["params"]
        svi = _sample_svi(random.Random(row["seed"]))
        assert 50 <= p["F"] <= 500
        assert p["T"] == svi.T == round(p["T"], 4) and 0.10 <= p["T"] <= 2.0
        assert p["domain"] == [-1.5, 1.5]
        assert -0.85 <= svi.rho <= 0.30 and -0.25 <= svi.m <= 0.25
        assert 0.05 <= svi.sigma <= 0.45 and 0.02 <= svi.b <= 0.50
        assert svi.b * (1 + abs(svi.rho)) <= 1.9
        assert svi.a + svi.b * svi.sigma * math.sqrt(1 - svi.rho**2) > 0
        x = domain - svi.m
        root = np.hypot(x, svi.sigma)
        w = svi.a + svi.b * (svi.rho * x + root)
        first = svi.b * (svi.rho + x / root)
        second = svi.b * svi.sigma**2 / root**3
        assert w.min() > 0
        assert ((1 - domain * first / (2 * w)) ** 2 - first**2 / 4 * (1 / w + 0.25) + second / 2).min() >= 0.01
        atm = math.sqrt((svi.a + svi.b * (-svi.rho * svi.m + math.hypot(svi.m, svi.sigma))) / p["T"])
        assert 0.12 <= atm <= 0.60
        strikes, vols = np.asarray(p["strikes"]), np.asarray(p["implied_vols"])
        k = np.log(strikes / p["F"])
        assert lo <= len(k) == len(vols) <= hi
        assert np.all(np.diff(k) > 0) and -0.6 <= k[0] < 0 < k[-1] <= 0.5
        assert np.all(vols > 0)
        x_quote = k - svi.m
        clean = np.sqrt((svi.a + svi.b * (svi.rho * x_quote + np.hypot(x_quote, svi.sigma))) / p["T"])
        assert not np.array_equal(vols, np.round(clean, 6))
        if difficulty == "hard":
            short_wing = k[k > 0] if k[-1] < -k[0] else k[k < 0]
            assert len(short_wing) <= 2


def test_hard_svi_adds_occasional_mild_outliers(monkeypatch):
    records = build_records("task_a", "heldout", 200, "hard", 20000)
    monkeypatch.setattr(gen, "_outlier_quotes", lambda rng, k, vols, noise, svi: vols)
    clean = build_records("task_a", "heldout", 200, "hard", 20000)
    changed = 0
    for row, baseline in zip(records, clean, strict=True):
        p = row["params"]
        vols = np.asarray(p["implied_vols"])
        base_vols = np.asarray(baseline["params"]["implied_vols"])
        delta = np.abs(vols - base_vols)
        if np.any(delta):
            changed += 1
            assert 1 <= np.count_nonzero(delta) <= 2
            assert np.max(delta) <= 0.037501
            k = np.log(np.asarray(p["strikes"]) / p["F"])
            svi = _sample_svi(random.Random(row["seed"]))
            assert gen._fit_butterfly(k, vols, svi) < 0 <= gen._fit_butterfly(k, base_vols, svi)
    assert 0 < changed < len(records)


@pytest.mark.parametrize("task", ["task_a", "task_b"])
def test_generated_splits_have_no_overlap(task):
    heldout_start = SEED_RANGES[(task, "heldout")][0]
    train_start, train_end = SEED_RANGES[(task, "train")]
    heldout = build_records(task, "heldout", 140, "mixed", heldout_start)
    train = build_records(task, "train", 2000, "mixed", train_start, held_out=heldout)
    assert len({r["id"] for r in [*train, *heldout]}) == 2140
    assert len({r["seed"] for r in train}) == 2000
    assert all(train_start <= r["seed"] <= train_end and "reference" not in r for r in train)
    assert find_near_duplicates(train, heldout) == []


def test_task_b_scaled_near_duplicate_is_rejected_and_resampled():
    (original,) = build_records("task_b", "heldout", 1, "easy", 10000)
    seed = SEED_RANGES[("task_b", "train")][0]
    (clean,) = build_records("task_b", "train", 1, "easy", seed, held_out=[original])
    p = clean["params"]
    scaled = p | {
        "S0": p["S0"] / 2,
        "K": p["K"] / 2,
        "dividends": [{**d, "amount": d["amount"] / 2} for d in p["dividends"]],
    }
    heldout = original | {"params": scaled}
    assert find_near_duplicates([clean], [heldout]) == [(clean["id"], heldout["id"])]
    assert not find_near_duplicates([clean], [heldout | {"params": scaled | {"T": p["T"] + 0.03}}])
    opposite = "put" if p["option_type"] == "call" else "call"
    assert not find_near_duplicates([clean], [heldout | {"params": scaled | {"option_type": opposite}}])
    replacements = build_records("task_b", "train", 2, "easy", seed, held_out=[heldout])
    assert len(replacements) == 2 and replacements[0]["seed"] > clean["seed"]
    assert find_near_duplicates(replacements, [heldout]) == []


def test_task_a_gate_uses_latent_smile_and_checks_exact_quotes():
    (row,) = build_records("task_a", "heldout", 1, "hard", 20000)
    p = row["params"]
    nearby = row | {
        "id": "nearby",
        "params": p | {"T": p["T"] + 0.01, "implied_vols": [v + 0.01 for v in p["implied_vols"]]},
    }
    distant = nearby | {"params": nearby["params"] | {"T": p["T"] + 0.05}}
    exact = row | {"id": "exact", "seed": 200000}
    assert find_near_duplicates([nearby, distant, exact], [row]) == [("nearby", row["id"]), ("exact", row["id"])]


def test_gen_rejects_invalid_split_ranges_and_training_without_heldout():
    with pytest.raises(ValueError, match="split"):
        build_records("task_a", "draft", 1, "easy", 1000)
    with pytest.raises(ValueError, match="seed"):
        build_records("task_b", "draft", 2, "easy", 1999)
    with pytest.raises(ValueError, match="held.out"):
        build_records("task_b", "train", 1, "easy", 100000)


def test_task_b_fixture_prompt_bytes_and_task_a_numbers_are_preserved():
    records = (FIXTURES / "task_b_params.jsonl").read_text(encoding="utf-8").splitlines()
    prompts = (FIXTURES / "task_b_prompts.jsonl").read_text(encoding="utf-8").splitlines()
    for record, prompt in zip(records, prompts, strict=True):
        assert render_prompt(json.loads(record)) == json.loads(prompt)["prompt"]

    (row,) = build_records("task_a", "heldout", 1, "hard", 20000)
    p = row["params"]
    prompt = render_prompt(json.loads(json.dumps(row)))
    assert f"Forward F = {p['F']}, maturity T = {p['T']} years" in prompt
    strikes, vols = re.findall(r"^(?:Strikes K|Implied vols sigma_imp): (.+)$", prompt, re.MULTILINE)
    assert json.loads(strikes) == p["strikes"]
    assert json.loads(vols) == p["implied_vols"]
    assert str(p["domain"]) in prompt
    assert render_prompt(row | {"reference": {"a": -99999}}) == prompt
    for contract in ("w_mkt(k_j) = T * sigma_imp_j**2", "Durrleman", "b * (1 + abs(rho)) <= 2", "```python", '"rho"'):
        assert contract in prompt


def test_draft_cli_writes_reproducible_parameter_only_jsonl(tmp_path):
    output = tmp_path / "draft.jsonl"
    command = [sys.executable, "-m", "quant.gen", "--task", "task_b", "--split", "draft", "--n", "100", "--out"]
    for path in (output, tmp_path / "second.jsonl"):
        subprocess.run([*command, str(path)], check=True, capture_output=True)
    assert output.read_bytes() == (tmp_path / "second.jsonl").read_bytes()
    rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 100
    assert [r["seed"] for r in rows] == list(range(1000, 1100))
    assert all(r["split"] == "draft" and "reference" not in r for r in rows)
