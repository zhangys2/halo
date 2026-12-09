"""Check the committed QuantLib fixture against independent no-dividend prices."""

import csv
import json
import math
from pathlib import Path

import numpy as np

FIXTURES = Path(__file__).parents[1] / "fixtures"


def load_parameters():
    return {
        record["id"]: record["params"]
        for record in (
            json.loads(line)
            for line in (FIXTURES / "task_b_params.jsonl").read_text().splitlines()
        )
    }


def load_oracle_rows():
    with (FIXTURES / "task_b_quantlib.csv").open(newline="") as stream:
        reader = csv.DictReader(stream)
        assert reader.fieldnames == ["id", "price", "delta", "grid"]
        return list(reader)


def normal_cdf(value):
    return 0.5 * (1.0 + math.erf(value / math.sqrt(2.0)))


def black_scholes_call(spot, strike, maturity, rate, volatility):
    root_t = math.sqrt(maturity)
    d1 = (
        math.log(spot / strike) + (rate + 0.5 * volatility**2) * maturity
    ) / (volatility * root_t)
    d2 = d1 - volatility * root_t
    return (
        spot * normal_cdf(d1)
        - strike * math.exp(-rate * maturity) * normal_cdf(d2)
    )


def crr_american_put(spot, strike, maturity, rate, volatility, steps=4000):
    dt = maturity / steps
    up = math.exp(volatility * math.sqrt(dt))
    down = 1.0 / up
    probability = (math.exp(rate * dt) - down) / (up - down)
    discount = math.exp(-rate * dt)
    nodes = np.arange(steps + 1)
    stock = spot * up**nodes * down ** (steps - nodes)
    values = np.maximum(strike - stock, 0.0)
    for step in range(steps - 1, -1, -1):
        values = discount * (
            probability * values[1:] + (1.0 - probability) * values[:-1]
        )
        nodes = np.arange(step + 1)
        stock = spot * up**nodes * down **(step - nodes)
        values = np.maximum(values, strike - stock)
    return float(values[0])


def test_quantlib_csv_schema_and_fixture_ids():
    params = load_parameters()
    rows = load_oracle_rows()

    assert len(params) == 30
    assert len(rows) == 30
    assert [row["id"] for row in rows] == list(params)
    assert all(row["grid"] == "16000x16000" for row in rows)
    for row in rows:
        assert math.isfinite(float(row["price"]))
        assert math.isfinite(float(row["delta"]))


def test_no_dividend_american_call_matches_black_scholes():
    params = load_parameters()
    rows = {row["id"]: row for row in load_oracle_rows()}
    for record_id, p in params.items():
        if p["option_type"] == "call" and not p["dividends"]:
            expected = black_scholes_call(
                p["S0"], p["K"], p["T"], p["r"], p["sigma"]
            )
            assert abs(float(rows[record_id]["price"]) - expected) <= (
                1e-5 * p["S0"] / 100.0
            )


def test_no_dividend_american_put_matches_4000_step_crr():
    params = load_parameters()
    rows = {row["id"]: row for row in load_oracle_rows()}
    for record_id, p in params.items():
        if p["option_type"] == "put" and not p["dividends"]:
            expected = crr_american_put(
                p["S0"], p["K"], p["T"], p["r"], p["sigma"]
            )
            assert abs(float(rows[record_id]["price"]) - expected) <= (
                5e-4 * p["S0"] / 100.0
            )
