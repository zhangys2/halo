"""Validate the Task B reference against the committed QuantLib oracle."""

import csv
import json
from pathlib import Path

from quant.reference_task_b import _solve_grid, solve_task_b

FIXTURES = Path(__file__).parents[1] / "fixtures"
_GRID_CAP_PREVIOUS = (6400, 3200)
_GRID_CAP = (12800, 6400)


def test_reference_matches_quantlib_and_reports_a_tight_error_bound():
    records = {
        record["id"]: record["params"]
        for record in map(json.loads, (FIXTURES / "task_b_params.jsonl").read_text().splitlines())
    }
    with (FIXTURES / "task_b_quantlib.csv").open(newline="") as stream:
        oracle_rows = list(csv.DictReader(stream))

    assert len(records) == 30
    assert {row["id"] for row in oracle_rows} == set(records)
    within_bound = 0
    for row in oracle_rows:
        params = records[row["id"]]
        oracle_price = float(row["price"])
        oracle_delta = float(row["delta"])
        result = solve_task_b(params)
        base_tolerance = 5e-4 * params["S0"] / 100.0

        assert abs(result["price"] - oracle_price) <= base_tolerance, row["id"]
        assert abs(result["delta"] - oracle_delta) <= 1e-3, row["id"]
        if 3.0 * result["price_err"] > 0.5 * base_tolerance:
            previous = _solve_grid(params, *_GRID_CAP_PREVIOUS)[0]
            final = _solve_grid(params, *_GRID_CAP)[0]
            if result["richardson_applied"]:
                assert result["price"] == final + (final - previous) / 3.0
                assert result["price_err"] == max(abs(final - previous) / 3.0, 1e-7)
            else:
                assert result["price"] == final
                assert result["price_err"] == max(abs(final - previous), 1e-9)
        else:
            assert result["price_err"] <= 0.5 * base_tolerance / 3.0
            within_bound += 1
    assert within_bound / len(oracle_rows) >= 0.95
