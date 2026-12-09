import json
import math
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import ndtr

from quant.reference_task_b import (
    _grid,
    _segment_steps,
    _solve_grid,
    _terminal_payoff,
    solve_task_b,
)

FIXTURES = Path(__file__).parents[1] / "fixtures"


def _black_scholes(option_type, spot, strike, maturity, rate, sigma):
    if spot == 0:
        return strike * math.exp(-rate * maturity) if option_type == "put" else 0.0
    root_t = math.sqrt(maturity)
    d1 = (math.log(spot / strike) + (rate + 0.5 * sigma**2) * maturity) / (sigma * root_t)
    d2 = d1 - sigma * root_t
    if option_type == "call":
        return spot * ndtr(d1) - strike * math.exp(-rate * maturity) * ndtr(d2)
    return strike * math.exp(-rate * maturity) * ndtr(-d2) - spot * ndtr(-d1)


def _crr_put(spot, strike, maturity, rate, sigma, steps):
    dt = maturity / steps
    up = math.exp(sigma * math.sqrt(dt))
    down = 1.0 / up
    probability = (math.exp(rate * dt) - down) / (up - down)
    prices = spot * down ** np.arange(steps, -1, -1) * up ** np.arange(steps + 1)
    values = np.maximum(strike - prices, 0.0)
    discount = math.exp(-rate * dt)
    for step in range(steps - 1, -1, -1):
        values = discount * (probability * values[1 : step + 2] + (1.0 - probability) * values[: step + 1])
        prices = spot * down ** np.arange(step, -1, -1) * up ** np.arange(step + 1)
        values = np.maximum(values, strike - prices)
    return float(values[0])


def _interpolated_binomial_price(params, steps, mesh_points=6001):
    """Price on a fixed spot mesh with binomial transitions and cubic remapping."""
    option_type = params["option_type"]
    spot0, strike = params["S0"], params["K"]
    maturity, rate, sigma = params["T"], params["r"], params["sigma"]
    dividends = params["dividends"]
    dates = [0.0, *(dividend["t"] for dividend in dividends), maturity]
    durations = np.diff(dates)
    quotas = (steps - 2 * len(durations)) * durations / maturity
    counts = np.floor(quotas).astype(int) + 2
    extras = steps - int(counts.sum())
    if extras:
        counts[np.argsort(quotas - np.floor(quotas))[-extras:]] += 1

    total_dividends = sum(dividend["amount"] for dividend in dividends)
    s_max = max(spot0, strike) * math.exp(5.0 * sigma * math.sqrt(maturity))
    s_max = max(4.0 * max(spot0, strike), s_max + 2.0 * total_dividends)
    coordinate = np.linspace(0.0, 1.0, mesh_points)
    spot = s_max * coordinate**3
    value = np.maximum(spot - strike, 0.0) if option_type == "call" else np.maximum(strike - spot, 0.0)
    event_amount = {dividend["t"]: dividend["amount"] for dividend in dividends}

    def boundary(time):
        if option_type == "put":
            return strike, 0.0
        remaining = sum(
            dividend["amount"] * math.exp(-rate * (dividend["t"] - time))
            for dividend in dividends if dividend["t"] > time
        )
        upper = max(s_max - strike, s_max - remaining - strike * math.exp(-rate * (maturity - time)))
        return 0.0, upper

    for start, end, count in reversed(tuple(zip(dates[:-1], dates[1:], counts))):
        dt = (end - start) / count
        for index in range(count):
            earlier = end - (index + 1) * dt
            up = math.exp(sigma * math.sqrt(dt))
            down = 1.0 / up
            probability = (math.exp(rate * dt) - down) / (up - down)
            spline = CubicSpline(spot, value, bc_type="natural")
            up_value = spline(np.clip(spot * up, spot[0], spot[-1]))
            down_value = spline(np.clip(spot * down, spot[0], spot[-1]))
            value = math.exp(-rate * dt) * (probability * up_value + (1.0 - probability) * down_value)
            payoff = np.maximum(spot - strike, 0.0) if option_type == "call" else np.maximum(strike - spot, 0.0)
            value = np.maximum(value, payoff)
            value[0], value[-1] = boundary(earlier)
        if start in event_amount:
            spline = CubicSpline(spot, value, bc_type="natural")
            value = spline(np.maximum(spot - event_amount[start], 0.0))
            payoff = np.maximum(spot - strike, 0.0) if option_type == "call" else np.maximum(strike - spot, 0.0)
            value = np.maximum(value, payoff)
            value[0], value[-1] = boundary(start)

    return float(CubicSpline(spot, value, bc_type="natural")(spot0))


def test_no_dividend_call_matches_black_scholes_and_put_matches_crr():
    common = {"S0": 100.0, "K": 100.0, "T": 1.0, "r": 0.05, "sigma": 0.2, "dividends": []}
    call = solve_task_b({**common, "option_type": "call"})
    put = solve_task_b({**common, "option_type": "put"})
    assert abs(call["price"] - _black_scholes("call", 100.0, 100.0, 1.0, 0.05, 0.2)) < 1e-5
    assert abs(put["price"] - _crr_put(100.0, 100.0, 1.0, 0.05, 0.2, 4000)) < 5e-4


def test_european_spot_drop_matches_gauss_hermite():
    params = {
        "option_type": "call", "S0": 100.0, "K": 105.0, "T": 1.0,
        "r": 0.04, "sigma": 0.25, "dividends": [{"t": 0.4, "amount": 4.0}],
    }
    actual, _, _ = _solve_grid(params, 2400, 1200, american=False)
    nodes, weights = np.polynomial.hermite.hermgauss(100)
    t = params["dividends"][0]["t"]
    samples = params["S0"] * np.exp(
        (params["r"] - 0.5 * params["sigma"] ** 2) * t + params["sigma"] * math.sqrt(2.0 * t) * nodes
    )
    after_dividend = np.maximum(samples - params["dividends"][0]["amount"], 0.0)
    continuation = np.array([
        _black_scholes("call", value, params["K"], params["T"] - t, params["r"], params["sigma"])
        for value in after_dividend
    ])
    quadrature = math.exp(-params["r"] * t) * float(weights @ continuation) / math.sqrt(math.pi)
    assert abs(actual - quadrature) < 1e-4


def test_spline_delta_agrees_with_bump_and_fixture_orders_are_reported():
    records = [json.loads(line) for line in (FIXTURES / "task_b_params.jsonl").read_text().splitlines()]
    assert len(records) == 30
    results = [solve_task_b(record["params"]) for record in records]
    for result in results:
        assert math.isfinite(result["obs_order"])
        assert math.isfinite(result["price_err"])
        assert abs(result["delta"] - result["delta_bump"]) < 0.02
        assert result["method"] == "cn_rannacher_howard_cubic"


def test_grid_refines_around_spot_strike_and_put_boundary():
    params = {"option_type": "put", "S0": 100.0, "K": 130.0, "T": 2.0, "r": 0.05, "sigma": 0.5, "dividends": []}
    grid = _grid(params, 200)
    differences = np.diff(grid)
    midpoints = 0.5 * (grid[:-1] + grid[1:])
    uniform_spacing = grid[-1] / 200
    boundary = params["K"] * 2 * params["r"] / (2 * params["r"] + params["sigma"] ** 2)
    for anchor in (params["S0"], params["K"], boundary):
        assert differences[np.abs(midpoints - anchor) < 10.0].max() < uniform_spacing * 0.5


def test_terminal_payoff_uses_cell_averages_at_the_kink():
    grid = np.array([0.0, 60.0, 90.0, 110.0, 150.0])
    call = _terminal_payoff("call", grid, 100.0)
    put = _terminal_payoff("put", grid, 100.0)
    assert call[3] == 15.0
    assert put[2] == 12.5
    assert call[-1] == 50.0
    assert put[0] == 100.0


def test_six_dividends_at_low_volatility_are_stable():
    params = {
        "option_type": "put", "S0": 100.0, "K": 110.0, "T": 2.0,
        "r": 0.04, "sigma": 0.12,
        "dividends": [{"t": t, "amount": 1.0} for t in (0.1, 0.35, 0.65, 0.95, 1.3, 1.7)],
    }
    result = solve_task_b(params)
    assert all(math.isfinite(result[key]) for key in ("price", "delta", "price_err", "delta_err", "obs_order"))
    assert result["price"] >= max(params["K"] - params["S0"], 0.0)


def test_delta_near_american_put_exercise_boundary_is_finite():
    params = {
        "option_type": "put", "S0": 80.0, "K": 100.0, "T": 1.0,
        "r": 0.05, "sigma": 0.2, "dividends": [],
    }
    result = solve_task_b(params)
    assert math.isfinite(result["delta"])
    assert -1.01 <= result["delta"] <= 0.0
    assert abs(result["delta"] - result["delta_bump"]) < 0.02


def test_fixture_extrapolation_follows_observed_order():
    records = [json.loads(line) for line in (FIXTURES / "task_b_params.jsonl").read_text().splitlines()]
    for record in records:
        params = record["params"]
        result = solve_task_b(params)
        coarse, medium, fine = [_solve_grid(params, m, n)[0] for m, n in ((200, 100), (400, 200), (800, 400))]
        difference = abs(fine - medium)
        if difference < 1e-10:
            assert not result["richardson_applied"]
            assert result["price_err"] >= 1e-9
        else:
            order = math.log2(abs(medium - coarse) / difference) if medium != coarse else 0.0
            assert result["richardson_applied"] == (1.7 <= order <= 2.3)
            if result["richardson_applied"]:
                assert result["price_err"] >= 1e-7
            else:
                assert result["price_err"] >= 1e-9


def test_segment_steps_preserve_total_count_for_rounded_event_times():
    dates = [0.0, 0.1234, 0.2678, 0.7012, 1.0]
    counts = _segment_steps(dates, 100)
    assert counts.sum() == 100
    assert len(counts) == len(dates) - 1
    assert np.all(counts >= 2)
    assert np.array_equal(_segment_steps(dates, 200), counts * 2)
    assert np.array_equal(_segment_steps(dates, 400), counts * 4)
    assert np.array_equal(_segment_steps(dates, 800), counts * 8)


def test_vellekoop_nieuwenhuis_tree_matches_all_fixture_records():
    records = [json.loads(line) for line in (FIXTURES / "task_b_params.jsonl").read_text().splitlines()]
    for record in records:
        params = record["params"]
        tree_price = _interpolated_binomial_price(params, 1000)
        reference = solve_task_b(params)["price"]
        assert abs(tree_price - reference) < 5e-3 * params["S0"] / 100.0, record["id"]


def test_adaptive_refinement_tightens_large_fixture_error_bounds():
    records = [json.loads(line) for line in (FIXTURES / "task_b_params.jsonl").read_text().splitlines()]
    selected = {"task_b_fixture_005", "task_b_fixture_013", "task_b_fixture_023", "task_b_fixture_029"}
    cap_previous = cap_final = None
    for record in records:
        if record["id"] not in selected:
            continue
        params = record["params"]
        result = solve_task_b(params)
        base_tolerance = 5e-4 * params["S0"] / 100.0
        if 3.0 * result["price_err"] <= 0.5 * base_tolerance:
            continue
        cap_previous = _solve_grid(params, 1600, 800)[0]
        cap_final = _solve_grid(params, 3200, 1600)[0]
        if result["richardson_applied"]:
            assert result["price"] == cap_final + (cap_final - cap_previous) / 3.0
            assert result["price_err"] == max(abs(cap_final - cap_previous) / 3.0, 1e-7)
        else:
            assert result["price"] == cap_final
            assert result["price_err"] == max(abs(cap_final - cap_previous), 1e-9)


def test_exact_convergence_uses_nonzero_spec_error_floor():
    records = [json.loads(line) for line in (FIXTURES / "task_b_params.jsonl").read_text().splitlines()]
    selected = {"task_b_fixture_017", "task_b_fixture_028"}
    for record in records:
        if record["id"] in selected:
            result = solve_task_b(record["params"])
            assert result["price_err"] >= 1e-9
            assert not result["richardson_applied"]


def test_reported_puts_with_dividends_solve_without_policy_cycles():
    cases = [
        {
            "option_type": "put", "S0": 200.27, "K": 162.22, "T": 0.7013,
            "r": 0.0349, "sigma": 0.1312,
            "dividends": [{"t": 0.3838, "amount": 3.46}],
        },
        {
            "option_type": "put", "S0": 219.59, "K": 188.85, "T": 0.3555,
            "r": 0.0633, "sigma": 0.1665,
            "dividends": [{"t": 0.2039, "amount": 4.28}, {"t": 0.2916, "amount": 10.18}],
        },
    ]
    for params in cases:
        result = solve_task_b(params)
        assert all(math.isfinite(result[key]) for key in ("price", "delta", "price_err", "delta_err"))
