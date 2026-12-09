"""Finite-difference reference solver for American options with cash dividends."""

from __future__ import annotations

import math

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.linalg import solve_banded

from quant.schema import TaskBParams, TaskBReference

_GRID_LEVELS = ((200, 100), (400, 200), (800, 400), (1600, 800), (3200, 1600), (6400, 3200), (12800, 6400))


def _payoff(option_type: str, spot: np.ndarray, strike: float) -> np.ndarray:
    if option_type == "call":
        return np.maximum(spot - strike, 0.0)
    return np.maximum(strike - spot, 0.0)


def _terminal_payoff(option_type: str, spot: np.ndarray, strike: float) -> np.ndarray:
    edges = np.empty(len(spot) + 1)
    edges[0], edges[-1] = spot[0], spot[-1]
    edges[1:-1] = 0.5 * (spot[:-1] + spot[1:])
    widths = np.diff(edges)
    lower, upper = edges[:-1], edges[1:]
    if option_type == "call":
        span = np.maximum(upper - np.maximum(lower, strike), 0.0)
        average = (span * (np.maximum(lower, strike) - strike) + 0.5 * span**2) / widths
    else:
        span = np.maximum(np.minimum(upper, strike) - lower, 0.0)
        average = span * (strike - lower - 0.5 * span) / widths
    average[0] = _payoff(option_type, spot[:1], strike)[0]
    average[-1] = _payoff(option_type, spot[-1:], strike)[0]
    return average


def _grid(params: TaskBParams, intervals: int) -> np.ndarray:
    s0, strike, maturity = params["S0"], params["K"], params["T"]
    total_dividends = sum(dividend["amount"] for dividend in params["dividends"])
    s_max = max(s0, strike) * math.exp(5.0 * params["sigma"] * math.sqrt(maturity))
    s_max = max(4.0 * max(s0, strike), s_max + 2.0 * total_dividends)

    scale = max(s0, strike)
    width = 0.10 * scale
    peak = 0.01 * s_max / (math.sqrt(2.0 * math.pi) * width)
    anchors = [s0, strike]
    if params["option_type"] == "put" and params["r"] > 0:
        boundary = strike * 2.0 * params["r"] / (2.0 * params["r"] + params["sigma"] ** 2)
        anchors.extend(boundary + fraction * (strike - boundary) for fraction in (0.0, 0.25, 0.5, 0.75))
    samples = np.linspace(0.0, s_max, max(8193, intervals * 32 + 1))
    density = np.ones_like(samples)
    for anchor in anchors:
        density += peak * np.exp(-0.5 * ((samples - anchor) / width) ** 2)
    cumulative = np.empty_like(samples)
    cumulative[0] = 0.0
    cumulative[1:] = np.cumsum(0.5 * (density[:-1] + density[1:]) * np.diff(samples))
    targets = np.linspace(0.0, cumulative[-1], intervals + 1)
    return np.interp(targets, cumulative, samples)


def _boundary(params: TaskBParams, time: float, s_max: float) -> tuple[float, float]:
    if params["option_type"] == "put":
        return params["K"], 0.0
    remaining = sum(
        dividend["amount"] * math.exp(-params["r"] * (dividend["t"] - time))
        for dividend in params["dividends"]
        if dividend["t"] > time
    )
    european = s_max - remaining - params["K"] * math.exp(-params["r"] * (params["T"] - time))
    return 0.0, max(s_max - params["K"], european)


def _segment_steps(dates: list[float], total_steps: int) -> np.ndarray:
    if total_steps in (200, 400, 800):
        return _segment_steps(dates, 100) * (total_steps // 100)
    durations = np.diff(dates)
    minimum = 2 * len(durations)
    if total_steps < minimum:
        raise ValueError("time-step budget must allow two steps per dividend interval")
    quotas = (total_steps - minimum) * durations / durations.sum()
    allocated = np.floor(quotas).astype(int)
    remainder = total_steps - minimum - int(allocated.sum())
    if remainder:
        allocated[np.argsort(quotas - allocated)[-remainder:]] += 1
    return allocated + 2


def _banded_residual(ab: np.ndarray, value: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    residual = ab[1] * value - rhs
    residual[:-1] += ab[0, 1:] * value[1:]
    residual[1:] += ab[2, :-1] * value[:-1]
    return residual


def _complementarity_violation(value: np.ndarray, payoff: np.ndarray, residual: np.ndarray) -> float:
    gap = value - payoff
    return max(
        float(np.max(np.maximum(-gap, 0.0))),
        float(np.max(np.maximum(-residual, 0.0))),
        float(np.max(np.abs(np.minimum(gap, residual)))),
    )


def _projected_sor(
    ab: np.ndarray,
    rhs: np.ndarray,
    payoff: np.ndarray,
    value: np.ndarray,
    tolerance: float,
) -> np.ndarray:
    diagonal = ab[1]
    omega = 1.2
    for _ in range(50000):
        for index in range(len(value)):
            residual = rhs[index] - diagonal[index] * value[index]
            if index:
                residual -= ab[2, index - 1] * value[index - 1]
            if index + 1 < len(value):
                residual -= ab[0, index + 1] * value[index + 1]
            value[index] = max(payoff[index], value[index] + omega * residual / diagonal[index])
        residual = _banded_residual(ab, value, rhs)
        if _complementarity_violation(value, payoff, residual) <= tolerance:
            break
    return value


def _step(
    value: np.ndarray,
    spot: np.ndarray,
    params: TaskBParams,
    dt: float,
    earlier_time: float,
    theta: float,
    american: bool,
) -> np.ndarray:
    interior = spot[1:-1]
    left_spacing = interior - spot[:-2]
    right_spacing = spot[2:] - interior
    d1_lower = -right_spacing / (left_spacing * (left_spacing + right_spacing))
    d1_diagonal = (right_spacing - left_spacing) / (left_spacing * right_spacing)
    d1_upper = left_spacing / (right_spacing * (left_spacing + right_spacing))
    d2_lower = 2.0 / (left_spacing * (left_spacing + right_spacing))
    d2_diagonal = -2.0 / (left_spacing * right_spacing)
    d2_upper = 2.0 / (right_spacing * (left_spacing + right_spacing))
    diffusion = 0.5 * (params["sigma"] * interior) ** 2
    drift = params["r"] * interior
    lower = diffusion * d2_lower + drift * d1_lower
    diagonal = diffusion * d2_diagonal + drift * d1_diagonal - params["r"]
    upper = diffusion * d2_upper + drift * d1_upper

    old_lower, old_upper = _boundary(params, earlier_time + dt, spot[-1])
    new_lower, new_upper = _boundary(params, earlier_time, spot[-1])
    rhs = (1.0 + (1.0 - theta) * dt * diagonal) * value[1:-1]
    rhs[1:] += (1.0 - theta) * dt * lower[1:] * value[1:-2]
    rhs[:-1] += (1.0 - theta) * dt * upper[:-1] * value[2:-1]
    rhs[0] += (1.0 - theta) * dt * lower[0] * old_lower + theta * dt * lower[0] * new_lower
    rhs[-1] += (1.0 - theta) * dt * upper[-1] * old_upper + theta * dt * upper[-1] * new_upper

    ab = np.zeros((3, len(interior)))
    ab[0, 1:] = -theta * dt * upper[:-1]
    ab[1] = 1.0 - theta * dt * diagonal
    ab[2, :-1] = -theta * dt * lower[1:]
    solution = solve_banded((1, 1), ab, rhs, check_finite=False)
    if american:
        payoff = _payoff(params["option_type"], interior, params["K"])
        tolerance = 1e-12 * max(1.0, float(np.max(np.abs(rhs))), float(np.max(np.abs(payoff))))
        for _ in range(100):
            residual = _banded_residual(ab, solution, rhs)
            active = solution - payoff < residual - tolerance
            policy = ab.copy()
            policy[0, 1:] *= ~active[:-1]
            policy[2, :-1] *= ~active[1:]
            policy[1, active] = 1.0
            policy_rhs = rhs.copy()
            policy_rhs[active] = payoff[active]
            updated = solve_banded((1, 1), policy, policy_rhs, check_finite=False)
            residual = _banded_residual(ab, updated, rhs)
            if _complementarity_violation(updated, payoff, residual) <= tolerance:
                solution = updated
                break
            solution = updated
        else:
            solution = _projected_sor(ab, rhs, payoff, solution, tolerance)
        solution = np.maximum(solution, payoff)

    result = np.empty_like(value)
    result[0], result[-1] = new_lower, new_upper
    result[1:-1] = solution
    return result


def _solve_grid(
    params: TaskBParams,
    intervals: int,
    steps: int,
    american: bool = True,
) -> tuple[float, float, CubicSpline]:
    spot = _grid(params, intervals)
    maturity = params["T"]
    value = _terminal_payoff(params["option_type"], spot, params["K"])
    dates = [0.0, *(dividend["t"] for dividend in params["dividends"]), maturity]
    event_by_time = {dividend["t"]: dividend["amount"] for dividend in params["dividends"]}
    counts = _segment_steps(dates, steps)

    for start, end, count in reversed(tuple(zip(dates[:-1], dates[1:], counts))):
        dt = (end - start) / count
        for index in range(count):
            later_time = end - index * dt
            earlier_time = later_time - dt
            if index < 2:
                half = dt / 2.0
                value = _step(value, spot, params, half, later_time - half, 1.0, american)
                value = _step(value, spot, params, half, earlier_time, 1.0, american)
            else:
                value = _step(value, spot, params, dt, earlier_time, 0.5, american)
        if start in event_by_time:
            after = CubicSpline(spot, value, bc_type="natural")
            value = after(np.maximum(spot - event_by_time[start], 0.0))
            if american:
                value = np.maximum(value, _payoff(params["option_type"], spot, params["K"]))

    spline = CubicSpline(spot, value, bc_type="natural")
    return float(spline(params["S0"])), float(spline(params["S0"], 1)), spline


def solve_task_b(params: TaskBParams) -> TaskBReference:
    """Price an American option; adaptive refinement caps at a 12800x6400 grid."""
    if params["T"] <= 0 or params["sigma"] <= 0 or params["S0"] <= 0 or params["K"] <= 0:
        raise ValueError("T, sigma, S0 and K must be positive")
    dividends = params["dividends"]
    if any(not 0 < dividend["t"] < params["T"] or dividend["amount"] <= 0 for dividend in dividends):
        raise ValueError("dividends must have positive amounts at dates strictly inside (0, T)")
    if any(left["t"] >= right["t"] for left, right in zip(dividends, dividends[1:])):
        raise ValueError("dividend dates must be strictly increasing")

    estimates = [_solve_grid(params, *level) for level in _GRID_LEVELS[:3]]
    values = [estimate[0] for estimate in estimates]
    difference = abs(values[2] - values[1])
    observed = math.log2(abs(values[1] - values[0]) / difference) if values[1] != values[0] and difference > 0 else 0.0
    if difference < 1e-10:
        price, price_err, applied, chosen = values[2], 1e-9, False, 2
    elif 1.7 <= observed <= 2.3:
        price = values[2] + (values[2] - values[1]) / 3.0
        price_err = max(difference / 3.0, 1e-7)
        applied, chosen = True, 2
    else:
        estimates.append(_solve_grid(params, *_GRID_LEVELS[3]))
        chosen = 3
        price = estimates[chosen][0]
        price_err = max(abs(price - values[2]), 1e-9)
        applied = False

    error_limit = 0.5 * (5e-4 * params["S0"] / 100.0) / 3.0
    while price_err > error_limit and len(estimates) < len(_GRID_LEVELS):
        previous = estimates[-1][0]
        estimates.append(_solve_grid(params, *_GRID_LEVELS[len(estimates)]))
        chosen = len(estimates) - 1
        current = estimates[chosen][0]
        if applied:
            price = current + (current - previous) / 3.0
            price_err = max(abs(current - previous) / 3.0, 1e-7)
        else:
            price = current
            price_err = max(abs(current - previous), 1e-9)

    delta = estimates[chosen][1]
    delta_err = abs(delta - estimates[chosen - 1][1])
    spline = estimates[chosen][2]
    bump = 1e-3 * params["S0"]
    delta_bump = float((spline(params["S0"] + bump) - spline(params["S0"] - bump)) / (2.0 * bump))
    return {
        "price": price,
        "delta": delta,
        "price_err": price_err,
        "delta_err": delta_err,
        "delta_bump": delta_bump,
        "obs_order": observed,
        "richardson_applied": applied,
        "method": "cn_rannacher_howard_cubic",
    }
