"""Arbitrage-free one-slice raw SVI math utilities and multi-start reference solver for Task A.

Implements raw SVI total variance, analytical derivatives, Durrleman's butterfly condition g(k),
Roger Lee wing-slope checks, and constrained multi-start SLSQP + Nelder-Mead calibration using
only numpy, scipy, and the Python standard library.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence

import numpy as np
from scipy.optimize import minimize

from quant.schema import TaskAParams, TaskAReference

DEFAULT_DOMAIN: tuple[float, float] = (-1.5, 1.5)
DENSE_GRID_POINTS = 2001
OPT_GRID_POINTS = 401
LEE_WING_BOUND = 2.0
MIN_W_BOUND = 1e-6
SLSQP_RHO_BOUND = 0.999
SLSQP_SIGMA_MIN = 1e-5
SLSQP_G_SAFETY = 1e-5
ARBITRAGE_TOL = 1e-9
NUM_RANDOM_STARTS = 8


def log_moneyness(strikes: Sequence[float] | np.ndarray, forward: float) -> np.ndarray:
    """Compute log-moneyness k = ln(K / F), validating positive forward and strikes."""
    if not math.isfinite(forward) or forward <= 0.0:
        raise ValueError(f"forward must be finite and > 0, got {forward}")
    arr = np.asarray(strikes, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"strikes must be a non-empty 1-D sequence, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)) or np.any(arr <= 0.0):
        raise ValueError("all strikes must be finite and > 0")
    return np.log(arr / float(forward))


def market_total_variance(implied_vols: Sequence[float] | np.ndarray, maturity: float) -> np.ndarray:
    """Compute market total implied variance w_mkt = T * sigma_imp^2."""
    if not math.isfinite(maturity) or maturity <= 0.0:
        raise ValueError(f"maturity must be finite and > 0, got {maturity}")
    arr = np.asarray(implied_vols, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"implied_vols must be a non-empty 1-D sequence, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)) or np.any(arr <= 0.0):
        raise ValueError("all implied_vols must be finite and > 0")
    return float(maturity) * (arr * arr)


def svi_w(k: np.ndarray | float, a: float, b: float, rho: float, m: float, sigma: float) -> np.ndarray:
    """Raw SVI total implied variance w(k) = a + b * (rho * (k - m) + sqrt((k - m)^2 + sigma^2))."""
    k_arr = np.asarray(k, dtype=np.float64)
    dm = k_arr - m
    return a + b * (rho * dm + np.sqrt(dm * dm + sigma * sigma))


def svi_w_prime(k: np.ndarray | float, a: float, b: float, rho: float, m: float, sigma: float) -> np.ndarray:
    """First derivative w'(k) = b * (rho + (k - m) / sqrt((k - m)^2 + sigma^2))."""
    del a
    k_arr = np.asarray(k, dtype=np.float64)
    dm = k_arr - m
    return b * (rho + dm / np.sqrt(dm * dm + sigma * sigma))


def svi_w_double_prime(k: np.ndarray | float, a: float, b: float, rho: float, m: float, sigma: float) -> np.ndarray:
    """Second derivative w''(k) = b * sigma^2 / ((k - m)^2 + sigma^2)^(3/2)."""
    del a, rho
    k_arr = np.asarray(k, dtype=np.float64)
    dm = k_arr - m
    s2 = sigma * sigma
    return b * s2 / np.power(dm * dm + s2, 1.5)


def durrleman_g(k: np.ndarray | float, a: float, b: float, rho: float, m: float, sigma: float) -> np.ndarray:
    """Durrleman's butterfly density function g(k); returns -inf wherever w(k) <= 0."""
    k_arr = np.asarray(k, dtype=np.float64)
    w = svi_w(k_arr, a, b, rho, m, sigma)
    wp = svi_w_prime(k_arr, a, b, rho, m, sigma)
    wpp = svi_w_double_prime(k_arr, a, b, rho, m, sigma)
    safe_w = np.where(w > 0.0, w, 1.0)
    term1 = np.square(1.0 - (k_arr * wp) / (2.0 * safe_w))
    term2 = 0.25 * (wp * wp) * (1.0 / safe_w + 0.25)
    g = term1 - term2 + 0.5 * wpp
    return np.where(w > 0.0, g, -np.inf)


def svi_min_variance(a: float, b: float, rho: float, sigma: float) -> float:
    """Global minimum total variance of raw SVI over all real k: a + b * sigma * sqrt(1 - rho^2)."""
    if abs(rho) >= 1.0:
        return -math.inf
    return float(a + b * sigma * math.sqrt(1.0 - rho * rho))


def check_roger_lee(b: float, rho: float, *, tol: float = 0.0) -> bool:
    """Return True iff b >= 0, |rho| < 1, and Roger Lee wing bound b * (1 + |rho|) <= 2 + tol holds."""
    if not (math.isfinite(b) and math.isfinite(rho)):
        return False
    return b >= 0.0 and abs(rho) < 1.0 and (b * (1.0 + abs(rho)) <= LEE_WING_BOUND + tol)


def svi_rmse(
    k: np.ndarray,
    w_mkt: np.ndarray,
    a: float,
    b: float,
    rho: float,
    m: float,
    sigma: float,
) -> float:
    """Unweighted RMSE in total implied variance across quoted log-moneyness points."""
    diff = svi_w(k, a, b, rho, m, sigma) - w_mkt
    return float(np.sqrt(np.mean(diff * diff)))


def build_dense_grid(
    domain: Sequence[float] = DEFAULT_DOMAIN,
    quoted_k: np.ndarray | None = None,
    n_points: int = DENSE_GRID_POINTS,
) -> np.ndarray:
    """Build the 2,001-point uniform grid over domain, unioned with any quoted log-moneyness points."""
    if len(domain) != 2 or not (math.isfinite(domain[0]) and math.isfinite(domain[1])) or domain[0] >= domain[1]:
        raise ValueError(f"domain must be [lo, hi] with lo < hi, got {domain!r}")
    grid = np.linspace(float(domain[0]), float(domain[1]), n_points, dtype=np.float64)
    if quoted_k is not None and quoted_k.size > 0:
        grid = np.unique(np.concatenate([grid, np.asarray(quoted_k, dtype=np.float64)]))
    return grid


def check_arbitrage_free(
    a: float,
    b: float,
    rho: float,
    m: float,
    sigma: float,
    *,
    domain: Sequence[float] = DEFAULT_DOMAIN,
    quoted_k: np.ndarray | None = None,
    grid: np.ndarray | None = None,
    g_tol: float = ARBITRAGE_TOL,
    lee_tol: float = ARBITRAGE_TOL,
    min_w_floor: float = 0.0,
) -> tuple[bool, str, float, float]:
    """Validate parameter domain, Roger Lee wings, positivity, and Durrleman g(k) on the dense grid.

    Returns ``(is_valid, status, min_w, min_g)`` where ``status`` matches ``VerifyStatus``.
    """
    params = (a, b, rho, m, sigma)
    if not all(isinstance(v, (int, float, np.floating)) and math.isfinite(float(v)) for v in params):
        return False, "non_finite", -math.inf, -math.inf
    a, b, rho, m, sigma = (float(v) for v in params)

    if b < 0.0 or abs(rho) >= 1.0 or sigma <= 0.0:
        return False, "domain", -math.inf, -math.inf
    w_global_min = svi_min_variance(a, b, rho, sigma)
    if not math.isfinite(w_global_min) or w_global_min <= min_w_floor:
        return False, "domain", w_global_min, -math.inf

    if not check_roger_lee(b, rho, tol=lee_tol):
        return False, "arbitrage", w_global_min, -math.inf

    eval_grid = build_dense_grid(domain, quoted_k) if grid is None else grid
    w_vals = svi_w(eval_grid, a, b, rho, m, sigma)
    min_w = float(np.min(w_vals))
    if not math.isfinite(min_w) or min_w <= min_w_floor:
        return False, "arbitrage", min_w, -math.inf

    g_vals = durrleman_g(eval_grid, a, b, rho, m, sigma)
    min_g = float(np.min(g_vals))
    if not math.isfinite(min_g) or min_g < -g_tol:
        return False, "arbitrage", min_w, min_g

    return True, "ok", min_w, min_g


def _deterministic_seed(params: TaskAParams) -> int:
    payload = json.dumps(
        {
            "F": float(params["F"]),
            "T": float(params["T"]),
            "strikes": [float(x) for x in params["strikes"]],
            "implied_vols": [float(x) for x in params["implied_vols"]],
            "domain": [float(x) for x in params.get("domain", list(DEFAULT_DOMAIN))],
        },
        sort_keys=True,
    ).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little")


def _project_feasible(
    x: np.ndarray,
    grid: np.ndarray,
    *,
    w_ref_level: float,
    g_margin: float = 1e-4,
) -> np.ndarray:
    """Project a raw SVI vector onto a strictly feasible starting point for local refinement."""
    a, b, rho, m, sigma = (float(v) for v in x)
    rho = float(np.clip(rho, -0.95, 0.95))
    b = float(np.clip(b, 1e-4, 1.9 / (1.0 + abs(rho))))
    sigma = float(np.clip(sigma, 0.01, 1.0))
    m = float(np.clip(m, -1.0, 1.0))

    min_a = MIN_W_BOUND * 2.0 - b * sigma * math.sqrt(1.0 - rho * rho)
    a = max(a, min_a)

    # If Durrleman g(k) is negative at this start, damp wing slope b and raise floor a toward flat variance.
    for _ in range(16):
        w_vals = svi_w(grid, a, b, rho, m, sigma)
        if float(np.min(w_vals)) < MIN_W_BOUND * 2.0:
            a += MIN_W_BOUND * 2.0 - float(np.min(w_vals))
        g_vals = durrleman_g(grid, a, b, rho, m, sigma)
        if float(np.min(g_vals)) >= g_margin:
            return np.array([a, b, rho, m, sigma], dtype=np.float64)
        b *= 0.65
        min_a = MIN_W_BOUND * 2.0 - b * sigma * math.sqrt(1.0 - rho * rho)
        a = max(a, min_a, 0.25 * w_ref_level)

    return np.array([max(w_ref_level, MIN_W_BOUND * 10.0), 1e-4, 0.0, 0.0, 0.2], dtype=np.float64)


def _quasi_explicit_candidates(k: np.ndarray, w_mkt: np.ndarray, grid: np.ndarray) -> list[np.ndarray]:
    """Solve inner linear least squares for (a, b*rho, b) on a compact (m, sigma) grid."""
    w_mean = float(np.mean(w_mkt))
    m_vals = (-0.25, -0.10, 0.0, 0.10, 0.25)
    sigma_vals = (0.05, 0.12, 0.25, 0.45)
    scored: list[tuple[float, np.ndarray]] = []
    ones = np.ones_like(k)

    for m in m_vals:
        dm = k - m
        for sigma in sigma_vals:
            root = np.sqrt(dm * dm + sigma * sigma)
            design = np.column_stack([ones, dm, root])
            coef, _, _, _ = np.linalg.lstsq(design, w_mkt, rcond=None)
            a_ls, d_ls, c_ls = (float(coef[0]), float(coef[1]), float(coef[2]))
            b_ls = max(c_ls, 1e-4)
            rho_ls = float(np.clip(d_ls / b_ls, -0.95, 0.95))
            cand = _project_feasible(
                np.array([a_ls, b_ls, rho_ls, m, sigma], dtype=np.float64),
                grid,
                w_ref_level=w_mean,
            )
            err = svi_rmse(k, w_mkt, *cand)
            scored.append((err, cand))

    scored.sort(key=lambda item: item[0])
    return [cand for _, cand in scored[:4]]


def _heuristic_starts(k: np.ndarray, w_mkt: np.ndarray, grid: np.ndarray) -> list[np.ndarray]:
    """Build deterministic heuristic starts from ATM variance, skew, wings, and eSSVI geometry."""
    order = np.argsort(k)
    ks = k[order]
    ws = w_mkt[order]
    w_mean = float(np.mean(ws))
    w_min_obs = float(np.min(ws))
    atm_idx = int(np.argmin(np.abs(ks)))
    w_atm = float(ws[atm_idx])

    starts: list[np.ndarray] = [
        # Guaranteed strictly feasible flat smile start.
        np.array([max(w_mean, MIN_W_BOUND * 10.0), 1e-4, 0.0, 0.0, 0.2], dtype=np.float64),
    ]

    # Empirical left/right wing slopes and minimum-variance location.
    if ks.size >= 3:
        s_left = float((ws[1] - ws[0]) / max(ks[1] - ks[0], 1e-4))
        s_right = float((ws[-1] - ws[-2]) / max(ks[-1] - ks[-2], 1e-4))
        b_emp = float(np.clip(0.5 * (s_right - s_left), 1e-3, 1.5))
        rho_emp = float(np.clip((s_right + s_left) / (2.0 * b_emp), -0.95, 0.95))
        m_emp = float(np.clip(ks[int(np.argmin(ws))], -0.5, 0.5))
        sigma_emp = 0.18
        a_emp = w_min_obs - b_emp * sigma_emp * math.sqrt(max(1.0 - rho_emp * rho_emp, 1e-4))
        starts.append(
            _project_feasible(
                np.array([a_emp, b_emp, rho_emp, m_emp, sigma_emp], dtype=np.float64),
                grid,
                w_ref_level=w_mean,
            )
        )

        # eSSVI-mapped warm start: w(k) = (theta/2)*(1 + rho*phi*k + sqrt((phi*k + rho)^2 + 1 - rho^2)).
        theta = max(w_atm, MIN_W_BOUND * 10.0)
        psi = float(np.clip(2.0 * b_emp, 1e-3, 3.6 / (1.0 + abs(rho_emp))))
        phi = psi / theta
        s_root = math.sqrt(max(1.0 - rho_emp * rho_emp, 1e-4))
        essvi_raw = np.array(
            [0.5 * theta * (1.0 - rho_emp * rho_emp), 0.5 * psi, rho_emp, -rho_emp / phi, s_root / phi],
            dtype=np.float64,
        )
        starts.append(_project_feasible(essvi_raw, grid, w_ref_level=w_mean))

    starts.extend(_quasi_explicit_candidates(k, w_mkt, grid))
    return starts


def _random_starts(k: np.ndarray, w_mkt: np.ndarray, grid: np.ndarray, rng: np.random.Generator) -> list[np.ndarray]:
    """Generate seeded random feasible starts across the spec's parameter ranges."""
    w_mean = float(np.mean(w_mkt))
    starts: list[np.ndarray] = []
    for _ in range(NUM_RANDOM_STARTS):
        rho = float(rng.uniform(-0.95, 0.95))
        b_max = 1.9 / (1.0 + abs(rho))
        b = float(np.exp(rng.uniform(math.log(1e-3), math.log(b_max))))
        sigma = float(np.exp(rng.uniform(math.log(0.01), math.log(1.0))))
        m = float(rng.uniform(-0.35, 0.35))
        shape = b * (rho * (k - m) + np.sqrt((k - m) ** 2 + sigma * sigma))
        a = float(np.mean(w_mkt - shape))
        starts.append(_project_feasible(np.array([a, b, rho, m, sigma], dtype=np.float64), grid, w_ref_level=w_mean))
    return starts


def _scaled_rmse_and_grad(x: np.ndarray, k: np.ndarray, w_mkt: np.ndarray, scale: float) -> tuple[float, np.ndarray]:
    """Normalized RMSE objective and exact analytical gradient w.r.t. (a, b, rho, m, sigma)."""
    a, b, rho, m, sigma = (float(v) for v in x)
    dm = k - m
    root = np.sqrt(dm * dm + sigma * sigma)
    w = a + b * (rho * dm + root)
    resid = w - w_mkt
    mse = float(np.mean(resid * resid))
    rmse = math.sqrt(mse)
    if rmse <= 1e-15:
        return 0.0, np.zeros(5, dtype=np.float64)

    factor = 1.0 / (float(k.size) * rmse * scale)
    dw_da = np.ones_like(k)
    dw_db = rho * dm + root
    dw_drho = b * dm
    dw_dm = -b * (rho + dm / root)
    dw_dsigma = b * sigma / root
    grad = np.array(
        [
            float(np.dot(resid, dw_da)),
            float(np.dot(resid, dw_db)),
            float(np.dot(resid, dw_drho)),
            float(np.dot(resid, dw_dm)),
            float(np.dot(resid, dw_dsigma)),
        ],
        dtype=np.float64,
    )
    return rmse / scale, grad * factor


def _refine_slsqp(
    x0: np.ndarray,
    k: np.ndarray,
    w_mkt: np.ndarray,
    grid: np.ndarray,
    scale: float,
) -> np.ndarray:
    """Run SLSQP constrained refinement on (a, b, rho, m, sigma)."""
    bounds = [
        (-2.0, 5.0),
        (0.0, LEE_WING_BOUND),
        (-SLSQP_RHO_BOUND, SLSQP_RHO_BOUND),
        (-1.5, 1.5),
        (SLSQP_SIGMA_MIN, 2.0),
    ]

    def _con_lee_pos(x: np.ndarray) -> float:
        return LEE_WING_BOUND - float(x[1]) * (1.0 + float(x[2]))

    def _con_lee_neg(x: np.ndarray) -> float:
        return LEE_WING_BOUND - float(x[1]) * (1.0 - float(x[2]))

    def _con_w_global(x: np.ndarray) -> float:
        rho = float(x[2])
        if abs(rho) >= 1.0:
            return -1.0
        return float(x[0]) + float(x[1]) * float(x[4]) * math.sqrt(1.0 - rho * rho) - MIN_W_BOUND

    def _con_min_w(x: np.ndarray) -> float:
        return (
            float(np.min(svi_w(grid, float(x[0]), float(x[1]), float(x[2]), float(x[3]), float(x[4])))) - MIN_W_BOUND
        )

    def _con_min_g(x: np.ndarray) -> float:
        g = durrleman_g(grid, float(x[0]), float(x[1]), float(x[2]), float(x[3]), float(x[4]))
        min_g = float(np.min(g))
        return -1e3 if not math.isfinite(min_g) else min_g - SLSQP_G_SAFETY

    constraints = [
        {"type": "ineq", "fun": _con_lee_pos},
        {"type": "ineq", "fun": _con_lee_neg},
        {"type": "ineq", "fun": _con_w_global},
        {"type": "ineq", "fun": _con_min_w},
        {"type": "ineq", "fun": _con_min_g},
    ]
    res = minimize(
        lambda x: _scaled_rmse_and_grad(x, k, w_mkt, scale),
        x0,
        method="SLSQP",
        jac=True,
        bounds=bounds,
        constraints=constraints,
        options={"maxiter": 250, "ftol": 1e-12},
    )
    return np.asarray(res.x, dtype=np.float64)


def _refine_nelder_mead_barrier(
    x0: np.ndarray,
    k: np.ndarray,
    w_mkt: np.ndarray,
    grid: np.ndarray,
    scale: float,
) -> np.ndarray:
    """Derivative-free Nelder-Mead fallback/polish with a heavy feasibility barrier."""

    def _penalized_obj(x: np.ndarray) -> float:
        a, b, rho, m, sigma = (float(v) for v in x)
        if not all(math.isfinite(v) for v in (a, b, rho, m, sigma)):
            return 1e12
        penalty = 0.0
        if b < 0.0:
            penalty += 1e6 * (-b) + 1e3
        if abs(rho) > SLSQP_RHO_BOUND:
            penalty += 1e6 * (abs(rho) - SLSQP_RHO_BOUND) + 1e3
        if sigma < SLSQP_SIGMA_MIN:
            penalty += 1e6 * (SLSQP_SIGMA_MIN - sigma) + 1e3
        lee_excess = b * (1.0 + abs(rho)) - LEE_WING_BOUND
        if lee_excess > 0.0:
            penalty += 1e6 * lee_excess + 1e3

        if penalty > 0.0:
            return (
                penalty
                + svi_rmse(k, w_mkt, a, max(b, 0.0), float(np.clip(rho, -0.999, 0.999)), m, max(sigma, 1e-5)) / scale
            )

        w_min_global = svi_min_variance(a, b, rho, sigma)
        if w_min_global < MIN_W_BOUND:
            penalty += 1e6 * (MIN_W_BOUND - w_min_global) + 1e3
        w_vals = svi_w(grid, a, b, rho, m, sigma)
        min_w = float(np.min(w_vals))
        if min_w < MIN_W_BOUND:
            penalty += 1e6 * (MIN_W_BOUND - min_w) + 1e3
        else:
            min_g = float(np.min(durrleman_g(grid, a, b, rho, m, sigma)))
            if not math.isfinite(min_g):
                penalty += 1e6
            elif min_g < SLSQP_G_SAFETY:
                penalty += 1e5 * (SLSQP_G_SAFETY - min_g) + 1e2

        return svi_rmse(k, w_mkt, a, b, rho, m, sigma) / scale + penalty

    res = minimize(
        _penalized_obj,
        x0,
        method="Nelder-Mead",
        options={"maxiter": 800, "xatol": 1e-8, "fatol": 1e-10},
    )
    return np.asarray(res.x, dtype=np.float64)


def _is_strictly_feasible_reference(
    x: np.ndarray,
    grid: np.ndarray,
) -> tuple[bool, float, float]:
    a, b, rho, m, sigma = (float(v) for v in x)
    if abs(rho) > SLSQP_RHO_BOUND or sigma < SLSQP_SIGMA_MIN:
        return False, -math.inf, -math.inf
    ok, _, min_w, min_g = check_arbitrage_free(
        a,
        b,
        rho,
        m,
        sigma,
        grid=grid,
        g_tol=0.0,
        lee_tol=0.0,
        min_w_floor=MIN_W_BOUND,
    )
    return ok, min_w, min_g


def solve_task_a(params: TaskAParams) -> TaskAReference:
    """Calibrate an arbitrage-free raw SVI reference fit for one implied-volatility slice."""
    strikes = params["strikes"]
    implied_vols = params["implied_vols"]
    if len(strikes) != len(implied_vols):
        raise ValueError(f"strikes ({len(strikes)}) and implied_vols ({len(implied_vols)}) length mismatch")
    if len(strikes) < 5:
        raise ValueError(f"Task A requires at least 5 strikes to fit 5 SVI parameters, got {len(strikes)}")

    k = log_moneyness(strikes, params["F"])
    w_mkt = market_total_variance(implied_vols, params["T"])
    domain = params.get("domain", list(DEFAULT_DOMAIN))
    opt_grid = build_dense_grid(domain, quoted_k=k, n_points=OPT_GRID_POINTS)
    grid = build_dense_grid(domain, quoted_k=k, n_points=DENSE_GRID_POINTS)
    scale = max(float(np.mean(w_mkt)), 1e-4)

    rng = np.random.default_rng(_deterministic_seed(params))
    starts = _heuristic_starts(k, w_mkt, opt_grid) + _random_starts(k, w_mkt, opt_grid, rng)

    feasible_candidates: list[tuple[float, np.ndarray, float, float]] = []
    slsqp_outputs: list[tuple[float, np.ndarray]] = []

    for x0 in starts:
        ok0, min_w0, min_g0 = _is_strictly_feasible_reference(x0, grid)
        if ok0:
            feasible_candidates.append((svi_rmse(k, w_mkt, *x0), x0, min_w0, min_g0))

        x_opt = _refine_slsqp(x0, k, w_mkt, opt_grid, scale)
        ok, min_w, min_g = _is_strictly_feasible_reference(x_opt, grid)
        if ok:
            rmse_val = svi_rmse(k, w_mkt, *x_opt)
            feasible_candidates.append((rmse_val, x_opt, min_w, min_g))
            slsqp_outputs.append((rmse_val, x_opt))
        else:
            slsqp_outputs.append((svi_rmse(k, w_mkt, *x0), x0))

    # Polish the top starts with Nelder-Mead barrier on the full 2,001-point grid (handles active min(g)=0 boundaries).
    slsqp_outputs.sort(key=lambda item: item[0])
    polish_seeds = [x for _, x in slsqp_outputs[:2]]
    for seed_x in polish_seeds:
        x_nm = _refine_nelder_mead_barrier(seed_x, k, w_mkt, grid, scale)
        ok_nm, min_w_nm, min_g_nm = _is_strictly_feasible_reference(x_nm, grid)
        if ok_nm:
            feasible_candidates.append((svi_rmse(k, w_mkt, *x_nm), x_nm, min_w_nm, min_g_nm))

    if not feasible_candidates:
        raise RuntimeError("solve_task_a found no strictly arbitrage-free raw SVI solution on the dense grid")

    feasible_candidates.sort(key=lambda item: item[0])
    best_rmse, best_x, best_min_w, best_min_g = feasible_candidates[0]

    # Final full-grid verification and non-zero RMSE assertion per Task A spec section 3.
    ok_final, status_final, verified_min_w, verified_min_g = check_arbitrage_free(
        float(best_x[0]),
        float(best_x[1]),
        float(best_x[2]),
        float(best_x[3]),
        float(best_x[4]),
        domain=domain,
        quoted_k=k,
        g_tol=0.0,
        lee_tol=0.0,
        min_w_floor=MIN_W_BOUND,
    )
    if not ok_final:
        raise RuntimeError(f"Selected SVI solution failed final arbitrage verification: status={status_final}")
    if not math.isfinite(best_rmse) or best_rmse <= 0.0:
        raise ValueError(
            f"solve_task_a requires strictly positive ref_rmse (noisy quotes), got ref_rmse={best_rmse!r}"
        )

    return TaskAReference(
        a=float(best_x[0]),
        b=float(best_x[1]),
        rho=float(best_x[2]),
        m=float(best_x[3]),
        sigma=float(best_x[4]),
        ref_rmse=float(best_rmse),
        min_g=float(min(best_min_g, verified_min_g)),
        min_w=float(min(best_min_w, verified_min_w)),
    )
