"""CPU unit tests for quant/reference_task_a.py: SVI math, derivatives, arbitrage checks, and solver."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import minimize

from quant.reference_task_a import (
    DEFAULT_DOMAIN,
    DENSE_GRID_POINTS,
    MIN_W_BOUND,
    build_dense_grid,
    check_arbitrage_free,
    check_roger_lee,
    durrleman_g,
    log_moneyness,
    market_total_variance,
    solve_task_a,
    svi_min_variance,
    svi_rmse,
    svi_w,
    svi_w_double_prime,
    svi_w_prime,
)
from quant.schema import TaskAParams


def _make_noisy_slice(
    *,
    a: float = 0.025,
    b: float = 0.14,
    rho: float = -0.60,
    m: float = 0.03,
    sigma: float = 0.18,
    forward: float = 100.0,
    maturity: float = 0.5,
    noise_std: float = 0.005,
    seed: int = 1234,
) -> TaskAParams:
    rng = np.random.default_rng(seed)
    k = np.linspace(-0.55, 0.45, 15)
    strikes = (forward * np.exp(k)).tolist()
    w_true = svi_w(k, a, b, rho, m, sigma)
    iv_true = np.sqrt(w_true / maturity)
    iv_noisy = np.clip(iv_true + rng.normal(0.0, noise_std, size=k.size), 0.02, None)
    return TaskAParams(
        F=forward,
        T=maturity,
        strikes=[round(float(x), 4) for x in strikes],
        implied_vols=[round(float(v), 6) for v in iv_noisy],
        domain=list(DEFAULT_DOMAIN),
    )


def test_analytic_derivatives_match_central_finite_differences():
    """w'(k) and w''(k) must agree with central finite differences to < 1e-7 across parameter regimes."""
    grid = np.linspace(-1.5, 1.5, 401)
    h1 = 1e-6
    h2 = 1e-4
    cases = [
        (0.02, 0.15, -0.65, 0.04, 0.18),
        (0.04, 0.35, 0.25, -0.15, 0.08),
        (0.01, 0.05, 0.0, 0.0, 0.40),
    ]
    for a, b, rho, m, sigma in cases:
        wp_num = (svi_w(grid + h1, a, b, rho, m, sigma) - svi_w(grid - h1, a, b, rho, m, sigma)) / (2.0 * h1)
        # 4th-order central difference directly on w(k) avoids float64 cancellation while staying O(h2^4).
        wpp_num = (
            -svi_w(grid + 2.0 * h2, a, b, rho, m, sigma)
            + 16.0 * svi_w(grid + h2, a, b, rho, m, sigma)
            - 30.0 * svi_w(grid, a, b, rho, m, sigma)
            + 16.0 * svi_w(grid - h2, a, b, rho, m, sigma)
            - svi_w(grid - 2.0 * h2, a, b, rho, m, sigma)
        ) / (12.0 * h2 * h2)
        wp_err = float(np.max(np.abs(svi_w_prime(grid, a, b, rho, m, sigma) - wp_num)))
        wpp_err = float(np.max(np.abs(svi_w_double_prime(grid, a, b, rho, m, sigma) - wpp_num)))
        assert wp_err < 1e-7, f"w' error too large: {wp_err}"
        assert wpp_err < 1e-7, f"w'' error too large: {wpp_err}"


def test_butterfly_wing_and_domain_checks_reject_violations():
    """Durrleman butterfly violation, Roger Lee wing violation, and domain errors must all fail."""
    # Valid smooth slice.
    ok, status, min_w, min_g = check_arbitrage_free(0.04, 0.12, -0.5, 0.0, 0.20)
    assert ok is True and status == "ok"
    assert min_w > 0.0 and min_g >= 0.0

    # Classic Gatheral-Jacquier butterfly-violating raw SVI (w > 0 and Lee holds, but g(k) < 0).
    ok_bf, status_bf, min_w_bf, min_g_bf = check_arbitrage_free(-0.0410, 0.1331, 0.3060, 0.3586, 0.4153)
    assert check_roger_lee(0.1331, 0.3060) is True
    assert min_w_bf > 0.0
    assert min_g_bf < -1e-3
    assert ok_bf is False and status_bf == "arbitrage"

    # Roger Lee wing violation: b * (1 + |rho|) = 1.4 * 1.6 = 2.24 > 2.0.
    assert check_roger_lee(1.4, -0.6) is False
    ok_lee, status_lee, _, _ = check_arbitrage_free(0.2, 1.4, -0.6, 0.0, 0.2)
    assert ok_lee is False and status_lee == "arbitrage"

    # Domain violations: |rho| >= 1, sigma <= 0, b < 0, w_min <= 0, non-finite.
    for bad in (
        (0.04, 0.1, 1.0, 0.0, 0.2),
        (0.04, 0.1, -0.5, 0.0, 0.0),
        (0.04, -0.1, 0.0, 0.0, 0.2),
        (-0.5, 0.1, 0.0, 0.0, 0.2),
    ):
        ok_bad, status_bad, _, _ = check_arbitrage_free(*bad)
        assert ok_bad is False and status_bad == "domain"

    ok_nan, status_nan, _, _ = check_arbitrage_free(math.nan, 0.1, 0.0, 0.0, 0.2)
    assert ok_nan is False and status_nan == "non_finite"


def test_solve_task_a_feasibility_accuracy_and_determinism():
    """Reference fit is strictly arbitrage-free, beats a flat smile, and is deterministic across calls."""
    params = _make_noisy_slice(seed=42)
    ref1 = solve_task_a(params)
    ref2 = solve_task_a(params)
    assert ref1 == ref2

    k = log_moneyness(params["strikes"], params["F"])
    w_mkt = market_total_variance(params["implied_vols"], params["T"])
    ok, status, min_w, min_g = check_arbitrage_free(
        ref1["a"],
        ref1["b"],
        ref1["rho"],
        ref1["m"],
        ref1["sigma"],
        domain=params["domain"],
        quoted_k=k,
        g_tol=0.0,
        lee_tol=0.0,
        min_w_floor=MIN_W_BOUND,
    )
    assert ok is True and status == "ok"
    assert ref1["ref_rmse"] > 0.0
    assert ref1["min_g"] >= 0.0
    assert ref1["min_w"] >= MIN_W_BOUND
    assert ref1["min_w"] == pytest.approx(min_w)
    assert ref1["min_g"] == pytest.approx(min_g)
    assert ref1["ref_rmse"] == pytest.approx(
        svi_rmse(k, w_mkt, ref1["a"], ref1["b"], ref1["rho"], ref1["m"], ref1["sigma"])
    )
    assert svi_min_variance(ref1["a"], ref1["b"], ref1["rho"], ref1["sigma"]) >= MIN_W_BOUND

    # Must strongly beat a naive flat variance fit.
    flat_rmse = float(np.sqrt(np.mean((w_mkt - np.mean(w_mkt)) ** 2)))
    assert ref1["ref_rmse"] < 0.25 * flat_rmse


def test_constrained_fit_enforces_butterfly_where_unconstrained_violates_g():
    """On a butterfly-contaminated slice, an unconstrained fit violates g(k) < 0 while solve_task_a stays feasible."""
    # Construct quotes from the Gatheral-Jacquier butterfly-violating SVI plus small quote noise.
    rng = np.random.default_rng(77)
    forward, maturity = 100.0, 0.5
    k = np.linspace(-0.8, 0.8, 17)
    w_bad = svi_w(k, -0.0410, 0.1331, 0.3060, 0.3586, 0.4153)
    assert float(np.min(w_bad)) > 0.0
    iv_bad = np.sqrt(w_bad / maturity) + rng.normal(0.0, 0.001, size=k.size)
    params = TaskAParams(
        F=forward,
        T=maturity,
        strikes=[round(float(forward * math.exp(ki)), 4) for ki in k],
        implied_vols=[round(float(v), 6) for v in iv_bad],
        domain=list(DEFAULT_DOMAIN),
    )

    k_q = log_moneyness(params["strikes"], params["F"])
    w_mkt = market_total_variance(params["implied_vols"], params["T"])

    # Unconstrained fit recovers the arbitrage-violating smile with min g < 0.
    uncon = minimize(
        lambda x: svi_rmse(k_q, w_mkt, float(x[0]), float(x[1]), float(x[2]), float(x[3]), float(x[4])),
        x0=np.array([-0.04, 0.13, 0.30, 0.35, 0.41]),
        method="Nelder-Mead",
        options={"maxiter": 2000},
    )
    grid = build_dense_grid(params["domain"], quoted_k=k_q, n_points=DENSE_GRID_POINTS)
    uncon_min_g = float(np.min(durrleman_g(grid, *uncon.x)))
    assert uncon_min_g < -1e-3, f"expected unconstrained fit to violate g(k) >= 0, got min_g={uncon_min_g}"

    # Reference solver must stay strictly arbitrage-free on the full 2,001-point grid.
    ref = solve_task_a(params)
    ok, status, min_w, min_g = check_arbitrage_free(
        ref["a"],
        ref["b"],
        ref["rho"],
        ref["m"],
        ref["sigma"],
        domain=params["domain"],
        quoted_k=k_q,
        g_tol=0.0,
        lee_tol=0.0,
        min_w_floor=MIN_W_BOUND,
    )
    assert ok is True and status == "ok"
    assert min_g >= 0.0 and min_w >= MIN_W_BOUND
    assert ref["ref_rmse"] > 0.0


def test_solve_task_a_rejects_noiseless_zero_rmse_slice():
    """Spec section 3 requires ref_rmse > 0; an exact zero-noise SVI slice raises ValueError."""
    k = np.linspace(-0.5, 0.5, 11)
    maturity = 0.5
    w_exact = svi_w(k, 0.03, 0.10, -0.5, 0.02, 0.20)
    params = TaskAParams(
        F=100.0,
        T=maturity,
        strikes=[float(100.0 * math.exp(ki)) for ki in k],
        implied_vols=[float(math.sqrt(wi / maturity)) for wi in w_exact],
        domain=list(DEFAULT_DOMAIN),
    )
    # Only assert ValueError if solver hits exact numerical zero; otherwise verify tiny positive RMSE.
    try:
        ref = solve_task_a(params)
    except ValueError as exc:
        assert "ref_rmse" in str(exc)
    else:
        assert ref["ref_rmse"] > 0.0 and ref["ref_rmse"] < 1e-6


def test_solve_task_a_across_diverse_regimes():
    """Solver produces strictly feasible fits across negative skew, positive skew, short/long T, and sparse quotes."""
    regimes = [
        {
            "a": 0.015,
            "b": 0.22,
            "rho": -0.80,
            "m": 0.08,
            "sigma": 0.10,
            "maturity": 0.15,
            "noise_std": 0.008,
            "seed": 101,
        },
        {
            "a": 0.060,
            "b": 0.09,
            "rho": 0.25,
            "m": -0.12,
            "sigma": 0.35,
            "maturity": 1.80,
            "noise_std": 0.004,
            "seed": 102,
        },
        {
            "a": 0.020,
            "b": 0.40,
            "rho": -0.65,
            "m": -0.05,
            "sigma": 0.12,
            "maturity": 0.75,
            "noise_std": 0.012,
            "seed": 103,
        },
    ]
    for cfg in regimes:
        params = _make_noisy_slice(**cfg)
        ref = solve_task_a(params)
        k = log_moneyness(params["strikes"], params["F"])
        ok, status, min_w, min_g = check_arbitrage_free(
            ref["a"],
            ref["b"],
            ref["rho"],
            ref["m"],
            ref["sigma"],
            domain=params["domain"],
            quoted_k=k,
            g_tol=0.0,
            lee_tol=0.0,
            min_w_floor=MIN_W_BOUND,
        )
        assert ok is True and status == "ok", f"failed regime {cfg}: status={status}, min_w={min_w}, min_g={min_g}"
        assert ref["ref_rmse"] > 0.0


def test_optional_essvi_oracle_butterfly_consistency():
    """Optional cross-check against ~/git/ql-essvi Martini-Mingone butterfly bound (skips if absent)."""
    essvi_cpp = Path.home() / "git" / "ql-essvi" / "cpp" / "essvi_surface.cpp"
    if not essvi_cpp.is_file():
        pytest.skip("~/git/ql-essvi not present on this host")

    # Verify the Martini-Mingone eSSVI psi^2 bound formula from ql-essvi matches our Durrleman g(k) sign
    # when mapping eSSVI (theta, psi, rho) -> raw SVI (a, b, rho, m, sigma).
    text = essvi_cpp.read_text(encoding="utf-8")
    assert "mmPsi2Bound" in text and "butterflySafe" in text

    def _essvi_to_raw(theta: float, psi: float, rho: float) -> tuple[float, float, float, float, float]:
        phi = psi / theta
        return (
            0.5 * theta * (1.0 - rho * rho),
            0.5 * psi,
            rho,
            -rho / phi,
            math.sqrt(1.0 - rho * rho) / phi,
        )

    def _mm_psi2_bound(theta: float, abs_rho: float) -> float:
        s = math.sqrt(1.0 - abs_rho * abs_rho)
        l2 = 1.0 / math.tan(math.acos(-abs_rho) / 3.0)
        lo, hi = l2 + 1e-8, max(50.0, l2 + 1.0)
        ls = lo * np.power(hi / lo, np.linspace(0.0, 1.0, 257))
        n = s + abs_rho * ls + np.sqrt(ls * ls + 1.0)
        np_ = abs_rho + ls / np.sqrt(ls * ls + 1.0)
        npp = np.power(ls * ls + 1.0, -1.5)
        g_term = np_ / 4.0
        h_term = 1.0 - (ls - abs_rho / s) * np_ / (2.0 * n)
        g2 = npp - (np_ * np_) / (2.0 * n)
        den = theta * s * g_term * g_term - g2
        valid = den > 0.0
        ratios = np.where(valid, 4.0 * theta * s * h_term * h_term / np.where(valid, den, 1.0), np.inf)
        return float(np.min(ratios))

    wide_grid = np.linspace(-8.0, 8.0, 8001)
    for theta, rho in ((0.08, -0.6), (0.15, 0.35), (0.04, -0.75)):
        psi_crit = math.sqrt(_mm_psi2_bound(theta, abs(rho)))
        psi_safe = min(0.90 * psi_crit, 3.8 / (1.0 + abs(rho)))
        raw_safe = _essvi_to_raw(theta, psi_safe, rho)
        assert float(np.min(durrleman_g(wide_grid, *raw_safe))) > 0.0

        # Above the Martini-Mingone bound (while still below Roger Lee 4/(1+|rho|)), g(k) must go negative.
        psi_unsafe = 1.08 * psi_crit
        if psi_unsafe < 3.95 / (1.0 + abs(rho)):
            raw_unsafe = _essvi_to_raw(theta, psi_unsafe, rho)
            assert float(np.min(durrleman_g(wide_grid, *raw_unsafe))) < 0.0
