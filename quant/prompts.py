"""Prompt rendering from a problem record. The prompt is a pure function of record["params"], never of the reference."""

from quant.schema import SANDBOX_TIMEOUT_SECONDS, Record, TaskAParams, TaskBParams

TASK_A_TEMPLATE = """Write one self-contained Python 3 program that fits an arbitrage-free raw SVI slice.

Forward F = {F}, maturity T = {T} years
Strikes K: {strikes}
Implied vols sigma_imp: {implied_vols}
Domain in log-moneyness: {domain}

For each quote j, k_j = log(K_j / F) and w_mkt(k_j) = T * sigma_imp_j**2.
Use raw SVI: x = k - m, R = sqrt(x**2 + sigma**2), w(k) = a + b * (rho * x + R).
The derivatives are w'(k) = b * (rho + x / R) and w''(k) = b * sigma**2 / R**3.
Minimize the unweighted RMSE of w(k_j) against w_mkt(k_j).

Constraints
- b >= 0, abs(rho) < 1, sigma > 0, and a + b * sigma * sqrt(1 - rho**2) > 0.
- At every quoted k_j and all 2,001 uniformly spaced points on the given domain, w(k) > 0 and Durrleman's butterfly condition g(k) >= 0 holds, where
  g(k) = (1 - k * w'(k) / (2 * w(k)))**2 - w'(k)**2 / 4 * (1 / w(k) + 1 / 4) + w''(k) / 2.
- The wing slopes satisfy b * (1 + abs(rho)) <= 2.

Rules
- Use only the Python standard library, numpy and scipy. No network or other packages.
- The program must finish in {timeout:g} seconds on one CPU core.
- The last non-empty line printed to stdout must be JSON: {{"a": <float>, "b": <float>, "rho": <float>, "m": <float>, "sigma": <float>}}
- Put the program in a single fenced ```python code block.
"""

TASK_B_TEMPLATE = """You are a quantitative developer. Write one self-contained Python 3 program that prices the option below and prints its price and delta.

Contract
- Option: American {option_type}, strike K = {K}, spot S0 = {S0}, maturity T = {T} years
- Risk-free rate r = {r} (flat, continuously compounded), volatility sigma = {sigma} (constant)
- Cash dividends (ex-dividend time in years, amount): {dividends}

Conventions (fixed, use exactly these)
1. Between ex-dividend dates the spot follows geometric Brownian motion under the risk-neutral measure: dS = r S dt + sigma S dW.
2. At each ex-dividend time t_i the spot drops by the cash dividend D_i: S -> max(S - D_i, 0). Do not use escrowed or proportional dividend approximations. No dividend occurs at t = 0 or t = T.
3. The option is American: exercisable at any time in [0, T], including immediately before an ex-dividend date. Payoff: max(S - K, 0) for a call, max(K - S, 0) for a put.
4. Report price = V(S0, 0) and delta = dV/dS at S0, t = 0.
5. Time is in years as given; there are no calendar dates.

Rules
- Use only the Python standard library, numpy and scipy. No network, no other packages (QuantLib is not installed).
- The program must finish in 10 seconds on one CPU core.
- The last non-empty line printed to stdout must be JSON: {{"price": <float>, "delta": <float>}}
- Put the program in a single fenced ```python code block.
"""


def format_dividends(params: TaskBParams) -> str:
    if not params["dividends"]:
        return "none"
    return "; ".join(f"(t = {d['t']}, D = {d['amount']})" for d in params["dividends"])


def render_task_b(params: TaskBParams) -> str:
    return TASK_B_TEMPLATE.format(
        option_type=params["option_type"],
        K=params["K"],
        S0=params["S0"],
        T=params["T"],
        r=params["r"],
        sigma=params["sigma"],
        dividends=format_dividends(params),
    )


def render_task_a(params: TaskAParams) -> str:
    return TASK_A_TEMPLATE.format(**params, timeout=SANDBOX_TIMEOUT_SECONDS)


def render_prompt(record: Record) -> str:
    if record["task"] == "task_a":
        return render_task_a(record["params"])
    if record["task"] == "task_b":
        return render_task_b(record["params"])
    raise ValueError(f"Unknown task: {record['task']}")
