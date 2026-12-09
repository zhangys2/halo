"""Extract, execute and score quant benchmark completions."""

import json
import math
import multiprocessing
import re
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from typing import cast

import numpy as np

from quant.sandbox import run_candidate
from quant.sandbox import sandbox_level as sandbox_level
from quant.schema import (
    FORMAT_CREDIT,
    SANDBOX_TIMEOUT_SECONDS,
    Record,
    TaskAParams,
    TaskAReference,
    TaskBParams,
    TaskBReference,
    VerifyResult,
    VerifyStatus,
)

_FENCE = re.compile(r"^[ \t]*```([^`\n]*)\n(.*?)^[ \t]*```[ \t]*(?=\n|\Z)", re.MULTILINE | re.DOTALL)
_B_FIELDS = ("price", "delta")
_A_FIELDS = ("a", "b", "rho", "m", "sigma")


class _NonFinite(ValueError):
    pass


def _reject_non_finite(token: str) -> None:
    raise _NonFinite(token)


def _result(status: VerifyStatus, reward: float = 0.0, passed: bool = False, **detail: float) -> VerifyResult:
    return {"status": status, "reward": reward, "passed": passed, "detail": detail}


def _credit(ratio: float) -> float:
    if ratio <= 1.0:
        return 1.0
    return max(0.0, 1.0 - (ratio - 1.0) / 9.0)


def _score_b(params: TaskBParams, ref: TaskBReference, price: float, delta: float) -> VerifyResult:
    price_tol = max(5e-4 * (params["S0"] / 100.0), 3 * ref["price_err"])
    delta_tol = max(2e-3, 3 * ref["delta_err"], 1.5 * abs(ref["delta"] - ref["delta_bump"]))
    price_ratio = abs(price - ref["price"]) / price_tol
    delta_ratio = abs(delta - ref["delta"]) / delta_tol
    ratio = max(price_ratio, delta_ratio)
    if ratio <= 1.0:
        return _result("ok", 1.0, True, tolerance_ratio=ratio)
    reward = FORMAT_CREDIT + 0.70 * _credit(price_ratio) + 0.25 * _credit(delta_ratio)
    return _result("ok", reward)


def _score_a(
    params: TaskAParams, ref: TaskAReference, a: float, b: float, rho: float, m: float, sigma: float
) -> VerifyResult:
    if b < 0 or abs(rho) >= 1 or sigma <= 0:
        return _result("domain")
    if a + b * (sigma * math.sqrt((1 - rho) * (1 + rho))) <= 0:
        return _result("domain")
    if b * (1 + abs(rho)) > 2 + 1e-9:
        return _result("arbitrage")
    strikes = np.log(np.asarray(params["strikes"]) / params["F"])
    k = np.concatenate((strikes, np.linspace(-1.5, 1.5, 2001)))
    with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
        x = k - m
        root = np.hypot(x, sigma)
        w = a + b * (rho * x + root)
        if not np.isfinite(w).all() or np.any(w <= 0):
            return _result("arbitrage")
        first = b * (rho + x / root)
        second = (b * np.square(sigma / root)) / root
        half_first = first / 2
        g = np.square(1 - k * half_first / w) - np.square(half_first / np.sqrt(w)) - np.square(first / 4) + second / 2
        if not np.isfinite(g).all() or np.any(g < -1e-9):
            return _result("arbitrage")
    market = params["T"] * np.square(params["implied_vols"])
    errors = w[: strikes.size] - market
    scale = float(np.max(np.abs(errors)))
    rmse = scale * float(np.sqrt(np.mean(np.square(errors / scale)))) if scale else 0.0
    ref_rmse = ref["ref_rmse"]
    if not math.isfinite(ref_rmse) or ref_rmse <= 0:
        raise ValueError("Task A requires a finite positive ref_rmse")
    threshold = 1.15 * ref_rmse
    reward = FORMAT_CREDIT + 0.95 * min(1.0, ref_rmse / max(rmse, 1e-12))
    if rmse <= threshold:
        return _result("ok", reward, True, tolerance_ratio=rmse / threshold)
    return _result("ok", reward)


def verify(record: Record, completion: str) -> VerifyResult:
    """Score the last accepted code fence against a trusted reference record."""
    source = None
    for block in _FENCE.finditer(completion.replace("\r\n", "\n")):
        if block[1].strip().lower() in ("", "python"):
            source = block[2]
    if source is None:
        return _result("no_code")
    status, stdout = run_candidate(source, SANDBOX_TIMEOUT_SECONDS)
    if status != "ok":
        return _result(status)
    line = stdout.rstrip().rsplit(b"\n", 1)[-1]
    if not line:
        return _result("no_output")
    try:
        payload = json.loads(line.decode("utf-8"), parse_constant=_reject_non_finite)
    except _NonFinite:
        return _result("non_finite")
    except (ValueError, RecursionError):
        return _result("bad_json")
    if not isinstance(payload, dict):
        return _result("bad_json")
    task = record["task"]
    if task == "task_b":
        fields = _B_FIELDS
    elif task == "task_a":
        fields = _A_FIELDS
    else:
        raise ValueError(f"Unknown quant task: {task!r}")
    if any(field not in payload for field in fields):
        return _result("missing_keys")
    values = []
    for field in fields:
        value = payload[field]
        if type(value) not in (int, float):
            return _result("non_finite")
        try:
            number = float(value)
        except OverflowError:
            return _result("non_finite")
        if not math.isfinite(number):
            return _result("non_finite")
        values.append(number)
    if task == "task_b":
        return _score_b(cast(TaskBParams, record["params"]), cast(TaskBReference, record["reference"]), *values)
    return _score_a(cast(TaskAParams, record["params"]), cast(TaskAReference, record["reference"]), *values)


def _verify_pair(pair: tuple[Record, str]) -> VerifyResult:
    return verify(*pair)


def verify_batch(pairs: Iterable[tuple[Record, str]], workers: int) -> list[VerifyResult]:
    """Score candidates in a process pool, preserving the input order."""
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        return list(pool.map(_verify_pair, pairs))
