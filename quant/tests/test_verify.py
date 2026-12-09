"""Verifier contract tests using hand-made records and independent prices."""

import errno
import json
import math
import sys
import time
from pathlib import Path

import pytest

from quant import sandbox
from quant.sandbox import run_candidate, sandbox_level
from quant.verify import verify, verify_batch

_BS = """
from math import erf, exp, sqrt
cdf = lambda x: (1 + erf(x / sqrt(2))) / 2
d1 = (0.05 + 0.2**2 / 2) / 0.2
d2 = d1 - 0.2
"""
_SCIENTIFIC_CHECKS = {
    "numpy": "mod.allclose(mod.arange(2), [0, 1])",
    "scipy.optimize": "mod.minimize(lambda z: float((z**2).sum()), [2.]).success",
    "scipy.integrate": "abs(mod.quad(lambda x: x*x, 0., 1.)[0] - 1/3) < 1e-12",
    "scipy.interpolate": "abs(mod.CubicSpline([0., 1., 2.], [0., 1., 2.])(0.5) - 0.5) < 1e-12",
    "scipy.linalg": "mod.solve_banded((1, 1), [[0., 0.], [1., 1.], [0., 0.]], [2., 2.]).tolist() == [2., 2.]",
    "scipy.sparse": "mod.eye(2, format='csc').nnz == 2",
    "scipy.sparse.linalg": "mod.spsolve(eye(2, format='csc'), [1., 2.]).tolist() == [1., 2.]",
    "scipy.special": "mod.erf(0) == 0",
    "scipy.stats": "mod.norm.cdf(0) == 0.5",
    "scipy.signal": "mod.convolve([1, 2], [1, 1]).tolist() == [1, 3, 2]",
    "scipy.fft": "mod.fftfreq(2).tolist() == [0, -0.5]",
    "math": "mod.sqrt(4) == 2",
    "json": "mod.loads('1') == 1",
    "decimal": "mod.Decimal('0.125') * 8 == 1",
    "fractions": "mod.Fraction(1, 8) * 8 == 1",
    "itertools": "list(mod.islice(mod.count(), 2)) == [0, 1]",
    "functools": "mod.partial(pow, 2)(3) == 8",
    "statistics": "mod.mean([1, 3]) == 2",
    "random": "mod.Random(1).randrange(1) == 0",
}


def code(source, language="python"):
    return f"```{language}\n{source}\n```"


def answer(**fields):
    return code(f"print({json.dumps(fields)!r})")


@pytest.fixture
def call():
    return {
        "id": "call",
        "task": "task_b",
        "split": "draft",
        "seed": 1000,
        "difficulty": "test",
        "params": {"option_type": "call", "S0": 100.0, "K": 100.0, "T": 1.0, "r": 0.05, "sigma": 0.2, "dividends": []},
        "reference": {
            "price": 10.450583572185565,
            "delta": 0.6368306511756191,
            "price_err": 1e-7,
            "delta_err": 1e-7,
            "delta_bump": 0.63683,
        },
    }


def test_task_b_black_scholes(call):
    solution = (
        _BS
        + """
import json
print('intermediate output')
print(json.dumps(dict(price=100*cdf(d1)-100*exp(-0.05)*cdf(d2), delta=cdf(d1))))
print('  ')
"""
    )
    completion = code("raise RuntimeError") + "\n" + code(solution, "") + "\n" + code("ignore me", "text")
    result = verify(call, completion)
    assert (result["status"], result["reward"], result["passed"]) == ("ok", 1.0, True)
    assert type(result["detail"]["tolerance_ratio"]) is float
    assert result["detail"]["tolerance_ratio"] == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize("approximation", ["escrowed", "proportional"])
def test_task_b_rejects_dividend_approximations(call, approximation):
    call["params"]["dividends"] = [{"t": 0.3, "amount": 8}, {"t": 0.65, "amount": 7}]
    # Independent normal-density quadrature with an exercise decision at each ex-date.
    call["reference"].update(price=5.790698649829084, delta=0.555010398212141, delta_bump=0.55501)
    source = (
        f"approximation = {approximation!r}\n"
        + """
import json
import numpy as np
n = 1000
r, sigma = 0.05, 0.2
u, d = np.exp(sigma/np.sqrt(n)), np.exp(-sigma/np.sqrt(n))
disc = np.exp(-r/n)
q = (1/disc-d)/(u-d)
dividends = [(300, 8), (650, 7)]

def price(s):
    if approximation == 'escrowed':
        s -= sum(amount * np.exp(-r * j/n) for j, amount in dividends)
    for i in range(n, -1, -1):
        nodes = s * u**(2*np.arange(i+1)-i)
        if approximation == 'escrowed':
            nodes += sum(amount * np.exp(-r*(j-i)/n) for j, amount in dividends if j >= i)
        else:
            nodes *= np.prod([1-amount/100 for j, amount in dividends if j < i])
        exercise = np.maximum(nodes - 100, 0)
        values = exercise if i == n else np.maximum(exercise, disc*((1-q)*values[:-1]+q*values[1:]))
    return values[0]

print(json.dumps(dict(price=price(100), delta=(price(100.01)-price(99.99))/0.02)))
"""
    )
    result = verify(call, code(source))
    assert result["status"] == "ok" and not result["passed"]
    assert 0.05 <= result["reward"] <= 0.30


def test_task_b_scales(call):
    ref = call["reference"]
    ref.update(price_err=0.001, delta_err=0.001, delta_bump=ref["delta"] + 0.004)
    price, delta = ref["price"], ref["delta"]
    passing = verify(call, answer(price=price + 0.0015, delta=delta + 0.0045))
    assert passing["passed"] and passing["reward"] == 1.0
    assert passing["detail"]["tolerance_ratio"] == pytest.approx(0.75)
    failing = verify(call, answer(price=price + 0.0165, delta=delta + 0.0045))
    assert not failing["passed"] and failing["reward"] == pytest.approx(0.05 + 0.70 / 2 + 0.25)
    wrong = verify(call, answer(price=1, delta=-1))
    assert (wrong["status"], wrong["reward"], wrong["passed"]) == ("ok", 0.05, False)


@pytest.mark.parametrize(
    "source,status",
    [
        ("this is not valid python!", "crash"),
        ("pass", "no_output"),
        ("print('not json')", "bad_json"),
        ("print('[]')", "bad_json"),
        ("print('{\"price\": 1}')", "missing_keys"),
        ('print(\'{"price": true, "delta": 0}\')', "non_finite"),
        ('print(\'{"price": NaN, "delta": 0}\')', "non_finite"),
        ('print(\'{"price": Infinity, "delta": 0}\')', "non_finite"),
        ('print(\'{"price": 1e400, "delta": 0}\')', "non_finite"),
    ],
)
def test_invalid_result(call, source, status):
    assert verify(call, code(source)) == {"status": status, "reward": 0.0, "passed": False, "detail": {}}


def test_batch_order(call):
    pairs = [(call, "no code"), (call, answer(price=1, delta=0)), (call, code("pass"))]
    assert [result["status"] for result in verify_batch(pairs, workers=2)] == ["no_code", "ok", "no_output"]


@pytest.fixture(scope="module")
def hardened_sandbox():
    if sandbox_level() != "hardened":
        pytest.skip("Landlock/seccomp hardening is not active; running the baseline")


@pytest.mark.usefixtures("hardened_sandbox")
@pytest.mark.parametrize(
    "source",
    [
        "open('/etc/passwd').close()",
        "import socket; socket.socket().close()",
        "import sys, subprocess; subprocess.run([sys.executable, '-I', '-c', 'pass'], check=True)",
        "import os; child = os.fork(); os._exit(0) if child == 0 else os.waitpid(child, 0)",
        "import mmap; mmap.mmap(-1, 3 * 1024**3)",
        "import fcntl; fcntl.fcntl(1, fcntl.F_GETFL)",
    ],
)
def test_disallowed_operation(call, source):
    completion = code(source + '\nprint(\'{"price": 1, "delta": 0}\')')
    assert verify(call, completion)["status"] == "crash"


@pytest.mark.usefixtures("hardened_sandbox")
def test_candidate_cannot_access_host_scratch_or_repo(call, tmp_path):
    outside = tmp_path / "write-canary"
    assert not outside.exists()
    assert verify(call, code(f"open({str(outside)!r}, 'w').close()"))["status"] == "crash"
    assert not outside.exists()
    root = Path(__file__).resolve().parents[2]
    source = f"import sys; sys.path.insert(0, {str(root)!r}); import quant.schema"
    assert verify(call, code(source))["status"] == "crash"


def test_explicit_baseline(monkeypatch):
    monkeypatch.setenv("QUANT_SANDBOX", "baseline")
    monkeypatch.setenv("HALO_TEST_CANARY", "synthetic")
    status, output = run_candidate(
        """
import os
assert not os.listdir('.')
assert 'HALO_TEST_CANARY' not in os.environ
assert not os.read(0, 1)
try:
    import quant
except ModuleNotFoundError:
    pass
else:
    raise AssertionError('quant import unexpectedly succeeded')
print('ready')
""",
        5,
    )
    assert (status, output) == ("ok", b"ready\n")
    assert sandbox_level() == "baseline"


@pytest.mark.parametrize("source", ["import quant.reference", "print('x' * 2**21)"])
def test_baseline_guards_in_current_mode(call, source):
    assert verify(call, code(source))["status"] == "crash"


def test_baseline_kills_child_group(monkeypatch, tmp_path):
    monkeypatch.setenv("QUANT_SANDBOX", "baseline")
    pid_file = tmp_path / "child.pid"
    source = f"""
import os
import time
if os.fork() == 0:
    with open({str(pid_file)!r}, 'w') as pid_file:
        pid_file.write(str(os.getpid()))
    time.sleep(5)
"""
    assert run_candidate(source, 1) == ("timeout", b"")
    stat = Path("/proc", pid_file.read_text(), "stat")
    deadline = time.monotonic() + 1
    while True:
        try:
            state = stat.read_text().rsplit(") ", 1)[1].split()[0]
        except FileNotFoundError:
            break
        if state == "Z":
            break
        assert time.monotonic() < deadline, "child survived the group timeout"
        time.sleep(0.01)


@pytest.mark.parametrize("mode", ["auto", "strict", "baseline"])
def test_mode_when_kernel_lacks_hardening(monkeypatch, caplog, mode):
    monkeypatch.setenv("QUANT_SANDBOX", mode)
    real_run = sandbox._run
    attempts = []

    def run(source, timeout, level):
        attempts.append(level)
        if level == "hardened":
            raise sandbox._HardeningError(str(OSError(errno.ENOSYS, "Landlock unavailable")))
        return real_run(source, timeout, level)

    monkeypatch.setattr(sandbox, "_run", run)
    if mode == "strict":
        with pytest.raises(RuntimeError, match="QUANT_SANDBOX=strict: hardening setup failed.*Errno 38"):
            run_candidate("print('ran')", 5)
        assert attempts == ["hardened"]
    else:
        assert run_candidate("print('ran')", 5) == ("ok", b"ran\n")
        assert attempts == (["hardened", "baseline"] if mode == "auto" else ["baseline"])
    assert ("using baseline" in caplog.text) == (mode == "auto")


def test_invalid_mode(monkeypatch):
    monkeypatch.setenv("QUANT_SANDBOX", "typo")
    with pytest.raises(ValueError, match="Invalid QUANT_SANDBOX"):
        sandbox_level()


def test_clean_environment(call, monkeypatch):
    monkeypatch.setenv("HALO_TEST_CANARY", "synthetic")
    source = """
import os
env = dict(os.environ)
# CPython can add LC_CTYPE by coercing the C locale during interpreter startup.
assert env.pop('LC_CTYPE', None) in (None, 'C.UTF-8', 'C.utf8', 'UTF-8')
assert env == {
    'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1',
    'NUMEXPR_NUM_THREADS': '1', 'OPENBLAS_VERBOSE': '0',
}
print('{"price": 1, "delta": 0}')
"""
    assert verify(call, code(source))["status"] == "ok"


def test_wall_timeout(call):
    assert verify(call, code("import time; time.sleep(60)"))["status"] == "timeout"


@pytest.mark.parametrize("directory", ["site-packages", "dist-packages"])
def test_runtime_package_directories_are_read_only(monkeypatch, tmp_path, directory):
    package_root = tmp_path / directory
    package_root.mkdir()
    unrelated = tmp_path / "unrelated"
    unrelated.mkdir()
    alias = unrelated / directory
    alias.symlink_to(unrelated, target_is_directory=True)
    monkeypatch.setattr(sys, "path", [*sys.path, str(package_root), str(unrelated), str(alias)])
    paths = sandbox._runtime_paths(tmp_path / "solution.py")
    assert paths[package_root.resolve()] == sandbox._READ_FILE | sandbox._READ_DIR
    assert not paths.get(unrelated.resolve(), 0) & sandbox._READ_FILE


@pytest.mark.usefixtures("hardened_sandbox")
@pytest.mark.parametrize("module", tuple(_SCIENTIFIC_CHECKS))
def test_scientific_stack(module, monkeypatch):
    monkeypatch.setenv("QUANT_SANDBOX", "strict")
    monkeypatch.setenv("QUANT_SANDBOX_DEBUG", "1")
    marker = f"import-ok:{module}"
    setup = "from scipy.sparse import eye\n" if module == "scipy.sparse.linalg" else ""
    source = f"import {module} as mod\n{setup}assert {_SCIENTIFIC_CHECKS[module]}\nprint({marker!r})"
    assert run_candidate(source, 10) == ("ok", (marker + "\n").encode())


@pytest.mark.usefixtures("hardened_sandbox")
@pytest.mark.parametrize("debug", [False, True])
def test_hardened_crash_stderr_is_bounded_and_opt_in(monkeypatch, caplog, debug):
    monkeypatch.setenv("QUANT_SANDBOX", "strict")
    monkeypatch.delenv("QUANT_SANDBOX_DEBUG", raising=False)
    if debug:
        monkeypatch.setenv("QUANT_SANDBOX_DEBUG", "1")
    source = """
import sys
sys.stderr.write('discard-this-prefix' + 'x' * 2**20 + '\\n')
raise RuntimeError('candidate crash marker')
"""
    assert run_candidate(source, 5) == ("crash", b"")
    assert ("Traceback (most recent call last)" in caplog.text) == debug
    assert ("RuntimeError: candidate crash marker" in caplog.text) == debug
    assert "discard-this-prefix" not in caplog.text
    assert len(caplog.text) < 20_000


@pytest.mark.usefixtures("hardened_sandbox")
def test_debug_stderr_does_not_change_successful_stdout(monkeypatch, caplog):
    monkeypatch.setenv("QUANT_SANDBOX", "strict")
    monkeypatch.setenv("QUANT_SANDBOX_DEBUG", "1")
    source = "import os; print('ready', flush=True); os.close(1); os.write(2, b'success marker' * 2**16)"
    assert run_candidate(source, 5) == ("ok", b"ready\n")
    assert "success marker" not in caplog.text


@pytest.mark.usefixtures("hardened_sandbox")
def test_policy_denial_after_start_is_a_crash_without_fallback(call, monkeypatch, caplog):
    monkeypatch.setenv("QUANT_SANDBOX", "auto")
    result = verify(call, code("import socket; socket.socket().close()"))
    assert result["status"] == "crash" and result["reward"] == 0
    assert "a policy denial is possible" in caplog.text
    assert "using baseline" not in caplog.text


@pytest.fixture
def smile():
    vols = [math.sqrt(0.039), 0.2, math.sqrt(0.041)]
    ref_rmse = math.sqrt(sum((0.04 - vol * vol) ** 2 for vol in vols) / len(vols))
    return {
        "id": "smile",
        "task": "task_a",
        "split": "heldout",
        "seed": 20000,
        "difficulty": "test",
        "params": {"F": 100.0, "T": 1.0, "strikes": [80.0, 100.0, 120.0], "implied_vols": vols, "domain": [-1.5, 1.5]},
        "reference": {"a": 0.04, "b": 0.0, "rho": 0.0, "m": 0.0, "sigma": 0.2, "ref_rmse": ref_rmse},
    }


def test_task_a_scores_recomputed_fit(smile):
    svi = {"b": 0, "rho": 0, "m": 0, "sigma": 0.2}
    best = verify(smile, answer(a=0.04, **svi))
    assert best["passed"] and best["reward"] == 1.0
    assert type(best["detail"]["tolerance_ratio"]) is float
    assert best["detail"]["tolerance_ratio"] == pytest.approx(1 / 1.15)
    close = verify(smile, answer(a=0.0404, **svi))
    assert close["passed"] and 0.05 < close["reward"] < 1.0
    assert close["detail"]["tolerance_ratio"] == pytest.approx(math.sqrt(1.24) / 1.15)
    worse = verify(smile, answer(a=0.05, **svi))
    assert not worse["passed"] and worse["reward"] == pytest.approx(0.05 + 0.95 / math.sqrt(151))


@pytest.mark.parametrize(
    "params,status",
    [
        ({"b": -0.01}, "domain"),
        ({"rho": 1}, "domain"),
        ({"sigma": 0}, "domain"),
        ({"a": -0.02}, "domain"),
        ({"a": 2, "b": 2.001}, "arbitrage"),
        ({"a": 0.001, "b": 0.9, "sigma": 0.01}, "arbitrage"),
    ],
)
def test_task_a_rejects_arbitrage_and_domain(smile, params, status):
    svi = {"a": 0.04, "b": 0, "rho": 0, "m": 0, "sigma": 0.2}
    svi.update(params)
    result = verify(smile, answer(**svi, model_rmse=0))
    assert (result["status"], result["reward"], result["passed"]) == (status, 0.0, False)


def test_task_a_checks_quotes_beyond_grid(smile):
    output = answer(a=0.01, b=0.3, m=1.0, sigma=0.05, rho=0)
    assert verify(smile, output)["status"] == "ok"
    smile["params"]["strikes"].append(100 * math.exp(2))
    smile["params"]["implied_vols"].append(0.2)
    assert verify(smile, output)["status"] == "arbitrage"
