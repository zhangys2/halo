"""Run Python candidates with mandatory resource limits and optional Linux hardening."""

import ctypes as C
import errno
import logging
import os
import platform
import resource
import selectors
import signal
import subprocess
import sys
import sysconfig
import tempfile
import time
from contextlib import suppress
from functools import cache
from pathlib import Path
from typing import Literal, cast, get_args

logger = logging.getLogger(__name__)

_RUNNER = Path(__file__).resolve()
_ENV = {
    **dict.fromkeys(("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"), "1"),
    "OPENBLAS_VERBOSE": "0",
}
_MAX_STDOUT = 1024 * 1024
_MAX_STDERR = 8 * 1024
_EXECUTE = 1
_READ_FILE = 1 << 2
_READ_DIR = 1 << 3
_FS_ABI3 = (1 << 15) - 1
_LIB_DIRS = ("/lib/x86_64-linux-gnu", "/lib64", "/usr/lib/x86_64-linux-gnu", "/usr/local/lib")
_PACKAGE_DIRS = frozenset({"site-packages", "dist-packages"})

# Linux x86-64 syscall numbers (asm/unistd_64.h). Everything else returns EPERM.
# fmt: off
_SYSCALLS = (
    0, 1, 3, 8, 17, 19, 20, 32, 33, 292,             # read/write/close/seek, vectored IO, dup
    2, 4, 5, 6, 21, 79, 89, 217,                   # open, stat, access, cwd, readlink, getdents
    257, 262, 267, 269, 332, 439,                   # *at variants, statx
    9, 10, 11, 12, 25, 28,                         # mmap, mprotect, munmap, brk, mremap, madvise
    7, 23, 270, 271,                                # poll, select, pselect6, ppoll
    13, 14, 15, 131,                                # signal handlers/masks/return and signal stack
    24, 158, 202, 218, 219, 273, 334,                # scheduler yield, TLS, futex, TID and libc setup
    35, 96, 228, 229, 230,                          # clocks and sleeps
    39, 63, 97, 98, 102, 104, 107, 108, 186, 318,    # IDs, system name, process stats and random
    59, 60, 231,                                    # execve (Landlock-gated), exit, exit_group
)
# fmt: on


_Mode = Literal["auto", "strict", "baseline"]
_Level = Literal["hardened", "baseline"]
_Status = Literal["ok", "crash", "timeout"]


class _HardeningError(RuntimeError):
    pass


class _LandlockPath(C.Structure):
    _pack_ = 1
    _fields_ = [("access", C.c_uint64), ("fd", C.c_int32)]


class _Filter(C.Structure):
    _fields_ = [("opcode", C.c_uint16), ("yes", C.c_uint8), ("no", C.c_uint8), ("value", C.c_uint32)]


class _Program(C.Structure):
    _fields_ = [("length", C.c_ushort), ("filters", C.POINTER(_Filter))]


def _checked(result: int, operation: str) -> int:
    if result == -1:
        error = C.get_errno()
        raise OSError(error, f"{operation}: {os.strerror(error)}")
    return result


def _runtime_paths(solution: Path) -> dict[Path, int]:
    paths: dict[Path, int] = {}

    def allow(path: Path, access: int) -> None:
        if path.exists():
            resolved = path.resolve()
            paths[resolved] = paths.get(resolved, 0) | access

    executable = Path(sys.executable)
    allow(executable, _READ_FILE | _EXECUTE)
    allow(Path("/lib64/ld-linux-x86-64.so.2"), _READ_FILE | _EXECUTE)
    allow(executable.parent.parent / "pyvenv.cfg", _READ_FILE)
    allow(solution, _READ_FILE)
    for name in ("/etc/ld.so.cache", "/dev/null", "/dev/urandom"):
        allow(Path(name), _READ_FILE)
    for name in _LIB_DIRS:
        allow(Path(name), _READ_DIR | _READ_FILE)
    libdir = Path(sysconfig.get_config_var("LIBDIR"))
    for library in libdir.glob(f"{sysconfig.get_config_var('LDLIBRARY')}*"):
        allow(library, _READ_FILE)

    stdlib = Path(sysconfig.get_path("stdlib"))
    allow(stdlib, _READ_DIR)
    for path in stdlib.iterdir():
        if path.name not in _PACKAGE_DIRS:
            allow(path, _READ_FILE | (_READ_DIR if path.is_dir() else 0))
    for entry in sys.path:
        path = Path(entry)
        if path.name in _PACKAGE_DIRS and path.is_dir():
            root = path.resolve()
            if root.name in _PACKAGE_DIRS:
                allow(root, _READ_DIR | _READ_FILE)
    return paths


def _apply_landlock(libc: C.CDLL, paths: dict[Path, int]) -> None:
    abi = _checked(libc.syscall(444, None, 0, 1), "query Landlock ABI")
    if abi < 3:
        raise RuntimeError("Sandbox requires Landlock ABI 3 or newer")
    rules = C.c_uint64(_FS_ABI3)
    ruleset = _checked(libc.syscall(444, C.byref(rules), C.sizeof(rules), 0), "create Landlock ruleset")
    try:
        for path, access in paths.items():
            fd = os.open(path, os.O_PATH | os.O_CLOEXEC)
            try:
                rule = _LandlockPath(access, fd)
                _checked(libc.syscall(445, ruleset, 1, C.byref(rule), 0), "add Landlock path")
            finally:
                os.close(fd)
        _checked(libc.syscall(446, ruleset, 0), "enforce Landlock ruleset")
    finally:
        os.close(ruleset)


def _command_filter(syscall: int, *commands: int) -> list[_Filter]:
    # ioctl and fcntl both take an unsigned command in args[1].
    instructions = [_Filter(0x15, 0, 2 + 2 * len(commands), syscall), _Filter(0x20, 0, 0, 24)]
    for command in commands:
        instructions.extend((_Filter(0x15, 0, 1, command), _Filter(0x06, 0, 0, 0x7FFF0000)))
    instructions.append(_Filter(0x06, 0, 0, 0x00050000 | errno.EPERM))
    return instructions


def _apply_seccomp(libc: C.CDLL) -> None:
    # Check the audit architecture before interpreting the syscall number. x32 numbers are not listed.
    instructions = [
        _Filter(0x20, 0, 0, 4),  # Load seccomp_data.arch.
        _Filter(0x15, 1, 0, 0xC000003E),
        _Filter(0x06, 0, 0, 0x80000000),  # KILL_PROCESS.
        _Filter(0x20, 0, 0, 0),  # Load seccomp_data.nr.
        *_command_filter(16, 0x5451),  # ioctl: FIOCLEX.
        *_command_filter(72, 1, 2),  # fcntl: F_GETFD and F_SETFD only.
    ]
    for number in _SYSCALLS:
        instructions.extend((_Filter(0x15, 0, 1, number), _Filter(0x06, 0, 0, 0x7FFF0000)))
    instructions.append(_Filter(0x06, 0, 0, 0x00050000 | errno.EPERM))
    filters = (_Filter * len(instructions))(*instructions)
    program = _Program(len(filters), filters)
    _checked(libc.syscall(317, 1, 0, C.byref(program)), "enforce seccomp filter")


def _apply_limits() -> None:
    for kind, ceiling in (
        (resource.RLIMIT_AS, 2 * 1024**3),
        (resource.RLIMIT_CPU, 12),
        (resource.RLIMIT_NOFILE, 128),
        (resource.RLIMIT_CORE, 0),
    ):
        soft, _ = resource.getrlimit(kind)
        cap = min(ceiling, soft) if soft != resource.RLIM_INFINITY else ceiling
        resource.setrlimit(kind, (cap, cap))


def _apply_hardening(solution: Path) -> None:
    if sys.platform != "linux" or platform.machine() != "x86_64":
        raise RuntimeError("Landlock/seccomp hardening requires Linux x86-64")
    paths = _runtime_paths(solution)
    libc = C.CDLL(None, use_errno=True)
    _checked(libc.prctl(38, 1, 0, 0, 0), "set no_new_privs")
    _apply_landlock(libc, paths)
    _apply_seccomp(libc)


def _launch(report_fd: int, hardened: bool, solution: Path) -> None:
    os.set_inheritable(report_fd, False)
    try:
        _apply_limits()
        if hardened:
            try:
                _apply_hardening(solution)
            except (OSError, RuntimeError, ValueError) as exc:
                os.write(report_fd, b"H" + str(exc).encode()[:512])
                sys.exit(1)
        os.write(report_fd, b"+")
        os.execve(sys.executable, [sys.executable, "-I", str(solution)], _ENV)
    except (OSError, RuntimeError, ValueError) as exc:
        os.write(report_fd, b"E" + str(exc).encode()[:512])
        sys.exit(1)


def _collect_output(proc: subprocess.Popen, deadline: float) -> tuple[bytes, bytes]:
    stdout, stderr = bytearray(), bytearray()
    with selectors.DefaultSelector() as selector:
        selector.register(proc.stdout, selectors.EVENT_READ)
        if proc.stderr is not None:
            selector.register(proc.stderr, selectors.EVENT_READ)
        while selector.get_map():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise subprocess.TimeoutExpired(proc.args, 0)
            for key, _ in selector.select(remaining):
                chunk = os.read(key.fd, 65536)
                if not chunk:
                    selector.unregister(key.fd)
                elif key.fileobj is proc.stdout:
                    stdout.extend(chunk)
                    if len(stdout) > _MAX_STDOUT:
                        raise OverflowError("Candidate exceeded stdout limit")
                else:
                    stderr.extend(chunk)
                    del stderr[:-_MAX_STDERR]
    # Keep the leader's PID reserved until group cleanup, even after it exits.
    while (remaining := deadline - time.monotonic()) > 0:
        if os.waitid(os.P_PID, proc.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is not None:
            return bytes(stdout), bytes(stderr)
        time.sleep(min(0.001, remaining))
    raise subprocess.TimeoutExpired(proc.args, 0)


def _run(source: str, timeout: float, level: _Level) -> tuple[_Status, bytes]:
    if Path(tempfile.gettempdir()).resolve().is_relative_to(_RUNNER.parents[1]):
        raise RuntimeError("Set TMPDIR to a path outside the repository")
    debug = level == "hardened" and os.environ.get("QUANT_SANDBOX_DEBUG") == "1"
    with tempfile.TemporaryDirectory(prefix="quant-") as work:
        solution = Path(work, "solution.py")
        solution.write_text(source, encoding="utf-8")
        cwd = Path(work, "cwd")
        cwd.mkdir()
        read_fd, write_fd = os.pipe()
        try:
            with subprocess.Popen(
                [sys.executable, "-I", str(_RUNNER), str(write_fd), level, str(solution)],
                cwd=cwd,
                env=_ENV,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE if debug else subprocess.DEVNULL,
                pass_fds=(write_fd,),
                start_new_session=True,
            ) as proc:
                os.close(write_fd)
                write_fd = -1
                deadline = time.monotonic() + timeout
                outcome = None
                try:
                    output, stderr = _collect_output(proc, deadline)
                except subprocess.TimeoutExpired:
                    outcome = "timeout", b""
                except OverflowError:
                    outcome = "crash", b""
                finally:
                    with suppress(ProcessLookupError):
                        os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
                report = os.read(read_fd, 514)
                if report.startswith(b"H"):
                    raise _HardeningError(report[1:].decode(errors="replace"))
                if report != b"+":
                    error = report.removeprefix(b"+").removeprefix(b"E").decode(errors="replace")
                    raise RuntimeError(f"Sandbox setup failed: {error or 'launcher did not report readiness'}")
                if outcome is not None:
                    return outcome
                if proc.returncode == 0:
                    return "ok", output
                if level == "hardened":
                    logger.warning(
                        "Hardened candidate exited with code %s; a policy denial is possible", proc.returncode
                    )
                    if stderr:
                        logger.warning("Hardened candidate stderr tail: %r", stderr.decode(errors="replace"))
                return "crash", b""
        finally:
            os.close(read_fd)
            if write_fd != -1:
                os.close(write_fd)


def _get_mode() -> _Mode:
    mode = os.environ.get("QUANT_SANDBOX", "auto")
    if mode not in get_args(_Mode):
        raise ValueError(f"Invalid QUANT_SANDBOX={mode!r}; expected auto, strict or baseline")
    return cast(_Mode, mode)


@cache
def _log_fallback(reason: str) -> None:
    logger.warning("QUANT_SANDBOX=auto: using baseline without file or network isolation (%s)", reason)


def _run_in_mode(source: str, timeout: float, mode: _Mode) -> tuple[_Level, tuple[_Status, bytes]]:
    if mode != "baseline":
        try:
            return "hardened", _run(source, timeout, "hardened")
        except _HardeningError as exc:
            if mode == "strict":
                raise RuntimeError(f"QUANT_SANDBOX=strict: hardening setup failed: {exc}") from exc
            _log_fallback(str(exc))
    return "baseline", _run(source, timeout, "baseline")


def sandbox_level() -> _Level:
    """Return the isolation level selected for a trusted probe in the current mode."""
    level, (status, _) = _run_in_mode("pass", 10, _get_mode())
    if status != "ok":
        raise RuntimeError(f"Sandbox runtime probe failed in {level} mode ({status})")
    return level


def run_candidate(source: str, timeout: float) -> tuple[_Status, bytes]:
    """Return exit status and bounded stdout; raise on required setup failure."""
    return _run_in_mode(source, timeout, _get_mode())[1]


if __name__ == "__main__":
    _launch(int(sys.argv[1]), sys.argv[2] == "hardened", Path(sys.argv[3]))
