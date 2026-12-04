"""macOS sandbox-exec profiles for the two kinds of untrusted process.

    agent shell    the bash commands a model issues during a trial
    candidate      the submitted code, built and run by the judge

Both profiles start from "deny default" plus Apple's `system.sb` (what any
process needs to start: the dynamic loader, a few system services). On top of
that they allow only:

    process-exec, sysctl-read            run programs, read machine facts
    process-fork                         agent shell and builds; NOT a running candidate
    file-read*                           everything except the home directory,
                                         the user's temp directory, keychains,
                                         other volumes, /private/tmp and the
                                         judge's directories (named re-allows)
    file-write*                          the named directories only
    signal, process-info                 processes of the same sandbox only
    System V IPC system calls            denied by number (shmget, semget, msgget, ...)
    network                              nothing; the agent keeps one Unix socket
    ipc-posix-shm                        nothing; a running candidate may open
                                         (not create, not unlink) the buffers
                                         the judge made for it
    mach-lookup "akol.sandbox.<token>"   a name nothing serves: the mark by
                                         which the judge finds every process
                                         of this sandbox (see `sandboxed_pids`)

Everything else is denied by the default: launchd job creation, LaunchServices
(`open`), Apple events, the pasteboard, preference writes, POSIX and System V
shared memory and semaphores, inspecting other processes. In SBPL the last
matching rule wins, so the re-allow lines come after the deny lines.

What this does NOT give (see README, "Sandbox limits"): it is not a
container. System files stay readable, CPU and memory are not limited, and
sandbox-exec is a deprecated Apple tool with no stability promise.
"""

from __future__ import annotations

import ctypes
import os
import platform
import re
import secrets
import shutil
import signal
import subprocess
import time
from pathlib import Path

SANDBOX_EXEC = "/usr/bin/sandbox-exec"
HOME = Path.home()
MARK = "akol.sandbox."
# Programs whose only use inside a sandbox would be to leave it or to reach a
# shared system channel. The operations behind them are denied anyway; this
# makes the failure immediate and visible ("Operation not permitted").
SYSV_SYSCALLS = ["SYS_shmget", "SYS_shmat", "SYS_shmdt", "SYS_shmctl", "SYS_shmsys", "SYS_semget", "SYS_semop", "SYS_semctl",
                 "SYS_semsys", "SYS_msgget", "SYS_msgsnd", "SYS_msgrcv", "SYS_msgctl", "SYS_msgsys"]
DENIED_PROGRAMS = ["/bin/launchctl", "/usr/bin/open", "/usr/bin/osascript", "/usr/bin/pbcopy", "/usr/bin/pbpaste",
                   "/usr/bin/defaults", "/usr/bin/at", "/usr/bin/batch", "/usr/bin/crontab"]


# Why: SBPL strings are double-quoted; a path with a quote or backslash would
# break out of the string, so such paths are refused instead of escaped.
def _q(path: Path | str) -> str:
    text = str(path)
    if '"' in text or "\\" in text:
        raise ValueError(f"path not allowed in a sandbox profile: {text!r}")
    return f'"{text}"'


# Why: macOS reaches /tmp and /var through /private; rules must name the real
# path or they silently do not match.
def real(path: Path | str) -> Path:
    return Path(os.path.realpath(path))


# Why: a process must be able to stat each directory above a path it may read,
# or path lookup fails before the allow rule is ever consulted.
def _ancestors(paths: list[Path]) -> list[Path]:
    seen: list[Path] = []
    for path in paths:
        for parent in path.parents:
            if parent != Path("/") and parent not in seen:
                seen.append(parent)
    return seen


# Why: other programs keep temporary files (some of them sensitive) in the
# per-user temp directory; no untrusted process has a reason to read it.
def _user_temp_dirs() -> list[Path]:
    try:
        return [real(os.confstr(65537))]  # _CS_DARWIN_USER_TEMP_DIR (Python has no name for it)
    except (ValueError, OSError, TypeError):
        return []


def _profile(*, read: list[Path], write: list[Path], socket: Path | None, private: list[Path], fork: bool, buffers: bool) -> str:
    # Both spellings of each read path: a symlinked directory must be readable
    # as a link and as its target.
    read = list(dict.fromkeys(q for p in read for q in (Path(os.path.abspath(p)), real(p))))
    write = [real(p) for p in write]
    home = real(HOME)
    token = secrets.token_hex(5)
    lines = [
        "(version 1)",
        "(deny default)",
        '(import "system.sb")',
        f'(allow mach-lookup (global-name "{MARK}{token}"))',
        "(allow process-exec*)",
        "(deny process-exec* " + " ".join(f"(literal {_q(p)})" for p in DENIED_PROGRAMS) + ")",
        "(allow sysctl-read)",
        "; signals to, and inspection of, processes of this sandbox only",
        "(allow signal (target same-sandbox))",
        # `(deny process-info* (target others))` alone does not deny anything
        # (system.sb allows process-info): deny all, then re-allow our own.
        "(deny process-info*)",
        "(allow process-info* (target self))",
        "(allow process-info* (target same-sandbox))",
        # System V IPC: the sandbox operations (ipc-sysv*) do not stop a
        # process from CREATING a segment or semaphore set, and the existence
        # of a key is readable by another process. Deny the system calls.
        "(deny syscall-unix (syscall-number " + " ".join(SYSV_SYSCALLS) + "))",
    ]
    if fork:
        lines.append("(allow process-fork)")
    if socket is not None:
        lines.append("; network: only the judge's socket")
        lines.append(f"(allow network-outbound (remote unix-socket (path-literal {_q(real(socket))})))")
    if buffers:
        lines += [
            "; the judge's shared buffers: open and map only (inputs read-only)",
            f'(allow ipc-posix-shm-read-data ipc-posix-shm-read-metadata (ipc-posix-name-regex #"^/akol-{token}-[io][0-9]+$"))',
            f'(allow ipc-posix-shm-write-data (ipc-posix-name-regex #"^/akol-{token}-o[0-9]+$"))',
        ]
    lines += [
        "; writes: only the listed directories",
        '(allow file-write* (literal "/dev/null") (literal "/dev/tty") (literal "/dev/dtracehelper"))',
    ]
    lines += [f"(allow file-write* (subpath {_q(p)}))" for p in write]
    lines += [
        "; reads: nothing under the home directory or the user's temp directory except the listed directories",
        "(allow file-read*)",
        f"(deny file-read* (subpath {_q(home)}))",
    ]
    lines += [f"(deny file-read* (subpath {_q(p)}))" for p in _user_temp_dirs()]
    lines += [
        "; nor keychains, other volumes, or other trials' directories in /tmp",
        '(deny file-read* (subpath "/Library/Keychains") (subpath "/private/var/db") (subpath "/Volumes") (subpath "/private/tmp"))',
    ]
    # The judge's own directories, wherever they are (they need not be under home).
    lines += [f"(deny file-read* (subpath {_q(q)}))" for p in private for q in dict.fromkeys((Path(os.path.abspath(p)), real(p)))]
    # Directories above an allowed path may be stat'ed (not listed, not read).
    lines += [f"(allow file-read-metadata (literal {_q(p)}))" for p in _ancestors(read + write)]
    lines += [f"(allow file-read* (subpath {_q(p)}))" for p in read + write]
    return "\n".join(lines) + "\n"


# Why: the judge needs the profile's mark to find the sandbox's processes and
# to name its shared buffers; the profile text is the one thing every caller
# already holds.
def token_of(profile: str) -> str:
    match = re.search(re.escape(MARK) + r"([0-9a-f]+)", profile)
    if not match:
        raise ValueError("not a profile made by akolbench.sandbox")
    return match.group(1)


# Why: the toolchain a track needs (the Python environment with NumPy/Numba)
# may sit under the home directory; it must be readable or nothing imports.
# A uv venv links to an interpreter under ~/.local/share/uv, hence realpath.
def toolchain_dirs(python_env: Path | None) -> list[Path]:
    if python_env is None:
        return []
    dirs = [python_env]
    link = python_env / "bin" / "python"
    if link.is_symlink():
        # e.g. ~/.local/share/uv/python/cpython-3.12-.../bin/python3.12, where
        # the cpython-3.12-... directory may itself be a link to a patch version.
        dirs.append(Path(os.readlink(link)).parent.parent)
    return dirs


def agent_profile(*, workspace: Path, tmp: Path, home: Path, socket: Path, toolchain: list[Path], private: list[Path]) -> str:
    """Profile for the agent's shell: write to workspace/tmp/home, talk to the judge.
    `private` lists judge directories (tasks, records) that must not be readable."""
    return _profile(read=[*toolchain, socket.parent], write=[workspace, tmp, home], socket=socket, private=private,
                    fork=True, buffers=False)


def candidate_profile(*, tree: Path, scratch: Path, toolchain: list[Path], build: bool, private: list[Path],
                      read_only: list[Path] | None = None) -> str:
    """Profile for submitted code. While building it may write the tree (object
    files, the binary) and start processes (the compiler does). While running
    it may write only its scratch directory, may not fork (so every thread it
    has is in the one process the judge can stop), and may open the judge's
    shared buffers. `read_only` adds directories it may read but not write
    (the judge's manifest directory)."""
    write = [scratch, tree] if build else [scratch]
    read = [*toolchain] if build else [*toolchain, tree]
    read += list(read_only or [])
    return _profile(read=read, write=write, socket=None, private=private, fork=build, buffers=not build)


def available() -> bool:
    return shutil.which(SANDBOX_EXEC) is not None


# Why: one place builds the wrapped command line, so no caller can forget the
# sandbox. The profile is passed inline (-p): there is no profile file for the
# sandboxed process to go looking for.
def wrap(profile: str, argv: list[str]) -> list[str]:
    if not available():
        raise RuntimeError(
            "sandbox-exec not found: refusing to run untrusted code unsandboxed. "
            "On Linux the judge needs a container backend (not implemented)."
        )
    return [SANDBOX_EXEC, "-p", profile, *argv]


_developer: tuple[Path, Path] | None | bool = False


# Why: /usr/bin/python3, clang++, make ... are xcrun shims. xcrun writes a
# cache file into the per-user temp directory (it ignores TMPDIR), which both
# profiles deny, so every call printed "couldn't create cache file". The real
# tools are found once here, outside the sandbox, and put first on PATH with
# SDKROOT set, so no shim (and no xcrun lookup) runs inside the sandbox. The
# temp directory stays closed.
def _developer_dirs() -> tuple[Path, Path] | None:
    global _developer
    if _developer is False:
        _developer = None
        try:
            dev = Path(subprocess.run(["/usr/bin/xcode-select", "-p"], capture_output=True, text=True, timeout=30).stdout.strip())
            sdk = Path(subprocess.run(["/usr/bin/xcrun", "--show-sdk-path"], capture_output=True, text=True, timeout=30).stdout.strip())
            if (dev / "usr" / "bin").is_dir() and sdk.is_dir():
                _developer = (dev / "usr" / "bin", sdk)
        except (OSError, subprocess.SubprocessError):
            pass
    return _developer  # type: ignore[return-value]


# Why: the untrusted process gets a small fixed environment, never a copy of
# ours: the runner's environment holds the API key.
def clean_env(*, home: Path, tmp: Path, path_prefix: list[Path] | None = None, extra: dict[str, str] | None = None) -> dict[str, str]:
    developer = _developer_dirs()
    tools = [str(developer[0])] if developer else []
    path = [str(p) for p in (path_prefix or [])] + tools + ["/usr/bin", "/bin", "/usr/sbin", "/sbin", "/opt/homebrew/bin"]
    env = {
        "PATH": ":".join(path),
        "HOME": str(home),
        "TMPDIR": str(tmp),
        "LANG": "en_US.UTF-8",
        "PAGER": "cat",
        "MANPAGER": "cat",
        "TERM": "dumb",
    }
    if developer:
        env["SDKROOT"] = str(developer[1])
    env.update(extra or {})
    return env


# ------------------------------------------------- finding a sandbox's processes

_SANDBOX_FILTER_GLOBAL_NAME = 2
_SANDBOX_CHECK_NO_REPORT = 0x40000000
_libs: dict[str, ctypes.CDLL] = {}


def _lib(name: str) -> ctypes.CDLL:
    if name not in _libs:
        _libs[name] = ctypes.CDLL(name, use_errno=True)
    return _libs[name]


# Why: sandbox_check(pid, operation, filter, name) is variadic. On arm64 macOS
# variadic arguments are passed on the stack and ctypes passes them in
# registers, so the five unused register slots are filled with padding and the
# name lands where the callee looks for it. On x86-64 the two conventions agree.
def _may_look_up(pid: int, name: str) -> bool:
    check = _lib("/usr/lib/libsandbox.1.dylib").sandbox_check
    check.restype = ctypes.c_int
    flags = _SANDBOX_FILTER_GLOBAL_NAME | _SANDBOX_CHECK_NO_REPORT
    if platform.machine() == "arm64":
        check.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int] + [ctypes.c_void_p] * 5 + [ctypes.c_char_p]
        return check(pid, b"mach-lookup", flags, None, None, None, None, None, name.encode()) == 0
    check.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p]
    return check(pid, b"mach-lookup", flags, name.encode()) == 0


def _all_pids() -> list[int]:
    libproc = _lib("/usr/lib/libproc.dylib")
    buffer = (ctypes.c_int * 16384)()
    count = libproc.proc_listallpids(buffer, ctypes.sizeof(buffer))
    return [pid for pid in buffer[: max(count, 0)] if pid > 1]


# Why: a process can leave its process group (setsid), its parent (double
# fork) and its directory, but not its sandbox. A process belongs to the
# sandbox with this token if it may look up the token's name (only that
# profile allows it) and may NOT look up a name no profile allows (which
# rules out unsandboxed processes and other programs' permissive sandboxes).
def sandboxed_pids(token: str) -> list[int]:
    mine, control = MARK + token, MARK + "control." + secrets.token_hex(4)
    return [pid for pid in _all_pids() if pid != os.getpid() and _may_look_up(pid, mine) and not _may_look_up(pid, control)]


def _signal_all(pids: list[int], signum: int) -> None:
    for pid in pids:
        try:
            os.kill(pid, signum)
        except (ProcessLookupError, PermissionError):
            pass


# Why: nothing an untrusted command started may survive it: a leftover
# process would load the machine during a later timing (this trial's or the
# next one's). Repeats because a process can fork while the list is read.
def kill_sandbox(token: str, rounds: int = 20) -> int:
    killed = 0
    for _ in range(rounds):
        pids = sandboxed_pids(token)
        if not pids:
            break
        killed += len(pids)
        _signal_all(pids, signal.SIGKILL)
        time.sleep(0.02)
    return killed


# Why: while the judge times something, the agent's own processes must not
# run (a spinning helper started before `./bench submit` would slow the
# baseline). Stopped processes cannot fork, so two quiet rounds are enough.
def freeze(token: str) -> list[int]:
    stopped: list[int] = []
    for _ in range(10):
        fresh = [pid for pid in sandboxed_pids(token) if pid not in stopped]
        if not fresh:
            break
        _signal_all(fresh, signal.SIGSTOP)
        stopped += fresh
    return stopped


def thaw(pids: list[int]) -> None:
    _signal_all(pids, signal.SIGCONT)


_tick_seconds: float | None = None


def _mach_ticks_to_seconds() -> float:
    class Timebase(ctypes.Structure):
        _fields_ = [("numer", ctypes.c_uint32), ("denom", ctypes.c_uint32)]

    info = Timebase()
    _lib("/usr/lib/libSystem.B.dylib").mach_timebase_info(ctypes.byref(info))
    return info.numer / info.denom / 1e9


# Why: the judge checks that a process it stopped really used no CPU while
# another was timed. proc_pid_rusage reports user and system time of all the
# process's threads, in Mach time units.
def cpu_seconds(pid: int) -> float | None:
    class Rusage(ctypes.Structure):  # rusage_info_v0
        _fields_ = [("uuid", ctypes.c_uint8 * 16), ("user", ctypes.c_uint64), ("system", ctypes.c_uint64),
                    ("rest", ctypes.c_uint64 * 9)]

    usage = Rusage()
    if _lib("/usr/lib/libproc.dylib").proc_pid_rusage(ctypes.c_int(pid), ctypes.c_int(0), ctypes.byref(usage)) != 0:
        return None
    global _tick_seconds
    if _tick_seconds is None:
        _tick_seconds = _mach_ticks_to_seconds()
    return (usage.user + usage.system) * _tick_seconds


# Why: one way to end an untrusted process tree, used after every command,
# build and candidate: its process group first, then whatever left the group.
def reap(process: subprocess.Popen, profile: str) -> None:
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass
    kill_sandbox(token_of(profile))


# Why: convenience for callers that just want output and an exit code. The
# whole process tree is killed when the command returns or times out, so no
# child keeps running.
def run(profile: str, argv: list[str], *, cwd: Path, env: dict[str, str], timeout: float) -> subprocess.CompletedProcess:
    process = subprocess.Popen(
        wrap(profile, argv),
        cwd=cwd,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    try:
        out, _ = process.communicate(timeout=timeout)
        return subprocess.CompletedProcess(argv, process.returncode, out.decode("utf-8", "replace"))
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        out, _ = process.communicate()
        return subprocess.CompletedProcess(argv, -9, out.decode("utf-8", "replace") + "\n[timed out]")
    finally:
        reap(process, profile)
