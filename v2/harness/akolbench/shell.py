"""The agent's side of a trial: its workspace and its sandboxed shell.

A trial gets a private root in /private/tmp:

    <root>/ws     the workspace: spec.md, BUILD.md, the editable baseline
                  files, read-only helper files, and the `bench` client
    <root>/tmp    TMPDIR for the agent's commands
    <root>/home   an empty HOME
    <root>/sock   holds the judge's Unix socket (not writable by the agent)

Every command a model issues runs as `sandbox-exec ... /bin/bash -c <command>`
with a small fixed environment. The API key is in the runner's environment
only and is never part of that environment.
"""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

from . import sandbox
from .taskspec import V2_ROOT, Task, Track

BENCH_CLIENT = Path(__file__).parent / "bench_client.py"
# Every agent command (so every `./bench ...`) is killed after this long. The
# judge answers every request well before it (judge.REQUEST_* constants).
COMMAND_TIMEOUT_SECONDS = 900.0


@dataclass
class TrialRoot:
    root: Path
    workspace: Path
    tmp: Path
    home: Path
    socket: Path


# Why: a short path under /private/tmp keeps the socket path below the
# 104-byte limit of Unix sockets and outside the user's home directory.
def make_trial_root(task: Task, track: Track) -> TrialRoot:
    root = sandbox.real(tempfile.mkdtemp(prefix="akol-", dir="/private/tmp"))
    paths = TrialRoot(root, root / "ws", root / "tmp", root / "home", root / "sock" / "judge.sock")
    for folder in (paths.workspace, paths.tmp, paths.home, paths.socket.parent):
        folder.mkdir()
    workspace = paths.workspace
    (workspace / "spec.md").write_text(task.spec_text, encoding="utf-8")
    (workspace / "BUILD.md").write_text(track.instructions, encoding="utf-8")
    for name in [*track.editable, *track.visible]:
        target = workspace / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(track.baseline_dir / name, target)
    shutil.copy(BENCH_CLIENT, workspace / "bench")
    (workspace / "bench").chmod(0o755)
    (workspace / ".bench_socket").write_text(str(paths.socket), encoding="utf-8")
    return paths


class SandboxedShell:
    """Runs one bash command at a time inside the agent sandbox."""

    # `private`: judge directories (the tasks root, the trial's record) that the
    # agent must not read even if they are not under the home directory.
    def __init__(self, paths: TrialRoot, track: Track, *, private: list[Path] | None = None, timeout: float = COMMAND_TIMEOUT_SECONDS) -> None:
        self.paths, self.timeout = paths, timeout
        python_env = (V2_ROOT / track.python_env) if track.python_env else None
        toolchain = sandbox.toolchain_dirs(python_env)
        self.profile = sandbox.agent_profile(
            workspace=paths.workspace, tmp=paths.tmp, home=paths.home, socket=paths.socket, toolchain=toolchain,
            private=[V2_ROOT, *(private or [])],
        )
        self.token = sandbox.token_of(self.profile)
        prefix = [python_env / "bin"] if python_env else []
        self.env = sandbox.clean_env(home=paths.home, tmp=paths.tmp, path_prefix=prefix)

    # Why: returns (output, exit code) and never raises, so every scaffold
    # sees the same thing for a failed, hung or killed command. Whatever the
    # command started is killed when it returns (also on success): a process
    # left in the background would load the machine during a later timing.
    def run(self, command: str) -> tuple[str, int]:
        process = subprocess.Popen(
            sandbox.wrap(self.profile, ["/bin/bash", "-c", command]),
            cwd=self.paths.workspace,
            env=self.env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            out, _ = process.communicate(timeout=self.timeout)
            return out.decode("utf-8", "replace"), process.returncode
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            out, _ = process.communicate()
            return out.decode("utf-8", "replace") + f"\n[command killed after {self.timeout:.0f} s]", -9
        finally:
            sandbox.reap(process, self.profile)

    # Why: called when the trial ends; nothing of this sandbox may outlive it.
    def close(self) -> int:
        return sandbox.kill_sandbox(self.token)
