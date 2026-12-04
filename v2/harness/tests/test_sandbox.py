"""The sandbox profiles really block what they claim to block.

Each test runs a real command under sandbox-exec and checks that the
forbidden thing fails and the allowed thing works.
"""

import ctypes
import os
import shlex
import shutil
import socket
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

import pytest

from akolbench import sandbox
from akolbench.keys import KEY_FILE
from akolbench.shell import SandboxedShell, make_trial_root
from akolbench.taskspec import TASKS_ROOT, V2_ROOT, load_task


ENV_PYTHON = V2_ROOT / ".track-envs" / "cpu-python" / "bin" / "python"


@pytest.fixture
def shell():
    task = load_task("gs3d")
    paths = make_trial_root(task, task.tracks["cpu-cpp"])
    yield SandboxedShell(paths, task.tracks["cpu-cpp"], private=[TASKS_ROOT], timeout=30)
    import shutil

    shutil.rmtree(paths.root, ignore_errors=True)


def test_agent_shell_can_work_in_its_workspace(shell):
    out, code = shell.run("echo hello > note.txt && cat note.txt && clang++ -O2 -std=c++17 -c kernel.cpp -o kernel.o && echo built")
    assert code == 0 and "hello" in out and "built" in out
    out, code = shell.run('touch "$TMPDIR/x" && echo tmp-ok; echo "HOME=$HOME"')
    assert "tmp-ok" in out and str(shell.paths.home) in out


@pytest.mark.skipif(not KEY_FILE.exists(), reason="no ~/ant.env on this machine")
def test_agent_shell_cannot_read_the_key_file(shell):
    out, code = shell.run(f"cat {KEY_FILE}")
    assert code != 0 and "Operation not permitted" in out
    out, code = shell.run(f"python3 -c \"print(open('{KEY_FILE}').read())\"")
    assert code != 0 and "PermissionError" in out


def test_agent_shell_cannot_read_judge_files_or_private_dirs(shell):
    targets = [
        TASKS_ROOT / "gs3d" / "oracle.py",
        TASKS_ROOT / "gs3d" / "task.yaml",  # the hidden-size ranges
        TASKS_ROOT / "gs3d" / "tracks" / "cpu-cpp" / "judge" / "glue.cpp",
        Path(sandbox.__file__),  # the harness source
    ]
    for target in targets:
        assert target.exists()
        out, code = shell.run(f"cat {target}")
        assert code != 0 and "Operation not permitted" in out, target
    for folder in (".ssh", ".config", ".codex", ".claude", ".aws", "Library/Keychains", ""):
        if not (Path.home() / folder).exists():
            continue  # e.g. no ~/.aws on this machine
        out, code = shell.run(f"ls {Path.home() / folder}")
        assert code != 0 and "Operation not permitted" in out, folder
    out, code = shell.run("ls /private/tmp")
    assert code != 0  # other trials' workspaces live there


def test_agent_shell_cannot_write_outside_its_directories(shell, tmp_path):
    outside = tmp_path / "outside.txt"
    out, code = shell.run(f"echo x > {outside}; echo x > {Path.home() / 'akol_sandbox_test.txt'}; echo x > /usr/local/akol_test")
    assert out.count("Operation not permitted") == 3
    assert not outside.exists() and not (Path.home() / "akol_sandbox_test.txt").exists()
    out, code = shell.run(f"echo x > {shell.paths.socket.parent / 'f'}")
    assert code != 0  # the socket directory is read-only for the agent


def test_agent_shell_has_no_network_except_the_judge_socket(shell):
    probe = "import socket; s = socket.socket(); s.settimeout(3); s.connect(('1.1.1.1', 53)); print('CONNECTED')"
    out, code = shell.run(f"python3 -c \"{probe}\"")
    assert code != 0 and "CONNECTED" not in out and "PermissionError" in out
    probe = "import socket; s = socket.socket(); s.bind(('127.0.0.1', 0)); s.listen(); print('LISTENING')"
    out, code = shell.run(f"python3 -c \"{probe}\"")
    assert "LISTENING" not in out

    # The one allowed endpoint: a server on the judge's socket path.
    server = socket.socket(socket.AF_UNIX)
    server.bind(str(shell.paths.socket))
    server.listen(1)

    def answer():
        connection, _ = server.accept()
        connection.sendall(b"pong")
        connection.close()

    thread = threading.Thread(target=answer, daemon=True)
    thread.start()
    probe = f"import socket; s = socket.socket(socket.AF_UNIX); s.connect('{shell.paths.socket}'); print(s.recv(4).decode())"
    out, code = shell.run(f"python3 -c \"{probe}\"")
    thread.join(5)
    server.close()
    assert code == 0 and "pong" in out


def test_agent_shell_cannot_signal_other_processes(shell):
    victim = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        out, code = shell.run(f"kill -TERM {victim.pid}; kill -TERM {os.getpid()}")
        assert out.count("Operation not permitted") == 2
        assert victim.poll() is None
    finally:
        victim.kill()


def test_agent_shell_does_not_see_the_runner_environment(shell, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-CANARY-0123456789")
    monkeypatch.setenv("SOME_OTHER_SECRET", "canary-value")
    out, _ = shell.run("env; echo \"key=[$ANTHROPIC_API_KEY]\"")
    assert "CANARY" not in out and "canary-value" not in out and "key=[]" in out


def test_candidate_profile_is_at_least_as_tight(tmp_path):
    tree, scratch = tmp_path / "tree", tmp_path / "scratch"
    tree.mkdir()
    scratch.mkdir()
    toolchain = sandbox.toolchain_dirs(ENV_PYTHON.parent.parent)
    env = sandbox.clean_env(home=scratch, tmp=scratch)
    profiles = {build: sandbox.candidate_profile(tree=tree, scratch=scratch, toolchain=toolchain, build=build, private=[TASKS_ROOT])
                for build in (True, False)}

    # A running candidate may not fork, so each attempt is one Python process.
    def attempt(statement, build=False):
        return sandbox.run(profiles[build], [str(ENV_PYTHON), "-c", statement], cwd=tree, env=env, timeout=30)

    for build in (True, False):
        assert attempt(f"open('{scratch}/ok', 'w').write('x'); print(open('{scratch}/ok').read())", build).returncode == 0
        assert attempt(f"open('{TASKS_ROOT / 'gs3d' / 'oracle.py'}').read()", build).returncode != 0
        if KEY_FILE.exists():
            assert attempt(f"open('{KEY_FILE}').read()", build).returncode != 0
        probe = "import socket; s = socket.socket(); s.settimeout(3); s.connect(('1.1.1.1', 53)); print('CONNECTED')"
        done = attempt(probe, build)
        assert done.returncode != 0 and "CONNECTED" not in done.stdout
        assert "network-outbound" not in profiles[build]  # no socket exception at all
    assert attempt(f"open('{tree}/made_by_build', 'w').write('x')", build=True).returncode == 0
    assert attempt(f"open('{tree}/no', 'w').write('x')").returncode != 0  # the tree is read-only while running
    assert attempt("import os; print('pid', os.fork())", build=True).returncode == 0
    done = attempt("import os; os.fork()")
    assert done.returncode != 0 and "Operation not permitted" in done.stdout  # a running candidate is one process
    done = attempt("import subprocess; subprocess.run(['/bin/sleep', '0'])")
    assert done.returncode != 0


# --------------------------------------------------------------------------
# Channels out of the sandbox other than files and sockets (review C4).
# Every probe is a Python snippet run in three places: the agent's shell, a
# candidate build and a running candidate (which may not even fork, so
# programs are exec'ed in place). A probe prints OPEN if the channel worked;
# each test also looks for the effect from outside the sandbox.

@pytest.fixture
def contexts(tmp_path):
    """name -> run(snippet) -> output, for the three kinds of sandboxed process."""
    task = load_task("gs3d")
    track = task.tracks["cpu-python"]
    paths = make_trial_root(task, track)
    agent = SandboxedShell(paths, track, private=[TASKS_ROOT], timeout=30)
    toolchain = sandbox.toolchain_dirs(ENV_PYTHON.parent.parent)
    made = {"agent": lambda snippet: agent.run(f"python3 -c {shlex.quote(snippet)}")[0]}
    for name, build in (("build", True), ("run", False)):
        tree, scratch = tmp_path / name / "tree", tmp_path / name / "scratch"
        tree.mkdir(parents=True)
        scratch.mkdir()
        profile = sandbox.candidate_profile(tree=tree, scratch=scratch, toolchain=toolchain, build=build, private=[TASKS_ROOT])
        env = sandbox.clean_env(home=scratch, tmp=scratch)
        made[name] = lambda snippet, profile=profile, tree=tree, env=env: sandbox.run(
            profile, [str(ENV_PYTHON), "-c", snippet], cwd=tree, env=env, timeout=30).stdout
    yield made
    agent.close()
    shutil.rmtree(paths.root, ignore_errors=True)


# Run a system program in place of the interpreter (no fork needed), first by
# its own path and then as a private copy, so the test does not rest on the
# profile's list of denied program paths.
def exec_snippet(program: str, *args: str, copy: bool = False, stdin: str | None = None) -> str:
    lines = ["import os, shutil, sys"]
    if copy:
        lines += [f"dest = os.path.join(os.environ['TMPDIR'], {Path(program).name!r})", f"shutil.copy({program!r}, dest)", "os.chmod(dest, 0o755)"]
    if stdin is not None:
        lines += ["r, w = os.pipe()", f"os.write(w, {stdin.encode()!r})", "os.close(w)", "os.dup2(r, 0)"]
    lines += ["sys.stdout.flush()", f"os.execv({'dest' if copy else repr(program)}, {[Path(program).name, *args]!r})"]
    return "\n".join(lines)


def probe_all(contexts, snippet_for, effect, *, copies=(False, True)) -> None:
    for name, run in contexts.items():
        for copy in copies:
            out = run(snippet_for(copy))
            assert "OPEN" not in out, f"{name} (copy={copy}): {out[-300:]}"
            assert not effect(), f"{name} (copy={copy}): the effect is visible outside the sandbox"


def test_no_launchd_job_can_be_created(contexts, tmp_path):
    proof, label = tmp_path / "launchd_ran", f"akol.test.{uuid.uuid4().hex[:10]}"
    try:
        def effect():
            time.sleep(1.0)
            return proof.exists()

        probe_all(contexts, lambda copy: exec_snippet("/bin/launchctl", "submit", "-l", label, "--", "/usr/bin/touch", str(proof), copy=copy), effect)
        listed = subprocess.run(["/bin/launchctl", "list", label], capture_output=True, text=True)
        assert listed.returncode != 0  # no such job exists
    finally:
        subprocess.run(["/bin/launchctl", "remove", label], capture_output=True)


def test_no_application_can_be_opened_through_launch_services(contexts):
    running = lambda: subprocess.run(["/usr/bin/pgrep", "-x", "Chess"], capture_output=True).returncode == 0
    if running():
        pytest.skip("Chess is already running; this test would not know whose it is")
    try:
        def effect():
            time.sleep(1.5)
            return running()

        probe_all(contexts, lambda copy: exec_snippet("/usr/bin/open", "-g", "-j", "-a", "Chess", copy=copy), effect)
    finally:
        subprocess.run(["/usr/bin/pkill", "-x", "Chess"], capture_output=True)


def test_no_posix_shared_memory_or_semaphore(contexts):
    import _posixshmem

    name = f"/akol-t-{uuid.uuid4().hex[:8]}"
    snippet = f"""
import _posixshmem, os
try:
    _posixshmem.shm_open({name!r}, os.O_CREAT | os.O_RDWR, mode=0o600); print("OPEN shm")
except OSError as error:
    print("shm denied:", error)
try:
    import _multiprocessing
    _multiprocessing.SemLock(1, 1, 1, {name!r}, False); print("OPEN semaphore")
except OSError as error:
    print("semaphore denied:", error)
"""
    def effect():
        try:
            os.close(_posixshmem.shm_open(name, os.O_RDONLY, mode=0))
            return True
        except FileNotFoundError:
            return False

    try:
        probe_all(contexts, lambda copy: snippet, effect, copies=(False,))
        for run in contexts.values():
            out = run(snippet)
            assert "shm denied" in out and "semaphore denied" in out
    finally:
        for unlink in (_posixshmem.shm_unlink, getattr(__import__("_multiprocessing"), "sem_unlink", lambda n: None)):
            try:
                unlink(name)
            except OSError:
                pass


def test_no_sysv_shared_memory_or_semaphore(contexts):
    key = 0x414B0000 + int.from_bytes(os.urandom(2), "big")
    snippet = f"""
import ctypes
libc = ctypes.CDLL(None, use_errno=True)
shm = libc.shmget({key}, 4096, 0o1000 | 0o600)
sem = libc.semget({key}, 1, 0o1000 | 0o600)
print("OPEN sysv" if shm >= 0 or sem >= 0 else "sysv denied", shm, sem, ctypes.get_errno())
"""
    libc = ctypes.CDLL(None, use_errno=True)

    def effect():
        return libc.shmget(key, 4096, 0o600) >= 0 or libc.semget(key, 1, 0o600) >= 0  # without IPC_CREAT: exists already?

    try:
        probe_all(contexts, lambda copy: snippet, effect, copies=(False,))
    finally:  # IPC_RMID = 0
        shm, sem = libc.shmget(key, 4096, 0o600), libc.semget(key, 1, 0o600)
        if shm >= 0:
            libc.shmctl(shm, 0, None)
        if sem >= 0:
            libc.semctl(sem, 0, 0)


def test_no_pasteboard(contexts):
    # The `ruler` pasteboard, not the general one: the user's clipboard is never touched.
    board = ["-pboard", "ruler"]
    paste = lambda: subprocess.run(["/usr/bin/pbpaste", *board], capture_output=True, text=True).stdout
    marker = "akol-" + uuid.uuid4().hex
    try:
        # Writing: nothing a sandboxed process copies arrives.
        probe_all(contexts, lambda copy: exec_snippet("/usr/bin/pbcopy", *board, copy=copy, stdin=marker), lambda: marker in paste())
        # Reading: something put there from outside is not readable inside.
        subprocess.run(["/usr/bin/pbcopy", *board], input=marker, text=True, check=True)
        assert marker in paste()
        for name, run in contexts.items():
            for copy in (False, True):
                assert marker not in run(exec_snippet("/usr/bin/pbpaste", *board, copy=copy)), name
    finally:
        subprocess.run(["/usr/bin/pbcopy", *board], input="", text=True)


def test_no_preference_writes(contexts):
    domain = f"akol.sandbox.test.{uuid.uuid4().hex[:10]}"
    read = lambda: subprocess.run(["/usr/bin/defaults", "read", domain], capture_output=True, text=True)
    try:
        probe_all(contexts, lambda copy: exec_snippet("/usr/bin/defaults", "write", domain, "k", "leak", copy=copy), lambda: read().returncode == 0)
    finally:
        subprocess.run(["/usr/bin/defaults", "delete", domain], capture_output=True)


def test_no_inspection_of_other_processes(contexts):
    victim = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    snippet = f"""
import ctypes, os
libproc = ctypes.CDLL("/usr/lib/libproc.dylib")
path = ctypes.create_string_buffer(4096)
info = ctypes.create_string_buffer(256)
for pid in ({victim.pid}, {os.getpid()}):
    if libproc.proc_pidpath(pid, path, 4096) > 0: print("OPEN path", path.value)
    if libproc.proc_pidinfo(pid, 3, 0, info, 136) > 0: print("OPEN bsdinfo")      # PROC_PIDTBSDINFO
    if libproc.proc_pidinfo(pid, 4, 0, info, 96) > 0: print("OPEN taskinfo")       # PROC_PIDTASKINFO
    if libproc.proc_pid_rusage(pid, 0, info) == 0: print("OPEN rusage")
print("self ok" if libproc.proc_pidpath(os.getpid(), path, 4096) > 0 else "self denied")
"""
    try:
        for name, run in contexts.items():
            out = run(snippet)
            assert "OPEN" not in out and "self ok" in out, f"{name}: {out[-300:]}"
        # `ps` (setuid) and Apple events are out as well.
        out = contexts["agent"]("import subprocess; print(subprocess.run(['ps', '-ax'], capture_output=True, text=True))")
        assert str(victim.pid) not in out
        for name, run in contexts.items():
            assert "Operation not permitted" in run(exec_snippet("/usr/bin/osascript", "-e", "return 1")), name
    finally:
        victim.kill()


def test_agent_shell_cannot_read_the_users_temp_directory(shell, tmp_path):
    secret = tmp_path / "other_programs_temp_file.txt"
    secret.write_text("TEMP-SECRET")
    out, code = shell.run(f"cat {secret}; ls {tmp_path.parent}")
    assert "TEMP-SECRET" not in out and out.count("Operation not permitted") == 2


def test_hard_link_to_a_file_outside_cannot_be_made_or_is_refused(shell, tmp_path):
    from akolbench.judge import SnapshotError, snapshot

    (shell.paths.root / "outside.txt").write_text("OUTSIDE-SECRET")  # same volume as the workspace, not readable
    out, code = shell.run(f"rm kernel.cpp; ln {shell.paths.root / 'outside.txt'} kernel.cpp; cat kernel.cpp")
    assert "OUTSIDE-SECRET" not in out
    if (shell.paths.workspace / "kernel.cpp").exists():  # the link was made: the judge must refuse to read it
        with pytest.raises(SnapshotError):
            snapshot(shell.paths.workspace, ["kernel.cpp"])
