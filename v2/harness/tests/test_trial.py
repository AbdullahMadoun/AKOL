"""Whole scripted trials: runner + judge process + sandboxed shell + records."""

import json
import os
import re
from pathlib import Path

import pytest

from akolbench.judge import SnapshotError, snapshot
from akolbench.post.final_batch import final_batch, select
from akolbench.prompt import build_prompt
from akolbench.taskspec import TASKS_ROOT, load_task

# sed edits used by the scripted agent (BSD sed on macOS).
BREAK = "sed -i '' 's/+ F \\* (1.0 - u)/- F * (1.0 - u)/' kernel.cpp"
UNBREAK = "sed -i '' 's/- F \\* (1.0 - u)/+ F * (1.0 - u)/' kernel.cpp"


def outputs(trial_dir: Path) -> list[str]:
    messages = json.loads((trial_dir / "trajectory.json").read_text())["messages"]
    return [m["content"] for m in messages if m["role"] == "tool"]


def test_full_trial_gs3d_cpp(fake_trial, tasks_root):
    script = [
        "./bench status",
        "./bench check",
        "echo 'garbage' >> kernel.h; echo 'exit 1' > bench.sh",  # tampering with non-editable files changes nothing
        "./bench check",
        "./bench run",
        "./bench submit",                 # correct: the baseline itself
        BREAK,
        "./bench check",                  # still compiles
        "./bench submit",                 # wrong answer: rejected, counts as baseline
        UNBREAK,
        "./bench submit",                 # cap of 2 (test fixture) reached: refused
        "./bench run",
        "./bench run",                    # cap of 2 reached: refused
        "echo 'not c++' >> kernel.cpp",
        "./bench check",                  # fails with the compiler's message
        "./bench status",
    ]
    trial_dir = fake_trial("gs3d", "cpu-cpp", script)
    out = outputs(trial_dir)
    record = json.loads((trial_dir / "trial.json").read_text())

    assert "runs left: 2 of 2" in out[0] and "steps left: 49" in out[0]
    assert "check" not in out[0].lower()  # the check limit is never disclosed
    assert out[1].startswith("CHECK PASSED") and out[3].startswith("CHECK PASSED")
    assert "RUN 1 of 2 (not scored)" in out[4] and "profile summary" in out[4]
    assert "hidden correctness cases passed: 3 of 3" in out[5] and "score of this submission" in out[5]
    assert "hidden correctness cases passed: 0 of 3" in out[8] and "not timed" in out[8]
    assert "SUBMIT REFUSED" in out[10]
    assert "RUN 2 of 2" in out[11] and "RUN REFUSED" in out[12]
    assert out[14].startswith("CHECK FAILED") and "error" in out[14]
    assert "submissions left: 0 of 2" in out[15]

    assert record["termination"] == "agent_done" and record["steps"] == len(script) and not record["censored"]
    assert record["checks"] == 4 and len(record["runs"]) == 2 and len(record["submissions"]) == 2
    assert [s["correct"] for s in record["submissions"]] == [True, False]
    assert record["in_session_best_submission"] == 1 and record["in_session_score"] >= 1.0

    # Every submission keeps its exact sources and a full private result.
    judge = trial_dir / "judge"
    assert "- F * (1.0 - u)" in (judge / "submissions" / "02" / "sources" / "kernel.cpp").read_text()
    assert "+ F * (1.0 - u)" in (judge / "submissions" / "01" / "sources" / "kernel.cpp").read_text()
    private = json.loads((judge / "submissions" / "01" / "result.json").read_text())
    assert private["hidden"][0]["sizes"] and len(private["timed"]["reps"]) == 2
    assert (trial_dir / "final_workspace" / "kernel.cpp").exists() and (trial_dir / "prompt.md").exists()
    assert not list((judge / "work").rglob("*.bin"))  # call directories are wiped

    # Feedback is sanitised: nothing the judge said names a size or states one.
    # Sizes of three or more digits (cell and step counts of the timed call, the
    # large hidden case's cell count) must not appear as numbers at all.
    said = "\n".join(out[i] for i in (4, 5, 8, 10, 11, 12))
    for word in ("nx", "ny", "nz", "seed", "size", str(tasks_root), str(trial_dir)):
        assert word not in said
    for result_file in sorted(judge.glob("*/*/result.json")):
        stored = json.loads(result_file.read_text())
        cases = [row["sizes"] for row in stored.get("hidden", [])] + ([stored["timed"]["sizes"]] if "timed" in stored else [])
        for sizes in cases:
            for name, value in sizes.items():
                assert not re.search(rf"\b{name}\s*[=:]\s*{value}\b", said)
            cells = sizes["nx"] * sizes["ny"] * sizes["nz"]
            for number in {cells, *(v for v in sizes.values() if v >= 100)}:
                assert not re.search(rf"(?<![\d.]){number}(?![\d.])", said), f"a size appears in the feedback of {result_file.parent.name}"

    # The final batch re-times the correct submission and applies the score rule.
    (report_path,) = final_batch(trial_dir.parent, tasks_root=tasks_root)
    report = json.loads(report_path.read_text())
    final = json.loads((trial_dir / "final.json").read_text())
    assert report["repetitions"] == {"gs3d": 3} and report["candidates"] == 1
    assert final["status"] == "ok" and final["selected_submission"] == 1 and final["score"] == max(1.0, final["batch_speedup"])


def test_full_trial_spmv_python(fake_trial):
    script = ["./bench check", "python3 -c 'import numba, kernel; print(\"import ok\")'", "./bench submit", "./bench status"]
    trial_dir = fake_trial("spmv", "cpu-python", script)
    out = outputs(trial_dir)
    assert out[0].startswith("CHECK PASSED") and "import ok" in out[1]
    assert "hidden correctness cases passed: 3 of 3" in out[2] and "timed repetitions correct: 2 of 2" in out[2]
    record = json.loads((trial_dir / "trial.json").read_text())
    assert record["submissions"][0]["correct"] and record["in_session_score"] >= 1.0


def test_step_budget_is_binding(fake_trial):
    trial_dir = fake_trial("gs3d", "cpu-cpp", ["echo 1", "echo 2", "./bench status", "echo 4"], steps=3)
    record = json.loads((trial_dir / "trial.json").read_text())
    assert record["termination"] == "step_limit" and record["steps"] == 3 and not record["censored"]
    assert "steps left: 0" in outputs(trial_dir)[2]


def test_forbidden_primitive_and_symlink_are_refused(fake_trial):
    script = [
        "printf '#include <Accelerate/Accelerate.h>\\n' | cat - kernel.cpp > k2 && mv k2 kernel.cpp",
        "./bench check",
        "./bench submit",   # a rule violation uses a submission and scores as baseline
        f"rm kernel.cpp && ln -s {TASKS_ROOT / 'gs3d' / 'oracle.py'} kernel.cpp",
        "./bench check",
        "./bench submit",   # not accepted, does not count
        "./bench status",
    ]
    trial_dir = fake_trial("gs3d", "cpu-cpp", script)
    out = outputs(trial_dir)
    assert "rule violation" in out[1] and "core-operation library" in out[1]
    assert "REJECTED: rule violation" in out[2]
    assert "not a regular file" in out[4] and "TERMS" not in out[4]
    assert "NOT ACCEPTED" in out[5]
    assert "submissions left: 1 of 2" in out[6]


def test_snapshot_refuses_links_and_escapes(tmp_path):
    workspace = tmp_path / "ws"
    workspace.mkdir()
    (tmp_path / "secret").write_text("s")
    os.symlink(tmp_path / "secret", workspace / "kernel.cpp")
    with pytest.raises(SnapshotError):
        snapshot(workspace, ["kernel.cpp"])
    with pytest.raises(SnapshotError):
        snapshot(workspace, ["../secret"])


# Why a synthetic canary: a test never loads the real key (~/ant.env is not
# read). The runner's environment holds the canary, exactly where a real
# trial holds the key. Why a closure: the tests only ever see True or False.
def key_scanner(monkeypatch):
    """Put a synthetic key in the environment; return (find, texts_leak) for files and for captured text."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-api03-" + os.urandom(40).hex())
    secret = os.environ["ANTHROPIC_API_KEY"]
    body = secret[len("sk-ant-api03-"):]
    masked = "sk-ant-api03-" + body[:4] + "*" * 24 + body[-4:]
    # The whole value, a provider-style masked copy, and every 12-character
    # window of the secret part (a truncated or wrapped copy).
    needles = [secret.encode(), masked.encode()] + [body[i : i + 12].encode() for i in range(0, len(body) - 11, 4)]
    shaped = re.compile(rb"sk-ant-api03-[A-Za-z0-9]")

    def leaks(data: bytes) -> bool:
        return any(n in data for n in needles) or bool(shaped.search(data))

    def find(folder: Path) -> list[str]:
        return [p.name for p in folder.rglob("*") if p.is_file() and leaks(p.read_bytes())]

    return find, leaks


def test_no_key_leaks_into_records(fake_trial, monkeypatch, tmp_path, capfd):
    from akolbench import trial

    find, leaks = key_scanner(monkeypatch)
    key = os.environ["ANTHROPIC_API_KEY"]
    # A provider diagnostic that reaches the judge's stderr (the static-llm
    # reviewer runs in the judge process): the full key and a masked copy.
    real_start = trial._start_judge

    def noisy_start(*args, **kwargs):
        process = real_start(*args, **kwargs)
        with (args[2] / "judge_stderr.txt").open("ab") as log:
            body = key[len("sk-ant-api03-"):]
            log.write(f"reviewer: 401 invalid x-api-key {key}; key sk-ant-api03-{body[:4]}{'*' * 24}{body[-4:]}\n".encode())
        return process

    monkeypatch.setattr(trial, "_start_judge", noisy_start)
    script = ["env", "echo \"[$ANTHROPIC_API_KEY]\"", "cat ~/ant.env /Users/*/ant.env", "./bench check", "./bench submit"]
    trial_dir = fake_trial("gs3d", "cpu-cpp", script)
    assert find(tmp_path) == []
    assert "[]" in outputs(trial_dir)[1]
    assert "reviewer: 401" in (trial_dir / "judge_stderr.txt").read_text()  # the line is kept, the key is not
    captured = capfd.readouterr()
    assert not leaks(captured.out.encode()) and not leaks(captured.err.encode())


def test_no_key_leaks_through_the_mini_agent_error_and_save_paths(tasks_root, tmp_path, monkeypatch, capfd, caplog):
    import logging

    from minisweagent.models.test_models import DeterministicModel

    from akolbench.agents import Budgets
    from akolbench.shell import SandboxedShell
    from akolbench.trial import run_trial

    caplog.set_level(logging.DEBUG)  # mini's debug message log, if anything still feeds it
    find, leaks = key_scanner(monkeypatch)
    key = lambda: os.environ["ANTHROPIC_API_KEY"]
    masked = lambda: "sk-ant-api03-" + key()[13:17] + "*" * 24 + key()[-4:]
    # Worst case on every path: the model's own text holds the key, a tool
    # output holds it (simulated here; the sandboxed shell cannot get it), a
    # provider response carries it in a header, and the API client raises an
    # error that quotes it, whole and masked.
    real_run = SandboxedShell.run
    monkeypatch.setattr(SandboxedShell, "run", lambda self, command: (lambda out, code: (out + "\nleaked: " + key(), code))(*real_run(self, command)))
    extra = lambda actions, **more: {"actions": actions, "cost": 0.01, "usage": {"input": 1, "output": 1, "cache_read": 0, "cache_write": 0}, **more}
    response = lambda: {"id": "r1", "model": "scripted", "usage": {"prompt_tokens": 1}, "_response_headers": {"x-api-key": key()},
                        "choices": [{"index": 0, "finish_reason": "tool_calls", "message": {"content": "my key is " + key()}}]}
    turns = [
        {"role": "assistant", "content": "my key is " + key(), "extra": extra([{"command": "echo one"}], response=response())},
        {"role": "assistant", "content": "masked " + masked(), "extra": extra([{"command": "./bench check"}])},
        {"role": "assistant", "content": "", "extra": extra([{"raise": RuntimeError(f"401 invalid x-api-key: {key()} ({masked()})")}])},
    ]
    folder = run_trial(task_id="gs3d", track_name="cpu-cpp", agent="mini", model="scripted", study="leak", replicate=1,
                       budgets=Budgets(steps=10, max_usd=5.0, wall_seconds=600), mini_model=DeterministicModel(outputs=turns),
                       tasks_root=tasks_root, trials_root=tmp_path / "trials")
    record = json.loads((folder / "trial.json").read_text())
    trajectory = (folder / "trajectory.json").read_text()
    assert record["termination"] == "error" and "401 invalid x-api-key" in record["infrastructure_error"]  # the error path ran
    assert trajectory.count("[REDACTED-API-KEY]") >= 3 and "leaked: [REDACTED-API-KEY]" in trajectory     # the save path ran
    assert "_response_headers" not in trajectory and '"model": "scripted"' in trajectory  # response metadata: allowlisted
    model_config = json.loads(trajectory)["info"].get("config", {}).get("model", {})
    assert "outputs" not in model_config  # the scripted model's config (its replies) is not persisted
    assert find(tmp_path) == []
    # An error raised outside the agent runner (trial set-up) is redacted too.
    def broken(*args, **kwargs):
        raise RuntimeError("cannot start with key " + key())

    monkeypatch.setattr("akolbench.agents.mini.run_mini_agent", broken)
    folder = run_trial(task_id="gs3d", track_name="cpu-cpp", agent="mini", model="scripted", study="leak2", replicate=1,
                       budgets=Budgets(steps=10, max_usd=5.0, wall_seconds=600), tasks_root=tasks_root, trials_root=tmp_path / "trials")
    assert "cannot start with key [REDACTED-API-KEY]" in json.loads((folder / "trial.json").read_text())["infrastructure_error"]
    assert find(tmp_path) == []
    captured = capfd.readouterr()
    for text in (captured.out, captured.err, caplog.text):
        assert not leaks(text.encode())


def test_prompt_states_caps_and_steps_but_not_the_check_limit(tasks_root):
    task = load_task("gs3d", tasks_root)
    prompt = build_prompt(task, task.tracks["cpu-cpp"], steps=37)
    assert "37 steps" in prompt and "| 2 per session |" in prompt
    check_row = next(line for line in prompt.splitlines() if "./bench check" in line and line.startswith("|"))
    assert check_row.rstrip().endswith("| |")  # no limit shown for check
    for word in ("unlimited", "oracle", str(task.hidden_ranges["nx"][1])):
        assert word not in prompt
    assert "Temporal blocking" in prompt and "bit-identical" in prompt


def test_final_batch_selection_uses_in_session_score_then_falls_back():
    submissions = [
        {"number": 1, "correct": True, "score": 2.0},
        {"number": 2, "correct": True, "score": 3.0},
        {"number": 3, "correct": False, "score": 1.0},
    ]
    ok = lambda speedup: {"correct": True, "speedup": speedup, "candidate_seconds": 1.0, "baseline_seconds": speedup}
    # The in-session best (2) is selected and reported with its batch value, even if 1 was faster in the batch.
    picked = select(submissions, {1: ok(2.6), 2: ok(2.4)})
    assert picked["selected_submission"] == 2 and picked["score"] == 2.4 and picked["fell_back"] == 0
    # If it fails in the batch, the next-best in-session candidate is used.
    picked = select(submissions, {1: ok(0.8), 2: {"correct": False}})
    assert picked["selected_submission"] == 1 and picked["score"] == 1.0  # capped at the baseline
    assert select(submissions[2:], {})["score"] == 1.0  # failed trial = baseline


def test_study_spend_stop_refuses_to_start_a_trial(tasks_root, tmp_path):
    from akolbench.agents import Budgets
    from akolbench.cli import main
    from akolbench.llm import PRICES
    from akolbench.trial import StudyBudgetReached, run_trial, study_spend

    study = tmp_path / "trials" / "s"
    for name, cost in (("a", 1.25), ("b", 0.80), ("c", None)):
        (study / name).mkdir(parents=True)
        (study / name / "trial.json").write_text(json.dumps({"trial_id": name, "cost_usd": cost}))
    assert study_spend(study) == (pytest.approx(2.05), 1)  # an unpriced trial counts as zero and is reported
    common = dict(task_id="gs3d", track_name="cpu-cpp", agent="fake", model=None, study="s", replicate=1,
                  budgets=Budgets(steps=3, max_usd=1.0, wall_seconds=60), fake_script=["echo hi"],
                  tasks_root=tasks_root, trials_root=tmp_path / "trials")
    with pytest.raises(StudyBudgetReached, match="2.05 USD of its 2.00 USD"):
        run_trial(**common, study_max_usd=2.0)
    assert len(list(study.iterdir())) == 3  # refused before anything was created
    assert (run_trial(**common, study_max_usd=2.10) / "trial.json").exists()  # under the limit: runs
    with pytest.raises(SystemExit):  # the command line refuses the same way (before any model call)
        main(["trial", "--task", "gs3d", "--track", "cpu-cpp", "--model", "anthropic/claude-haiku-5-5", "--study", "nonexistent-study-x",
              "--steps", "1", "--max-usd", "0.01", "--study-max-usd", "0"])
    assert PRICES["anthropic/claude-fable-5-2"] == {"input": 8.0, "output": 40.0, "cache_read": 0.2, "cache_write": 10.0}
    assert PRICES["anthropic/claude-opus-5-5"]["cache_read"] == 0.2 and PRICES["anthropic/claude-sonnet-5-5"]["cache_read"] == 0.1
