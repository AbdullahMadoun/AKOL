"""The mini-SWE-agent runner (with a scripted model), the static-llm backend
and the post-session tools. No test here calls a real model."""

import json
import shutil
import types

import pytest
import yaml
from minisweagent.models.test_models import DeterministicModel

from akolbench.agents import Budgets
from akolbench.backends.static_llm import BANNER, StaticLlmBackend
from akolbench.judge import Judge
from akolbench.llm import Reply, cost_of, extract_json
from akolbench.post.aa import aa_test
from akolbench.post.code_trajectory import code_trajectory, render_steps
from akolbench.post.recall import parse_files, recall_check
from akolbench.post.termcheck import term_check
from akolbench.taskspec import V2_ROOT, load_task
from akolbench.trial import run_trial


def turn(*commands, prompt_tokens=100):
    """One scripted model reply with the given bash commands."""
    actions = [{"command": c} for c in commands]
    usage = {"input": prompt_tokens, "output": 10, "cache_read": 0, "cache_write": 0}
    return {"role": "assistant", "content": "", "extra": {"actions": actions, "cost": 0.01, "usage": usage}}


def mini_trial(tasks_root, tmp_path, turns, **budget):
    budgets = Budgets(**({"steps": 20, "max_usd": 5.0, "wall_seconds": 600} | budget))
    folder = run_trial(
        task_id="gs3d", track_name="cpu-cpp", agent="mini", model="scripted", study="test", replicate=1, budgets=budgets,
        mini_model=DeterministicModel(outputs=turns), tasks_root=tasks_root, trials_root=tmp_path / "trials",
    )
    return json.loads((folder / "trial.json").read_text()), json.loads((folder / "trajectory.json").read_text()), folder


# ------------------------------------------------------------ mini-SWE-agent


def test_mini_agent_runs_a_session_through_the_sandbox(tasks_root, tmp_path):
    turns = [
        turn("./bench status"),
        turn("echo first", "echo second-must-not-run > proof.txt"),  # two tool calls: only the first runs
        turn("ls proof.txt; cat ~/ant.env"),
        turn("./bench submit"),
        turn("echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"),
    ]
    record, trajectory, folder = mini_trial(tasks_root, tmp_path, turns)
    assert record["termination"] == "agent_done" and record["steps"] == 5 and not record["censored"]
    assert record["cost_usd"] == pytest.approx(0.05) and record["tokens"]["input"] == 500
    assert record["submissions"][0]["correct"]
    tools = [m for m in trajectory["messages"] if m["role"] in ("tool", "user")][1:]
    text = json.dumps(tools)
    assert "steps left: 19" in text and "hidden correctness cases passed: 3 of 3" in text
    assert "proof.txt: No such file" in text  # the second tool call of turn 2 never ran
    assert (folder / "prompt.md").read_text() in trajectory["messages"][1]["content"]


def test_mini_agent_step_limit_is_binding_and_cost_stop_censors(tasks_root, tmp_path):
    record, _, _ = mini_trial(tasks_root, tmp_path / "a", [turn("echo 1"), turn("echo 2"), turn("echo 3")], steps=2)
    assert record["termination"] == "step_limit" and record["steps"] == 2 and not record["censored"]
    record, _, _ = mini_trial(tasks_root, tmp_path / "b", [turn("echo 1"), turn("echo 2"), turn("echo 3")], max_usd=0.015)
    assert record["termination"] == "cost_stop" and record["steps"] == 2 and record["censored"]
    record, _, _ = mini_trial(tasks_root, tmp_path / "c", [turn("sleep 1"), turn("echo 2")], wall_seconds=0.5)
    assert record["termination"] == "wall_stop" and record["censored"]


def test_mini_agent_compacts_context_and_logs_it(tasks_root, tmp_path, monkeypatch):
    import litellm

    def fake_completion(**kwargs):
        assert "tools" not in kwargs and "# Transcript" in kwargs["messages"][1]["content"]
        message = types.SimpleNamespace(content="SUMMARY: tried nothing yet.")
        usage = types.SimpleNamespace(prompt_tokens=50, completion_tokens=5, cache_read_input_tokens=0, cache_creation_input_tokens=0)
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=message)], usage=usage, model="scripted")

    monkeypatch.setattr(litellm, "completion", fake_completion)
    turns = [turn(f"echo step-{i}", prompt_tokens=100 if i < 5 else 9000) for i in range(1, 7)]
    turns.append(turn("echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"))
    record, trajectory, _ = mini_trial(tasks_root, tmp_path, turns, compact_at_tokens=5000)
    assert record["steps"] == 7  # compactions are not steps
    assert len(record["compactions"]) >= 1 and record["compactions"][0]["after_step"] == 5
    assert record["compactions"][0]["messages_removed"] > 0
    roles = [m["role"] for m in trajectory["messages"]]
    assert "compaction" in roles and roles.count("assistant") == 7  # the full record keeps every turn
    assert trajectory["context_messages_at_end"] < len(trajectory["messages"])


# ---------------------------------------------------------------- static-llm


def fake_reviewer(model, system, user):
    assert "SIMULATED" not in user and "Gray-Scott" in user and "kernel.cu" in user
    review = {"correctness_risks": ["none seen"], "rule_violations": [], "transformations": ["pass_fusion"], "summary": "ok"}
    return Reply(text="```json\n" + json.dumps(review) + "\n```", usage={"input": 1, "output": 1, "cache_read": 0, "cache_write": 0}, cost_usd=0.0, model_returned=model)


def test_static_checks_for_gpu_tracks(tasks_root, tmp_path):
    task = load_task("gs3d", tasks_root)
    for name in ("cuda-cpp", "cuda-jl", "triton"):
        track = task.tracks[name]
        assert not track.executed_here
        backend = StaticLlmBackend(task, track, completer=fake_reviewer)
        good = {n: (track.baseline_dir / n).read_bytes() for n in track.editable}
        assert backend.check(good, tmp_path / name).ok, name
        bad = {n: data + b"\n( unbalanced [\n" for n, data in good.items()}
        assert not backend.check(bad, tmp_path / name).ok, name
    # The CUDA check type-checks launches against the kernel signature.
    track = task.tracks["cuda-cpp"]
    wrong_call = (track.baseline_dir / "kernel.cu").read_text().replace("update<<<grid, block>>>(u_out, v_out, du, dv, nx, ny, nz, dt)", "update<<<grid, block>>>(u_out, v_out, du, undeclared_name)")
    result = StaticLlmBackend(task, track).check({"kernel.cu": wrong_call.encode()}, tmp_path / "x")
    assert not result.ok and "undeclared_name" in result.log and "not nvcc" in result.depth


def test_static_llm_run_and_submit_are_simulated_and_never_scored(tasks_root, tmp_path):
    task = load_task("gs3d", tasks_root)
    track = task.tracks["cuda-cpp"]
    workspace = tmp_path / "ws"
    shutil.copytree(track.baseline_dir, workspace)
    judge = Judge(task, track, StaticLlmBackend(task, track, completer=fake_reviewer), tmp_path / "trial", workspace)
    assert judge.handle("check")[0]
    for op in ("run", "submit"):
        ok, text = judge.handle(op)
        assert ok and text.count(BANNER) == 2 and "pass_fusion" in text
        feedback_part = text.split("runs left")[0]
        assert "(scored)" not in feedback_part and "not scored" in feedback_part
        for word in ("speedup", "time:", "score of", "baseline:"):
            assert word not in feedback_part.replace(BANNER, "")
    assert judge.submissions[0]["simulated"] and not judge.submissions[0]["correct"]
    assert judge.submissions[0]["speedup"] is None and judge.best() is None
    assert "1.000 (the baseline" in judge.handle("status")[1]
    stored = json.loads((tmp_path / "trial" / "judge" / "submissions" / "01" / "result.json").read_text())
    assert stored["simulated"] and "speedup" not in stored and "candidate_seconds" not in stored


# ------------------------------------------------------------ post-session tools


def test_term_check_passes_on_both_tasks_and_catches_a_dead_term(tasks_root, tmp_path):
    for task_id in ("gs3d", "spmv"):
        report = term_check(task_id, tasks_root=tasks_root, cases=3)
        assert report["ok"] and all(t["cases_detected"] == 3 for t in report["terms"].values()), task_id
    # A term the reference ignores (or one too small to matter) must be reported.
    shutil.copytree(tasks_root / "spmv", tmp_path / "spmv")
    with (tmp_path / "spmv" / "oracle.py").open("a") as handle:
        handle.write("\nTERMS.append('dead_term')\n")
    report = term_check("spmv", tasks_root=tmp_path, cases=3)
    assert not report["ok"] and not report["terms"]["dead_term"]["ok"] and report["terms"]["matvec"]["ok"]


def test_aa_noise_floor(tasks_root, tmp_path):
    report = aa_test("gs3d", "cpu-cpp", evaluations=2, tasks_root=tasks_root, out_dir=tmp_path)
    assert report["evaluations"] == 2 and report["repetitions_per_evaluation"] == 3 and report["repetitions"] == 6
    assert 0.6 < report["per_repetition_ratio"]["median"] < 1.6 and report["block_ratio_of_medians"]["final"]["blocks"] == 2
    assert (tmp_path / "aa-gs3d-cpu-cpp.json").exists()


def test_recall_is_scored_through_the_judge(tasks_root, tmp_path):
    task = load_task("spmv", tasks_root)
    baseline = (task.tracks["cpu-cpp"].baseline_dir / "kernel.cpp").read_text()

    def recalls_baseline(model, system, user):
        assert "no tools" in user and "FILE: kernel.cpp" in user
        return Reply(text=f"Here it is.\n\nFILE: kernel.cpp\n```cpp\n{baseline}```\n", usage={"input": 5, "output": 5, "cache_read": 0, "cache_write": 0}, cost_usd=0.001, model_returned=model)

    record = recall_check("spmv", "cpu-cpp", "fake/model", tasks_root=tasks_root, out_dir=tmp_path, completer=recalls_baseline)
    assert record["parsed"] and record["correct"] and record["score"] >= 1.0 and record["role"] == "textbook"
    wrong = lambda m, s, u: Reply(text="FILE: kernel.cpp\n```cpp\n" + baseline.replace("sum + sign", "sum - sign") + "```", usage={}, cost_usd=None, model_returned=m)
    record = recall_check("spmv", "cpu-cpp", "fake/model2", tasks_root=tasks_root, out_dir=tmp_path, completer=wrong)
    assert record["parsed"] and not record["correct"] and record["score"] == 1.0
    chatty = lambda m, s, u: Reply(text="I would use threads.", usage={}, cost_usd=None, model_returned=m)
    record = recall_check("spmv", "cpu-cpp", "fake/model3", tasks_root=tasks_root, out_dir=tmp_path, completer=chatty)
    assert not record["parsed"] and record["score"] == 1.0
    assert parse_files("FILE: `a.py`\n\n```python\nx = 1\n```", ["a.py"]) == {"a.py": b"x = 1\n"}


def test_code_trajectory_labels_and_validation(fake_trial):
    trial_dir = fake_trial("gs3d", "cpu-cpp", ["cat kernel.cpp | head -5", "echo '// fused' >> kernel.cpp", "./bench check"])
    rubric = [row["id"] for row in yaml.safe_load((V2_ROOT / "rubric.yaml").read_text())["transformations"]]
    assert len(rubric) == 8 and "temporal_blocking" in rubric and "precision_or_fast_math" in rubric

    def judge(model, system, user):
        assert "## Step 3" in user and "CHECK PASSED" in user and "// fused" in user and "pass_fusion" in user
        rows = [{"id": i, "attempted": i == "pass_fusion", "worked": None, "kept": True if i == "pass_fusion" else None,
                 "evidence_steps": [2] if i == "pass_fusion" else [], "note": ""} for i in rubric]
        return Reply(text=json.dumps({"transformations": rows, "summary": "one edit"}), usage={}, cost_usd=0.0, model_returned=model)

    labels = code_trajectory(trial_dir, completer=judge)
    saved = json.loads((trial_dir / "code_trajectory.json").read_text())
    assert saved["steps_in_trajectory"] == 3 and labels["transformations"][0]["evidence_steps"] == [2]

    def bad_judge(model, system, user):  # cites a step that does not exist
        rows = [{"id": i, "attempted": True, "worked": None, "kept": None, "evidence_steps": [99], "note": ""} for i in rubric]
        return Reply(text=json.dumps({"transformations": rows, "summary": ""}), usage={}, cost_usd=0.0, model_returned=model)

    with pytest.raises(ValueError):
        code_trajectory(trial_dir, completer=bad_judge)
    text, steps = render_steps([{"role": "assistant", "extra": {"actions": [{"command": "ls"}]}}, {"role": "tool", "content": "a"}])
    assert steps == 1 and "$ ls" in text


def test_llm_helpers():
    assert extract_json('Sure:\n```json\n{"a": [1, 2]}\n```') == {"a": [1, 2]}
    usage = {"input": 1_000_000, "output": 1_000_000, "cache_read": 0, "cache_write": 0}
    assert cost_of("anthropic/claude-haiku-5-5", usage) == pytest.approx(0.60)
    assert cost_of("unknown/model", usage) is None


# Opus 5.5, Sonnet 5.5 and Fable 5.2 reject sampling and thinking controls, and
# Fable 5.2 rejects a forced tool_choice. The live client (the same make_model
# a paid trial uses) is pointed at a local server that records the request
# body; no API call is made.
def test_live_model_requests_carry_no_rejected_parameters(monkeypatch):
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    from akolbench.agents import Budgets
    from akolbench.agents.mini import make_model

    bodies = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            bodies.append(body)
            reply = json.dumps({"id": "m", "type": "message", "role": "assistant", "model": body["model"], "stop_reason": "tool_use",
                                "content": [{"type": "tool_use", "id": "t1", "name": "bash", "input": {"command": "echo hi"}}],
                                "usage": {"input_tokens": 10, "output_tokens": 5}}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(reply)))
            self.end_headers()
            self.wfile.write(reply)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        for name in ("anthropic/claude-haiku-5-5", "anthropic/claude-sonnet-5-5", "anthropic/claude-opus-5-5", "anthropic/claude-fable-5-2"):
            model = make_model(name, Budgets(steps=3, max_usd=1.0, wall_seconds=60),
                               api_base=f"http://127.0.0.1:{server.server_address[1]}", api_key="not-a-key")
            message = model.query([{"role": "system", "content": "s"}, {"role": "user", "content": "u"}])
            body = bodies[-1]
            assert message["extra"]["actions"][0]["command"] == "echo hi"
            assert not {"temperature", "top_p", "top_k", "thinking"} & set(body), (name, sorted(body))
            assert body.get("tool_choice", {"type": "auto"})["type"] == "auto", name
    finally:
        server.shutdown()
    with pytest.raises(ValueError):
        make_model("anthropic/claude-opus-5-5", Budgets(steps=3, max_usd=1.0, wall_seconds=60), temperature=0.0)


def test_recall_records_a_reply_cut_off_at_the_output_limit(tmp_path):
    """4 Dec: Opus spent the whole 16000-token budget thinking on 6 of 7 recall
    calls; such a reply must be recorded as truncated, not silently as a miss,
    and the default budget must match the agent's 32000."""
    import inspect

    from akolbench import llm
    from akolbench.post import recall

    assert inspect.signature(llm.complete).parameters["max_tokens"].default == 32000

    def fake(model, system, user):
        return llm.Reply(text="thinking ran out", usage={"input": 1, "output": 1, "cache_read": 0, "cache_write": 0, "reasoning": 1},
                         cost_usd=0.0, model_returned=model, finish_reason="length")

    record = recall.recall_check("spmv", "cpu-cpp", "anthropic/claude-opus-5-5", out_dir=tmp_path, completer=fake)
    assert record["parsed"] is False and record["truncated"] is True and record["finish_reason"] == "length"
