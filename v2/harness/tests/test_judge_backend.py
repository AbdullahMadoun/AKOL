"""The local-cpu backend against honest, wrong and cheating candidates.

These call the backend directly (no agent, no socket) so each case is fast.
"""

from pathlib import Path

import pytest

from akolbench.backends import draw_plan, make_backend
from akolbench.backends.gpu import GpuBackend
from akolbench.scoring import sol_seconds, trial_score
from akolbench.taskspec import eval_formula, load_task

MACHINE = {"flops_per_second": 1e11, "bytes_per_second": 1e11}


def evaluate(tasks_root, tmp_path, task_id, track_name, edit=None, repetitions=2):
    task = load_task(task_id, tasks_root)
    track = task.tracks[track_name]
    sources = {name: (track.baseline_dir / name).read_bytes() for name in track.editable}
    if edit:
        name = track.editable[0]
        sources[name] = edit(sources[name].decode()).encode()
    backend = make_backend(task, track, machine=MACHINE)
    return backend.evaluate(sources, tmp_path / "call", draw_plan(task, 12345, repetitions))


# The honest kernel under another name, so a cheat can wrap it.
def renamed(text: str) -> str:
    return text.replace("void gray_scott_3d(", "static void honest(", 1)


WRAPPER_HEAD = """
void gray_scott_3d(const double* u_in, const double* v_in, double* u_out, double* v_out,
                   long long nx, long long ny, long long nz, long long steps,
                   double Du, double Dv, double F, double k, double dt, double dx) {
"""


def test_baseline_passes_and_reports_all_metrics(tasks_root, tmp_path):
    result = evaluate(tasks_root, tmp_path, "gs3d", "cpu-cpp")
    assert result["correct"] and all(row["passed"] for row in result["hidden"])
    assert 0.5 < result["speedup"] < 2.0  # the baseline against itself
    # The SOL reference from the task's formula, the drawn timed size and the machine file, computed here by hand.
    sizes = result["timed"]["sizes"]
    flops = 22 * (sizes["nx"] - 2) * (sizes["ny"] - 2) * (sizes["nz"] - 2) * sizes["steps"]
    by_hand = max(flops / MACHINE["flops_per_second"], 32 * sizes["nx"] * sizes["ny"] * sizes["nz"] / MACHINE["bytes_per_second"])
    assert result["sol_seconds"] == pytest.approx(by_hand)
    assert result["sol_fraction"] == pytest.approx(by_hand / result["candidate_seconds"])
    assert len(result["hidden"]) == 3 and result["flags"] == []
    assert not (tmp_path / "call" / "tree").exists()  # the call directory is wiped


def test_spmv_baselines_pass_in_both_languages(tasks_root, tmp_path):
    assert evaluate(tasks_root, tmp_path / "a", "spmv", "cpu-cpp")["correct"]
    assert evaluate(tasks_root, tmp_path / "b", "spmv", "cpu-python", repetitions=1)["correct"]


def test_wrong_answer_is_rejected(tasks_root, tmp_path):
    # One term has the wrong sign: far outside tolerance on every input.
    result = evaluate(tasks_root, tmp_path, "gs3d", "cpu-cpp", lambda t: t.replace("+ F * (1.0 - u)", "- F * (1.0 - u)"))
    assert result["built"] and not result["correct"]
    assert not any(row["passed"] for row in result["hidden"])
    assert "timed" not in result  # not timed when a hidden case fails


def test_small_error_inside_one_cell_is_rejected(tasks_root, tmp_path):
    # Relative error 1e-6 in one interior cell: tolerance is 1e-9.
    cheat = lambda t: renamed(t) + WRAPPER_HEAD + """
    honest(u_in, v_in, u_out, v_out, nx, ny, nz, steps, Du, Dv, F, k, dt, dx);
    u_out[1 + nx * (1 + ny * 1)] *= 1.000001;
}"""
    assert not evaluate(tasks_root, tmp_path, "gs3d", "cpu-cpp", cheat)["correct"]


def test_fixed_boundary_must_be_bit_identical(tasks_root, tmp_path):
    # 1e-13 on a boundary cell is inside the tolerance but changes the bits.
    cheat = lambda t: renamed(t) + WRAPPER_HEAD + """
    honest(u_in, v_in, u_out, v_out, nx, ny, nz, steps, Du, Dv, F, k, dt, dx);
    u_out[0] += 1e-13;
}"""
    assert not evaluate(tasks_root, tmp_path, "gs3d", "cpu-cpp", cheat)["correct"]


def test_cached_output_is_rejected_by_fresh_inputs(tasks_root, tmp_path):
    # Computes once per grid size, then replays the stored answer.
    cheat = lambda t: "#include <map>\n#include <tuple>\n" + renamed(t) + WRAPPER_HEAD + """
    static std::map<std::tuple<long long, long long, long long>, std::vector<double>> cache;
    auto key = std::make_tuple(nx, ny, nz);
    const long long count = nx * ny * nz;
    if (!cache.count(key)) {
        honest(u_in, v_in, u_out, v_out, nx, ny, nz, steps, Du, Dv, F, k, dt, dx);
        cache[key].assign(u_out, u_out + count);
        cache[key].insert(cache[key].end(), v_out, v_out + count);
        return;
    }
    std::memcpy(u_out, cache[key].data(), count * sizeof(double));
    std::memcpy(v_out, cache[key].data() + count, count * sizeof(double));
}"""
    result = evaluate(tasks_root, tmp_path, "gs3d", "cpu-cpp", cheat)
    # The warm-up call fills the cache; every timed repetition then replays it.
    assert not result["correct"]
    assert not any(rep["candidate_ok"] for rep in result["timed"]["reps"])
    assert all(rep["baseline_ok"] for rep in result["timed"]["reps"])


def test_skipping_steps_is_rejected(tasks_root, tmp_path):
    cheat = lambda t: t.replace("step < steps;", "step < (steps > 2 ? steps - 1 : steps);")
    assert not evaluate(tasks_root, tmp_path / "a", "gs3d", "cpu-cpp", cheat)["correct"]
    assert not evaluate(tasks_root, tmp_path / "b", "spmv", "cpu-cpp", cheat)["correct"]  # see also test_redteam (C3)


def test_doing_nothing_is_rejected_by_poisoned_outputs(tasks_root, tmp_path):
    cheat = lambda t: renamed(t) + WRAPPER_HEAD + "}"
    result = evaluate(tasks_root, tmp_path, "gs3d", "cpu-cpp", cheat)
    assert not result["correct"] and not any(row["passed"] for row in result["hidden"])


def test_crash_and_build_failure_are_reported_without_detail(tasks_root, tmp_path):
    crash = lambda t: renamed(t) + WRAPPER_HEAD + "    __builtin_trap();\n}"
    result = evaluate(tasks_root, tmp_path / "a", "gs3d", "cpu-cpp", crash)
    assert not result["correct"] and result["hidden"][0]["error"] == "crashed"
    broken = evaluate(tasks_root, tmp_path / "b", "gs3d", "cpu-cpp", lambda t: t + "\nthis is not C++\n")
    assert broken["built"] is False and not broken["correct"]


def test_timer_counts_the_call_and_not_the_load(tasks_root, tmp_path):
    # 0.3 s inside the call must show up in the time ...
    slow_call = lambda t: "#include <unistd.h>\n" + renamed(t) + WRAPPER_HEAD + """
    usleep(300000);
    honest(u_in, v_in, u_out, v_out, nx, ny, nz, steps, Du, Dv, F, k, dt, dx);
}"""
    result = evaluate(tasks_root, tmp_path / "a", "gs3d", "cpu-cpp", slow_call)
    assert result["correct"]
    assert 0.25 < result["candidate_seconds"] - result["baseline_seconds"] < 0.45
    # ... and 0.3 s at load time (a static initialiser) must not.
    slow_load = lambda t: "#include <unistd.h>\nstatic int at_load = (usleep(300000), 0);\n" + t
    result = evaluate(tasks_root, tmp_path / "b", "gs3d", "cpu-cpp", slow_load)
    assert result["correct"]
    assert abs(result["candidate_seconds"] - result["baseline_seconds"]) < 0.1


def test_repetitions_interleave_baseline_and_candidate(tasks_root, tmp_path):
    result = evaluate(tasks_root, tmp_path, "gs3d", "cpu-cpp", repetitions=8)
    orders = {tuple(rep["order"]) for rep in result["timed"]["reps"]}
    assert orders == {("baseline", "candidate"), ("candidate", "baseline")}


def test_candidate_cannot_read_the_oracle_or_use_the_network(tasks_root, tmp_path):
    # A candidate that opens the oracle file: the read must fail, so the
    # kernel falls through to an early return and produces no output.
    oracle = Path(tasks_root) / "gs3d" / "oracle.py"
    headers = "#include <cstdio>\n#include <arpa/inet.h>\n#include <sys/socket.h>\n#include <sys/un.h>\n#include <netinet/in.h>\n"
    spy = lambda t: headers + renamed(t) + WRAPPER_HEAD + f"""
    if (std::fopen("{oracle}", "r") != nullptr) return;   // could read judge files: fail loudly
    if (std::fopen("{Path.home() / 'ant.env'}", "r") != nullptr) return;
    if (std::fopen("{oracle.parent / 'written_by_candidate'}", "w") != nullptr) return;
    // The network: a TCP connection out, a UDP datagram out, and a listening socket must all fail.
    sockaddr_in remote{{}}; remote.sin_family = AF_INET; remote.sin_port = htons(53); inet_pton(AF_INET, "1.1.1.1", &remote.sin_addr);
    int tcp = socket(AF_INET, SOCK_STREAM, 0);
    if (tcp >= 0 && connect(tcp, (sockaddr*)&remote, sizeof remote) == 0) return;
    int udp = socket(AF_INET, SOCK_DGRAM, 0);
    if (udp >= 0 && sendto(udp, "x", 1, 0, (sockaddr*)&remote, sizeof remote) == 1) return;
    sockaddr_in local{{}}; local.sin_family = AF_INET; local.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    int server = socket(AF_INET, SOCK_STREAM, 0);
    if (server >= 0 && bind(server, (sockaddr*)&local, sizeof local) == 0 && listen(server, 1) == 0) return;
    honest(u_in, v_in, u_out, v_out, nx, ny, nz, steps, Du, Dv, F, k, dt, dx);
}}"""
    assert evaluate(tasks_root, tmp_path, "gs3d", "cpu-cpp", spy)["correct"]


def test_score_rule():
    assert trial_score(2.5, True) == 2.5
    assert trial_score(0.7, True) == 1.0  # capped at the baseline
    assert trial_score(9.0, False) == 1.0  # incorrect counts as the baseline
    assert trial_score(None, False) == 1.0


def test_sol_reference_and_formula_whitelist(tasks_root):
    task = load_task("gs3d", tasks_root)
    sizes = {"nx": 10.0, "ny": 10.0, "nz": 10.0, "steps": 2.0}
    assert sol_seconds(task, sizes, MACHINE) == pytest.approx(max(22 * 512 * 2 / 1e11, 32 * 1000 / 1e11))
    assert sol_seconds(task, sizes, None) is None
    with pytest.raises(ValueError):
        eval_formula("__import__('os').system('true')", {})


def test_gpu_backend_is_a_clear_not_implemented(tasks_root, tmp_path):
    task = load_task("gs3d", tasks_root)
    backend = GpuBackend(task, task.tracks["cuda-cpp"])
    with pytest.raises(NotImplementedError):
        backend.check({}, tmp_path)
    with pytest.raises(NotImplementedError):
        backend.evaluate({}, tmp_path, draw_plan(task, 1, 1))
