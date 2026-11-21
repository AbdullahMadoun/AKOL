#!/usr/bin/env julia

using Dates
using JSON3
using Statistics

const ROOT = normpath(joinpath(@__DIR__, ".."))
include(joinpath(ROOT, "kernels", "gray_scott_3d", "notebook.jl"))
using .GrayScott3D

function parse_args(args)
    parsed = Dict{String,String}()
    index = 1
    while index <= length(args)
        startswith(args[index], "--") || error("expected option, got $(args[index])")
        index == length(args) && error("missing value for $(args[index])")
        parsed[args[index][3:end]] = args[index + 1]
        index += 2
    end
    return parsed
end

parse_shapes(value) = [
    Tuple(parse.(Int, split(shape, 'x'))) for shape in split(value, ',') if !isempty(shape)
]
parse_steps(value) = [parse(Int, step) for step in split(value, ',') if !isempty(step)]

const OPTIONS = parse_args(ARGS)
const BACKEND = get(OPTIONS, "backend", "cpu")
BACKEND in ("cpu", "cuda", "ka") || error("backend must be cpu, cuda, or ka")
const KERNEL_DIR = joinpath(ROOT, "kernels", "gray_scott_3d", BACKEND)
const CORRECTNESS_STEPS = Tuple(parse_steps(get(OPTIONS, "correctness-steps", "1,5,7,50")))

if BACKEND != "cpu"
    using CUDA
end
if BACKEND == "ka"
    include(joinpath(KERNEL_DIR, "backend.jl"))
    using .GrayScottKABackend
end
include(joinpath(KERNEL_DIR, "baseline.jl"))
include(joinpath(KERNEL_DIR, "candidate.jl"))
using .GrayScottBaseline
using .GrayScottCandidate

function errors(actual_u, actual_v, expected_u, expected_v)
    max_abs = max(maximum(abs.(actual_u .- expected_u)), maximum(abs.(actual_v .- expected_v)))
    relative = max(relative_l2_error(actual_u, expected_u), relative_l2_error(actual_v, expected_v))
    return Float64(max_abs), Float64(relative)
end

host_fields(fields) = (Array(fields[1]), Array(fields[2]))

function boundary_fixed(actual, initial)
    return actual[1, :, :] == initial[1, :, :] && actual[end, :, :] == initial[end, :, :] &&
           actual[:, 1, :] == initial[:, 1, :] && actual[:, end, :] == initial[:, end, :] &&
           actual[:, :, 1] == initial[:, :, 1] && actual[:, :, end] == initial[:, :, end]
end

function matches(actual_u, actual_v, expected_u, expected_v, initial_u, initial_v, atol, rtol, dtype)
    return eltype(actual_u) == dtype && eltype(actual_v) == dtype &&
           size(actual_u) == size(expected_u) && size(actual_v) == size(expected_v) &&
           all(isfinite, actual_u) && all(isfinite, actual_v) &&
           isapprox(actual_u, expected_u; atol=atol, rtol=rtol) &&
           isapprox(actual_v, expected_v; atol=atol, rtol=rtol) &&
           boundary_fixed(actual_u, initial_u) && boundary_fixed(actual_v, initial_v)
end

function make_states(initial_u, initial_v, backend, ka_device)
    initial_u, initial_v = copy(initial_u), copy(initial_v)
    if backend == "ka"
        return (
            prepare_baseline(initial_u, initial_v; backend=ka_device),
            prepare_candidate(initial_u, initial_v; backend=ka_device),
        )
    end
    return prepare_baseline(initial_u, initial_v), prepare_candidate(initial_u, initial_v)
end

uses_cuda_events(backend, state) = backend == "cuda" ||
    (backend == "ka" && nameof(typeof(state.backend)) == :CUDABackend)
timer_name(backend, state) = uses_cuda_events(backend, state) ? "cuda_event" : "cpu_ns"

if BACKEND == "cpu"
    synchronize_run(backend, state) = nothing
    function timed_run!(backend, runner, state, p, steps)
        started = time_ns()
        runner(state, p, steps)
        return Float64((time_ns() - started) / 1e6)
    end
else
    include(joinpath(@__DIR__, "timing_gpu.jl"))
end

function run_both(initial_u, initial_v, backend, ka_device, p, steps)
    baseline_state, candidate_state = make_states(initial_u, initial_v, backend, ka_device)
    run_baseline!(baseline_state, p, steps)
    synchronize_run(backend, baseline_state)
    run_candidate!(candidate_state, p, steps)
    synchronize_run(backend, candidate_state)
    return host_fields(baseline_fields(baseline_state)), host_fields(candidate_fields(candidate_state))
end

function parse_dtypes(text)
    names = filter(!isempty, split(text, ','))
    isempty(names) && error("correctness-dtypes is empty")
    return map(names) do name
        name == "Float32" && return Float32
        name == "Float64" && return Float64
        error("unknown dtype $name")
    end
end

function candidate_correctness(backend, ka_device, shapes, p, atol, rtol, dtypes)
    cases = []
    for dtype in dtypes
        case_atol = dtype == Float32 ? 1e-5 : atol
        case_rtol = dtype == Float32 ? 1e-5 : rtol
        label = dtype == Float32 ? "Float32" : "Float64"
        for shape in shapes
            initial_u, initial_v = initialize_fields(shape...)
            initial_u, initial_v = dtype.(initial_u), dtype.(initial_v)
            for steps in CORRECTNESS_STEPS
                (expected_u, expected_v), (actual_u, actual_v) =
                    run_both(initial_u, initial_v, backend, ka_device, p, steps)
                max_abs, relative = errors(actual_u, actual_v, expected_u, expected_v)
                correct = matches(
                    actual_u, actual_v, expected_u, expected_v, initial_u, initial_v,
                    case_atol, case_rtol, dtype,
                )
                push!(cases, Dict(
                    "dtype" => label, "shape" => collect(shape), "steps" => steps,
                    "correct" => correct, "atol" => case_atol, "rtol" => case_rtol,
                    "max_abs_error" => max_abs, "relative_l2_error" => relative,
                ))
            end
        end
    end
    return all(case["correct"] for case in cases), cases
end

function benchmark_workload(backend, ka_device, shape, p, steps, warmups, repetitions, atol, rtol)
    initial_u, initial_v = initialize_fields(shape...)
    warmup_steps = min(steps, 10)
    for _ in 1:warmups
        baseline_state, candidate_state = make_states(initial_u, initial_v, backend, ka_device)
        timed_run!(backend, run_baseline!, baseline_state, p, warmup_steps)
        timed_run!(backend, run_candidate!, candidate_state, p, warmup_steps)
    end
    baseline_samples = Float64[]
    candidate_samples = Float64[]
    last_baseline = last_candidate = nothing
    for repetition in 1:repetitions
        baseline_state, candidate_state = make_states(initial_u, initial_v, backend, ka_device)
        if isodd(repetition)
            push!(baseline_samples, timed_run!(backend, run_baseline!, baseline_state, p, steps))
            push!(candidate_samples, timed_run!(backend, run_candidate!, candidate_state, p, steps))
        else
            push!(candidate_samples, timed_run!(backend, run_candidate!, candidate_state, p, steps))
            push!(baseline_samples, timed_run!(backend, run_baseline!, baseline_state, p, steps))
        end
        last_baseline, last_candidate = baseline_state, candidate_state
    end
    synchronize_run(backend, last_baseline)
    synchronize_run(backend, last_candidate)
    actual_u, actual_v = host_fields(candidate_fields(last_candidate))
    expected_u, expected_v = host_fields(baseline_fields(last_baseline))
    max_abs, relative = errors(actual_u, actual_v, expected_u, expected_v)
    correct = matches(actual_u, actual_v, expected_u, expected_v, initial_u, initial_v, atol, rtol, Float64)
    baseline_median, candidate_median = median(baseline_samples), median(candidate_samples)
    return Dict(
        "shape" => collect(shape),
        "baseline_samples_ms" => baseline_samples,
        "candidate_samples_ms" => candidate_samples,
        "baseline_median_ms" => baseline_median,
        "candidate_median_ms" => candidate_median,
        "baseline_std_ms" => length(baseline_samples) > 1 ? std(baseline_samples) : 0.0,
        "candidate_std_ms" => length(candidate_samples) > 1 ? std(candidate_samples) : 0.0,
        "speedup" => baseline_median / candidate_median,
        "correct" => correct,
        "max_abs_error" => max_abs,
        "relative_l2_error" => relative,
        "timer" => timer_name(backend, last_candidate),
    )
end

function main()
    options = OPTIONS
    backend = BACKEND
    language = get(options, "language", "julia-$backend")
    candidate_id = get(options, "candidate-id", "manual")
    output = get(options, "output", joinpath(ROOT, "results", "$candidate_id.json"))
    performance_shapes = parse_shapes(get(options, "shapes", "128x128x128"))
    correctness_shapes = parse_shapes(get(options, "correctness-shapes", "17x19x23"))
    steps = parse(Int, get(options, "steps", "200"))
    warmups = parse(Int, get(options, "warmups", "1"))
    repetitions = parse(Int, get(options, "repetitions", "3"))
    atol = parse(Float64, get(options, "atol", "1e-10"))
    rtol = parse(Float64, get(options, "rtol", "1e-8"))
    threads = parse(Int, get(options, "threads", "0"))
    p = GrayScottParams()
    started = time()
    evaluator_version = "gray-scott-3d-julia-$(backend)-v1"
    result = try
        get(options, "dtype", "Float64") == "Float64" || error("timed runs are Float64")
        dtypes = parse_dtypes(get(options, "correctness-dtypes", "Float32,Float64"))
        threads == 0 || Threads.nthreads() == threads ||
            error("expected $(threads) Julia threads, got $(Threads.nthreads())")
        if backend == "ka"
            getfield(Main, :CUDA).functional() || error("KernelAbstractions requires a CUDA GPU")
            ka_device = select_backend(get(options, "device", "auto"))
        else
            ka_device = nothing
        end
        if backend == "cuda"
            getfield(Main, :CUDA).functional() || error("CUDA is not functional on this host")
        end
        compile_started = time()
        run_both(initialize_fields(16, 16, 16)..., backend, ka_device, p, 1)
        compile_seconds = time() - compile_started
        correct, correctness_cases =
            candidate_correctness(backend, ka_device, correctness_shapes, p, atol, rtol, dtypes)
        workloads = correct ? [
            benchmark_workload(backend, ka_device, shape, p, steps, warmups, repetitions, atol, rtol)
            for shape in performance_shapes
        ] : []
        all_correct = correct && all(workload["correct"] for workload in workloads)
        speedup = all_correct && !isempty(workloads) ?
                  exp(mean(log(workload["speedup"]) for workload in workloads)) : nothing
        Dict(
            "schema_version" => "3.0", "candidate_id" => candidate_id, "language" => language,
            "backend" => backend, "evaluator_version" => evaluator_version,
            "status" => all_correct ? "passed" : "failed", "correct" => all_correct,
            "correctness_cases" => correctness_cases, "workloads" => workloads,
            "geometric_mean_speedup" => speedup, "compile_seconds" => compile_seconds,
            "end_to_end_seconds" => time() - started,
            "environment" => Dict("backend" => backend, "julia_threads" => Threads.nthreads()),
            "error" => nothing, "created_at" => string(Dates.now(Dates.UTC)),
        )
    catch exception
        Dict(
            "schema_version" => "3.0", "candidate_id" => candidate_id, "language" => language,
            "backend" => backend, "evaluator_version" => evaluator_version,
            "status" => "error", "correct" => false, "workloads" => [],
            "geometric_mean_speedup" => nothing, "compile_seconds" => nothing,
            "end_to_end_seconds" => time() - started,
            "environment" => Dict("backend" => backend, "julia_threads" => Threads.nthreads()),
            "error" => sprint(showerror, exception, catch_backtrace()),
            "created_at" => string(Dates.now(Dates.UTC)),
        )
    end
    mkpath(dirname(output))
    open(output, "w") do handle
        JSON3.pretty(handle, result)
        write(handle, '\n')
    end
    println(output)
    status = result["status"]
    status == "passed" && return
    exit(status == "failed" ? 2 : 1)
end

main()
