use std::env;
use std::fs;
use std::io::Write;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use gray_scott_3d::{baseline, candidate, hot, initialize, index, Fields, Params};

fn main() -> ExitCode {
    let mut args = env::args().skip(1);
    let command = args.next().unwrap_or_else(|| "eval".to_string());
    match command.as_str() {
        "dump" => {
            let dir = args.next().expect("dump directory");
            dump(&dir);
            ExitCode::SUCCESS
        }
        "eval" => match eval(env::args().skip(1).filter(|arg| arg != "eval")) {
            Ok(passed) => ExitCode::from(if passed { 0 } else { 2 }),
            Err(error) => {
                eprintln!("{error}");
                ExitCode::from(1)
            }
        },
        other => {
            eprintln!("unknown command {other}");
            ExitCode::from(1)
        }
    }
}

fn dump(dir: &str) {
    fs::create_dir_all(dir).unwrap();
    let params = Params::default();
    let shapes = [(17, 19, 23), (31, 29, 27), (32, 16, 24), (18, 20, 21)];
    for (nx, ny, nz) in shapes {
        for steps in [0, 1, 5, 7, 50] {
            let mut fields = initialize(nx, ny, nz);
            baseline::run(&mut fields, &params, steps, 4);
            write_bin(&format!("{dir}/noise-{nx}x{ny}x{nz}-s{steps}.bin"), &fields);
        }
    }
    let hots = [
        (16, 16, 16, 8, 8, 8),
        (16, 17, 18, 4, 5, 6),
        (16, 16, 16, 1, 1, 1),
        (16, 17, 18, 14, 15, 16),
    ];
    for (nx, ny, nz, x, y, z) in hots {
        for both in [false, true] {
            let mut fields = hot(nx, ny, nz, x, y, z, both);
            baseline::run(&mut fields, &params, 1, 4);
            let kind = if both { "hot-uv" } else { "hot-u" };
            write_bin(&format!("{dir}/{kind}-{nx}x{ny}x{nz}-{x}-{y}-{z}.bin"), &fields);
        }
    }
}

fn write_bin(path: &str, fields: &Fields) {
    let mut file = fs::File::create(path).unwrap();
    for value in fields.u.iter().chain(fields.v.iter()) {
        file.write_all(&value.to_le_bytes()).unwrap();
    }
}

struct Options {
    candidate_id: String,
    output: PathBuf,
    language: String,
    shapes: Vec<(usize, usize, usize)>,
    correctness_shapes: Vec<(usize, usize, usize)>,
    correctness_steps: Vec<usize>,
    steps: usize,
    warmups: usize,
    repetitions: usize,
    atol: f64,
    rtol: f64,
    threads: usize,
    compile_seconds: f64,
    correctness_dtypes: Vec<String>,
}

fn eval(args: impl Iterator<Item = String>) -> Result<bool, String> {
    let options = parse(args)?;
    let started = Instant::now();
    let params = Params::default();
    let gpu = options.language == "rust-gpu";
    if gpu && !cfg!(feature = "cuda") {
        return write_error(&options, started, "rust-gpu evaluator needs cargo --features cuda");
    }
    let mut cases = Vec::new();
    let mut all_correct = true;
    for shape in &options.correctness_shapes {
        for &steps in &options.correctness_steps {
            let (correct, max_abs, relative) = compare_case(*shape, steps, &params, &options, gpu)?;
            all_correct &= correct;
            cases.push(serde_json::json!({
                "dtype": "Float64",
                "shape": [shape.0, shape.1, shape.2],
                "steps": steps,
                "correct": correct,
                "atol": options.atol,
                "rtol": options.rtol,
                "max_abs_error": json_num(max_abs),
                "relative_l2_error": json_num(relative),
            }));
        }
    }
    if options.correctness_dtypes.iter().any(|name| name == "Float32") {
        const ATOL32: f64 = 1e-5;
        const RTOL32: f64 = 1e-5;
        for shape in &options.correctness_shapes {
            for &steps in &options.correctness_steps {
                let (correct, max_abs, relative) = compare_f32(*shape, steps, &params, &options, gpu)?;
                all_correct &= correct;
                cases.push(serde_json::json!({
                    "dtype": "Float32",
                    "shape": [shape.0, shape.1, shape.2],
                    "steps": steps,
                    "correct": correct,
                    "atol": ATOL32,
                    "rtol": RTOL32,
                    "max_abs_error": json_num(max_abs),
                    "relative_l2_error": json_num(relative),
                }));
            }
        }
    }
    let mut workloads = Vec::new();
    if all_correct {
        for shape in &options.shapes {
            let workload = time_case(*shape, &params, &options, gpu)?;
            all_correct &= workload["correct"].as_bool().unwrap();
            workloads.push(workload);
        }
    }
    let speedup = if all_correct && !workloads.is_empty() {
        let mean = workloads
            .iter()
            .map(|item| item["speedup"].as_f64().unwrap().ln())
            .sum::<f64>()
            / workloads.len() as f64;
        serde_json::Value::from(mean.exp())
    } else {
        serde_json::Value::Null
    };
    write_json(&options, &serde_json::json!({
        "schema_version": "3.0",
        "candidate_id": options.candidate_id,
        "language": options.language,
        "backend": if gpu { "cubecl" } else { "cpu" },
        "evaluator_version": "gray-scott-3d-rust-v1",
        "status": if all_correct { "passed" } else { "failed" },
        "correct": all_correct,
        "correctness_cases": cases,
        "workloads": workloads,
        "geometric_mean_speedup": speedup,
        "compile_seconds": options.compile_seconds,
        "end_to_end_seconds": started.elapsed().as_secs_f64(),
        "environment": {"timer": if gpu { "host_ns" } else { "cpu_ns" }, "threads": options.threads},
        "error": null,
    }))?;
    Ok(all_correct)
}

fn compare_case(
    shape: (usize, usize, usize),
    steps: usize,
    params: &Params,
    options: &Options,
    gpu: bool,
) -> Result<(bool, f64, f64), String> {
    let (expected, actual, initial) = run_pair(shape, steps, params, options.threads, gpu)?;
    Ok(judge(&actual, &expected, &initial, options.atol, options.rtol))
}

fn time_case(
    shape: (usize, usize, usize),
    params: &Params,
    options: &Options,
    gpu: bool,
) -> Result<serde_json::Value, String> {
    let warmup_steps = options.steps.min(10);
    for _ in 0..options.warmups {
        let _ = run_pair(shape, warmup_steps, params, options.threads, gpu)?;
    }
    let mut baseline_samples = Vec::new();
    let mut candidate_samples = Vec::new();
    let mut last_expected = None;
    let mut last_actual = None;
    let mut initial = None;
    for repetition in 0..options.repetitions {
        let mut base = initialize(shape.0, shape.1, shape.2);
        let mut cand = base.clone();
        initial = Some(base.clone());
        let (first_base, second_base) = if repetition % 2 == 0 { (true, false) } else { (false, true) };
        for baseline_turn in [first_base, second_base] {
            let started = Instant::now();
            if gpu {
                let result = run_gpu(&initial.clone().unwrap(), params, options.steps, baseline_turn)?;
                if baseline_turn {
                    base = result;
                } else {
                    cand = result;
                }
            } else if baseline_turn {
                baseline::run(&mut base, params, options.steps, options.threads);
            } else {
                candidate::run(&mut cand, params, options.steps, options.threads);
            }
            let elapsed = started.elapsed().as_secs_f64() * 1e3;
            if baseline_turn {
                baseline_samples.push(elapsed);
            } else {
                candidate_samples.push(elapsed);
            }
        }
        last_expected = Some(base);
        last_actual = Some(cand);
    }
    let (correct, max_abs, relative) = judge(
        last_actual.as_ref().unwrap(),
        last_expected.as_ref().unwrap(),
        initial.as_ref().unwrap(),
        options.atol,
        options.rtol,
    );
    let baseline_median = median(&baseline_samples);
    let candidate_median = median(&candidate_samples);
    Ok(serde_json::json!({
        "shape": [shape.0, shape.1, shape.2],
        "baseline_samples_ms": baseline_samples,
        "candidate_samples_ms": candidate_samples,
        "baseline_median_ms": baseline_median,
        "candidate_median_ms": candidate_median,
        "baseline_std_ms": sample_std(&baseline_samples),
        "candidate_std_ms": sample_std(&candidate_samples),
        "speedup": baseline_median / candidate_median,
        "correct": correct,
        "max_abs_error": json_num(max_abs),
        "relative_l2_error": json_num(relative),
        "timer": if gpu { "host_ns" } else { "cpu_ns" },
    }))
}

fn run_pair(
    shape: (usize, usize, usize),
    steps: usize,
    params: &Params,
    threads: usize,
    gpu: bool,
) -> Result<(Fields, Fields, Fields), String> {
    let initial = initialize(shape.0, shape.1, shape.2);
    if gpu {
        let expected = run_gpu(&initial, params, steps, true)?;
        let actual = run_gpu(&initial, params, steps, false)?;
        Ok((expected, actual, initial))
    } else {
        let mut expected = initial.clone();
        let mut actual = initial.clone();
        baseline::run(&mut expected, params, steps, threads);
        candidate::run(&mut actual, params, steps, threads);
        Ok((expected, actual, initial))
    }
}

fn compare_f32(
    shape: (usize, usize, usize),
    steps: usize,
    params: &Params,
    options: &Options,
    gpu: bool,
) -> Result<(bool, f64, f64), String> {
    let initial = initialize(shape.0, shape.1, shape.2);
    let u0: Vec<f32> = initial.u.iter().map(|value| *value as f32).collect();
    let v0: Vec<f32> = initial.v.iter().map(|value| *value as f32).collect();
    let (expected_u, expected_v, actual_u, actual_v) = if gpu {
        let (expected_u, expected_v) = run_gpu_f32(&u0, &v0, shape, params, steps, true)?;
        let (actual_u, actual_v) = run_gpu_f32(&u0, &v0, shape, params, steps, false)?;
        (expected_u, expected_v, actual_u, actual_v)
    } else {
        let mut expected_u = u0.clone();
        let mut expected_v = v0.clone();
        let mut actual_u = u0.clone();
        let mut actual_v = v0.clone();
        baseline::run_slice(&mut expected_u, &mut expected_v, shape.0, shape.1, shape.2, params, steps, options.threads);
        candidate::run_slice(&mut actual_u, &mut actual_v, shape.0, shape.1, shape.2, params, steps, options.threads);
        (expected_u, expected_v, actual_u, actual_v)
    };
    let widen = |values: &[f32]| values.iter().map(|value| *value as f64).collect();
    let expected = Fields { nx: shape.0, ny: shape.1, nz: shape.2, u: widen(&expected_u), v: widen(&expected_v) };
    let actual = Fields { nx: shape.0, ny: shape.1, nz: shape.2, u: widen(&actual_u), v: widen(&actual_v) };
    let start = Fields { nx: shape.0, ny: shape.1, nz: shape.2, u: widen(&u0), v: widen(&v0) };
    Ok(judge(&actual, &expected, &start, 1e-5, 1e-5))
}

fn run_gpu_f32(
    u: &[f32],
    v: &[f32],
    shape: (usize, usize, usize),
    params: &Params,
    steps: usize,
    baseline_turn: bool,
) -> Result<(Vec<f32>, Vec<f32>), String> {
    #[cfg(feature = "cuda")]
    {
        let device = cubecl::Device::cuda(0).map_err(|error| format!("{error:?}"))?;
        let result = if baseline_turn {
            gray_scott_3d::gpu::run_f32(u, v, shape.0, shape.1, shape.2, params, steps, &device)
        } else {
            gray_scott_3d::gpu_candidate::run_f32(u, v, shape.0, shape.1, shape.2, params, steps, &device)
        };
        return Ok(result);
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (u, v, shape, params, steps, baseline_turn);
        Err("built without the cuda feature".to_string())
    }
}

fn run_gpu(initial: &Fields, params: &Params, steps: usize, baseline_turn: bool) -> Result<Fields, String> {
    #[cfg(feature = "cuda")]
    {
        let device = cubecl::Device::cuda(0).map_err(|error| format!("{error:?}"))?;
        let (u, v) = if baseline_turn {
            gray_scott_3d::gpu::run(&initial.u, &initial.v, initial.nx, initial.ny, initial.nz, params, steps, &device)
        } else {
            gray_scott_3d::gpu_candidate::run(
                &initial.u, &initial.v, initial.nx, initial.ny, initial.nz, params, steps, &device,
            )
        };
        return Ok(Fields { nx: initial.nx, ny: initial.ny, nz: initial.nz, u, v });
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (initial, params, steps, baseline_turn);
        Err("built without the cuda feature".to_string())
    }
}

fn judge(actual: &Fields, expected: &Fields, initial: &Fields, atol: f64, rtol: f64) -> (bool, f64, f64) {
    let max_abs = max_abs(&actual.u, &expected.u).max(max_abs(&actual.v, &expected.v));
    let relative = relative_l2(&actual.u, &expected.u).max(relative_l2(&actual.v, &expected.v));
    let close = allclose(&actual.u, &expected.u, atol, rtol) && allclose(&actual.v, &expected.v, atol, rtol);
    let faces = faces_frozen(&actual.u, &initial.u, actual.nx, actual.ny, actual.nz)
        && faces_frozen(&actual.v, &initial.v, actual.nx, actual.ny, actual.nz);
    (close && faces && max_abs.is_finite(), max_abs, relative)
}

fn faces_frozen(actual: &[f64], initial: &[f64], nx: usize, ny: usize, nz: usize) -> bool {
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                if x == 0 || y == 0 || z == 0 || x + 1 == nx || y + 1 == ny || z + 1 == nz {
                    let i = index(x, y, z, nx, ny);
                    if actual[i] != initial[i] {
                        return false;
                    }
                }
            }
        }
    }
    true
}

fn allclose(actual: &[f64], expected: &[f64], atol: f64, rtol: f64) -> bool {
    actual.iter().zip(expected).all(|(a, e)| a.is_finite() && (a - e).abs() <= atol + rtol * e.abs())
}

fn max_abs(actual: &[f64], expected: &[f64]) -> f64 {
    actual.iter().zip(expected).map(|(a, e)| (a - e).abs()).fold(0.0, f64::max)
}

fn relative_l2(actual: &[f64], expected: &[f64]) -> f64 {
    let mut num = 0.0;
    let mut den = 0.0;
    for (a, e) in actual.iter().zip(expected) {
        num += (a - e) * (a - e);
        den += e * e;
    }
    num.sqrt() / den.sqrt().max(f64::EPSILON)
}

fn median(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let mid = sorted.len() / 2;
    if sorted.len() % 2 == 1 { sorted[mid] } else { 0.5 * (sorted[mid - 1] + sorted[mid]) }
}

fn sample_std(values: &[f64]) -> f64 {
    if values.len() < 2 {
        return 0.0;
    }
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    let var = values.iter().map(|value| (value - mean).powi(2)).sum::<f64>() / (values.len() - 1) as f64;
    var.sqrt()
}

fn json_num(value: f64) -> serde_json::Value {
    if value.is_finite() { serde_json::Value::from(value) } else { serde_json::Value::Null }
}

fn parse(args: impl Iterator<Item = String>) -> Result<Options, String> {
    let list: Vec<String> = args.collect();
    let mut map = std::collections::HashMap::new();
    let mut index = 0;
    while index < list.len() {
        let key = list[index].strip_prefix("--").ok_or_else(|| format!("expected option, got {}", list[index]))?;
        let value = list.get(index + 1).ok_or_else(|| format!("missing value for {key}"))?;
        map.insert(key.to_string(), value.clone());
        index += 2;
    }
    let get = |key: &str, default: &str| map.get(key).cloned().unwrap_or_else(|| default.to_string());
    Ok(Options {
        candidate_id: get("candidate-id", "manual"),
        output: PathBuf::from(get("output", "result.json")),
        language: get("language", "rust-cpu"),
        shapes: parse_shapes(&get("shapes", "64x64x64")),
        correctness_shapes: parse_shapes(&get("correctness-shapes", "17x19x23")),
        correctness_steps: get("correctness-steps", "1,5,7,50")
            .split(',')
            .filter(|item| !item.is_empty())
            .map(|item| item.parse().unwrap())
            .collect(),
        steps: get("steps", "200").parse().unwrap(),
        warmups: get("warmups", "1").parse().unwrap(),
        repetitions: get("repetitions", "3").parse().unwrap(),
        atol: get("atol", "1e-10").parse().unwrap(),
        rtol: get("rtol", "1e-8").parse().unwrap(),
        threads: get("threads", "4").parse().unwrap(),
        compile_seconds: get("compile-seconds", "0").parse().unwrap(),
        correctness_dtypes: get("correctness-dtypes", "Float32,Float64")
            .split(',')
            .filter(|item| !item.is_empty())
            .map(|item| item.to_string())
            .collect(),
    })
}

fn parse_shapes(value: &str) -> Vec<(usize, usize, usize)> {
    value
        .split(',')
        .filter(|item| !item.is_empty())
        .map(|item| {
            let dims: Vec<usize> = item.split('x').map(|dim| dim.parse().unwrap()).collect();
            (dims[0], dims[1], dims[2])
        })
        .collect()
}

fn write_json(options: &Options, value: &serde_json::Value) -> Result<(), String> {
    if let Some(parent) = options.output.parent() {
        fs::create_dir_all(parent).map_err(|error| error.to_string())?;
    }
    fs::write(&options.output, serde_json::to_string_pretty(value).unwrap() + "\n").map_err(|error| error.to_string())
}

fn write_error(options: &Options, started: Instant, error: &str) -> Result<bool, String> {
    write_json(options, &serde_json::json!({
        "schema_version": "3.0",
        "candidate_id": options.candidate_id,
        "language": options.language,
        "backend": "cubecl",
        "evaluator_version": "gray-scott-3d-rust-v1",
        "status": "error",
        "correct": false,
        "workloads": [],
        "geometric_mean_speedup": null,
        "end_to_end_seconds": started.elapsed().as_secs_f64(),
        "environment": {},
        "error": error,
    }))?;
    Err(error.to_string())
}
