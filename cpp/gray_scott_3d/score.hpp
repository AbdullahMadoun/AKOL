#pragma once

// Argument parsing and result JSON for the 3D C++ evaluators.

#include "notebook.hpp"
#include "cpu/threads.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <sstream>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

struct EvalOptions {
    std::string candidate_id = "manual";
    std::filesystem::path output = "result.json";
    std::string language = "cpp-cpu";
    std::vector<std::array<int, 3>> shapes;
    std::vector<std::array<int, 3>> correctness_shapes;
    std::vector<int> correctness_steps = {1, 5, 7, 50};
    std::vector<std::string> correctness_dtypes = {"Float32", "Float64"};
    int steps = 200;
    int warmups = 1;
    int repetitions = 3;
    double atol = 1e-10;
    double rtol = 1e-8;
    int threads = 4;
    double compile_seconds = 0;
};

inline std::vector<std::array<int, 3>> parse_shape_list(const std::string& text) {
    std::vector<std::array<int, 3>> shapes;
    std::stringstream stream(text);
    std::string item;
    while (std::getline(stream, item, ',')) {
        if (item.empty()) {
            continue;
        }
        std::array<int, 3> shape{};
        char sep = 0;
        std::stringstream piece(item);
        piece >> shape[0] >> sep >> shape[1] >> sep >> shape[2];
        shapes.push_back(shape);
    }
    return shapes;
}

inline EvalOptions parse_eval_options(int argc, char** argv) {
    std::map<std::string, std::string> args;
    for (int index = 1; index + 1 < argc; index += 2) {
        args[std::string(argv[index]).substr(2)] = argv[index + 1];
    }
    EvalOptions options;
    if (args.count("candidate-id")) options.candidate_id = args["candidate-id"];
    if (args.count("output")) options.output = args["output"];
    if (args.count("language")) options.language = args["language"];
    if (args.count("shapes")) options.shapes = parse_shape_list(args["shapes"]);
    if (args.count("correctness-shapes")) options.correctness_shapes = parse_shape_list(args["correctness-shapes"]);
    if (args.count("correctness-steps")) {
        options.correctness_steps.clear();
        std::stringstream stream(args["correctness-steps"]);
        std::string item;
        while (std::getline(stream, item, ',')) {
            if (!item.empty()) options.correctness_steps.push_back(std::stoi(item));
        }
    }
    if (args.count("correctness-dtypes")) {
        options.correctness_dtypes.clear();
        std::stringstream stream(args["correctness-dtypes"]);
        std::string item;
        while (std::getline(stream, item, ',')) {
            if (!item.empty()) options.correctness_dtypes.push_back(item);
        }
    }
    if (args.count("steps")) options.steps = std::stoi(args["steps"]);
    if (args.count("warmups")) options.warmups = std::stoi(args["warmups"]);
    if (args.count("repetitions")) options.repetitions = std::stoi(args["repetitions"]);
    if (args.count("atol")) options.atol = std::stod(args["atol"]);
    if (args.count("rtol")) options.rtol = std::stod(args["rtol"]);
    if (args.count("threads")) options.threads = std::stoi(args["threads"]);
    if (args.count("compile-seconds")) options.compile_seconds = std::stod(args["compile-seconds"]);
    return options;
}

template <typename Real>
inline bool faces_frozen(const std::vector<Real>& actual, const std::vector<Real>& initial, int nx, int ny, int nz) {
    for (int z = 0; z < nz; ++z) {
        for (int y = 0; y < ny; ++y) {
            for (int x = 0; x < nx; ++x) {
                if (x == 0 || y == 0 || z == 0 || x + 1 == nx || y + 1 == ny || z + 1 == nz) {
                    if (actual[field_index(x, y, z, nx, ny)] != initial[field_index(x, y, z, nx, ny)]) {
                        return false;
                    }
                }
            }
        }
    }
    return true;
}

struct Judgment {
    bool correct = false;
    double max_abs = 0;
    double relative = 0;
};

inline Judgment judge(
    const GrayScottFields& actual, const GrayScottFields& expected, const GrayScottFields& initial,
    double atol, double rtol
) {
    Judgment result{true, 0.0, 0.0};
    auto accumulate = [&](const std::vector<double>& got, const std::vector<double>& want) {
        double num = 0.0;
        double den = 0.0;
        for (std::size_t i = 0; i < got.size(); ++i) {
            if (!std::isfinite(got[i])) {
                result.correct = false;
                result.max_abs = std::numeric_limits<double>::infinity();
                result.relative = std::numeric_limits<double>::infinity();
                return;
            }
            const double diff = std::abs(got[i] - want[i]);
            result.max_abs = std::max(result.max_abs, diff);
            if (diff > atol + rtol * std::abs(want[i])) {
                result.correct = false;
            }
            num += diff * diff;
            den += want[i] * want[i];
        }
        const double relative = std::sqrt(num) / std::max(std::sqrt(den), std::numeric_limits<double>::epsilon());
        result.relative = std::max(result.relative, relative);
    };
    accumulate(actual.U, expected.U);
    accumulate(actual.V, expected.V);
    if (!faces_frozen(actual.U, initial.U, actual.nx, actual.ny, actual.nz) ||
        !faces_frozen(actual.V, initial.V, actual.nx, actual.ny, actual.nz)) {
        result.correct = false;
    }
    return result;
}

template <typename Real>
inline Judgment judge_raw(
    const std::vector<Real>& actual_u, const std::vector<Real>& actual_v,
    const std::vector<Real>& expected_u, const std::vector<Real>& expected_v,
    const std::vector<Real>& initial_u, const std::vector<Real>& initial_v,
    int nx, int ny, int nz, double atol, double rtol
) {
    GrayScottFields actual{nx, ny, nz, {}, {}};
    GrayScottFields expected{nx, ny, nz, {}, {}};
    GrayScottFields initial{nx, ny, nz, {}, {}};
    auto widen = [](const std::vector<Real>& values) {
        std::vector<double> out(values.size());
        for (std::size_t i = 0; i < values.size(); ++i) out[i] = static_cast<double>(values[i]);
        return out;
    };
    actual.U = widen(actual_u);
    actual.V = widen(actual_v);
    expected.U = widen(expected_u);
    expected.V = widen(expected_v);
    initial.U = widen(initial_u);
    initial.V = widen(initial_v);
    return judge(actual, expected, initial, atol, rtol);
}

inline double median_of(std::vector<double> values);
inline void write_eval_json(
    const EvalOptions& options, const std::string& backend, const std::string& version,
    bool correct, const std::string& cases_json, const std::string& workloads_json,
    double speedup_or_nan, double end_to_end, const std::string& error
);

inline double milliseconds_since(std::chrono::steady_clock::time_point started) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
}

// `run(fields, params, steps, baseline)` advances a copy of the initial fields.
template <typename Run, typename Run32 = std::nullptr_t>
int evaluate_main(int argc, char** argv, const char* backend, const char* version, Run&& run, Run32&& run32 = nullptr) {
    const auto started = std::chrono::steady_clock::now();
    EvalOptions options;
    try {
        options = parse_eval_options(argc, argv);
        if (options.threads > 0) {
            cpu_thread_count() = options.threads;
        }
        const GrayScottParams params;
        std::ostringstream cases;
        cases << std::setprecision(17) << '[';
        bool correct = true;
        bool first = true;
        for (const auto& shape : options.correctness_shapes) {
            for (int steps : options.correctness_steps) {
                GrayScottFields initial = initialize_fields(shape[0], shape[1], shape[2]);
                GrayScottFields expected = initial;
                GrayScottFields actual = initial;
                run(expected, params, steps, true);
                run(actual, params, steps, false);
                const Judgment judgment = judge(actual, expected, initial, options.atol, options.rtol);
                correct = correct && judgment.correct;
                cases << (first ? "" : ",") << "{\"dtype\":\"Float64\",\"shape\":[" << shape[0] << ','
                      << shape[1] << ',' << shape[2] << "],\"steps\":" << steps
                      << ",\"correct\":" << (judgment.correct ? "true" : "false")
                      << ",\"atol\":" << options.atol << ",\"rtol\":" << options.rtol
                      << ",\"max_abs_error\":" << judgment.max_abs
                      << ",\"relative_l2_error\":" << judgment.relative << '}';
                first = false;
            }
        }
        const bool want_float32 = std::find(
            options.correctness_dtypes.begin(), options.correctness_dtypes.end(), "Float32"
        ) != options.correctness_dtypes.end();
        if (want_float32) {
            if constexpr (std::is_same_v<std::decay_t<Run32>, std::nullptr_t>) {
                throw std::runtime_error("Float32 correctness was requested and this evaluator has no Float32 kernel");
            } else {
                const double atol32 = 1e-5;
                const double rtol32 = 1e-5;
                for (const auto& shape : options.correctness_shapes) {
                    for (int steps : options.correctness_steps) {
                        GrayScottFields initial = initialize_fields(shape[0], shape[1], shape[2]);
                        std::vector<float> u0(initial.U.size());
                        std::vector<float> v0(initial.V.size());
                        for (std::size_t i = 0; i < u0.size(); ++i) {
                            u0[i] = static_cast<float>(initial.U[i]);
                            v0[i] = static_cast<float>(initial.V[i]);
                        }
                        std::vector<float> expected_u = u0;
                        std::vector<float> expected_v = v0;
                        std::vector<float> actual_u = u0;
                        std::vector<float> actual_v = v0;
                        run32(expected_u, expected_v, shape[0], shape[1], shape[2], params, steps, true);
                        run32(actual_u, actual_v, shape[0], shape[1], shape[2], params, steps, false);
                        const Judgment judgment = judge_raw(
                            actual_u, actual_v, expected_u, expected_v, u0, v0, shape[0], shape[1], shape[2],
                            atol32, rtol32
                        );
                        correct = correct && judgment.correct;
                        cases << (first ? "" : ",") << "{\"dtype\":\"Float32\",\"shape\":[" << shape[0] << ','
                              << shape[1] << ',' << shape[2] << "],\"steps\":" << steps
                              << ",\"correct\":" << (judgment.correct ? "true" : "false")
                              << ",\"atol\":" << atol32 << ",\"rtol\":" << rtol32
                              << ",\"max_abs_error\":" << judgment.max_abs
                              << ",\"relative_l2_error\":" << judgment.relative << '}';
                        first = false;
                    }
                }
            }
        }
        cases << ']';
        std::ostringstream workloads;
        workloads << std::setprecision(17) << '[';
        double log_speedup = 0.0;
        int workload_count = 0;
        if (correct) {
            bool first_workload = true;
            for (const auto& shape : options.shapes) {
                const int warmup_steps = std::min(options.steps, 10);
                for (int i = 0; i < options.warmups; ++i) {
                    GrayScottFields scratch = initialize_fields(shape[0], shape[1], shape[2]);
                    run(scratch, params, warmup_steps, true);
                    scratch = initialize_fields(shape[0], shape[1], shape[2]);
                    run(scratch, params, warmup_steps, false);
                }
                std::vector<double> baseline_samples;
                std::vector<double> candidate_samples;
                GrayScottFields last_expected;
                GrayScottFields last_actual;
                GrayScottFields initial;
                for (int repetition = 0; repetition < options.repetitions; ++repetition) {
                    const bool baseline_first = repetition % 2 == 0;
                    for (bool baseline_turn : {baseline_first, !baseline_first}) {
                        GrayScottFields fields = initialize_fields(shape[0], shape[1], shape[2]);
                        if (baseline_turn && repetition == 0) initial = fields;
                        const auto tick = std::chrono::steady_clock::now();
                        run(fields, params, options.steps, baseline_turn);
                        const double elapsed = milliseconds_since(tick);
                        if (baseline_turn) {
                            baseline_samples.push_back(elapsed);
                            last_expected = std::move(fields);
                        } else {
                            candidate_samples.push_back(elapsed);
                            last_actual = std::move(fields);
                        }
                    }
                }
                if (initial.U.empty()) initial = initialize_fields(shape[0], shape[1], shape[2]);
                const Judgment judgment = judge(last_actual, last_expected, initial, options.atol, options.rtol);
                correct = correct && judgment.correct;
                const double baseline_median = median_of(baseline_samples);
                const double candidate_median = median_of(candidate_samples);
                log_speedup += std::log(baseline_median / candidate_median);
                ++workload_count;
                workloads << (first_workload ? "" : ",") << "{\"shape\":[" << shape[0] << ',' << shape[1]
                          << ',' << shape[2] << "],\"baseline_samples_ms\":[";
                for (std::size_t i = 0; i < baseline_samples.size(); ++i) workloads << (i ? "," : "") << baseline_samples[i];
                workloads << "],\"candidate_samples_ms\":[";
                for (std::size_t i = 0; i < candidate_samples.size(); ++i) workloads << (i ? "," : "") << candidate_samples[i];
                workloads << "],\"baseline_median_ms\":" << baseline_median
                          << ",\"candidate_median_ms\":" << candidate_median
                          << ",\"baseline_std_ms\":0,\"candidate_std_ms\":0,\"speedup\":"
                          << baseline_median / candidate_median
                          << ",\"correct\":" << (judgment.correct ? "true" : "false")
                          << ",\"max_abs_error\":" << judgment.max_abs
                          << ",\"relative_l2_error\":" << judgment.relative
                          << ",\"timer\":\"cpu_ns\"}";
                first_workload = false;
            }
        }
        workloads << ']';
        const double speedup = workload_count ? std::exp(log_speedup / workload_count) : NAN;
        write_eval_json(
            options, backend, version, correct, cases.str(), workloads.str(), speedup,
            milliseconds_since(started) / 1000.0, ""
        );
        std::cout << options.output.string() << '\n';
        return correct ? 0 : 2;
    } catch (const std::exception& exception) {
        write_eval_json(options, backend, version, false, "[]", "[]", NAN, milliseconds_since(started) / 1000.0, exception.what());
        std::cerr << exception.what() << '\n';
        return 1;
    }
}

inline double median_of(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    const std::size_t mid = values.size() / 2;
    return values.size() % 2 ? values[mid] : 0.5 * (values[mid - 1] + values[mid]);
}

inline void write_eval_json(
    const EvalOptions& options, const std::string& backend, const std::string& version,
    bool correct, const std::string& cases_json, const std::string& workloads_json,
    double speedup_or_nan, double end_to_end, const std::string& error
) {
    if (!options.output.parent_path().empty()) std::filesystem::create_directories(options.output.parent_path());
    std::ofstream output(options.output);
    output << std::setprecision(17);
    output << "{\"schema_version\":\"3.0\",\"candidate_id\":\"" << options.candidate_id
           << "\",\"language\":\"" << options.language << "\",\"backend\":\"" << backend
           << "\",\"evaluator_version\":\"" << version << "\",\"status\":\""
           << (error.empty() ? (correct ? "passed" : "failed") : "error")
           << "\",\"correct\":" << (correct ? "true" : "false")
           << ",\"correctness_cases\":" << (cases_json.empty() ? "[]" : cases_json)
           << ",\"workloads\":" << (workloads_json.empty() ? "[]" : workloads_json)
           << ",\"geometric_mean_speedup\":";
    if (correct && std::isfinite(speedup_or_nan)) output << speedup_or_nan;
    else output << "null";
    output << ",\"compile_seconds\":" << options.compile_seconds
           << ",\"end_to_end_seconds\":" << end_to_end
           << ",\"environment\":{\"threads\":" << options.threads << "},\"error\":";
    if (error.empty()) output << "null";
    else output << "\"" << error << "\"";
    output << "}\n";
}
