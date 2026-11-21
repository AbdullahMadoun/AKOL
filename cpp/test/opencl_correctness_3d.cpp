#include "../gray_scott_3d/baseline_opencl.hpp"
#include "../gray_scott_3d/candidate_opencl.hpp"
#include "../gray_scott_3d/cpu/baseline.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <string>
#include <vector>

// The H200 OpenCL compiler is about 1 ulp away from the CPU on the noise field.
// The scored check is candidate against the OpenCL baseline, with the same
// tolerances as the evaluator. The baseline must also stay within those
// tolerances of the CPU oracle, which is what catches a wrong stencil.

template <typename Real>
double max_abs(const std::vector<Real>& got, const std::vector<Real>& want) {
    double max_diff = 0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        max_diff = std::max(
            max_diff, std::abs(static_cast<double>(got[i]) - static_cast<double>(want[i]))
        );
    }
    return max_diff;
}

template <typename Real>
bool within(const std::vector<Real>& got, const std::vector<Real>& want, double atol, double rtol) {
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double have = static_cast<double>(got[i]);
        const double need = static_cast<double>(want[i]);
        if (std::abs(have - need) > atol + rtol * std::abs(need)) {
            return false;
        }
    }
    return true;
}

static std::vector<float> as_float(const std::vector<double>& values) {
    std::vector<float> out(values.size());
    for (std::size_t i = 0; i < values.size(); ++i) {
        out[i] = static_cast<float>(values[i]);
    }
    return out;
}

int main() {
    try {
        cpu_thread_count() = 4;
        const GrayScottParams params;
        const double atol64 = 1e-10;
        const double rtol64 = 1e-8;
        const double atol32 = 1e-5;
        const double rtol32 = 1e-5;
        double worst64 = 0;
        double worst32 = 0;
        const int shapes[][3] = {{17, 19, 23}, {16, 17, 18}};
        for (const auto& shape : shapes) {
            for (int steps : {1, 7}) {
                const GrayScottFields initial = initialize_fields(shape[0], shape[1], shape[2]);
                GrayScottFields cpu = initial;
                GrayScottFields baseline = initial;
                GrayScottFields candidate = initial;
                gray_scott_cpu_baseline::run(cpu, params, steps);
                gray_scott_opencl_baseline::run(baseline, params, steps);
                gray_scott_opencl_candidate::run(candidate, params, steps);
                const double baseline_u = max_abs(baseline.U, cpu.U);
                const double baseline_v = max_abs(baseline.V, cpu.V);
                const double candidate_u = max_abs(candidate.U, baseline.U);
                const double candidate_v = max_abs(candidate.V, baseline.V);
                worst64 = std::max(worst64, std::max(baseline_u, baseline_v));
                const std::string label = std::to_string(shape[0]) + "x" + std::to_string(shape[1]) + "x" +
                                           std::to_string(shape[2]) + " after " + std::to_string(steps);
                if (!within(baseline.U, cpu.U, atol64, rtol64) || !within(baseline.V, cpu.V, atol64, rtol64) ||
                    !within(candidate.U, baseline.U, atol64, rtol64) ||
                    !within(candidate.V, baseline.V, atol64, rtol64)) {
                    std::cerr << "OpenCL drifted on " << label << " (baseline vs CPU " << baseline_u << " / "
                              << baseline_v << ", candidate vs baseline " << candidate_u << " / " << candidate_v
                              << ")\n";
                    return 1;
                }

                std::vector<float> cpu_u = as_float(initial.U);
                std::vector<float> cpu_v = as_float(initial.V);
                std::vector<float> base_u = cpu_u;
                std::vector<float> base_v = cpu_v;
                std::vector<float> cand_u = cpu_u;
                std::vector<float> cand_v = cpu_v;
                gray_scott_cpu_baseline::run_buffer(
                    cpu_u.data(), cpu_v.data(), shape[0], shape[1], shape[2], params, steps
                );
                gray_scott_opencl_baseline::run_float(base_u, base_v, shape[0], shape[1], shape[2], params, steps);
                gray_scott_opencl_candidate::run_float(cand_u, cand_v, shape[0], shape[1], shape[2], params, steps);
                const double f_base = std::max(max_abs(base_u, cpu_u), max_abs(base_v, cpu_v));
                const double f_cand = std::max(max_abs(cand_u, base_u), max_abs(cand_v, base_v));
                worst32 = std::max(worst32, f_base);
                if (!within(base_u, cpu_u, atol32, rtol32) || !within(base_v, cpu_v, atol32, rtol32) ||
                    !within(cand_u, base_u, atol32, rtol32) || !within(cand_v, base_v, atol32, rtol32)) {
                    std::cerr << "OpenCL Float32 drifted on " << label << " (baseline vs CPU " << f_base
                              << ", candidate vs baseline " << f_cand << ")\n";
                    return 1;
                }
            }
        }
        std::cout << "OpenCL 3D passed: candidate matches the baseline (max abs vs CPU Float64 " << worst64
                  << ", Float32 " << worst32 << ")\n";
    } catch (const std::exception& exception) {
        const std::string message = exception.what();
        if (message.find("no OpenCL") != std::string::npos || message.find("double") != std::string::npos) {
            std::cout << "[ Info ] " << message << "; OpenCL tests skipped\n";
            return 0;
        }
        std::cerr << message << "\n";
        return 1;
    }
    return 0;
}
