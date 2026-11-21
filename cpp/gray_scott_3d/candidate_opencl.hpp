#pragma once

#include "opencl_run.hpp"

namespace gray_scott_opencl_candidate {

inline void run(GrayScottFields& fields, const GrayScottParams& params, int steps) {
    run_opencl(opencl_kernel_path("candidate_kernel.cl"), fields, params, steps, 8);
}

inline void run_float(
    std::vector<float>& u, std::vector<float>& v, int nx, int ny, int nz, const GrayScottParams& params, int steps
) {
    run_opencl_typed<float>(
        opencl_kernel_path("candidate_kernel.cl"), u.data(), v.data(), u.size(), nx, ny, nz, params, steps, 8,
        "-DGS_FLOAT"
    );
}

}  // namespace gray_scott_opencl_candidate
