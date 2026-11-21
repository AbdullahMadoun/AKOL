#include "gray_scott_3d/baseline_opencl.hpp"
#include "gray_scott_3d/candidate_opencl.hpp"
#include "gray_scott_3d/score.hpp"

#include <vector>

int main(int argc, char** argv) {
    return evaluate_main(
        argc, argv, "opencl", "gray-scott-3d-cpp-opencl-v1",
        [](GrayScottFields& fields, const GrayScottParams& params, int steps, bool baseline) {
            if (baseline) gray_scott_opencl_baseline::run(fields, params, steps);
            else gray_scott_opencl_candidate::run(fields, params, steps);
        },
        [](std::vector<float>& u, std::vector<float>& v, int nx, int ny, int nz, const GrayScottParams& params, int steps, bool baseline) {
            if (baseline) gray_scott_opencl_baseline::run_float(u, v, nx, ny, nz, params, steps);
            else gray_scott_opencl_candidate::run_float(u, v, nx, ny, nz, params, steps);
        }
    );
}
