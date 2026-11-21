#include "gray_scott_3d/cpu/baseline.hpp"
#include "gray_scott_3d/cpu/candidate.hpp"
#include "gray_scott_3d/score.hpp"

#include <vector>

int main(int argc, char** argv) {
    return evaluate_main(
        argc, argv, "cpu", "gray-scott-3d-cpp-cpu-v1",
        [](GrayScottFields& fields, const GrayScottParams& params, int steps, bool baseline) {
            if (baseline) gray_scott_cpu_baseline::run(fields, params, steps);
            else gray_scott_cpu_candidate::run(fields, params, steps);
        },
        [](std::vector<float>& u, std::vector<float>& v, int nx, int ny, int nz, const GrayScottParams& params, int steps, bool baseline) {
            if (baseline) gray_scott_cpu_baseline::run_buffer(u.data(), v.data(), nx, ny, nz, params, steps);
            else gray_scott_cpu_candidate::run_buffer(u.data(), v.data(), nx, ny, nz, params, steps);
        }
    );
}
