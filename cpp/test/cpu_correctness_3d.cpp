#include "baseline.hpp"
#include "candidate.hpp"

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace {

const int SHAPES[][3] = {{17, 19, 23}, {31, 29, 27}, {32, 16, 24}, {18, 20, 21}};
const int STEPS[] = {1, 5, 7, 50};
const int HOTS[][6] = {{16, 16, 16, 8, 8, 8}, {16, 17, 18, 4, 5, 6}, {16, 16, 16, 1, 1, 1}, {16, 17, 18, 14, 15, 16}};

GrayScottFields impulse(int nx, int ny, int nz, int x, int y, int z, bool both) {
    const GrayScottParams p;
    GrayScottFields fields{nx, ny, nz, std::vector<double>(nx * ny * nz), std::vector<double>(nx * ny * nz)};
    for (int k = 1; k < nz - 1; ++k) {
        for (int j = 1; j < ny - 1; ++j) {
            for (int i = 1; i < nx - 1; ++i) {
                const int manhattan = std::abs(i - x) + std::abs(j - y) + std::abs(k - z);
                double lap = 0.0;
                double cell_u = 0.0;
                double cell_v = 0.0;
                if (manhattan == 0) {
                    lap = -6.0;
                    cell_u = 1.0;
                    cell_v = both ? 1.0 : 0.0;
                } else if (manhattan == 1) {
                    lap = 1.0;
                }
                const double lap_v = both ? lap : 0.0;
                const double uvv = cell_u * (cell_v * cell_v);
                const double du = p.D_u * lap - uvv + p.F * (1.0 - cell_u);
                const double dv = p.D_v * lap_v + uvv - (p.F + p.k) * cell_v;
                const std::size_t at = field_index(i, j, k, nx, ny);
                fields.U[at] = cell_u + du * p.dt;
                fields.V[at] = cell_v + dv * p.dt;
            }
        }
    }
    return fields;
}

GrayScottFields hot_fields(int nx, int ny, int nz, int x, int y, int z, bool both) {
    GrayScottFields fields{nx, ny, nz, std::vector<double>(nx * ny * nz), std::vector<double>(nx * ny * nz)};
    fields.U[field_index(x, y, z, nx, ny)] = 1.0;
    if (both) {
        fields.V[field_index(x, y, z, nx, ny)] = 1.0;
    }
    return fields;
}

bool faces_frozen(const std::vector<double>& actual, const std::vector<double>& initial, int nx, int ny, int nz) {
    for (int z = 0; z < nz; ++z) {
        for (int y = 0; y < ny; ++y) {
            for (int x = 0; x < nx; ++x) {
                if (x == 0 || y == 0 || z == 0 || x == nx - 1 || y == ny - 1 || z == nz - 1) {
                    const std::size_t i = field_index(x, y, z, nx, ny);
                    if (actual[i] != initial[i]) {
                        return false;
                    }
                }
            }
        }
    }
    return true;
}

void write_bin(const std::filesystem::path& path, const GrayScottFields& fields) {
    std::ofstream output(path, std::ios::binary);
    output.write(reinterpret_cast<const char*>(fields.U.data()), fields.U.size() * sizeof(double));
    output.write(reinterpret_cast<const char*>(fields.V.data()), fields.V.size() * sizeof(double));
}

void dump(const std::filesystem::path& dir) {
    std::filesystem::create_directories(dir);
    const GrayScottParams params;
    for (const auto& shape : SHAPES) {
        for (int steps : {0, 1, 5, 7, 50}) {
            GrayScottFields fields = initialize_fields(shape[0], shape[1], shape[2]);
            gray_scott_cpu_baseline::run(fields, params, steps);
            write_bin(dir / ("noise-" + std::to_string(shape[0]) + "x" + std::to_string(shape[1]) + "x" +
                              std::to_string(shape[2]) + "-s" + std::to_string(steps) + ".bin"),
                      fields);
        }
    }
    for (const auto& hot : HOTS) {
        for (bool both : {false, true}) {
            GrayScottFields fields = hot_fields(hot[0], hot[1], hot[2], hot[3], hot[4], hot[5], both);
            gray_scott_cpu_baseline::run(fields, params, 1);
            const char* kind = both ? "hot-uv" : "hot-u";
            write_bin(dir / (std::string(kind) + "-" + std::to_string(hot[0]) + "x" + std::to_string(hot[1]) + "x" +
                              std::to_string(hot[2]) + "-" + std::to_string(hot[3]) + "-" + std::to_string(hot[4]) +
                              "-" + std::to_string(hot[5]) + ".bin"),
                      fields);
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    cpu_thread_count() = 4;
    const GrayScottParams params;
    const GrayScottFields initial = initialize_fields(17, 19, 23);
    const int first8[] = {70, 10, 16, 94, 47, 3, 53, 17};
    for (int i = 0; i < 8; ++i) {
        if (std::llround(initial.U[i] * 1000.0) != first8[i]) {
            std::cerr << "initial generator drifted at " << i << "\n";
            return 1;
        }
    }
    int x0, x1, y0, y1, z0, z1;
    cube_bounds(17, x0, x1);
    cube_bounds(19, y0, y1);
    cube_bounds(23, z0, z1);
    if (initial.U[field_index(x0 + 1, y0 + 1, z0 + 1, 17, 19)] != 0.5 ||
        initial.V[field_index(x0 + 1, y0 + 1, z0 + 1, 17, 19)] != 0.25 ||
        initial.U[field_index(x0 + 1, y0 + 1, z0 - 1, 17, 19)] > 0.1) {
        std::cerr << "seed cube uses one axis for all three dimensions\n";
        return 1;
    }

    for (const auto& shape : SHAPES) {
        for (int steps : STEPS) {
            GrayScottFields expected = initialize_fields(shape[0], shape[1], shape[2]);
            GrayScottFields actual = expected;
            const GrayScottFields start = expected;
            gray_scott_cpu_baseline::run(expected, params, steps);
            gray_scott_cpu_candidate::run(actual, params, steps);
            if (expected.U != actual.U || expected.V != actual.V ||
                !faces_frozen(actual.U, start.U, shape[0], shape[1], shape[2]) ||
                !faces_frozen(actual.V, start.V, shape[0], shape[1], shape[2])) {
                std::cerr << "candidate drifted on " << shape[0] << "x" << shape[1] << "x" << shape[2]
                          << " after " << steps << "\n";
                return 1;
            }
        }
    }

    for (const auto& hot : HOTS) {
        for (bool both : {false, true}) {
            GrayScottFields actual = hot_fields(hot[0], hot[1], hot[2], hot[3], hot[4], hot[5], both);
            gray_scott_cpu_baseline::run(actual, params, 1);
            const GrayScottFields expected = impulse(hot[0], hot[1], hot[2], hot[3], hot[4], hot[5], both);
            if (actual.U != expected.U || actual.V != expected.V) {
                std::cerr << "impulse mismatch " << hot[0] << "x" << hot[1] << "x" << hot[2] << "\n";
                return 1;
            }
        }
    }

    GrayScottFields center = hot_fields(16, 16, 16, 8, 8, 8, false);
    gray_scott_cpu_baseline::run(center, params, 1);
    const double lap = (0.0 - 2.0 * 1.0 + 0.0) + (0.0 - 2.0 * 1.0 + 0.0) + (0.0 - 2.0 * 1.0 + 0.0);
    const double du = params.D_u * lap - (1.0 * (0.0 * 0.0)) + params.F * (1.0 - 1.0);
    const double neighbor = (1.0 - 2.0 * 0.0 + 0.0) + 0.0 + 0.0;
    const double du_n = params.D_u * neighbor + params.F * (1.0 - 0.0);
    if (center.U[field_index(8, 8, 8, 16, 16)] != 1.0 + du * params.dt ||
        center.U[field_index(9, 8, 8, 16, 16)] != du_n ||
        center.U[field_index(8, 9, 8, 16, 16)] != du_n ||
        center.U[field_index(8, 8, 9, 16, 16)] != du_n ||
        center.U[field_index(7, 7, 8, 16, 16)] != params.F ||
        center.U[field_index(1, 1, 1, 16, 16)] != params.F ||
        center.U[field_index(14, 14, 14, 16, 16)] != params.F ||
        center.U[field_index(0, 8, 8, 16, 16)] != 0.0) {
        std::cerr << "inlined hot-U cell mismatch\n";
        return 1;
    }
    for (double value : center.V) {
        if (value != 0.0) {
            std::cerr << "hot-U changed V\n";
            return 1;
        }
    }

    for (const auto& shape : SHAPES) {
        for (int steps : STEPS) {
            GrayScottFields initial = initialize_fields(shape[0], shape[1], shape[2]);
            std::vector<float> base_u(initial.U.size()), base_v(initial.V.size());
            for (std::size_t i = 0; i < base_u.size(); ++i) {
                base_u[i] = static_cast<float>(initial.U[i]);
                base_v[i] = static_cast<float>(initial.V[i]);
            }
            std::vector<float> cand_u = base_u;
            std::vector<float> cand_v = base_v;
            const std::vector<float> start_u = base_u;
            const std::vector<float> start_v = base_v;
            gray_scott_cpu_baseline::run_buffer(base_u.data(), base_v.data(), shape[0], shape[1], shape[2], params, steps);
            gray_scott_cpu_candidate::run_buffer(cand_u.data(), cand_v.data(), shape[0], shape[1], shape[2], params, steps);
            if (base_u != cand_u || base_v != cand_v) {
                std::cerr << "Float32 candidate drifted\n";
                return 1;
            }
            for (int z = 0; z < shape[2]; ++z) {
                for (int y = 0; y < shape[1]; ++y) {
                    for (int x = 0; x < shape[0]; ++x) {
                        if (x == 0 || y == 0 || z == 0 || x + 1 == shape[0] || y + 1 == shape[1] || z + 1 == shape[2]) {
                            const std::size_t i = field_index(x, y, z, shape[0], shape[1]);
                            if (cand_u[i] != start_u[i] || cand_v[i] != start_v[i]) {
                                std::cerr << "Float32 ghost moved\n";
                                return 1;
                            }
                        }
                    }
                }
            }
        }
    }
    {
        const int n = 16;
        std::vector<float> u(n * n * n, 0.0f), v(n * n * n, 0.0f);
        u[field_index(8, 8, 8, n, n)] = 1.0f;
        gray_scott_cpu_baseline::run_buffer(u.data(), v.data(), n, n, n, params, 1);
        const float d_u = static_cast<float>(params.D_u);
        const float feed = static_cast<float>(params.F);
        const float center = 1.0f + d_u * -6.0f;
        const float neighbor = d_u + feed;
        if (u[field_index(8, 8, 8, n, n)] != center || u[field_index(9, 8, 8, n, n)] != neighbor ||
            u[field_index(8, 9, 8, n, n)] != neighbor || u[field_index(8, 8, 9, n, n)] != neighbor ||
            u[field_index(1, 1, 1, n, n)] != feed || u[field_index(0, 8, 8, n, n)] != 0.0f) {
            std::cerr << "Float32 impulse mismatch\n";
            return 1;
        }
        for (float value : v) {
            if (value != 0.0f) {
                std::cerr << "Float32 hot-U changed V\n";
                return 1;
            }
        }
    }

    if (argc > 1) {
        dump(argv[1]);
    }
    std::cout << "C++ CPU 3D candidate matches the baseline and the impulse\n";
    return 0;
}
