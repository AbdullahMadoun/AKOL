#pragma once

// Parameters and initial condition for the 3D study. Lifted from
// kernels/gray_scott/notebook.jl. x is contiguous: index x + nx*y + nx*ny*z.

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

struct GrayScottParams {
    double D_u = 0.16;
    double D_v = 0.08;
    double F = 0.035;
    double k = 0.06;
    double dt = 1.0;
    double dx = 1.0;
};

struct GrayScottFields {
    int nx = 0;
    int ny = 0;
    int nz = 0;
    std::vector<double> U;
    std::vector<double> V;
};

constexpr std::uint64_t GRAY_SCOTT_SEED = 20260918;

inline std::uint64_t splitmix64(std::uint64_t z) {
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

inline std::size_t field_index(int x, int y, int z, int nx, int ny) {
    return static_cast<std::size_t>(x) +
           static_cast<std::size_t>(nx) *
               (static_cast<std::size_t>(y) + static_cast<std::size_t>(ny) * static_cast<std::size_t>(z));
}

// 0-based inclusive range matching Julia's div(n, 2)-5 : div(n, 2)+5.
inline void cube_bounds(int n, int& begin, int& end_inclusive) {
    const int mid = n / 2;
    begin = mid - 6;
    end_inclusive = mid + 4;
}

inline GrayScottFields initialize_fields(
    int nx, int ny, int nz, std::uint64_t seed = GRAY_SCOTT_SEED, double init_multi = 0.5
) {
    if (nx < 16 || ny < 16 || nz < 16) {
        throw std::invalid_argument("grid must be at least 16x16x16");
    }
    const std::size_t count = static_cast<std::size_t>(nx) * ny * nz;
    GrayScottFields fields{nx, ny, nz, std::vector<double>(count), std::vector<double>(count, 0.0)};
    for (int z = 0; z < nz; ++z) {
        for (int y = 0; y < ny; ++y) {
            for (int x = 0; x < nx; ++x) {
                const std::size_t index = field_index(x, y, z, nx, ny);
                const std::uint64_t draw =
                    splitmix64(seed + static_cast<std::uint64_t>(index) * 0x9e3779b97f4a7c15ULL) % 101ULL;
                fields.U[index] = static_cast<double>(draw) / 1000.0;
            }
        }
    }
    int x0, x1, y0, y1, z0, z1;
    cube_bounds(nx, x0, x1);
    cube_bounds(ny, y0, y1);
    cube_bounds(nz, z0, z1);
    for (int z = z0; z <= z1; ++z) {
        for (int y = y0; y <= y1; ++y) {
            for (int x = x0; x <= x1; ++x) {
                const std::size_t index = field_index(x, y, z, nx, ny);
                fields.U[index] = 1.0 * init_multi;
                fields.V[index] = 0.5 * init_multi;
            }
        }
    }
    return fields;
}
