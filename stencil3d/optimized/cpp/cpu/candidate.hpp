#pragma once

#include "../notebook.hpp"
#include "threads.hpp"

#include <memory>

// Two-pass 7-point step. Ghosts on all six faces are not written.

namespace gray_scott_cpu_candidate {

template <typename Real>
inline Real laplacian(const Real* a, int x, int y, int z, Real dx, int nx, int ny) {
    const auto at = [&](int i, int j, int k) { return a[field_index(i, j, k, nx, ny)]; };
    const Real two = static_cast<Real>(2);
    const Real d_ax = (at(x - 1, y, z) - (two * at(x, y, z)) + at(x + 1, y, z)) / dx;
    const Real d_ay = (at(x, y - 1, z) - (two * at(x, y, z)) + at(x, y + 1, z)) / dx;
    const Real d_az = (at(x, y, z - 1) - (two * at(x, y, z)) + at(x, y, z + 1)) / dx;
    return (d_ax + d_ay) + d_az;
}

template <typename Real>
inline void calculate(Real* u, Real* v, const GrayScottParams& p, int nx, int ny, int nz) {
    const Real d_u = static_cast<Real>(p.D_u);
    const Real d_v = static_cast<Real>(p.D_v);
    const Real feed = static_cast<Real>(p.F);
    const Real kill = static_cast<Real>(p.k);
    const Real dt = static_cast<Real>(p.dt);
    const Real dx = static_cast<Real>(p.dx);
    const Real one = static_cast<Real>(1);
    const std::size_t count = static_cast<std::size_t>(nx) * ny * nz;
    std::unique_ptr<Real[]> du(new Real[count]);
    std::unique_ptr<Real[]> dv(new Real[count]);
    threads_for(1, nz - 1, [&](int z) {
        for (int y = 1; y < ny - 1; ++y) {
            for (int x = 1; x < nx - 1; ++x) {
                const std::size_t i = field_index(x, y, z, nx, ny);
                const Real lap_u = laplacian(u, x, y, z, dx, nx, ny);
                const Real lap_v = laplacian(v, x, y, z, dx, nx, ny);
                const Real uvv = u[i] * (v[i] * v[i]);
                du[i] = d_u * lap_u - uvv + feed * (one - u[i]);
                dv[i] = d_v * lap_v + uvv - (feed + kill) * v[i];
            }
        }
    });
    threads_for(1, nz - 1, [&](int z) {
        for (int y = 1; y < ny - 1; ++y) {
            for (int x = 1; x < nx - 1; ++x) {
                const std::size_t i = field_index(x, y, z, nx, ny);
                u[i] += du[i] * dt;
                v[i] += dv[i] * dt;
            }
        }
    });
}

template <typename Real>
inline void run_buffer(Real* u, Real* v, int nx, int ny, int nz, const GrayScottParams& p, int steps) {
    for (int step = 0; step < steps; ++step) {
        calculate(u, v, p, nx, ny, nz);
    }
}

inline void run(GrayScottFields& fields, const GrayScottParams& p, int steps) {
    run_buffer(fields.U.data(), fields.V.data(), fields.nx, fields.ny, fields.nz, p, steps);
}

}  // namespace gray_scott_cpu_candidate
