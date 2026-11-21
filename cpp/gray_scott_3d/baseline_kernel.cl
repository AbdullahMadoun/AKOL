// Two-pass 7-point Gray-Scott step. Indices are 0-based and x is contiguous.
// Ghosts on all six faces are skipped. The host launches this twice per step.
// -DGS_FLOAT selects Float32. The default is Float64.

#ifdef GS_FLOAT
typedef float gs_real;
#else
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
typedef double gs_real;
#endif

gs_real laplacian(__global const gs_real* a, int x, int y, int z, gs_real dx, int nx, int ny) {
    const int base = x + nx * y + nx * ny * z;
    const gs_real center = a[base];
    const gs_real two = (gs_real)2;
    const gs_real d_ax = (a[base - 1] - (two * center) + a[base + 1]) / dx;
    const gs_real d_ay = (a[base - nx] - (two * center) + a[base + nx]) / dx;
    const int stride_z = nx * ny;
    const gs_real d_az = (a[base - stride_z] - (two * center) + a[base + stride_z]) / dx;
    return (d_ax + d_ay) + d_az;
}

__kernel void calculate_gs(
    __global gs_real* du, __global gs_real* dv,
    __global const gs_real* u, __global const gs_real* v,
    const gs_real d_u, const gs_real d_v, const gs_real feed, const gs_real kill, const gs_real dx,
    const int nx, const int ny, const int nz
) {
    const int x = (int)get_global_id(0);
    const int y = (int)get_global_id(1);
    const int z = (int)get_global_id(2);
    if ((0 < x && x < nx - 1) && (0 < y && y < ny - 1) && (0 < z && z < nz - 1)) {
        const int i = x + nx * y + nx * ny * z;
        const gs_real lap_u = laplacian(u, x, y, z, dx, nx, ny);
        const gs_real lap_v = laplacian(v, x, y, z, dx, nx, ny);
        const gs_real uvv = u[i] * (v[i] * v[i]);
        const gs_real one = (gs_real)1;
        du[i] = d_u * lap_u - uvv + feed * (one - u[i]);
        dv[i] = d_v * lap_v + uvv - (feed + kill) * v[i];
    }
}

__kernel void update_gs(
    __global gs_real* u, __global gs_real* v,
    __global const gs_real* du, __global const gs_real* dv,
    const gs_real dt, const int nx, const int ny, const int nz
) {
    const int x = (int)get_global_id(0);
    const int y = (int)get_global_id(1);
    const int z = (int)get_global_id(2);
    if ((0 < x && x < nx - 1) && (0 < y && y < ny - 1) && (0 < z && z < nz - 1)) {
        const int i = x + nx * y + nx * ny * z;
        u[i] += du[i] * dt;
        v[i] += dv[i] * dt;
    }
}
