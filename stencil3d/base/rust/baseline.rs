use rayon::prelude::*;

use crate::{index, set_threads, Fields, Params, Scalar};

fn laplacian<T: Scalar>(a: &[T], x: usize, y: usize, z: usize, nx: usize, ny: usize, dx: T) -> T {
    let two = T::from_f64(2.0);
    let center = a[index(x, y, z, nx, ny)];
    let d_ax = (a[index(x - 1, y, z, nx, ny)] - (two * center) + a[index(x + 1, y, z, nx, ny)]) / dx;
    let d_ay = (a[index(x, y - 1, z, nx, ny)] - (two * center) + a[index(x, y + 1, z, nx, ny)]) / dx;
    let d_az = (a[index(x, y, z - 1, nx, ny)] - (two * center) + a[index(x, y, z + 1, nx, ny)]) / dx;
    (d_ax + d_ay) + d_az
}

pub fn run(fields: &mut Fields, params: &Params, steps: usize, threads: usize) {
    run_slice(&mut fields.u, &mut fields.v, fields.nx, fields.ny, fields.nz, params, steps, threads);
}

pub fn run_slice<T: Scalar>(
    u: &mut [T],
    v: &mut [T],
    nx: usize,
    ny: usize,
    nz: usize,
    params: &Params,
    steps: usize,
    threads: usize,
) {
    let d_u = T::from_f64(params.d_u);
    let d_v = T::from_f64(params.d_v);
    let feed = T::from_f64(params.f);
    let kill = T::from_f64(params.k);
    let dt = T::from_f64(params.dt);
    let dx = T::from_f64(params.dx);
    for _ in 0..steps {
        step(u, v, nx, ny, nz, d_u, d_v, feed, kill, dt, dx, threads);
    }
}

fn step<T: Scalar>(
    u: &mut [T],
    v: &mut [T],
    nx: usize,
    ny: usize,
    nz: usize,
    d_u: T,
    d_v: T,
    feed: T,
    kill: T,
    dt: T,
    dx: T,
    threads: usize,
) {
    if threads > 0 {
        set_threads(threads);
    }
    let plane = nx * ny;
    let one = T::from_f64(1.0);
    let mut du = vec![T::from_f64(0.0); u.len()];
    let mut dv = vec![T::from_f64(0.0); v.len()];
    {
        let u = u.as_ref();
        let v = v.as_ref();
        du.par_chunks_mut(plane)
            .zip(dv.par_chunks_mut(plane))
            .enumerate()
            .for_each(|(z, (du_slab, dv_slab))| {
                if z == 0 || z + 1 == nz {
                    return;
                }
                for y in 1..ny - 1 {
                    for x in 1..nx - 1 {
                        let local = x + nx * y;
                        let lap_u = laplacian(u, x, y, z, nx, ny, dx);
                        let lap_v = laplacian(v, x, y, z, nx, ny, dx);
                        let cell_u = u[index(x, y, z, nx, ny)];
                        let cell_v = v[index(x, y, z, nx, ny)];
                        let uvv = cell_u * (cell_v * cell_v);
                        du_slab[local] = d_u * lap_u - uvv + feed * (one - cell_u);
                        dv_slab[local] = d_v * lap_v + uvv - (feed + kill) * cell_v;
                    }
                }
            });
    }
    let du = du.as_slice();
    let dv = dv.as_slice();
    u.par_chunks_mut(plane)
        .zip(v.par_chunks_mut(plane))
        .enumerate()
        .for_each(|(z, (u_slab, v_slab))| {
            if z == 0 || z + 1 == nz {
                return;
            }
            for y in 1..ny - 1 {
                for x in 1..nx - 1 {
                    let local = x + nx * y;
                    let global = z * plane + local;
                    u_slab[local] = u_slab[local] + du[global] * dt;
                    v_slab[local] = v_slab[local] + dv[global] * dt;
                }
            }
        });
}
