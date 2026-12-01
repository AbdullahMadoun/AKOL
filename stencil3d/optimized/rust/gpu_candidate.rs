//! CubeCL 0.11 two-pass 7-point step. The same source runs on the CPU runtime
//! (public tests) and on CUDA (H200). ABSOLUTE_POS_* is not a CUDA builtin, so
//! the thread id is cube * cube_dim + unit. Work group is 8×8×8.
//! `run` is Float64. `run_f32` is the Float32 correctness pass.

use cubecl::prelude::*;

use crate::{index, Params};

const BLOCK: u32 = 8;

macro_rules! define_kernels {
    ($calc:ident, $update:ident, $ty:ty, $run_fn:ident, $two:expr, $one:expr) => {
        #[cube(launch_unchecked)]
        fn $calc(
            du: &mut [$ty],
            dv: &mut [$ty],
            u: &[$ty],
            v: &[$ty],
            d_u: $ty,
            d_v: $ty,
            feed: $ty,
            kill: $ty,
            dx: $ty,
            nx: u32,
            ny: u32,
            nz: u32,
        ) {
            let x = CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X;
            let y = CUBE_POS_Y * CUBE_DIM_Y + UNIT_POS_Y;
            let z = CUBE_POS_Z * CUBE_DIM_Z + UNIT_POS_Z;
            if x > 0 && y > 0 && z > 0 && x + 1 < nx && y + 1 < ny && z + 1 < nz {
                let stride_y = nx as usize;
                let stride_z = (nx * ny) as usize;
                let i = (x + nx * y + nx * ny * z) as usize;
                let center_u = u[i];
                let d_ax = (u[i - 1] - ($two * center_u) + u[i + 1]) / dx;
                let d_ay = (u[i - stride_y] - ($two * center_u) + u[i + stride_y]) / dx;
                let d_az = (u[i - stride_z] - ($two * center_u) + u[i + stride_z]) / dx;
                let lap_u = (d_ax + d_ay) + d_az;
                let center_v = v[i];
                let v_ax = (v[i - 1] - ($two * center_v) + v[i + 1]) / dx;
                let v_ay = (v[i - stride_y] - ($two * center_v) + v[i + stride_y]) / dx;
                let v_az = (v[i - stride_z] - ($two * center_v) + v[i + stride_z]) / dx;
                let lap_v = (v_ax + v_ay) + v_az;
                let uvv = center_u * (center_v * center_v);
                du[i] = d_u * lap_u - uvv + feed * ($one - center_u);
                dv[i] = d_v * lap_v + uvv - (feed + kill) * center_v;
            }
        }

        #[cube(launch_unchecked)]
        fn $update(u: &mut [$ty], v: &mut [$ty], du: &[$ty], dv: &[$ty], dt: $ty, nx: u32, ny: u32, nz: u32) {
            let x = CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X;
            let y = CUBE_POS_Y * CUBE_DIM_Y + UNIT_POS_Y;
            let z = CUBE_POS_Z * CUBE_DIM_Z + UNIT_POS_Z;
            if x > 0 && y > 0 && z > 0 && x + 1 < nx && y + 1 < ny && z + 1 < nz {
                let i = (x + nx * y + nx * ny * z) as usize;
                u[i] = u[i] + du[i] * dt;
                v[i] = v[i] + dv[i] * dt;
            }
        }

        pub fn $run_fn(
            u_host: &[$ty],
            v_host: &[$ty],
            nx: usize,
            ny: usize,
            nz: usize,
            params: &Params,
            steps: usize,
            device: &cubecl::Device,
        ) -> (Vec<$ty>, Vec<$ty>) {
            assert_eq!(u_host.len(), index(nx - 1, ny - 1, nz - 1, nx, ny) + 1);
            let client = device.client();
            let count = u_host.len();
            let bytes = count * std::mem::size_of::<$ty>();
            let u = client.create_from_slice(<$ty>::as_bytes(u_host));
            let v = client.create_from_slice(<$ty>::as_bytes(v_host));
            let du = client.empty(bytes);
            let dv = client.empty(bytes);
            let nx = nx as u32;
            let ny = ny as u32;
            let nz = nz as u32;
            let blocks = |n: u32| (n + BLOCK - 1) / BLOCK;
            for _ in 0..steps {
                unsafe {
                    $calc::launch_unchecked(
                        &client,
                        CubeCount::Static(blocks(nx), blocks(ny), blocks(nz)),
                        CubeDim::new_3d(BLOCK, BLOCK, BLOCK),
                        BufferArg::from_raw_parts(du.clone(), count),
                        BufferArg::from_raw_parts(dv.clone(), count),
                        BufferArg::from_raw_parts(u.clone(), count),
                        BufferArg::from_raw_parts(v.clone(), count),
                        params.d_u as $ty,
                        params.d_v as $ty,
                        params.f as $ty,
                        params.k as $ty,
                        params.dx as $ty,
                        nx,
                        ny,
                        nz,
                    );
                    $update::launch_unchecked(
                        &client,
                        CubeCount::Static(blocks(nx), blocks(ny), blocks(nz)),
                        CubeDim::new_3d(BLOCK, BLOCK, BLOCK),
                        BufferArg::from_raw_parts(u.clone(), count),
                        BufferArg::from_raw_parts(v.clone(), count),
                        BufferArg::from_raw_parts(du.clone(), count),
                        BufferArg::from_raw_parts(dv.clone(), count),
                        params.dt as $ty,
                        nx,
                        ny,
                        nz,
                    );
                }
            }
            let u_out = <$ty>::from_bytes(&client.read_one_unchecked(u)).to_vec();
            let v_out = <$ty>::from_bytes(&client.read_one_unchecked(v)).to_vec();
            (u_out, v_out)
        }
    };
}

define_kernels!(calculate_gs, update_gs, f64, run, 2.0, 1.0);
define_kernels!(calculate_gs_f32, update_gs_f32, f32, run_f32, 2.0f32, 1.0f32);
