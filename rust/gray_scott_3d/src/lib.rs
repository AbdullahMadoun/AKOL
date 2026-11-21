//! 3D Gray-Scott: parameters, initial condition, and the CPU baseline.
//! x is contiguous. Index = x + nx*y + nx*ny*z.

use std::sync::Once;

pub trait Scalar: Copy + Send + Sync + std::ops::Add<Output = Self> + std::ops::Sub<Output = Self> + std::ops::Mul<Output = Self> + std::ops::Div<Output = Self> {
    fn from_f64(value: f64) -> Self;
}

impl Scalar for f64 {
    fn from_f64(value: f64) -> Self {
        value
    }
}

impl Scalar for f32 {
    fn from_f64(value: f64) -> Self {
        value as f32
    }
}

pub mod baseline;
pub mod candidate;

#[cfg(any(feature = "cpu", feature = "cuda"))]
pub mod gpu;
#[cfg(any(feature = "cpu", feature = "cuda"))]
pub mod gpu_candidate;

pub const SEED: u64 = 20260918;

#[derive(Clone, Copy)]
pub struct Params {
    pub d_u: f64,
    pub d_v: f64,
    pub f: f64,
    pub k: f64,
    pub dt: f64,
    pub dx: f64,
}

impl Default for Params {
    fn default() -> Self {
        Self { d_u: 0.16, d_v: 0.08, f: 0.035, k: 0.06, dt: 1.0, dx: 1.0 }
    }
}

#[derive(Clone)]
pub struct Fields {
    pub nx: usize,
    pub ny: usize,
    pub nz: usize,
    pub u: Vec<f64>,
    pub v: Vec<f64>,
}

pub fn index(x: usize, y: usize, z: usize, nx: usize, ny: usize) -> usize {
    x + nx * (y + ny * z)
}

fn splitmix64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}

/// 0-based inclusive range matching Julia's `div(n, 2)-5 : div(n, 2)+5`.
pub fn cube_bounds(n: usize) -> (usize, usize) {
    let mid = n / 2;
    (mid - 6, mid + 4)
}

pub fn initialize(nx: usize, ny: usize, nz: usize) -> Fields {
    if nx < 16 || ny < 16 || nz < 16 {
        panic!("grid must be at least 16x16x16");
    }
    let count = nx * ny * nz;
    let mut u = vec![0.0; count];
    let v = vec![0.0; count];
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let i = index(x, y, z, nx, ny);
                let draw = splitmix64(SEED.wrapping_add((i as u64).wrapping_mul(0x9e3779b97f4a7c15))) % 101;
                u[i] = draw as f64 / 1000.0;
            }
        }
    }
    let (x0, x1) = cube_bounds(nx);
    let (y0, y1) = cube_bounds(ny);
    let (z0, z1) = cube_bounds(nz);
    let mut fields = Fields { nx, ny, nz, u, v };
    for z in z0..=z1 {
        for y in y0..=y1 {
            for x in x0..=x1 {
                let i = index(x, y, z, nx, ny);
                fields.u[i] = 0.5;
                fields.v[i] = 0.25;
            }
        }
    }
    fields
}

pub fn hot(nx: usize, ny: usize, nz: usize, x: usize, y: usize, z: usize, both: bool) -> Fields {
    let mut fields = Fields {
        nx,
        ny,
        nz,
        u: vec![0.0; nx * ny * nz],
        v: vec![0.0; nx * ny * nz],
    };
    let i = index(x, y, z, nx, ny);
    fields.u[i] = 1.0;
    if both {
        fields.v[i] = 1.0;
    }
    fields
}

static THREADS: Once = Once::new();

pub fn set_threads(threads: usize) {
    THREADS.call_once(|| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads.max(1))
            .build_global()
            .expect("rayon thread pool");
    });
}

