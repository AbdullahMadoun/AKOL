use gray_scott_3d::{baseline, candidate, hot, index, initialize, Fields, Params};

const SHAPES: [(usize, usize, usize); 4] = [(17, 19, 23), (31, 29, 27), (32, 16, 24), (18, 20, 21)];
const STEPS: [usize; 4] = [1, 5, 7, 50];
const HOTS: [(usize, usize, usize, usize, usize, usize); 4] = [
    (16, 16, 16, 8, 8, 8),
    (16, 17, 18, 4, 5, 6),
    (16, 16, 16, 1, 1, 1),
    (16, 17, 18, 14, 15, 16),
];

fn impulse(nx: usize, ny: usize, nz: usize, x: usize, y: usize, z: usize, both: bool) -> Fields {
    let p = Params::default();
    let mut u = vec![0.0; nx * ny * nz];
    let mut v = vec![0.0; nx * ny * nz];
    for k in 1..nz - 1 {
        for j in 1..ny - 1 {
            for i in 1..nx - 1 {
                let manhattan = i.abs_diff(x) + j.abs_diff(y) + k.abs_diff(z);
                let (lap, cell_u, cell_v) = if manhattan == 0 {
                    (-6.0, 1.0, if both { 1.0 } else { 0.0 })
                } else if manhattan == 1 {
                    (1.0, 0.0, 0.0)
                } else {
                    (0.0, 0.0, 0.0)
                };
                let lap_v = if both { lap } else { 0.0 };
                let uvv = cell_u * (cell_v * cell_v);
                let du = p.d_u * lap - uvv + p.f * (1.0 - cell_u);
                let dv = p.d_v * lap_v + uvv - (p.f + p.k) * cell_v;
                let at = index(i, j, k, nx, ny);
                u[at] = cell_u + du * p.dt;
                v[at] = cell_v + dv * p.dt;
            }
        }
    }
    Fields { nx, ny, nz, u, v }
}

#[test]
fn initial_condition_matches_the_2d_generator_and_keeps_axes_apart() {
    let fields = initialize(17, 19, 23);
    let first: Vec<i64> = fields.u[..8].iter().map(|value| (value * 1000.0).round() as i64).collect();
    assert_eq!(first, vec![70, 10, 16, 94, 47, 3, 53, 17]);
    let (x0, x1) = gray_scott_3d::cube_bounds(17);
    let (y0, y1) = gray_scott_3d::cube_bounds(19);
    let (z0, z1) = gray_scott_3d::cube_bounds(23);
    assert_eq!(fields.u[index(x0 + 1, y0 + 1, z0 + 1, 17, 19)], 0.5);
    assert_eq!(fields.v[index(x0 + 1, y0 + 1, z0 + 1, 17, 19)], 0.25);
    assert!(fields.u[index(x0 + 1, y0 + 1, z0 - 1, 17, 19)] <= 0.1);
    assert_eq!(fields.v[index(0, 0, 0, 17, 19)], 0.0);
    assert!(x1 < 16 && y1 < 18 && z1 < 22);
}

#[test]
fn candidate_matches_baseline_on_awkward_grids() {
    let params = Params::default();
    for (nx, ny, nz) in SHAPES {
        for steps in STEPS {
            let mut expected = initialize(nx, ny, nz);
            let mut actual = expected.clone();
            baseline::run(&mut expected, &params, steps, 4);
            candidate::run(&mut actual, &params, steps, 4);
            assert_eq!(actual.u, expected.u, "{nx}x{ny}x{nz} after {steps}");
            assert_eq!(actual.v, expected.v);
            let initial = initialize(nx, ny, nz);
            assert!(faces_equal(&actual.u, &initial.u, nx, ny, nz));
            assert!(faces_equal(&actual.v, &initial.v, nx, ny, nz));
        }
    }
}

#[test]
fn impulse_matches_the_closed_form_including_feed_and_ghosts() {
    let params = Params::default();
    for (nx, ny, nz, x, y, z) in HOTS {
        for both in [false, true] {
            let mut fields = hot(nx, ny, nz, x, y, z, both);
            baseline::run(&mut fields, &params, 1, 4);
            let expected = impulse(nx, ny, nz, x, y, z, both);
            assert_eq!(fields.u, expected.u, "u {nx}x{ny}x{nz} @ {x},{y},{z} both={both}");
            assert_eq!(fields.v, expected.v, "v {nx}x{ny}x{nz} @ {x},{y},{z} both={both}");
        }
    }
    // Inlined, not via the manhattan helper: center, face neighbor, diagonal, far, ghost.
    let mut fields = hot(16, 16, 16, 8, 8, 8, false);
    baseline::run(&mut fields, &params, 1, 4);
    let lap = (0.0 - 2.0 * 1.0 + 0.0) + (0.0 - 2.0 * 1.0 + 0.0) + (0.0 - 2.0 * 1.0 + 0.0);
    let du = params.d_u * lap - (1.0 * (0.0 * 0.0)) + params.f * (1.0 - 1.0);
    assert_eq!(fields.u[index(8, 8, 8, 16, 16)], 1.0 + du * params.dt);
    let neighbor = (1.0 - 2.0 * 0.0 + 0.0) + (0.0 - 2.0 * 0.0 + 0.0) + (0.0 - 2.0 * 0.0 + 0.0);
    let du = params.d_u * neighbor + params.f * (1.0 - 0.0);
    assert_eq!(fields.u[index(9, 8, 8, 16, 16)], du * params.dt);
    assert_eq!(fields.u[index(8, 9, 8, 16, 16)], du * params.dt);
    assert_eq!(fields.u[index(8, 8, 9, 16, 16)], du * params.dt);
    assert_eq!(fields.u[index(7, 7, 8, 16, 16)], params.f);
    assert_eq!(fields.u[index(1, 1, 1, 16, 16)], params.f);
    assert_eq!(fields.u[index(14, 14, 14, 16, 16)], params.f);
    assert_eq!(fields.u[index(0, 8, 8, 16, 16)], 0.0);
    assert!(fields.v.iter().all(|value| *value == 0.0));

    let mut both = hot(16, 16, 16, 8, 8, 8, true);
    baseline::run(&mut both, &params, 1, 4);
    let uvv = 1.0 * (1.0 * 1.0);
    let du = params.d_u * lap - uvv + params.f * (1.0 - 1.0);
    let dv = params.d_v * lap + uvv - (params.f + params.k) * 1.0;
    assert_eq!(both.u[index(8, 8, 8, 16, 16)], 1.0 + du * params.dt);
    assert_eq!(both.v[index(8, 8, 8, 16, 16)], 1.0 + dv * params.dt);
    let du = params.d_u * neighbor + params.f;
    let dv = params.d_v * neighbor;
    assert_eq!(both.u[index(8, 8, 9, 16, 16)], du);
    assert_eq!(both.v[index(8, 8, 9, 16, 16)], dv);
    assert_eq!(both.v[index(1, 1, 1, 16, 16)], 0.0);
}

#[test]
fn float32_matches_the_baseline_and_the_one_step_impulse() {
    let params = Params::default();
    for (nx, ny, nz) in SHAPES {
        for steps in STEPS {
            let initial = initialize(nx, ny, nz);
            let start_u: Vec<f32> = initial.u.iter().map(|value| *value as f32).collect();
            let start_v: Vec<f32> = initial.v.iter().map(|value| *value as f32).collect();
            let mut base_u = start_u.clone();
            let mut base_v = start_v.clone();
            let mut cand_u = start_u.clone();
            let mut cand_v = start_v.clone();
            baseline::run_slice(&mut base_u, &mut base_v, nx, ny, nz, &params, steps, 4);
            candidate::run_slice(&mut cand_u, &mut cand_v, nx, ny, nz, &params, steps, 4);
            assert_eq!(cand_u, base_u, "Float32 {nx}x{ny}x{nz} after {steps}");
            assert_eq!(cand_v, base_v);
            assert!(faces_equal_f32(&cand_u, &start_u, nx, ny, nz));
            assert!(faces_equal_f32(&cand_v, &start_v, nx, ny, nz));
        }
    }
    let n = 16usize;
    let mut u = vec![0.0f32; n * n * n];
    let mut v = vec![0.0f32; n * n * n];
    u[index(8, 8, 8, n, n)] = 1.0;
    baseline::run_slice(&mut u, &mut v, n, n, n, &params, 1, 4);
    let d_u = params.d_u as f32;
    let feed = params.f as f32;
    assert_eq!(u[index(8, 8, 8, n, n)], 1.0 + d_u * -6.0);
    assert_eq!(u[index(9, 8, 8, n, n)], d_u + feed);
    assert_eq!(u[index(8, 9, 8, n, n)], d_u + feed);
    assert_eq!(u[index(8, 8, 9, n, n)], d_u + feed);
    assert_eq!(u[index(1, 1, 1, n, n)], feed);
    assert_eq!(u[index(0, 8, 8, n, n)], 0.0);
    assert!(v.iter().all(|value| *value == 0.0));
}

fn faces_equal(actual: &[f64], initial: &[f64], nx: usize, ny: usize, nz: usize) -> bool {
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                if x == 0 || y == 0 || z == 0 || x + 1 == nx || y + 1 == ny || z + 1 == nz {
                    if actual[index(x, y, z, nx, ny)] != initial[index(x, y, z, nx, ny)] {
                        return false;
                    }
                }
            }
        }
    }
    true
}

fn faces_equal_f32(actual: &[f32], initial: &[f32], nx: usize, ny: usize, nz: usize) -> bool {
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                if x == 0 || y == 0 || z == 0 || x + 1 == nx || y + 1 == ny || z + 1 == nz {
                    if actual[index(x, y, z, nx, ny)] != initial[index(x, y, z, nx, ny)] {
                        return false;
                    }
                }
            }
        }
    }
    true
}

#[cfg(feature = "cpu")]
#[test]
fn cubecl_cpu_kernel_matches_the_closed_form() {
    let device = cubecl::Device::cpu().expect("CubeCL CPU runtime");
    let params = Params::default();
    for (nx, ny, nz, x, y, z) in HOTS {
        for both in [false, true] {
            let fields = hot(nx, ny, nz, x, y, z, both);
            let (u, v) = gray_scott_3d::gpu::run(&fields.u, &fields.v, nx, ny, nz, &params, 1, &device);
            let expected = impulse(nx, ny, nz, x, y, z, both);
            assert_eq!(u, expected.u, "one step U {nx}x{ny}x{nz} both={both}");
            assert_eq!(v, expected.v, "one step V {nx}x{ny}x{nz} both={both}");
            let (candidate_u, candidate_v) =
                gray_scott_3d::gpu_candidate::run(&fields.u, &fields.v, nx, ny, nz, &params, 7, &device);
            let (baseline_u, baseline_v) =
                gray_scott_3d::gpu::run(&fields.u, &fields.v, nx, ny, nz, &params, 7, &device);
            assert_eq!(candidate_u, baseline_u);
            assert_eq!(candidate_v, baseline_v);
            let mut reference = fields;
            baseline::run(&mut reference, &params, 7, 4);
            // The CPU runtime may contract a multiply-add. One step above is bit-exact.
            // Seven steps stay inside the study tolerance; the hot reaction is unstable.
            assert!(close(&candidate_u, &reference.u), "seven steps U {nx}x{ny}x{nz} both={both}");
            assert!(close(&candidate_v, &reference.v), "seven steps V {nx}x{ny}x{nz} both={both}");
        }
    }
    let (nx, ny, nz, x, y, z) = HOTS[0];
    let fields = hot(nx, ny, nz, x, y, z, true);
    let u0: Vec<f32> = fields.u.iter().map(|value| *value as f32).collect();
    let v0: Vec<f32> = fields.v.iter().map(|value| *value as f32).collect();
    let (gpu_u, gpu_v) = gray_scott_3d::gpu::run_f32(&u0, &v0, nx, ny, nz, &params, 1, &device);
    let (cand_u, cand_v) = gray_scott_3d::gpu_candidate::run_f32(&u0, &v0, nx, ny, nz, &params, 1, &device);
    assert_eq!(cand_u, gpu_u);
    assert_eq!(cand_v, gpu_v);
    let mut reference_u = u0;
    let mut reference_v = v0;
    baseline::run_slice(&mut reference_u, &mut reference_v, nx, ny, nz, &params, 1, 4);
    assert!(close32(&gpu_u, &reference_u), "Float32 one step U");
    assert!(close32(&gpu_v, &reference_v), "Float32 one step V");
}

#[cfg(feature = "cpu")]
fn close32(actual: &[f32], expected: &[f32]) -> bool {
    actual.iter().zip(expected).all(|(got, want)| {
        got.is_finite() && (*got as f64 - *want as f64).abs() <= 1e-5 + 1e-5 * (*want as f64).abs()
    })
}

#[cfg(feature = "cpu")]
fn close(actual: &[f64], expected: &[f64]) -> bool {
    actual.iter().zip(expected).all(|(got, want)| {
        got.is_finite() && (got - want).abs() <= 1e-10 + 1e-8 * want.abs()
    })
}
