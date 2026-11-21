module CPUKernels
include(joinpath(Main.ROOT, "kernels", "gray_scott_3d", "cpu", "baseline.jl"))
include(joinpath(Main.ROOT, "kernels", "gray_scott_3d", "cpu", "candidate.jl"))
end

@testset "Gray-Scott 3D CPU" begin
    Main.check_backend(
        (CPUKernels.GrayScottBaseline.prepare_baseline, CPUKernels.GrayScottBaseline.run_baseline!, CPUKernels.GrayScottBaseline.baseline_fields),
        (CPUKernels.GrayScottCandidate.prepare_candidate, CPUKernels.GrayScottCandidate.run_candidate!, CPUKernels.GrayScottCandidate.candidate_fields),
    )
    # Inlined, not via the manhattan helper. Center, +x/+y/+z, diagonal, far, ghost.
    u, v = Main.hot_fields(16, 16, 16, 8, 8, 8, false)
    actual = Main.run_fields(
        CPUKernels.GrayScottBaseline.prepare_baseline,
        CPUKernels.GrayScottBaseline.run_baseline!,
        CPUKernels.GrayScottBaseline.baseline_fields,
        u, v, 1,
    )
    lap = (0.0 - 2.0 * 1.0 + 0.0) + (0.0 - 2.0 * 1.0 + 0.0) + (0.0 - 2.0 * 1.0 + 0.0)
    du = Main.PARAMS.D_u * lap + Main.PARAMS.F * (1.0 - 1.0)
    @test actual[1][9, 9, 9] == 1.0 + du
    neighbor = (1.0 - 0.0) + 0.0 + 0.0
    @test actual[1][10, 9, 9] == Main.PARAMS.D_u * neighbor + Main.PARAMS.F
    @test actual[1][9, 10, 9] == Main.PARAMS.D_u * neighbor + Main.PARAMS.F
    @test actual[1][9, 9, 10] == Main.PARAMS.D_u * neighbor + Main.PARAMS.F
    @test actual[1][8, 8, 9] == Main.PARAMS.F
    @test actual[1][2, 2, 2] == Main.PARAMS.F
    @test actual[1][15, 15, 15] == Main.PARAMS.F
    @test actual[1][1, 9, 9] == 0.0
    @test all(iszero, actual[2])
    both_u, both_v = Main.hot_fields(16, 16, 16, 8, 8, 8, true)
    both = Main.run_fields(
        CPUKernels.GrayScottBaseline.prepare_baseline,
        CPUKernels.GrayScottBaseline.run_baseline!,
        CPUKernels.GrayScottBaseline.baseline_fields,
        both_u, both_v, 1,
    )
    uvv = 1.0 * (1.0 * 1.0)
    du = Main.PARAMS.D_u * lap - uvv + Main.PARAMS.F * (1.0 - 1.0)
    dv = Main.PARAMS.D_v * lap + uvv - (Main.PARAMS.F + Main.PARAMS.k) * 1.0
    @test both[1][9, 9, 9] == 1.0 + du
    @test both[2][9, 9, 9] == 1.0 + dv
    @test both[1][9, 9, 10] == Main.PARAMS.D_u * neighbor + Main.PARAMS.F
    @test both[2][9, 9, 10] == Main.PARAMS.D_v * neighbor
    @test both[2][2, 2, 2] == 0.0
end
