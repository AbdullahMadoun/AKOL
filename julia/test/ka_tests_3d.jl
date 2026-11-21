module KAKernels3D
include(joinpath(Main.ROOT, "kernels", "gray_scott_3d", "ka", "backend.jl"))
include(joinpath(Main.ROOT, "kernels", "gray_scott_3d", "ka", "baseline.jl"))
include(joinpath(Main.ROOT, "kernels", "gray_scott_3d", "ka", "candidate.jl"))
end

const KA3D_BASELINE = (
    KAKernels3D.GrayScottBaseline.prepare_baseline,
    KAKernels3D.GrayScottBaseline.run_baseline!,
    KAKernels3D.GrayScottBaseline.baseline_fields,
)
const KA3D_CANDIDATE = (
    KAKernels3D.GrayScottCandidate.prepare_candidate,
    KAKernels3D.GrayScottCandidate.run_candidate!,
    KAKernels3D.GrayScottCandidate.candidate_fields,
)

# The scored backend is CUDA. This laptop has no H200, so the same kernel is
# executed on KernelAbstractions' CPU backend. That still runs the launch,
# the 8³ workgroup, and the bounds guard.
cpu = KAKernels3D.GrayScottKABackend.select_backend("cpu")
@testset "Gray-Scott 3D KernelAbstractions CPU" begin
    Main.check_backend(KA3D_BASELINE, KA3D_CANDIDATE; prepare_kwargs=(backend=cpu,))
end

if CUDA.functional()
    gpu = KAKernels3D.GrayScottKABackend.select_backend("cuda")
    @testset "Gray-Scott 3D KernelAbstractions CUDA" begin
        Main.check_backend(KA3D_BASELINE, KA3D_CANDIDATE; prepare_kwargs=(backend=gpu,))
    end
end
