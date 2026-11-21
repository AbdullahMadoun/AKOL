module CUDAKernels3D
include(joinpath(Main.ROOT, "kernels", "gray_scott_3d", "cuda", "baseline.jl"))
include(joinpath(Main.ROOT, "kernels", "gray_scott_3d", "cuda", "candidate.jl"))
end

@testset "Gray-Scott 3D CUDA" begin
    if CUDA.functional()
        Main.check_backend(
            (CUDAKernels3D.GrayScottBaseline.prepare_baseline, CUDAKernels3D.GrayScottBaseline.run_baseline!, CUDAKernels3D.GrayScottBaseline.baseline_fields),
            (CUDAKernels3D.GrayScottCandidate.prepare_candidate, CUDAKernels3D.GrayScottCandidate.run_candidate!, CUDAKernels3D.GrayScottCandidate.candidate_fields),
        )
    else
        @info "CUDA unavailable; CUDA.jl 3D tests skipped"
    end
end
