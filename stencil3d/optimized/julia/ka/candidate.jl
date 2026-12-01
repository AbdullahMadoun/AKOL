module GrayScottCandidate

# Two KernelAbstractions launches per step, workgroup (8, 8, 8). The body is the
# portable form of the CUDA kernel: no CUDA intrinsics. Indices are 1-based.

using KernelAbstractions
using ..GrayScottKABackend

export candidate_fields, prepare_candidate, run_candidate!

function laplacian(A, x, y, z, dx)
    @inbounds d_ax = (A[x - 1, y, z] - (2 * A[x, y, z]) + A[x + 1, y, z]) / dx
    @inbounds d_ay = (A[x, y - 1, z] - (2 * A[x, y, z]) + A[x, y + 1, z]) / dx
    @inbounds d_az = (A[x, y, z - 1] - (2 * A[x, y, z]) + A[x, y, z + 1]) / dx
    return (d_ax + d_ay) + d_az
end

@kernel function calculate!(DU, DV, U, V, D_u, D_v, F, k, dx, nx, ny, nz)
    x, y, z = @index(Global, NTuple)
    if (1 < x < nx) && (1 < y < ny) && (1 < z < nz)
        ΔU = laplacian(U, x, y, z, dx)
        ΔV = laplacian(V, x, y, z, dx)
        UVV = @inbounds U[x, y, z] * (V[x, y, z] * V[x, y, z])
        @inbounds DU[x, y, z] = D_u * ΔU - UVV + F * (1 - U[x, y, z])
        @inbounds DV[x, y, z] = D_v * ΔV + UVV - (F + k) * V[x, y, z]
    end
end

@kernel function update!(U, V, DU, DV, dt, nx, ny, nz)
    x, y, z = @index(Global, NTuple)
    if (1 < x < nx) && (1 < y < ny) && (1 < z < nz)
        @inbounds U[x, y, z] += DU[x, y, z] * dt
        @inbounds V[x, y, z] += DV[x, y, z] * dt
    end
end

struct CandidateState{B,A}
    backend::B
    U::A
    V::A
    DU::A
    DV::A
end

function prepare_candidate(U::AbstractArray{<:AbstractFloat,3}, V::AbstractArray{<:AbstractFloat,3}; backend=select_backend())
    U_gpu = to_device(backend, U)
    V_gpu = to_device(backend, V)
    DU = KernelAbstractions.allocate(backend, eltype(U), size(U)...)
    DV = KernelAbstractions.allocate(backend, eltype(U), size(U)...)
    return CandidateState(backend, U_gpu, V_gpu, DU, DV)
end

function run_candidate!(state::CandidateState, p, steps::Int)
    nx, ny, nz = size(state.U)
    calculate_kernel! = calculate!(state.backend, (8, 8, 8))
    update_kernel! = update!(state.backend, (8, 8, 8))
    T = eltype(state.U)
    for _ in 1:steps
        calculate_kernel!(
            state.DU, state.DV, state.U, state.V, T(p.D_u), T(p.D_v), T(p.F), T(p.k), T(p.dx), nx, ny, nz;
            ndrange=(nx, ny, nz),
        )
        update_kernel!(state.U, state.V, state.DU, state.DV, T(p.dt), nx, ny, nz; ndrange=(nx, ny, nz))
    end
    KernelAbstractions.synchronize(state.backend)
    return state
end

candidate_fields(state::CandidateState) = (state.U, state.V)

end
