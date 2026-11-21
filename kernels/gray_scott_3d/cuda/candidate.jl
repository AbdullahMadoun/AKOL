module GrayScottCandidate

# Two CUDA launches per step. A block barrier does not order the neighbouring
# block, so U and V are not updated in the same launch that reads them.
# Work group is 8×8×8 (512 threads). Indices are 1-based.

using CUDA

export candidate_fields, prepare_candidate, run_candidate!

function laplacian(A, x, y, z, dx)
    @inbounds d_ax = (A[x - 1, y, z] - (2 * A[x, y, z]) + A[x + 1, y, z]) / dx
    @inbounds d_ay = (A[x, y - 1, z] - (2 * A[x, y, z]) + A[x, y + 1, z]) / dx
    @inbounds d_az = (A[x, y, z - 1] - (2 * A[x, y, z]) + A[x, y, z + 1]) / dx
    return (d_ax + d_ay) + d_az
end

function calculate!(DU, DV, U, V, D_u, D_v, F, k, dx, nx, ny, nz)
    x = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    y = (blockIdx().y - 1) * blockDim().y + threadIdx().y
    z = (blockIdx().z - 1) * blockDim().z + threadIdx().z
    if (1 < x < nx) && (1 < y < ny) && (1 < z < nz)
        ΔU = laplacian(U, x, y, z, dx)
        ΔV = laplacian(V, x, y, z, dx)
        UVV = @inbounds U[x, y, z] * (V[x, y, z] * V[x, y, z])
        @inbounds DU[x, y, z] = D_u * ΔU - UVV + F * (1 - U[x, y, z])
        @inbounds DV[x, y, z] = D_v * ΔV + UVV - (F + k) * V[x, y, z]
    end
    return
end

function update!(U, V, DU, DV, dt, nx, ny, nz)
    x = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    y = (blockIdx().y - 1) * blockDim().y + threadIdx().y
    z = (blockIdx().z - 1) * blockDim().z + threadIdx().z
    if (1 < x < nx) && (1 < y < ny) && (1 < z < nz)
        @inbounds U[x, y, z] += DU[x, y, z] * dt
        @inbounds V[x, y, z] += DV[x, y, z] * dt
    end
    return
end

struct CandidateState{A}
    U::A
    V::A
    DU::A
    DV::A
end

function prepare_candidate(U::AbstractArray{<:AbstractFloat,3}, V::AbstractArray{<:AbstractFloat,3})
    U_gpu = CuArray(U)
    V_gpu = CuArray(V)
    return CandidateState(U_gpu, V_gpu, similar(U_gpu), similar(V_gpu))
end

function run_candidate!(state::CandidateState, p, steps::Int)
    nx, ny, nz = size(state.U)
    threads = (8, 8, 8)
    blocks = (cld(nx, 8), cld(ny, 8), cld(nz, 8))
    T = eltype(state.U)
    for _ in 1:steps
        @cuda threads=threads blocks=blocks calculate!(
            state.DU, state.DV, state.U, state.V, T(p.D_u), T(p.D_v), T(p.F), T(p.k), T(p.dx), nx, ny, nz,
        )
        @cuda threads=threads blocks=blocks update!(
            state.U, state.V, state.DU, state.DV, T(p.dt), nx, ny, nz,
        )
    end
    return state
end

candidate_fields(state::CandidateState) = (state.U, state.V)

end
