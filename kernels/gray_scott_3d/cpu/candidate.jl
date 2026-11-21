module GrayScottCandidate

# Two-pass 7-point Gray-Scott step on the CPU. The six face ghosts stay fixed.
# One step reads only the incoming fields, then writes U and V.

export candidate_fields, prepare_candidate, run_candidate!

function laplacian(A, x, y, z, dx)
    @inbounds d_ax = (A[x - 1, y, z] - (2 * A[x, y, z]) + A[x + 1, y, z]) / dx
    @inbounds d_ay = (A[x, y - 1, z] - (2 * A[x, y, z]) + A[x, y + 1, z]) / dx
    @inbounds d_az = (A[x, y, z - 1] - (2 * A[x, y, z]) + A[x, y, z + 1]) / dx
    return (d_ax + d_ay) + d_az
end

function calculate!(U, V, D_u, D_v, F, k, dt, dx)
    nx, ny, nz = size(U)
    DU = similar(U)
    DV = similar(V)
    Threads.@threads for z in 2:(nz - 1)
        for y in 2:(ny - 1), x in 2:(nx - 1)
            ΔU = laplacian(U, x, y, z, dx)
            ΔV = laplacian(V, x, y, z, dx)
            UVV = @inbounds U[x, y, z] * (V[x, y, z] * V[x, y, z])
            @inbounds DU[x, y, z] = D_u * ΔU - UVV + F * (1 - U[x, y, z])
            @inbounds DV[x, y, z] = D_v * ΔV + UVV - (F + k) * V[x, y, z]
        end
    end
    Threads.@threads for z in 2:(nz - 1)
        for y in 2:(ny - 1), x in 2:(nx - 1)
            @inbounds U[x, y, z] += DU[x, y, z] * dt
            @inbounds V[x, y, z] += DV[x, y, z] * dt
        end
    end
    return
end

struct CandidateState{A}
    U::A
    V::A
end

prepare_candidate(U::AbstractArray{<:AbstractFloat,3}, V::AbstractArray{<:AbstractFloat,3}) =
    CandidateState(copy(U), copy(V))

function run_candidate!(state::CandidateState, p, steps::Int)
    T = eltype(state.U)
    for _ in 1:steps
        calculate!(state.U, state.V, T(p.D_u), T(p.D_v), T(p.F), T(p.k), T(p.dt), T(p.dx))
    end
    return state
end

candidate_fields(state::CandidateState) = (state.U, state.V)

end
