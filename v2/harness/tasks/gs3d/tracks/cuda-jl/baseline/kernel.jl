# Naive CUDA.jl baseline. UNEXECUTED on the development machine (no GPU, no julia).
# Two launches per step (compute dU and dV, then update), 8x8x8 blocks, one
# thread per cell. Same algorithm as the cpu-cpp baseline. Indices are 1-based.

using CUDA

@inline function laplacian(A, x, y, z, dx)
    @inbounds c = A[x, y, z]
    @inbounds d_ax = (A[x - 1, y, z] - 2.0 * c + A[x + 1, y, z]) / dx
    @inbounds d_ay = (A[x, y - 1, z] - 2.0 * c + A[x, y + 1, z]) / dx
    @inbounds d_az = (A[x, y, z - 1] - 2.0 * c + A[x, y, z + 1]) / dx
    return d_ax + d_ay + d_az
end

# Pass 1: the right-hand sides from the current fields.
function calculate!(DU, DV, U, V, Du, Dv, F, k, dx)
    nx, ny, nz = size(U)
    x = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    y = (blockIdx().y - 1) * blockDim().y + threadIdx().y
    z = (blockIdx().z - 1) * blockDim().z + threadIdx().z
    if (1 < x < nx) && (1 < y < ny) && (1 < z < nz)
        @inbounds u = U[x, y, z]
        @inbounds v = V[x, y, z]
        uvv = u * v * v
        @inbounds DU[x, y, z] = Du * laplacian(U, x, y, z, dx) - uvv + F * (1.0 - u)
        @inbounds DV[x, y, z] = Dv * laplacian(V, x, y, z, dx) + uvv - (F + k) * v
    end
    return nothing
end

# Pass 2: the update. Boundary cells are never written.
function update!(U, V, DU, DV, dt)
    nx, ny, nz = size(U)
    x = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    y = (blockIdx().y - 1) * blockDim().y + threadIdx().y
    z = (blockIdx().z - 1) * blockDim().z + threadIdx().z
    if (1 < x < nx) && (1 < y < ny) && (1 < z < nz)
        @inbounds U[x, y, z] += dt * DU[x, y, z]
        @inbounds V[x, y, z] += dt * DV[x, y, z]
    end
    return nothing
end

function gray_scott_3d!(U_out, V_out, U_in, V_in, steps, Du, Dv, F, k, dt, dx)
    copyto!(U_out, U_in)
    copyto!(V_out, V_in)
    DU = similar(U_out)
    DV = similar(V_out)
    nx, ny, nz = size(U_out)
    threads = (8, 8, 8)
    blocks = (cld(nx, 8), cld(ny, 8), cld(nz, 8))
    for _ in 1:steps
        @cuda threads=threads blocks=blocks calculate!(DU, DV, U_out, V_out, Du, Dv, F, k, dx)
        @cuda threads=threads blocks=blocks update!(U_out, V_out, DU, DV, dt)
    end
    CUDA.synchronize()
    return nothing
end
