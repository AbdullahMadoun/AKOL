# Starter, CUDA.jl. UNEXECUTED on the development machine (no GPU, no julia).
# One launch per specification statement, in statement order (two launches
# per time step), 16x16 blocks, one thread per cell. Same schedule as the
# cpu-cpp starter. Indices are 1-based; the fields have size (nx, ny), so
# cell (i, j) of the specification is A[j + 1, i + 1].
# TO VERIFY ON TOOLCHAIN: cost of Int64 index arithmetic and of mod1;
# default FMA contraction; that the (nx, ny) column-major layout is the
# judge's i*nx + j buffer.

using CUDA

# Statement 1: U_new from U and V. One thread owns one cell; wraps by mod1.
function step_u!(UN, U, V, Du, F, dt)
    nx, ny = size(U)
    j = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    i = (blockIdx().y - 1) * blockDim().y + threadIdx().y
    (i > ny || j > nx) && return nothing
    ip = mod1(i + 1, ny); im = mod1(i - 1, ny); jp = mod1(j + 1, nx); jm = mod1(j - 1, nx)
    @inbounds c = U[j, i]
    @inbounds w = V[j, i]
    @inbounds lu = U[j, im] + U[j, ip] + U[jm, i] + U[jp, i] - 4.0 * c
    @inbounds UN[j, i] = c + dt * (Du * lu - c * w * w + F * (1.0 - c))
    return nothing
end

# Statement 2: V_new from V, the old U and the new U. One thread owns one cell.
function step_v!(VN, U, V, UN, Dv, F, k, dt, chi)
    nx, ny = size(V)
    j = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    i = (blockIdx().y - 1) * blockDim().y + threadIdx().y
    (i > ny || j > nx) && return nothing
    ip = mod1(i + 1, ny); im = mod1(i - 1, ny); jp = mod1(j + 1, nx); jm = mod1(j - 1, nx)
    @inbounds c = U[j, i]
    @inbounds w = V[j, i]
    @inbounds lv = V[j, im] + V[j, ip] + V[jm, i] + V[jp, i] - 4.0 * w
    @inbounds lun = UN[j, im] + UN[j, ip] + UN[jm, i] + UN[jp, i] - 4.0 * UN[j, i]
    @inbounds VN[j, i] = w + dt * (Dv * lv + chi * lun + c * w * w - (F + k) * w)
    return nothing
end

# Host side: the outputs hold the current fields, two work arrays the new
# ones; statement 3 swaps the names, so nothing is copied per step.
function lagged_cross_diffusion!(U_out, V_out, U_in, V_in, steps, Du, Dv, F, k, dt, chi)
    copyto!(U_out, U_in)
    copyto!(V_out, V_in)
    U = U_out
    V = V_out
    UN = similar(U_out)
    VN = similar(V_out)
    nx, ny = size(U_out)
    threads = (16, 16)
    blocks = (cld(nx, 16), cld(ny, 16))
    for _ in 1:steps
        @cuda threads=threads blocks=blocks step_u!(UN, U, V, Du, F, dt)
        @cuda threads=threads blocks=blocks step_v!(VN, U, V, UN, Dv, F, k, dt, chi)
        U, UN = UN, U
        V, VN = VN, V
    end
    CUDA.synchronize()
    if U !== U_out
        copyto!(U_out, U)
        copyto!(V_out, V)
    end
    return nothing
end
