# Starter, CUDA.jl. UNEXECUTED on the development machine (no GPU, no julia).
# One launch per specification statement, 256-thread blocks, one thread per
# output element with a serial loop over the other set. Same schedule as the
# cpu-cpp starter. Indices are 1-based; positions are vectors stored by
# coordinate, so coordinate c (0, 1, 2) of target i (1-based) is X[c*I + i].
# TO VERIFY ON TOOLCHAIN: default FMA contraction; Int64 index arithmetic
# (2J + j); that sqrt lowers to the device intrinsic without a domain check.

using CUDA

# Statement 1: one thread owns one target and sums serially over the sources.
function field!(out, X, Y, weight, I, J, eps2)
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    i > I && return nothing
    sx = 0.0; sy = 0.0; sz = 0.0
    for j in 1:J
        @inbounds dx = Y[j] - X[i]
        @inbounds dy = Y[J + j] - X[I + i]
        @inbounds dz = Y[2J + j] - X[2I + i]
        s = dx * dx + dy * dy + dz * dz + eps2
        @inbounds f = weight[j] / (s * sqrt(s))
        sx += f * dx; sy += f * dy; sz += f * dz
    end
    @inbounds out[i] = sx
    @inbounds out[I + i] = sy
    @inbounds out[2I + i] = sz
    return nothing
end

# Statement 2: one thread owns one source and sums serially over the targets.
function react!(B, X, Y, p, I, J, eps2)
    j = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    j > J && return nothing
    sx = 0.0; sy = 0.0; sz = 0.0
    for i in 1:I
        @inbounds dx = Y[j] - X[i]
        @inbounds dy = Y[J + j] - X[I + i]
        @inbounds dz = Y[2J + j] - X[2I + i]
        s = dx * dx + dy * dy + dz * dz + eps2
        @inbounds f = p[i] / (s * sqrt(s))
        sx -= f * dx; sy -= f * dy; sz -= f * dz
    end
    @inbounds B[j] = sx
    @inbounds B[J + j] = sy
    @inbounds B[2J + j] = sz
    return nothing
end

# Host side: one launch per statement.
function two_sided_pair_sum!(A, B, X, Y, q, p, eps2)
    I = length(X) ÷ 3
    J = length(Y) ÷ 3
    @cuda threads=256 blocks=cld(I, 256) field!(A, X, Y, q, I, J, eps2)
    @cuda threads=256 blocks=cld(J, 256) react!(B, X, Y, p, I, J, eps2)
    CUDA.synchronize()
    return nothing
end
