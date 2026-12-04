# Starter, CUDA.jl. UNEXECUTED on the development machine (no GPU, no julia).
# One launch per time step (statement 1) and one launch for the mean
# (statement 2), 256-thread blocks, one thread per trajectory. The mean is
# one atomic add per trajectory into a one-element device array. Same
# schedule as the cpu-cpp starter. Indices are 1-based.
# TO VERIFY ON TOOLCHAIN: CUDA.@atomic on Float64 takes the native add path
# (not the compare-and-swap fallback); default FMA contraction; promotion of
# the literal 8.0 / 3.0; cost of Int64 index arithmetic.

using CUDA

# One RK4 step for trajectory n; the four stages stay in registers.
function step!(x, y, z, rho, h, macc, g)
    n = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    N = length(x)
    n > N && return nothing
    @inbounds r = rho[n] + g * macc[1] / N
    @inbounds X = x[n]
    @inbounds Y = y[n]
    @inbounds Z = z[n]
    a1 = 10.0 * (Y - X); b1 = X * (r - Z) - Y; c1 = X * Y - (8.0 / 3.0) * Z
    X2 = X + 0.5 * h * a1; Y2 = Y + 0.5 * h * b1; Z2 = Z + 0.5 * h * c1
    a2 = 10.0 * (Y2 - X2); b2 = X2 * (r - Z2) - Y2; c2 = X2 * Y2 - (8.0 / 3.0) * Z2
    X3 = X + 0.5 * h * a2; Y3 = Y + 0.5 * h * b2; Z3 = Z + 0.5 * h * c2
    a3 = 10.0 * (Y3 - X3); b3 = X3 * (r - Z3) - Y3; c3 = X3 * Y3 - (8.0 / 3.0) * Z3
    X4 = X + h * a3; Y4 = Y + h * b3; Z4 = Z + h * c3
    a4 = 10.0 * (Y4 - X4); b4 = X4 * (r - Z4) - Y4; c4 = X4 * Y4 - (8.0 / 3.0) * Z4
    @inbounds x[n] = X + h / 6.0 * (a1 + 2.0 * a2 + 2.0 * a3 + a4)
    @inbounds y[n] = Y + h / 6.0 * (b1 + 2.0 * b2 + 2.0 * b3 + b4)
    @inbounds z[n] = Z + h / 6.0 * (c1 + 2.0 * c2 + 2.0 * c3 + c4)
    return nothing
end

# Sum of z: every thread adds its own element with one atomic operation.
function mean_z!(macc, z)
    n = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    n > length(z) && return nothing
    @inbounds CUDA.@atomic macc[1] += z[n]
    return nothing
end

# Host side: copy the initial states into the outputs, launch per statement.
function coupled_lorenz_ensemble!(x, y, z, m, x0, y0, z0, rho, steps, h, S, g)
    copyto!(x, x0)
    copyto!(y, y0)
    copyto!(z, z0)
    N = length(x)
    macc = CUDA.zeros(Float64, 1)
    threads = 256
    blocks = cld(N, 256)
    for t in 0:(steps - 1)
        if t % S == 0
            fill!(macc, 0.0)
            @cuda threads=threads blocks=blocks mean_z!(macc, z)
        end
        @cuda threads=threads blocks=blocks step!(x, y, z, rho, h, macc, g)
    end
    fill!(macc, 0.0)
    @cuda threads=threads blocks=blocks mean_z!(macc, z)
    CUDA.synchronize()
    total = Array(macc)[1]
    copyto!(m, [total / N])
    return nothing
end
