module GrayScott3D

# Parameters and initial condition for the 3D study. Lifted from
# kernels/gray_scott/notebook.jl. There is no 3D notebook upstream.
# U[x, y, z] is column-major: x is contiguous, index (x-1) + nx*(y-1) + nx*ny*(z-1).

export GrayScottParams, initialize_fields, relative_l2_error, SEED, cube_range

Base.@kwdef struct GrayScottParams
    D_u::Float64 = 0.16
    D_v::Float64 = 0.08
    F::Float64 = 0.035
    k::Float64 = 0.06
    dt::Float64 = 1.0
    dx::Float64 = 1.0
end

const SEED = 20260918

function splitmix64(z::UInt64)
    z = (z ⊻ (z >> 30)) * 0xbf58476d1ce4e5b9
    z = (z ⊻ (z >> 27)) * 0x94d049bb133111eb
    return z ⊻ (z >> 31)
end

# Julia div(n, 2)-5 : div(n, 2)+5, 1-based and inclusive.
cube_range(n::Integer) = (div(n, 2) - 5):(div(n, 2) + 5)

function initialize_fields(nx::Integer, ny::Integer, nz::Integer; seed::Integer=SEED, init_multi=0.5)
    nx >= 16 && ny >= 16 && nz >= 16 || throw(ArgumentError("grid must be at least 16×16×16"))
    U = Array{Float64}(undef, nx, ny, nz)
    for z in 1:nz, y in 1:ny, x in 1:nx
        index = UInt64((x - 1) + nx * (y - 1) + nx * ny * (z - 1))
        draw = splitmix64(UInt64(seed) + index * 0x9e3779b97f4a7c15) % UInt64(101)
        U[x, y, z] = Float64(draw) / 1000
    end
    V = zeros(nx, ny, nz)
    U[cube_range(nx), cube_range(ny), cube_range(nz)] .= 1.0 * init_multi
    V[cube_range(nx), cube_range(ny), cube_range(nz)] .= 0.5 * init_multi
    return U, V
end

function relative_l2_error(actual::AbstractArray, expected::AbstractArray)
    denominator = max(sqrt(sum(abs2, expected)), eps(Float64))
    return sqrt(sum(abs2, actual .- expected)) / denominator
end

end
