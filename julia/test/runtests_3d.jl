using Test
using CUDA

const ROOT = normpath(joinpath(@__DIR__, "..", ".."))
include(joinpath(ROOT, "kernels", "gray_scott_3d", "notebook.jl"))
using .GrayScott3D

const REQUESTED = isempty(ARGS) ? "cpu" : ARGS[1]
const SHAPES = ((17, 19, 23), (31, 29, 27), (32, 16, 24), (18, 20, 21))
const STEPS = (1, 5, 7, 50)
const HOTS = ((16, 16, 16, 8, 8, 8), (16, 17, 18, 4, 5, 6), (16, 16, 16, 1, 1, 1), (16, 17, 18, 14, 15, 16))
const ATOL, RTOL = 1e-10, 1e-8
const PARAMS = GrayScottParams()

function faces_frozen(actual, initial)
    return actual[1, :, :] == initial[1, :, :] && actual[end, :, :] == initial[end, :, :] &&
           actual[:, 1, :] == initial[:, 1, :] && actual[:, end, :] == initial[:, end, :] &&
           actual[:, :, 1] == initial[:, :, 1] && actual[:, :, end] == initial[:, :, end]
end

function check_fields(actual_u, actual_v, expected_u, expected_v, initial_u, initial_v; dtype=Float64)
    atol = dtype == Float32 ? 1e-5 : ATOL
    rtol = dtype == Float32 ? 1e-5 : RTOL
    @test eltype(actual_u) == dtype && eltype(actual_v) == dtype
    @test all(isfinite, actual_u) && all(isfinite, actual_v)
    @test actual_u ≈ expected_u atol=atol rtol=rtol
    @test actual_v ≈ expected_v atol=atol rtol=rtol
    @test faces_frozen(actual_u, initial_u)
    @test faces_frozen(actual_v, initial_v)
end

run_fields(prepare, run!, fields, u, v, steps; kwargs...) =
    Array.(fields(run!(prepare(copy(u), copy(v); kwargs...), PARAMS, steps)))

# 0-based hot coordinate. The closed form is not the stencil: one cell is 1,
# face neighbors have Laplacian 1, the hot cell has -6, everything else 0.
# F*(1-U) still moves every interior cell.
function impulse(nx, ny, nz, x, y, z, both, ::Type{T}=Float64) where {T}
    expected_u = zeros(T, nx, ny, nz)
    expected_v = zeros(T, nx, ny, nz)
    for k in 2:nz-1, j in 2:ny-1, i in 2:nx-1
        manhattan = abs(i - (x + 1)) + abs(j - (y + 1)) + abs(k - (z + 1))
        lap = manhattan == 0 ? T(-6) : manhattan == 1 ? one(T) : zero(T)
        cell_u = manhattan == 0 ? one(T) : zero(T)
        cell_v = both && manhattan == 0 ? one(T) : zero(T)
        lap_v = both ? lap : zero(T)
        uvv = cell_u * (cell_v * cell_v)
        du = T(PARAMS.D_u) * lap - uvv + T(PARAMS.F) * (1 - cell_u)
        dv = T(PARAMS.D_v) * lap_v + uvv - (T(PARAMS.F) + T(PARAMS.k)) * cell_v
        expected_u[i, j, k] = cell_u + du * T(PARAMS.dt)
        expected_v[i, j, k] = cell_v + dv * T(PARAMS.dt)
    end
    return expected_u, expected_v
end

function hot_fields(nx, ny, nz, x, y, z, both)
    u = zeros(nx, ny, nz)
    v = zeros(nx, ny, nz)
    u[x + 1, y + 1, z + 1] = 1.0
    both && (v[x + 1, y + 1, z + 1] = 1.0)
    return u, v
end

function check_backend(baseline, candidate; prepare_kwargs=NamedTuple())
    for T in (Float64, Float32)
        for shape in SHAPES, steps in STEPS
            u, v = initialize_fields(shape...)
            u, v = T.(u), T.(v)
            expected = run_fields(baseline..., u, v, steps; prepare_kwargs...)
            actual = run_fields(candidate..., u, v, steps; prepare_kwargs...)
            check_fields(actual..., expected..., u, v; dtype=T)
        end
        for (nx, ny, nz, x, y, z) in HOTS, both in (false, true)
            u, v = hot_fields(nx, ny, nz, x, y, z, both)
            u, v = T.(u), T.(v)
            actual = run_fields(baseline..., u, v, 1; prepare_kwargs...)
            expected_u, expected_v = impulse(nx, ny, nz, x, y, z, both, T)
            @test eltype(actual[1]) == T
            @test actual[1] == expected_u
            @test actual[2] == expected_v
        end
    end
end

@testset "Gray-Scott 3D initial condition" begin
    u, v = initialize_fields(17, 19, 23)
    @test round.(Int, vec(u)[1:8] .* 1000) == [70, 10, 16, 94, 47, 3, 53, 17]
    xr, yr, zr = cube_range(17), cube_range(19), cube_range(23)
    @test u[xr[2], yr[2], zr[2]] == 0.5
    @test v[xr[2], yr[2], zr[2]] == 0.25
    @test u[xr[2], yr[2], zr[1] - 1] <= 0.1
    @test v[1, 1, 1] == 0.0 && u[1, 1, 1] != 0.5
    @test_throws ArgumentError initialize_fields(15, 16, 16)
end

REQUESTED in ("cpu", "cuda", "ka") || error("backend must be cpu, cuda, or ka")
REQUESTED == "cpu" && include("cpu_tests_3d.jl")
REQUESTED == "cuda" && include("cuda_tests_3d.jl")
REQUESTED == "ka" && include("ka_tests_3d.jl")
