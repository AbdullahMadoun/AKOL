# Dump baseline fields as little-endian Float64, U then V, for the cross-language check.
const ROOT = normpath(joinpath(@__DIR__, "..", ".."))
include(joinpath(ROOT, "kernels", "gray_scott_3d", "notebook.jl"))
include(joinpath(ROOT, "kernels", "gray_scott_3d", "cpu", "baseline.jl"))
using .GrayScott3D
using .GrayScottBaseline

const DIR = ARGS[1]
mkpath(DIR)
const PARAMS = GrayScottParams()
const SHAPES = ((17, 19, 23), (31, 29, 27), (32, 16, 24), (18, 20, 21))
const HOTS = ((16, 16, 16, 8, 8, 8), (16, 17, 18, 4, 5, 6), (16, 16, 16, 1, 1, 1), (16, 17, 18, 14, 15, 16))

function write_case(name, u, v)
    open(joinpath(DIR, name), "w") do io
        write(io, reinterpret(UInt8, vec(u)))
        write(io, reinterpret(UInt8, vec(v)))
    end
end

for (nx, ny, nz) in SHAPES, steps in (0, 1, 5, 7, 50)
    u, v = initialize_fields(nx, ny, nz)
    state = prepare_baseline(u, v)
    run_baseline!(state, PARAMS, steps)
    write_case("noise-$(nx)x$(ny)x$(nz)-s$(steps).bin", state.U, state.V)
end

for (nx, ny, nz, x, y, z) in HOTS, both in (false, true)
    u = zeros(nx, ny, nz)
    v = zeros(nx, ny, nz)
    u[x + 1, y + 1, z + 1] = 1.0
    both && (v[x + 1, y + 1, z + 1] = 1.0)
    state = prepare_baseline(u, v)
    run_baseline!(state, PARAMS, 1)
    kind = both ? "hot-uv" : "hot-u"
    write_case("$(kind)-$(nx)x$(ny)x$(nz)-$(x)-$(y)-$(z).bin", state.U, state.V)
end
