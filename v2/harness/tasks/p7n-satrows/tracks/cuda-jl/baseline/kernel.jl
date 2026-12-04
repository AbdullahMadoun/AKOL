# Starter, CUDA.jl. UNEXECUTED on the development machine (no GPU, no julia).
# Statement 1 as one launch, 256-thread blocks, one thread per row with a
# serial loop over the row's stored entries. Same schedule as the cpu-cpp
# starter. Arrays are indexed from 1, but the VALUES in row_ptr and col_idx
# are 0-based, as supplied: hence the `+ 1` below.
# TO VERIFY ON TOOLCHAIN: default FMA contraction; Int64/Int32 index
# promotion in x[col_idx[p] + 1]; that an empty range (an empty row) costs
# no bounds-check path.

using CUDA

# Statement 1: one thread owns one row and walks its entries in stored order.
function rows!(y, row_ptr, col_idx, val, x, tau)
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    i > length(y) && return nothing
    s = 0.0
    @inbounds lo = row_ptr[i] + 1
    @inbounds hi = row_ptr[i + 1]
    for p in lo:hi
        @inbounds s = min(max(s + val[p] * x[col_idx[p] + 1], -tau), tau)
    end
    @inbounds y[i] = s
    return nothing
end

# Host side: one launch.
function saturating_rows!(y, row_ptr, col_idx, val, x, tau)
    nrows = length(y)
    @cuda threads=256 blocks=cld(nrows, 256) rows!(y, row_ptr, col_idx, val, x, tau)
    CUDA.synchronize()
    return nothing
end
