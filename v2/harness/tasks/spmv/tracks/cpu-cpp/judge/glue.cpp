// Judge-owned: unpack the generic call into the spmv kernel signature.
#include "akol_driver.hpp"
#include "kernel.h"

void akol_run(const akol::Call& c) {
    spmv_iterate(c.in<int64_t>("row_ptr"), c.in<int32_t>("col_idx"), c.in<double>("val"),
                 c.in<double>("x0"), c.in<double>("b"), c.out<double>("x_out"),
                 c.dim("x0", 0), c.i("steps"), c.f("beta"));
}
