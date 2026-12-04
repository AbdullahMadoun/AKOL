// Judge-owned: unpack the generic call into the kernel signature.
#include "akol_driver.hpp"
#include "kernel.h"

void akol_run(const akol::Call& c) {
    saturating_rows(c.in<int64_t>("row_ptr"), c.in<int32_t>("col_idx"), c.in<double>("val"),
        c.in<double>("x"), c.out<double>("y"), c.dim("x", 0), c.f("tau"));
}
