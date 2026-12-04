// Judge-owned: unpack the generic call into the kernel signature.
#include "akol_driver.hpp"
#include "kernel.h"

void akol_run(const akol::Call& c) {
    sptrsv(c.in<int64_t>("row_ptr"), c.in<int32_t>("col_idx"), c.in<double>("val"),
           c.in<double>("b"), c.in<double>("z"), c.dim("b", 0), c.dim("z", 0),
           c.out<double>("x"), c.out<double>("xs"));
}
