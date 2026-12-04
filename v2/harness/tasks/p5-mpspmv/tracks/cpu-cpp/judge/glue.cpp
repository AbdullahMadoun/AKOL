// Judge-owned: unpack the generic call into the kernel signature.
#include "akol_driver.hpp"
#include "kernel.h"

void akol_run(const akol::Call& c) {
    mpspmv(c.in<int64_t>("block_ptr"), c.in<int32_t>("block_col"), c.in<double>("val"),
           c.dim("block_ptr", 0) - 1, c.f("tau"), c.in<double>("z"), c.dim("z", 0),
           c.out<double>("y"), c.out<double>("fmt"));
}
