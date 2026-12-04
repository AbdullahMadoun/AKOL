// Judge-owned: unpack the generic call into the kernel signature.
#include "akol_driver.hpp"
#include "kernel.h"

void akol_run(const akol::Call& c) {
    deposit(c.in<int32_t>("cell"), c.in<double>("fx"), c.in<double>("fy"), c.in<double>("fz"),
            c.in<double>("q"), c.out<double>("rho"), c.dim("q", 0), c.i("nx"), c.i("ny"), c.i("nz"));
}
