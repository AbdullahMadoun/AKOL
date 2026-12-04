// Judge-owned: unpack the generic call into the kernel signature.
#include "akol_driver.hpp"
#include "kernel.h"

void akol_run(const akol::Call& c) {
    // The oracle's position arrays have shape (3, I) and (3, J).
    pair_fields(c.in<double>("X"), c.in<double>("Y"), c.in<double>("q"), c.in<double>("r"),
        c.out<double>("A"), c.out<double>("C"), c.dim("X", 1), c.dim("Y", 1), c.f("eps2"));
}
