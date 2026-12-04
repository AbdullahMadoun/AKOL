// Judge-owned: unpack the generic call into the kernel signature.
#include "akol_driver.hpp"
#include "kernel.h"

void akol_run(const akol::Call& c) {
    // The oracle's arrays have shape (ny, nx).
    lagged_cross_diffusion(c.in<double>("U"), c.in<double>("V"), c.out<double>("U_out"), c.out<double>("V_out"),
        c.dim("U", 1), c.dim("U", 0), c.i("steps"),
        c.f("Du"), c.f("Dv"), c.f("F"), c.f("k"), c.f("dt"), c.f("chi"));
}
