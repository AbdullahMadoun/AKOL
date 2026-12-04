// Judge-owned: unpack the generic call into the kernel signature.
#include "akol_driver.hpp"
#include "kernel.h"

void akol_run(const akol::Call& c) {
    coupled_lorenz_ensemble(c.in<double>("x0"), c.in<double>("y0"), c.in<double>("z0"), c.in<double>("rho"),
        c.out<double>("x_out"), c.out<double>("y_out"), c.out<double>("z_out"), c.out<double>("m_out"),
        c.dim("x0", 0), c.i("steps"), c.f("h"), c.i("S"), c.f("g"));
}
