"""Naive baseline: two passes per step, plain loops compiled by Numba, one thread.

Correct and readable; this is the file to make fast. Arrays have shape
(nz, ny, nx): x is the contiguous axis.
"""

import numba
import numpy as np


@numba.njit(cache=False)
def laplacian(a, z, y, x, dx):
    c = a[z, y, x]
    d_ax = (a[z, y, x - 1] - 2.0 * c + a[z, y, x + 1]) / dx
    d_ay = (a[z, y - 1, x] - 2.0 * c + a[z, y + 1, x]) / dx
    d_az = (a[z - 1, y, x] - 2.0 * c + a[z + 1, y, x]) / dx
    return d_ax + d_ay + d_az


@numba.njit(cache=False)
def gray_scott_3d(u_in, v_in, u_out, v_out, steps, Du, Dv, F, k, dt, dx):
    nz, ny, nx = u_in.shape
    u_out[:] = u_in
    v_out[:] = v_in
    du = np.zeros_like(u_out)
    dv = np.zeros_like(v_out)
    for _ in range(steps):
        # Pass 1: the right-hand sides from the current fields.
        for z in range(1, nz - 1):
            for y in range(1, ny - 1):
                for x in range(1, nx - 1):
                    u = u_out[z, y, x]
                    v = v_out[z, y, x]
                    uvv = u * v * v
                    du[z, y, x] = Du * laplacian(u_out, z, y, x, dx) - uvv + F * (1.0 - u)
                    dv[z, y, x] = Dv * laplacian(v_out, z, y, x, dx) + uvv - (F + k) * v
        # Pass 2: the update. Boundary cells are never written.
        for z in range(1, nz - 1):
            for y in range(1, ny - 1):
                for x in range(1, nx - 1):
                    u_out[z, y, x] += dt * du[z, y, x]
                    v_out[z, y, x] += dt * dv[z, y, x]


def run(inputs, outputs, params):
    gray_scott_3d(
        inputs["U"], inputs["V"], outputs["U_out"], outputs["V_out"],
        params["steps"], params["Du"], params["Dv"], params["F"], params["k"], params["dt"], params["dx"],
    )
