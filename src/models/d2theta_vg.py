import numpy as np


def d2theta_vg(u, ell):
    u = np.asarray(u, dtype=float).reshape(-1)

    d2theta = np.zeros_like(u, dtype=float)

    I = u < 0.0

    x = -u[I]

    d2theta[I] = (
        -ell * (ell - 1.0) * x**(ell - 2.0)
        / (1.0 + x**ell)**2
        + 2.0 * ell**2 * x**(2.0 * ell - 2.0)
        / (1.0 + x**ell)**3
    )

    d2theta[u >= 0.0] = 0.0

    return d2theta.reshape(-1)