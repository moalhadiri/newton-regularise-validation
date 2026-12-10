import numpy as np


def cp(psi, ell):
    psi = np.asarray(psi, dtype=float).reshape(-1)

    cp_val = np.zeros_like(psi, dtype=float)

    I = psi < 0.0
    x = -psi[I]

    cp_val[I] = (
        -ell * (ell - 1.0) * x**(ell - 2.0)
        / (1.0 + x**ell)**2
        + 2.0 * ell**2 * x**(2.0 * ell - 2.0)
        / (1.0 + x**ell)**3
    )

    cp_val[psi >= 0.0] = 0.0

    return cp_val.reshape(-1)