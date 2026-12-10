import numpy as np


def c(psi, ell):
    psi = np.asarray(psi, dtype=float).reshape(-1)

    c_val = np.zeros_like(psi, dtype=float)

    I = psi < 0.0

    c_val[I] = (
        ell * (-psi[I])**(ell - 1.0)
        / (1.0 + (-psi[I])**ell)**2
    )

    c_val[psi >= 0.0] = 1e-8

    return c_val.reshape(-1)