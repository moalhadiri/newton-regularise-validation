import numpy as np


def theta_vg(u, ell):
    u = np.asarray(u, dtype=float).reshape(-1)

    theta = np.ones_like(u, dtype=float)

    I = u < 0.0

    theta[I] = 1.0 / (
        1.0 + (-u[I])**ell
    )

    theta = np.maximum(0.0, np.minimum(1.0, theta))

    return theta.reshape(-1)