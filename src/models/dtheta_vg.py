import numpy as np


def dtheta_vg(u, ell):
    u = np.asarray(u, dtype=float).reshape(-1)

    dtheta = np.zeros_like(u, dtype=float)

    I = u < 0.0

    dtheta[I] = (
        ell * (-u[I])**(ell - 1.0)
        / (1.0 + (-u[I])**ell)**2
    )

    # Même régularisation numérique que dans le MATLAB
    dtheta[u >= 0.0] = 1e-8

    return dtheta.reshape(-1)