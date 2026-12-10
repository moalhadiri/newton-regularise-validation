"""
Fonction de retrait (indice des vides) basée sur Se(psi).

Traduction Python de e.m.
"""

import numpy as np


def e(u, ell):
    """
    Calcule l'indice des vides :

        e(Se) = exp(Se) - Se
    """

    # MATLAB : u = u(:)
    u = np.asarray(u, dtype=float).reshape(-1)

    q = 1.0 - 1.0 / ell

    # Saturation effective
    Se = np.ones_like(u, dtype=float)

    I = u < 0.0

    Se[I] = (
        1.0
        / (1.0 + (-u[I])**ell)**q
    )

    # MATLAB : Se = max(0, min(1, Se))
    Se = np.maximum(
        0.0,
        np.minimum(1.0, Se)
    )

    # Loi de retrait
    eb = np.exp(Se) - Se

    # MATLAB : eb = eb(:)
    return eb.reshape(-1)