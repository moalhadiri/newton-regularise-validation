"""
Dérivée seconde de la fonction de retrait e(u).

Traduction Python de epp.m.
"""

import numpy as np


def epp(u, ell):
    """
    Calcule la dérivée seconde e''(u).
    """

    # MATLAB : u = u(:)
    u = np.asarray(u, dtype=float).reshape(-1)

    # MATLAB : depp = zeros(size(u))
    depp = np.zeros_like(u, dtype=float)

    q = 1.0 - 1.0 / ell

    # Domaine non saturé
    I = u < 0.0
    ps = u[I]

    # MATLAB : x = -ps
    x = -ps

    # A = 1 + (-u)^ell
    A = 1.0 + x**ell

    # Se(u)
    Se = A**(-q)

    # Bornage physique
    Se = np.maximum(0.0, np.minimum(1.0, Se))

    # Se'(u)
    Se_p = (
        q * ell
        * x**(ell - 1.0)
        * A**(-q - 1.0)
    )

    # Se''(u)
    Se_pp = (
        -q * ell * (ell - 1.0)
        * x**(ell - 2.0)
        * A**(-q - 1.0)
        +
        q * ell**2 * (q + 1.0)
        * x**(2.0 * ell - 2.0)
        * A**(-q - 2.0)
    )

    # e''(u)
    depp[I] = (
        np.exp(Se) * Se_p**2
        + (np.exp(Se) - 1.0) * Se_pp
    )

    # Saturé : dérivée nulle
    depp[~I] = 0.0

    # MATLAB : depp = depp(:)
    return depp.reshape(-1)