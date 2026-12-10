"""
Dérivée de la fonction de retrait e(u).

Traduction Python de ep.m.
"""

import numpy as np


def ep(u, ell):
    """
    Calcule la dérivée de e(u) par rapport à u.
    """

    # MATLAB : u = u(:)
    u = np.asarray(u, dtype=float).reshape(-1)

    # MATLAB : dep = zeros(size(u))
    dep = np.zeros_like(u, dtype=float)

    q = 1.0 - 1.0 / ell

    # MATLAB : I = (u < 0)
    I = u < 0.0
    ps = u[I]

    # Se(u)
    A = 1.0 + (-ps)**ell
    Se = A**(-q)

    # Bornage physique
    Se = np.maximum(0.0, np.minimum(1.0, Se))

    # dSe/du
    dSe = (
        q * ell
        * (-ps)**(ell - 1.0)
        * A**(-q - 1.0)
    )

    # de/du = (exp(Se) - 1) * dSe/du
    dep[I] = (np.exp(Se) - 1.0) * dSe

    # Saturé : dérivée nulle
    dep[~I] = 0.0

    # MATLAB : dep = dep(:)
    return dep.reshape(-1)