"""
Dérivée dK/dpsi de la conductivité hydraulique.

Traduction Python de khp.m.
"""

import numpy as np


def khp(u, ell):
    """
    Calcule la dérivée première dK/dpsi.
    """

    # MATLAB : u = u(:)
    u = np.asarray(u, dtype=float).reshape(-1)

    # MATLAB : dK = zeros(size(u))
    dK = np.zeros_like(u, dtype=float)

    q = 1.0 - 1.0 / ell

    # ---------------------------------------------------------
    # Zone non saturée : psi < 0
    # ---------------------------------------------------------

    I = u < 0.0
    ps = u[I]

    # ---------------------------------------------------------
    # Theta = Se(psi)
    # ---------------------------------------------------------

    A = 1.0 + (-ps) ** ell
    Theta = A ** (-q)

    # Bornage physique identique au MATLAB
    Theta = np.maximum(
        0.0,
        np.minimum(1.0, Theta)
    )

    # ---------------------------------------------------------
    # dTheta/dpsi
    # ---------------------------------------------------------

    dTheta = (
        q
        * ell
        * (-ps) ** (ell - 1.0)
        * A ** (-q - 1.0)
    )

    # ---------------------------------------------------------
    # dK/dTheta
    # ---------------------------------------------------------

    Theta_safe = np.maximum(
        Theta,
        1.0e-14
    )

    B = Theta_safe ** (1.0 / q)

    oneMinusB = np.maximum(
        1.0 - B,
        1.0e-14
    )

    F = 1.0 - oneMinusB ** q

    dKdTheta = (
        0.5
        * Theta_safe ** (-0.5)
        * F ** 2

        + 2.0
        * Theta_safe ** (1.0 / q - 0.5)
        * F
        * oneMinusB ** (q - 1.0)
    )

    # ---------------------------------------------------------
    # dK/dpsi
    # ---------------------------------------------------------

    dK[I] = dKdTheta * dTheta

    # Saturé : K = 1 => dérivée nulle
    dK[~I] = 0.0

    return dK.reshape(-1)