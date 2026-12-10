"""
Conductivité hydraulique van Genuchten–Mualem modifiée.

Traduction Python de kh.m.
"""

import numpy as np


def kh(u, ell):
    """
    Calcule la conductivité hydraulique K(psi).

    Parameters
    ----------
    u : array_like
        Potentiel matriciel psi.
    ell : float
        Paramètre ell (> 1).

    Returns
    -------
    K : ndarray
        Conductivité hydraulique.
    """

    # MATLAB : u = u(:)
    u = np.asarray(u, dtype=float).reshape(-1)

    q = 1.0 - 1.0 / ell

    # ---------------------------------------------------------
    # Saturation effective Se
    # ---------------------------------------------------------

    Se = np.ones_like(u, dtype=float)

    I = u < 0.0

    Se[I] = (
        1.0
        / (1.0 + (-u[I])**ell)**q
    )

    # ---------------------------------------------------------
    # Bornage physique
    # MATLAB : Se = max(0, min(1, Se))
    # ---------------------------------------------------------

    Se = np.maximum(
        0.0,
        np.minimum(1.0, Se)
    )

    # ---------------------------------------------------------
    # Conductivité K(Theta), Theta = Se
    # ---------------------------------------------------------

    Theta = Se

    # MATLAB :
    # Theta_safe = max(Theta, 0)
    Theta_safe = np.maximum(Theta, 0.0)

    K = (
        np.sqrt(Theta_safe)
        * (
            1.0
            - (
                1.0
                - Theta_safe**(1.0 / q)
            )**q
        )**2
    )

    # ---------------------------------------------------------
    # Zone saturée : K = 1
    # ---------------------------------------------------------

    K[u >= 0.0] = 1.0

    # MATLAB : K = K(:)
    return K.reshape(-1)