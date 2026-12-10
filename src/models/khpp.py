"""
Dérivée seconde d²K/dpsi² pour la loi K(Se(psi)).

Traduction Python de khpp.m.
"""

import numpy as np


def khpp(u, ell):
    """
    Calcule la dérivée seconde K''(psi).

    Parameters
    ----------
    u : array_like
        Valeurs de psi.
    ell : float
        Paramètre ell de la loi.

    Returns
    -------
    ddK : ndarray
        Valeurs de K''(psi).
    """

    # MATLAB : u = u(:)
    u = np.asarray(u, dtype=float).reshape(-1)

    # MATLAB : ddK = zeros(size(u))
    ddK = np.zeros_like(u, dtype=float)

    q = 1.0 - 1.0 / ell

    # ---------------------------------------------------------
    # Zone non saturée : psi < 0
    # ---------------------------------------------------------

    I = u < 0.0

    ps = u[I]
    x = -ps

    # ---------------------------------------------------------
    # Theta = Se(psi)
    # ---------------------------------------------------------

    A = 1.0 + x**ell

    Theta = A**(-q)

    # MATLAB :
    # Theta = max(0, min(1, Theta))
    Theta = np.maximum(
        0.0,
        np.minimum(1.0, Theta)
    )

    # ---------------------------------------------------------
    # Theta' et Theta''
    # ---------------------------------------------------------

    Theta_p = (
        q
        * ell
        * x**(ell - 1.0)
        * A**(-q - 1.0)
    )

    Theta_pp = (
        -q
        * ell
        * (ell - 1.0)
        * x**(ell - 2.0)
        * A**(-q - 1.0)
        +
        q
        * ell**2
        * (q + 1.0)
        * x**(2.0 * ell - 2.0)
        * A**(-q - 2.0)
    )

    # ---------------------------------------------------------
    # K_Theta et K_ThetaTheta
    # ---------------------------------------------------------

    # Sécurité numérique identique au MATLAB
    Theta_safe = np.maximum(
        Theta,
        1.0e-14
    )

    B = Theta_safe**(1.0 / q)

    U = np.maximum(
        1.0 - B,
        1.0e-14
    )

    F = 1.0 - U**q

    Fp = (
        U**(q - 1.0)
        * Theta_safe**(1.0 / q - 1.0)
    )

    Fpp = (
        -(q - 1.0) / q
        * U**(q - 2.0)
        * Theta_safe**(1.0 / q - 2.0)
    )

    # ---------------------------------------------------------
    # K_Theta
    # ---------------------------------------------------------

    K_Theta = (
        0.5
        * Theta_safe**(-0.5)
        * F**2
        +
        2.0
        * Theta_safe**0.5
        * F
        * Fp
    )

    # ---------------------------------------------------------
    # K_ThetaTheta
    # ---------------------------------------------------------

    K_ThetaTheta = (
        -0.25
        * Theta_safe**(-1.5)
        * F**2

        + 2.0
        * Theta_safe**(-0.5)
        * F
        * Fp

        + 2.0
        * Theta_safe**0.5
        * Fp**2

        + 2.0
        * Theta_safe**0.5
        * F
        * Fpp
    )

    # ---------------------------------------------------------
    # K''(psi)
    # ---------------------------------------------------------

    ddK[I] = (
        K_ThetaTheta * Theta_p**2
        + K_Theta * Theta_pp
    )

    # MATLAB :
    # ddK(~I) = 0
    ddK[~I] = 0.0

    # Équivalent de ddK = ddK(:)
    return ddK.reshape(-1)