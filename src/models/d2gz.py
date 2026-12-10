"""
Dérivée seconde de la gravitation de l'écoulement.

Traduction Python de d2gz.m.
"""

import numpy as np

from src.models.we import we
from src.models.wep import wep
from src.models.wepp import wepp


def d2gz(u, ell):
    """
    Calcule la dérivée seconde de gz.
    """

    u = np.asarray(u, dtype=float)

    eps1 = 1.0e-8

    g = -(
        we(u, ell) * wepp(u, ell)
        - 2.0 * wep(u, ell)**2
    ) / (we(u, ell) + eps1)**3

    return g