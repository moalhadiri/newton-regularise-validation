"""
Dérivée de la gravitation de l'écoulement.

Traduction Python de dgz.m.
"""

import numpy as np

from src.models.we import we
from src.models.wep import wep


def dgz(u, ell):
    """
    Calcule la dérivée :
        g'(u) = -wep(u,ell) / (we(u,ell) + eps1)^2
    """

    u = np.asarray(u, dtype=float)

    eps1 = 1.0e-8

    g = -wep(u, ell) / (we(u, ell) + eps1)**2

    return g