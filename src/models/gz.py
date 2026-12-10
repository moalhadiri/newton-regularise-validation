"""
Calcul de la gravitation de l'écoulement.

Traduction Python de gz.m.
"""

import numpy as np

from src.models.we import we


def gz(u, ell):
    """
    Calcule :
        g(u) = 1 / we(u, ell)
    """

    u = np.asarray(u, dtype=float)

    g = 1.0 / we(u, ell)

    return g