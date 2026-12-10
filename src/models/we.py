"""
Fonction we = 1 + e.

Traduction Python de we.m.
"""

import numpy as np

from src.models.e import e


def we(Theta, ell):
    """
    Calcule :
        we(Theta, ell) = 1 + e(Theta, ell)
    """

    Theta = np.asarray(Theta, dtype=float)

    g = 1.0 + e(Theta, ell)

    return g