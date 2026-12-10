"""
Traduction fidèle de g2.m.
"""

import numpy as np

from src.models.g1 import g1
from src.models.gz import gz


def g2(u, ell):
    u = np.asarray(u, dtype=float).reshape(-1)

    g = g1(u, ell) * gz(u, ell)

    return np.asarray(g, dtype=float).reshape(-1)