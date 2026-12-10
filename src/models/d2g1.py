"""
Traduction fidèle de d2g1.m.
"""

import numpy as np

from src.models.wepp import wepp


def d2g1(u, ell):
    u = np.asarray(u, dtype=float).reshape(-1)

    g = wepp(u, ell)

    return np.asarray(g, dtype=float).reshape(-1)