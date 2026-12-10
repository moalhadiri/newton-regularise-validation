"""
Traduction fidèle de g1.m.
"""

import numpy as np

from src.models.we import we


def g1(u, ell):
    # MATLAB : u = u(:)
    u = np.asarray(u, dtype=float).reshape(-1)

    # MATLAB : g = we(u,ell)
    g = we(u, ell)

    # MATLAB : g = g(:)
    return np.asarray(g, dtype=float).reshape(-1)