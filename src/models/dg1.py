"""
Traduction fidèle de dg1.m.
"""

import numpy as np

from src.models.wep import wep


def dg1(u, ell):
    # MATLAB : u = u(:)
    u = np.asarray(u, dtype=float).reshape(-1)

    # MATLAB : g = wep(u,ell)
    g = wep(u, ell)

    # MATLAB : g = g(:)
    return np.asarray(g, dtype=float).reshape(-1)