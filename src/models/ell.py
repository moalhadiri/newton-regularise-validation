"""
Traduction fidèle de ell.m.
"""

import numpy as np

from src.models.kh import kh
from src.models.gz import gz


def ell(u, ell0):
    u = np.asarray(u, dtype=float).reshape(-1)

    g = kh(u, ell0) * gz(u, ell0)**2

    return g.reshape(-1)