"""
Traduction fidèle de dg2.m.
"""

import numpy as np

from src.models.dg1 import dg1
from src.models.g1 import g1
from src.models.gz import gz
from src.models.dgz import dgz


def dg2(u, ell):
    u = np.asarray(u, dtype=float).reshape(-1)

    g = (
        dg1(u, ell) * gz(u, ell)
        + g1(u, ell) * dgz(u, ell)
    )

    return np.asarray(g, dtype=float).reshape(-1)