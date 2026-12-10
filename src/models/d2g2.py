"""
Traduction fidèle de d2g2.m.
"""

import numpy as np

from src.models.d2g1 import d2g1
from src.models.dg1 import dg1
from src.models.g1 import g1
from src.models.gz import gz
from src.models.dgz import dgz
from src.models.d2gz import d2gz


def d2g2(u, ell):
    u = np.asarray(u, dtype=float).reshape(-1)

    g = (
        d2g1(u, ell) * gz(u, ell)
        + 2.0 * dg1(u, ell) * dgz(u, ell)
        + g1(u, ell) * d2gz(u, ell)
    )

    return np.asarray(g, dtype=float).reshape(-1)