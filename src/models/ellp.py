"""
Traduction fidèle de ellp.m.
"""

import numpy as np

from src.models.kh import kh
from src.models.khp import khp
from src.models.gz import gz
from src.models.dgz import dgz


def ellp(u, ell):
    u = np.asarray(u, dtype=float).reshape(-1)

    g = (
        khp(u, ell) * gz(u, ell) * gz(u, ell)
        + 2.0 * kh(u, ell) * dgz(u, ell) * gz(u, ell)
    )

    return g.reshape(-1)