"""
Dérivée seconde de ell.

Traduction fidèle de ellp2.m.
"""

import numpy as np

from src.models.kh import kh
from src.models.khp import khp
from src.models.khpp import khpp
from src.models.gz import gz
from src.models.dgz import dgz
from src.models.d2gz import d2gz


def ellp2(u, ell):
    u = np.asarray(u, dtype=float).reshape(-1)

    g = (
        khpp(u, ell) * gz(u, ell)**2
        + khp(u, ell) * (2.0 * dgz(u, ell) * gz(u, ell))
        + 2.0 * khp(u, ell) * dgz(u, ell) * gz(u, ell)
        + 2.0 * kh(u, ell) * d2gz(u, ell) * gz(u, ell)
        + 2.0 * kh(u, ell) * dgz(u, ell)**2
    )

    return g.reshape(-1)