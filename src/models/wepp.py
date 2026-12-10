"""
Dérivée seconde de we.

Traduction Python de wepp.m.
"""

from src.models.epp import epp


def wepp(Theta, ell):
    """
    Calcule :
        wepp(Theta, ell) = epp(Theta, ell)
    """

    g = epp(Theta, ell)

    return g