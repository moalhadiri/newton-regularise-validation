"""
Dérivée de we.

Traduction Python de wep.m.
"""

from src.models.ep import ep


def wep(Theta, ell):
    """
    Calcule :
        wep(Theta, ell) = ep(Theta, ell)
    """

    g = ep(Theta, ell)

    return g