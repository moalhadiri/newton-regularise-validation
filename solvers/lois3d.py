"""Laws of the three-dimensional deformable model used in the article.

LoisModele      : dimensionless laws, Theta = 1/(1+|psi|^3), Mualem m = 2/3,
                  e = exp(Se) - Se, g = 1 + e, g_z = 1/g.
LoisBraudeauLN  : clay (van Genuchten-Mualem and continuous Braudeau curve,
                  src/physique/physical_parallele.py).
In both, Theta' = 0 in the saturated zone.
"""
import numpy as np

from solvers.linearisation import LoisValidation


class LoisModele(LoisValidation):
    """Lois sans dimension de notre modèle  :
    Theta = 1/(1+|psi|^3), Mualem q = 2/3, e = exp(Se) - Se, g1 = 1 + e,
    g_z = 1/g1, kappa = K, ell = K g_z^2 (g2 = 1).

    Seule différence avec LoisValidation : Theta' = 0 en zone saturée
    (LoisValidation renvoie 1e-8, régularisation de l'ancien code)."""

    def __init__(self):
        super().__init__(3.0)

    def dtheta(self, u):
        d = super().dtheta(u)
        return np.where(np.asarray(u) >= 0, 0.0, d)

    def d2theta(self, u):
        """dérivée de Theta' = l s^(l-1)/(1+s^l)^2, s = -psi (psi < 0)."""
        u = np.asarray(u, float); l = self.ell0
        sv = np.maximum(-u, 0.0)
        num = l * (l - 1) * sv ** (l - 2) * (1 + sv ** l) - 2 * l ** 2 * sv ** (2 * l - 2)
        return np.where(u < 0, -num / (1 + sv ** l) ** 3, 0.0)



class LoisBraudeauLN:
    """cas_sphere.LoisBraudeau, avec Theta' = 0 en zone saturée (au lieu du
    plancher 1e-8 de physical_parallele.py), pour que le poids de Newton
    soit nul là où Theta est constant."""

    def __init__(self):
        from cas_sphere import LoisBraudeau
        self._l = LoisBraudeau()

    def theta(self, u):
        return self._l.theta(u)

    def dtheta(self, u):
        return np.where(np.asarray(u) >= 0, 0.0, self._l.dtheta(u))

    def d2theta(self, u):
        return np.where(np.asarray(u) >= 0, 0.0, self._l.d2theta(u))

    def coefficients(self, u):
        return self._l.coefficients(u)

    def derivees(self, u):
        return self._l.derivees(u)
