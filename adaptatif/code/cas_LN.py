"""
Cas tests de l'article L/N (Section 6), en 3D.

  verif_richards : test 1 de Stokke et al. (équation de Richards, lois VG de
                   leur Table 2), extrudé en 3D (une maille en y, flux nul
                   en y) pour comparer à leur Figure 3a.
  test1          : milieu strictement non saturé, notre modèle.
  test2          : nappe + zone non saturée (dégénéré), notre modèle.
  test3          : recharge d'une nappe par un bassin (cas_tranchee.py,
                   lois de Braudeau, cm).
  test4          : milieu hétérogène (deux couches), dégénéré, notre modèle.

Chaque fonction renvoie un objet Cas : maillage, lois, état initial,
valeurs de Dirichlet ub(t), second membre nodal b_f(t), tau, nombre de pas,
L1 (quasi optimal) et L2 (= sup Theta').
"""
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from src.FEM.kpde3dumsh import kpde3dumsh
from solvers.linearisation import LoisValidation

from adaptatif.code.hybride import Maillage


# ======================================================================
#  Lois de Richards (van Genuchten-Mualem), dérivées analytiques
# ======================================================================
class LoisRichardsVG:
    """e = 0, g_z = 1, kappa = ell = K : g1 = g2 = 1, S = -K' dz psi."""

    def __init__(self, alpha, n, theta_r, theta_s, Ks):
        self.a, self.n, self.tr, self.ts, self.Ks = alpha, n, theta_r, theta_s, Ks
        self.m = 1 - 1 / n

    def _se(self, u):
        a, n, m = self.a, self.n, self.m
        u = np.asarray(u, float)
        neg = u < 0
        x = np.where(neg, (a * np.abs(u)) ** n, 0.0)
        se = (1 + x) ** (-m)
        # dérivées en psi (psi < 0, |psi| = -psi)
        au = np.where(neg, a * np.abs(u), 0.0)
        ds = np.where(neg, m * n * a * au ** (n - 1) * (1 + x) ** (-m - 1), 0.0)
        dds = np.where(neg, -a ** 2 * m * n * au ** (n - 2) * ((n - 1) - (n * m + 1) * x)
                       * (1 + x) ** (-m - 2), 0.0)
        return se, ds, dds

    def theta(self, u):
        return self.tr + (self.ts - self.tr) * self._se(u)[0]

    def dtheta(self, u):
        return (self.ts - self.tr) * self._se(u)[1]

    def d2theta(self, u):
        return (self.ts - self.tr) * self._se(u)[2]

    def _K(self, u):
        se, ds, dds = self._se(u)
        m = self.m
        s = np.clip(se, 1e-12, 1 - 1e-10)
        om = 1 - s ** (1 / m)
        ss, bb = 1 - om ** m, om ** (m - 1)
        K = s ** 0.5 * ss ** 2
        # dK/ds et d2K/ds2 (mêmes expressions que physical_parallele.py)
        ka = 0.5 * s ** (-0.5) * ss ** 2 + 2 * ss * bb * s ** (1 / m - 0.5)
        kat = (-0.25 * s ** (-1.5) * ss ** 2 + (2 / m) * ss * bb * s ** (1 / m - 1.5)
               + 2 * bb ** 2 * s ** (2 / m - 1.5)
               - 2 * ((m - 1) / m) * ss * om ** (m - 2) * s ** (2 / m - 1.5))
        sat = np.asarray(u) >= 0
        K = np.where(sat, 1.0, K)
        Kp = np.where(sat, 0.0, ka * ds)
        Kpp = np.where(sat, 0.0, kat * ds ** 2 + ka * dds)
        return self.Ks * K, self.Ks * Kp, self.Ks * Kpp

    def coefficients(self, u):
        K, Kp, _ = self._K(u)
        z = np.zeros_like(K)
        return dict(kg1=K, lg2=K, kdg1=z, ldg2=z, g2lp=Kp)

    def derivees(self, u):
        _, Kp, Kpp = self._K(u)
        z = np.zeros_like(Kp)
        return dict(kg1=Kp, lg2=Kp, kdg1=z, ldg2=z, g2lp=Kpp)


class LoisModele(LoisValidation):
    """Lois sans dimension de notre modèle (papier_linearisation, test 2) :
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


@dataclass
class Cas:
    nom: str
    mh: Maillage
    lois: object
    u0: np.ndarray
    ub: Callable                 # t -> valeurs sur mh.D
    bf: Callable                 # t -> vecteur nodal (f, phi_j)
    tau: float
    n_pas: int
    L1: float
    L2: float
    info: dict = field(default_factory=dict)


def _cube(nx, ny=None, nz=None, Ly=1.0):
    ny = nx if ny is None else ny
    nz = nx if nz is None else nz
    p, t, *_ = kpde3dumsh(0, 1, 0, Ly, 0, 1, nx, ny, nz)
    return p, t


def sup_dtheta(lois, a, b, n=200001):
    return float(np.max(lois.dtheta(np.linspace(a, b, n))))


# ======================================================================
#  Vérification : test 1 de Stokke et al. (Richards), extrudé en 3D
# ======================================================================
def verif_richards(n_part, tau=0.01, ny=2):
    """n_part = sqrt(2)/h dans Stokke et al. (x_part = y_part). Une maille
    d'épaisseur 1/n_part en y, flux nul sur y = 0 et y = 1/n_part."""
    lois = LoisRichardsVG(alpha=0.551, n=2.9, theta_r=0.026, theta_s=0.42, Ks=0.12)
    nx = n_part + 1
    p, t = _cube(nx, ny, nx, Ly=(ny - 1) / n_part)
    x, y, z = p.T
    dirichlet = np.isclose(z, 1.0)
    mh = Maillage(p, t, dirichlet)
    u0 = np.where(z > 0.25, -4.0, -z - 0.25)
    f = np.where(z > 0.25, 0.06 * np.cos(4 / 3 * np.pi * z) * np.sin(x), 0.0)
    return Cas("verif_richards", mh, lois, u0, lambda tt: np.full(mh.D.size, -4.0),
               lambda tt: mh.rhs(f), tau, 1, L1=0.1, L2=0.136,
               info=dict(n_part=n_part, h_stokke=np.sqrt(2) / n_part))


# ======================================================================
#  Test 1 : milieu strictement non saturé (notre modèle)
# ======================================================================
def test1(nx, tau=0.01, L1=None):
    lois = LoisModele()
    p, t = _cube(nx)
    x, y, z = p.T
    mh = Maillage(p, t, np.isclose(z, 1.0))
    u0 = np.where(z > 0.25, -4.0, -z - 0.25)
    f = np.where(z > 0.25, 0.06 * np.cos(4 / 3 * np.pi * z) * np.sin(x), 0.0)
    L2 = sup_dtheta(lois, -4.0, 0.0)
    return Cas("test1", mh, lois, u0, lambda tt: np.full(mh.D.size, -4.0),
               lambda tt: mh.rhs(f), tau, 1, L1=L1 if L1 else L2 / 2, L2=L2,
               info=dict(h=1 / (nx - 1)))


# ======================================================================
#  Test 2 : nappe + zone non saturée (dégénéré)
# ======================================================================
def test2(nx, tau=0.01, L1=None):
    lois = LoisModele()
    p, t = _cube(nx)
    x, y, z = p.T
    mh = Maillage(p, t, np.isclose(z, 1.0))
    u0 = np.where(z > 0.25, -3.0, -z + 0.25)
    f = np.where(z > 0.25, 0.006 * np.cos(4 / 3 * np.pi * (z - 1)) * np.sin(2 * np.pi * x), 0.0)
    L2 = sup_dtheta(lois, -3.0, 0.25)
    return Cas("test2", mh, lois, u0, lambda tt: np.full(mh.D.size, -3.0),
               lambda tt: mh.rhs(f), tau, 1, L1=L1 if L1 else L2 / 2, L2=L2,
               info=dict(h=1 / (nx - 1)))


# ======================================================================
#  Test 4 : milieu hétérogène, dégénéré
# ======================================================================
def test4(nx, tau=0.1, n_pas=20, K_phi=0.1, L1=None):
    lois = LoisModele()
    p, t = _cube(nx)
    x, y, z = p.T
    D1 = np.isclose(z, 1.0) & (x <= 0.5 + 1e-12)
    D2 = np.isclose(x, 1.0) & (z <= 0.5 + 1e-12)
    zc = p[t, 2].mean(axis=1)
    bas = zc <= 0.5
    fp = np.where(bas, K_phi, 1.0)
    fz = np.where(bas, K_phi, 0.5)
    mh = Maillage(p, t, D1 | D2, fp=fp, fz=fz)
    u0 = np.where(z > 0.5, 0.9, -3.0)
    ubv = u0[mh.D].copy()
    L2 = sup_dtheta(lois, -3.0, 0.9)
    return Cas("test4", mh, lois, u0, lambda tt: ubv, lambda tt: np.zeros(mh.N),
               tau, n_pas, L1=L1 if L1 else L2 / 2, L2=L2,
               info=dict(h=1 / (nx - 1), K_phi=K_phi))


# ======================================================================
#  Test 3 : recharge d'une nappe par un bassin (cas_tranchee.py), Braudeau
# ======================================================================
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


def test3(h=12.5, tau=50.0, n_pas=20, t_D=500.0, h_p=5.0, L1=None):
    """Quart de bassin sur (0,100)x(0,50)x(0,150) cm, nappe z_w = 50 drainée
    par le fossé x = 100 ; rampe du bassin de -100 à h_p en t_D ; flux nul
    ailleurs. Etat initial : équilibre discret sans infiltration."""
    from adaptatif.code.hybride import Probleme, Solveur, resoudre_pas
    LX, LY, H, A, ZW = 100.0, 50.0, 150.0, 25.0, 50.0
    lois = LoisBraudeauLN()
    nx, ny, nz = (int(round(Ld / h)) + 1 for Ld in (LX, LY, H))
    p, t, *_ = kpde3dumsh(0, LX, 0, LY, 0, H, nx, ny, nz)
    x, y, z = p.T
    e = 1e-9 * h
    bassin = (np.abs(z - H) < e) & (x <= A + e) & (y <= A + e)
    fosse = (np.abs(x - LX) < e) & (z <= ZW + e)
    mh = Maillage(p, t, bassin | fosse)
    hydro = ZW - z
    def ub(tt):
        u = hydro.copy()
        s = min(tt / t_D, 1.0) if t_D > 0 else 1.0
        u[bassin] = (ZW - H) + (h_p - (ZW - H)) * s
        return u[mh.D]
    # équilibre discret (Newton, pas infini)
    pb = Probleme(mh, lois, Solveur())
    u0 = pb.nouveau_pas(hydro, ub(0.0), None, 1e12)
    for _ in range(50):                  # Newton, arrêt sur l'incrément relatif
        u0, d = pb.pas_N(u0)
        if np.linalg.norm(d) <= 1e-12 * np.linalg.norm(u0):
            break
    else:
        raise RuntimeError("équilibre initial")
    L2 = sup_dtheta(lois, ZW - H, 0.0)
    return Cas("test3", mh, lois, u0, ub, lambda tt: np.zeros(mh.N), tau, n_pas,
               L1=L1 if L1 else L2, L2=L2,
               info=dict(h=h, t_D=t_D, h_p=h_p))
