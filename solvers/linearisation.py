"""
Schémas de linéarisation de l'article (Section 3) : LS, MS et PS.

Écrit à partir de solveNonLinearLscheme.py (these-python), en reprenant
la même discrétisation P1 (mêmes routines d'assemblage, mêmes lois), mais
en suivant exactement les formulations (3.3)-(3.6) de l'article :

    (L psi^i, v) + tau a(psi^{i-1}; psi^i, v)
        = (L psi^{i-1}, v) - (Theta(psi^{i-1}) - Theta(psi^{n-1}), v)
          - tau (S(psi^{i-1}), v) + tau (f^n, v),

avec
    a(psi; w, v) = (kappa g1 grad_p w, grad_p v) + (ell g2 dz w, dz v),
    S(psi)       = kappa g1' |grad_p psi|^2 + ell g2' (dz psi)^2
                   - g2 ell' dz psi,
où les dérivées des coefficients sont prises par rapport à psi
(c'est-à-dire, dans les notations de l'article, Theta'(psi) (.)'(Theta)).

Choix du paramètre de stabilisation L :
    - "LS" : L constant (schéma L) ;
    - "MS" : L^i = max(Theta'(psi^{i-1}) + M tau, 2 M tau)  (schéma L modifié) ;
    - "PS" : L^i = Theta'(psi^{i-1})                          (Picard modifié, M = 0).

Différences assumées avec solveNonLinearLscheme.py (voir README) :
    1. le terme S est entièrement explicite (évalué en psi^{i-1}), comme dans
       l'article ; l'ancien code traitait les termes quadratiques par une
       matrice d'advection ;
    2. le terme horizontal de S est kappa g1' |grad_p psi|^2 ; l'ancien code
       utilisait kappa g1' |grad_p psi|^2 (d_x psi^i + d_y psi^i), qui est
       cubique en gradient ;
    3. pas de régularisation eps = 1e-8 dans S ;
    4. les valeurs de Dirichlet du pas courant sont imposées dès l'itéré
       initial psi^0_n.
"""

import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve

from src.FEM.kpde3dmass import kpde3dmass
from src.FEM.kpde3drgd import kpde3drgd
from src.FEM.kpde3drhs import kpde3drhs
from src.FEM.edp3dgrad import edp3dgrad

from src.models.kh import kh
from src.models.g1 import g1
from src.models.g2 import g2
from src.models.dg1 import dg1
from src.models.dg2 import dg2
from src.models.ell import ell as ell_fun
from src.models.ellp import ellp
from src.models.theta_vg import theta_vg
from src.models.c import c as dtheta


def moyenne_element(v, t):
    """Moyenne des valeurs nodales sur chaque tétraèdre (P0)."""
    return (v[t[:, 0]] + v[t[:, 1]] + v[t[:, 2]] + v[t[:, 3]]) / 4.0


class LoisValidation:
    """
    Lois du cas de validation (these-python/src/models), en fonction de psi.
    Toutes les dérivées sont prises par rapport à psi.
    """

    def __init__(self, ell0):
        self.ell0 = ell0

    def theta(self, u):
        return theta_vg(u, self.ell0)

    def dtheta(self, u):
        return dtheta(u, self.ell0)

    def coefficients(self, u):
        l0 = self.ell0
        return dict(kg1=kh(u, l0) * g1(u, l0),
                    lg2=ell_fun(u, l0) * g2(u, l0),
                    kdg1=kh(u, l0) * dg1(u, l0),
                    ldg2=ell_fun(u, l0) * dg2(u, l0),
                    g2lp=g2(u, l0) * ellp(u, l0))

    def derivees(self, u):
        """Dérivées en psi des coefficients (pour le jacobien de Newton)."""
        from src.models.khp import khp
        from src.models.d2g1 import d2g1
        from src.models.d2g2 import d2g2
        from src.models.ellp2 import ellp2
        l0 = self.ell0
        return dict(kg1=khp(u, l0) * g1(u, l0) + kh(u, l0) * dg1(u, l0),
                    lg2=ellp(u, l0) * g2(u, l0) + ell_fun(u, l0) * dg2(u, l0),
                    kdg1=khp(u, l0) * dg1(u, l0) + kh(u, l0) * d2g1(u, l0),
                    ldg2=ellp(u, l0) * dg2(u, l0) + ell_fun(u, l0) * d2g2(u, l0),
                    g2lp=dg2(u, l0) * ellp(u, l0) + g2(u, l0) * ellp2(u, l0))


def _lois(lois, ell0):
    return lois if lois is not None else LoisValidation(ell0)


def coefficients_diffusion(u, t, ell0, lois=None):
    """kappa g1 (horizontal) et ell g2 (vertical), moyennés par élément."""
    c = _lois(lois, ell0).coefficients(u)
    return moyenne_element(c["kg1"], t), moyenne_element(c["lg2"], t)


def terme_volumique(u, p, t, ell0, lois=None, gravite="volume"):
    """
    S(psi) par élément (P0).

    gravite = "volume" (formulation de l'article) :
        kappa g1' |grad_p psi|^2 + ell g2' (dz psi)^2 - g2 ell' dz psi ;
    gravite = "flux" (variante conservative, Section 5) : la gravité est
        écrite comme le flux g2 ell e_z, intégré par parties (voir
        flux_gravite) ; il reste
        kappa g1' |grad_p psi|^2 + ell g2' (dz psi)^2 + ell g2' dz psi.
    """
    c = _lois(lois, ell0).coefficients(u)
    dxu, dyu, dzu = edp3dgrad(p, t, u)
    a_p = moyenne_element(c["kdg1"], t)
    a_z = moyenne_element(c["ldg2"], t)
    if gravite == "flux":
        return a_p * (dxu**2 + dyu**2) + a_z * dzu * (dzu + 1.0)
    a_g = moyenne_element(c["g2lp"], t)
    return a_p * (dxu**2 + dyu**2) + a_z * dzu**2 - a_g * dzu


def flux_gravite(u, p, t, ell0, lois=None):
    """Vecteur nodal (g2 ell, dz phi_i), coefficient moyenné par élément
    (même moyenne que le terme de diffusion verticale)."""
    from src.FEM.kpde3dgphi import kpde3dgphi
    vol, *G = kpde3dgphi(p, t)[:5]
    vz = moyenne_element(_lois(lois, ell0).coefficients(u)["lg2"], t)
    loc = np.stack([vol * vz * Gk[:, 2] for Gk in G], axis=1)
    return np.bincount(t.ravel(), weights=loc.ravel(), minlength=len(p))


def parametre_L(methode, u_prev, ell0, tau, L=None, M=None, lois=None):
    """Paramètre de stabilisation (scalaire ou nodal)."""
    methode = methode.upper()
    if methode == "LS":
        if L is None:
            raise ValueError("LS : fournir L.")
        return float(L)
    d = _lois(lois, ell0).dtheta(u_prev)
    if methode == "PS":
        return d
    if methode == "MS":
        if M is None:
            raise ValueError("MS : fournir M.")
        return np.maximum(d + M * tau, 2.0 * M * tau)
    raise ValueError(f"Méthode inconnue : {methode}")


def resoudre_pas_de_temps(
    methode, p, t, ibcd, inodes, up, ubcd, f_nodal, tau, ell0,
    L=None, M=None, tol=1e-8, iter_max=500, M_masse=None, lois=None,
    condensee=True, bord=None, gravite="volume",
):
    """
    Résout le problème discret en temps (P_n) par LS, MS ou PS.

    Paramètres
    ----------
    up      : solution du pas précédent psi^{n-1} (valeurs nodales).
    ubcd    : valeurs de Dirichlet au pas courant, sur les noeuds ibcd.
    f_nodal : second membre f^n aux noeuds.

    Retour
    ------
    u, historique : solution et liste des incréments relatifs
                    ||psi^i - psi^{i-1}|| / ||psi^i|| (norme L2 via la
                    matrice de masse).
    """
    if M_masse is None:
        M_masse = kpde3dmass(p, t, 1.0)
    lois = _lois(lois, ell0)

    u = up.copy()
    u[ibcd] = ubcd                     # itéré initial avec le bord courant

    b_f = kpde3drhs(p, t, f_nodal)
    # Accumulation : même produit scalaire discret pour (L psi, v) et
    # (Theta(psi), v). Par défaut, masse condensée (lumping) pour les deux :
    #   (L psi, phi_i) ~ m_i L_i psi_i,  (Theta(psi), phi_i) ~ m_i Theta(psi_i).
    # condensee=False reproduit l'assemblage de l'ancien code (masse
    # consistante pour L, quadrature à un point par élément pour Theta).
    m_i = np.asarray(M_masse.sum(axis=1)).ravel()
    def acc(v):
        return m_i * v if condensee else kpde3drhs(p, t, v)
    b_theta_prev = acc(lois.theta(up))

    historique = []
    for _ in range(iter_max):
        u_prev = u.copy()

        Lval = parametre_L(methode, u_prev, ell0, tau, L=L, M=M, lois=lois)
        if condensee:
            ML = diags(m_i * np.broadcast_to(Lval, m_i.shape))
        else:
            ML = kpde3dmass(p, t, Lval)

        hz, vz = coefficients_diffusion(u_prev, t, ell0, lois)
        R = kpde3drgd(p, t, hz, hz, vz)

        S = terme_volumique(u_prev, p, t, ell0, lois, gravite)

        A = (ML + tau * R).tocsr()
        b = (
            ML @ u_prev
            - (acc(lois.theta(u_prev)) - b_theta_prev)
            - tau * kpde3drhs(p, t, S)
            + tau * b_f
        )
        if bord is not None:           # flux de gravité sur les bords de Neumann
            b = b - tau * bord.valeur(u_prev)
        if gravite == "flux":          # gravité sous forme de flux, explicite
            b = b - tau * flux_gravite(u_prev, p, t, ell0, lois)

        # Dirichlet : inconnues intérieures seulement
        u_bord = np.zeros_like(u)
        u_bord[ibcd] = ubcd
        b = b - A @ u_bord
        Aint = A[inodes, :][:, inodes].tocsc()
        u = u_bord.copy()
        u[inodes] = spsolve(Aint, b[inodes])

        du = u - u_prev
        inc = np.sqrt(max(du @ (M_masse @ du), 0.0)
                      / max(u @ (M_masse @ u), 1e-300))
        historique.append(float(inc))
        if not np.isfinite(inc):
            raise FloatingPointError(f"{methode} : itéré non fini.")
        if inc <= tol:
            return u, historique

    raise RuntimeError(
        f"{methode} : pas de convergence en {iter_max} itérations "
        f"(dernier incrément {historique[-1]:.3e})."
    )


def taux_observe(historique, n_premiers=10):
    """
    Taux de convergence estimé comme la moyenne géométrique des rapports
    d'incréments successifs (premières itérations), comme dans l'article.
    """
    h = np.asarray(historique[:n_premiers + 1], dtype=float)
    h = h[h > 0]
    if h.size < 3:
        return np.nan
    r = h[1:] / h[:-1]
    return float(np.exp(np.mean(np.log(r))))
