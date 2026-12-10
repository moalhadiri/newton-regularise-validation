"""
Méthode de Newton avec jacobien exact du problème discret (P_n).

Le résidu est exactement celui dont LS, MS et PS cherchent le point fixe
(même assemblage P1, coefficients moyennés par élément, gradients P0) :

  R_i(u) = m_i (Theta(u_i) - Theta(up_i)) / tau      (masse condensée)
         + sum_K vol_K/4 [ S_K(u) - mean_K f ]
         + sum_K vol_K [ hz_K grad_p u . grad_p phi_i + vz_K dz u dz phi_i ],

  hz_K = mean_K(kappa g1), vz_K = mean_K(ell g2),
  S_K  = mean_K(kappa g1') |grad_p u|^2 + mean_K(ell g2') (dz u)^2
         - mean_K(g2 ell') dz u.

Le jacobien J_ij = dR_i/du_j est assemblé élément par élément, sans
approximation (c'est la version discrète de (3.2) dans l'article).
Le résidu est multiplié par tau (même échelle que LS/MS/PS).
"""

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve

from src.FEM.kpde3dgphi import kpde3dgphi


def _mean(v, t):
    return (v[t[:, 0]] + v[t[:, 1]] + v[t[:, 2]] + v[t[:, 3]]) / 4.0


class OperateurNewton:
    def __init__(self, p, t, lois, bord=None, forme="mixte", gravite="volume"):
        """bord : terme de bord non linéaire optionnel (valeur(u), derivee(u)),
        par exemple le flux de gravité sur les bords de Neumann horizontaux.
        forme = "mixte" : accumulation m_i (Theta(u_i) - Theta(up_i)) (schéma
        de l'article) ; forme = "charge" : m_i Theta'(u_i) (u_i - up_i), la
        forme en charge, non conservative (étude de la Section 5)."""
        self.p, self.t, self.lois = p, t, lois
        self.bord, self.forme, self.gravite = bord, forme, gravite
        # gravite = "volume" : -g2 ell' dz psi dans S (article) ;
        # gravite = "flux"   : flux vertical ell g2 (dz psi + 1), et
        #                      ell g2' dz psi dans S (variante conservative).
        vol, g1, g2, g3, g4, _ = kpde3dgphi(p, t)
        self.vol = vol
        self.m = np.bincount(t.ravel(), weights=np.repeat(vol / 4.0, 4),
                             minlength=len(p))           # masse condensée
        self.G = np.stack([g1, g2, g3, g4], axis=1)        # (nt, 4, 3)
        self.n = len(p)

    def _champs(self, u):
        G = self.G
        grad = np.einsum("ej,ejk->ek", u[self.t], G)       # (nt, 3)
        return grad

    def residu(self, u, up, tau, f):
        t, vol, G, lo = self.t, self.vol, self.G, self.lois
        c = lo.coefficients(u)
        grad = self._champs(u)
        gp2 = grad[:, 0]**2 + grad[:, 1]**2
        gz = grad[:, 2]
        hz, vz = _mean(c["kg1"], t), _mean(c["lg2"], t)
        if self.gravite == "flux":
            S = _mean(c["kdg1"], t) * gp2 + _mean(c["ldg2"], t) * gz * (gz + 1.0)
            gzf = gz + 1.0
        else:
            S = _mean(c["kdg1"], t) * gp2 + _mean(c["ldg2"], t) * gz**2 \
                - _mean(c["g2lp"], t) * gz
            gzf = gz
        src = tau * (S - _mean(f, t))
        gflux = np.c_[grad[:, 0], grad[:, 1], gzf]
        flux = np.einsum("ek,ejk->ej", gflux * np.c_[hz, hz, vz], G)  # (nt,4)
        loc = (vol / 4.0)[:, None] * src[:, None] + tau * vol[:, None] * flux
        R = np.bincount(t.ravel(), weights=loc.ravel(), minlength=self.n)
        if self.bord is not None:
            R = R + tau * self.bord.valeur(u)
        if self.forme == "charge":
            return R + self.m * lo.dtheta(u) * (u - up)
        return R + self.m * (lo.theta(u) - lo.theta(up))

    def jacobien(self, u, up, tau):
        t, vol, G, lo = self.t, self.vol, self.G, self.lois
        c = lo.coefficients(u)
        d = lo.derivees(u)                    # dérivées en psi des coefficients
        grad = self._champs(u)
        gp2 = grad[:, 0]**2 + grad[:, 1]**2
        gz = grad[:, 2]
        hz, vz = _mean(c["kg1"], t), _mean(c["lg2"], t)
        ap, az, ag = _mean(c["kdg1"], t), _mean(c["ldg2"], t), _mean(c["g2lp"], t)
        # dérivées nodales (indexées par le sommet local j)
        dhz = d["kg1"][t] / 4.0
        dvz = d["lg2"][t] / 4.0
        if self.gravite == "flux":
            dS_coef = (d["kdg1"][t] * gp2[:, None]
                       + d["ldg2"][t] * (gz * (gz + 1.0))[:, None]) / 4.0
            cz = az * (2 * gz + 1.0)
            gzf = gz + 1.0
        else:
            dS_coef = (d["kdg1"][t] * gp2[:, None] + d["ldg2"][t] * gz[:, None]**2
                       - d["g2lp"][t] * gz[:, None]) / 4.0            # (nt,4)
            cz = 2 * az * gz - ag
            gzf = gz
        # dS/du_j via le gradient : 2 ap grad_p u . grad_p phi_j + cz dz phi_j
        dS_grad = (2 * ap[:, None] * (grad[:, None, 0] * G[:, :, 0] + grad[:, None, 1] * G[:, :, 1])
                   + cz[:, None] * G[:, :, 2])                        # (nt,4)
        # partie source : (vol/4) [dth_j + tau (dS_coef_j + dS_grad_j)], identique pour tout i
        src_j = tau * (dS_coef + dS_grad)
        Jloc = (vol / 4.0)[:, None, None] * np.broadcast_to(src_j[:, None, :], (len(t), 4, 4))
        # partie flux : tau vol [ hz grad_p phi_j.grad_p phi_i + vz dz phi_j dz phi_i
        #                        + dhz_j grad_p u . grad_p phi_i + dvz_j dz u dz phi_i ]
        Gp = G[:, :, :2]
        K = (hz[:, None, None] * np.einsum("eik,ejk->eij", Gp, Gp)
             + vz[:, None, None] * G[:, :, None, 2] * G[:, None, :, 2])
        fu_p = np.einsum("ek,eik->ei", grad[:, :2], Gp)               # grad_p u . grad_p phi_i
        fu_z = gzf[:, None] * G[:, :, 2]                              # (dz u [+1]) dz phi_i
        K += fu_p[:, :, None] * dhz[:, None, :] + fu_z[:, :, None] * dvz[:, None, :]
        Jloc = Jloc + tau * vol[:, None, None] * K
        rows = np.broadcast_to(t[:, :, None], Jloc.shape).ravel()
        cols = np.broadcast_to(t[:, None, :], Jloc.shape).ravel()
        J = coo_matrix((Jloc.ravel(), (rows, cols)), shape=(self.n, self.n)).tocsr()
        if self.bord is not None:
            J = J + diags(tau * self.bord.derivee(u))
        if self.forme == "charge":
            return J + diags(self.m * (lo.d2theta(u) * (u - up) + lo.dtheta(u)))
        return J + diags(self.m * lo.dtheta(u))


def pas_newton_exact(op, up, tau, f, ibcd, inodes, ubcd, masse,
                     lam=1.0, tol=1e-8, iter_max=100):
    u = up.copy()
    u[ibcd] = ubcd
    hist = []
    for _ in range(iter_max):
        R = op.residu(u, up, tau, f)
        J = op.jacobien(u, up, tau)
        w = np.zeros_like(u)
        w[inodes] = spsolve(J[inodes, :][:, inodes].tocsc(), -R[inodes])
        u = u + lam * w
        inc = np.sqrt(max(w @ (masse @ w), 0.0) / max(u @ (masse @ u), 1e-300))
        hist.append(float(inc))
        if not np.all(np.isfinite(u)) or not np.isfinite(inc):
            raise FloatingPointError("NS : itéré non fini.")
        if inc <= tol:
            return u, hist
    raise RuntimeError(f"NS : pas de convergence en {iter_max} itérations "
                       f"(dernier incrément {hist[-1]:.3e}).")
