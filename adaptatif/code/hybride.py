"""
Stratégie adaptative schéma L / Newton pilotée par estimateurs a posteriori
(Stokke, Mitra, Storvik, Both, Radu, CAMWA 2023), pour le modèle en milieu
déformable, en 3D, P1, matrices assemblées comme les codes MATLAB
(kpde3dmass, kpde3drgd, kpde3drhs), terme en temps et jacobien comme le
code de Stokke et al. (RichardsEquation-1.0.1) : <Theta(psi_h), phi_i> et
<Theta'(psi_h) phi_j, phi_i> par quadrature de Gauss (ordre 2), schéma L
avec L M ; GMRES + ILU.

Référence théorique : adaptatif/article/article_LN.tex
  - problème discret (2.x)          : Probleme.residu
  - jacobien exact (3.1)-(3.2)      : Probleme.jacobien
  - schémas (3.3)-(3.4)             : Probleme.pas_L, Probleme.pas_N
  - normes d'énergie (3.5)          : Probleme.norme
  - représentation du résidu (L4.1) : Probleme.residu_represente
  - constante C_N (D4.3)            : Probleme.CN
  - flux équilibré discret (D4.5)   : dans Probleme.estimateur
  - estimateur eta_{X->Y} (T4.6)    : Probleme.estimateur
  - Algorithme 1 (L/N)              : resoudre_pas(..., methode="LN")
  - Algorithme 2 (L adaptatif)      : resoudre_pas(..., methode="Ladapt")

Tout est vectorisé (aucune boucle Python sur les éléments). Les matrices
élémentaires 4x4 sont assemblées avec un motif creux précalculé, comme dans
tests_knabner/cadre.py. Le jacobien est celui de solvers/newton_exact.py,
étendu aux facteurs d'hétérogénéité par élément et au terme de bord.

Lois : objet avec theta(u), dtheta(u), coefficients(u), derivees(u)
(mêmes conventions que solvers/linearisation.LoisValidation et
cas_sphere.LoisBraudeau : dérivées en psi ; clés kg1, lg2, kdg1, ldg2, g2lp).
"""
import time as chrono

import numpy as np
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import splu, cg, LinearOperator, bicgstab, spsolve

from src.FEM.kpde3dgphi import kpde3dgphi
from src.FEM.kpde3dmass import kpde3dmass
from src.FEM.kpde3drhs import kpde3drhs


def _q(f, xq):
    """évalue une loi nodale f aux points de quadrature xq (nt, 4)."""
    return np.asarray(f(xq.ravel()), float).reshape(xq.shape)


# ======================================================================
#  Maillage
# ======================================================================
class Maillage:
    """Maillage tétraédrique, motif creux, faces horizontales de Neumann.

    dirichlet : masque booléen nodal (Gamma_D).
    fp, fz    : facteurs par élément sur les coefficients horizontaux
                (kappa) et verticaux (ell) ; 1 par défaut.
    """

    def __init__(self, p, t, dirichlet, fp=None, fz=None, z_bords=None):
        self.p, self.t = np.asarray(p, float), np.asarray(t, np.int64)
        self.N, self.nt = len(p), len(t)
        vol, g1, g2, g3, g4, _ = kpde3dgphi(self.p, self.t)
        self.vol = np.abs(vol)
        self.G = np.stack([g1, g2, g3, g4], axis=1)            # (nt,4,3)
        # masse consistante P1 (kpde3dmass) et matrice locale V/20 (1 + delta)
        self.M = kpde3dmass(self.p, self.t, 1.0)
        self.Mloc = (self.vol / 20.0)[:, None, None] * (np.ones((4, 4)) + np.eye(4))
        # quadrature de Gauss d'ordre 2 sur le tétraèdre (4 points, poids |K|/4),
        # comme gauss_quadrature_points(2) de Stokke et al. en 2D
        a, b = 0.5854101966249685, 0.1381966011250105
        self.lam = np.full((4, 4), b) + (a - b) * np.eye(4)   # (point q, sommet i)
        self.wq = self.vol / 4.0
        self.dirichlet = np.asarray(dirichlet, bool)
        self.I = np.flatnonzero(~self.dirichlet)
        self.D = np.flatnonzero(self.dirichlet)
        self.fp = np.ones(self.nt) if fp is None else np.asarray(fp, float)
        self.fz = np.ones(self.nt) if fz is None else np.asarray(fz, float)
        # motif creux (ligne = noeud test a, colonne = noeud inconnu b)
        Ir = np.repeat(self.t, 4, axis=1).ravel()
        Jc = np.tile(self.t, (1, 4)).ravel()
        cle, self._inv = np.unique(Ir * self.N + Jc, return_inverse=True)
        lig, col = cle // self.N, cle % self.N
        self._indptr = np.searchsorted(lig, np.arange(self.N + 1))
        self._indices = col
        self._nnz = len(col)
        G = self.G
        self._Kp = self.vol[:, None, None] * np.einsum("eak,ebk->eab", G[..., :2], G[..., :2])
        self._Kz = self.vol[:, None, None] * G[:, :, None, 2] * G[:, None, :, 2]
        self._faces_neumann(z_bords)

    # -------------------------------------------------------------- bord
    def _faces_neumann(self, z_bords):
        """Faces de bord horizontales (z = zmin ou zmax) hors Dirichlet :
        poids w_j = sum_F n_z |F|/3 fz_K(F), et (élément, sommet local)
        pour la contribution au jacobien local (C_N)."""
        p, t = self.p, self.t
        z = p[:, 2]
        if z_bords is None:
            z_bords = [(z.min(), -1.0), (z.max(), 1.0)]
        el, loc, poids = [], [], []
        for z0, nz in z_bords:
            sur = np.isclose(z[t], z0)
            for k in range(4):
                autres = [j for j in range(4) if j != k]
                ok = sur[:, autres].all(axis=1) & ~sur[:, k]
                e = np.flatnonzero(ok)
                if e.size == 0:
                    continue
                F = t[e][:, autres]
                # face de Dirichlet si ses trois sommets le sont
                neu = ~self.dirichlet[F].all(axis=1)
                e, F = e[neu], F[neu]
                a, b, c = p[F[:, 0]], p[F[:, 1]], p[F[:, 2]]
                aire = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
                for jj, kk in enumerate(autres):
                    el.append(e); loc.append(np.full(e.size, kk))
                    poids.append(nz * aire / 3.0 * self.fz[e])
        if el:
            self.fe = np.concatenate(el)          # élément
            self.fl = np.concatenate(loc)         # sommet local
            self.fw = np.concatenate(poids)       # n_z |F|/3 fz
            self.fn = self.t[self.fe, self.fl]    # noeud global
        else:
            self.fe = self.fl = self.fn = np.zeros(0, np.int64)
            self.fw = np.zeros(0)
        self.w = np.bincount(self.fn, self.fw, minlength=self.N)

    # -------------------------------------------------------- utilitaires
    def assembler(self, loc):
        """loc : (nt,4,4) -> matrice creuse N x N."""
        data = np.bincount(self._inv, loc.reshape(-1), minlength=self._nnz)
        return csr_matrix((data, self._indices, self._indptr), shape=(self.N, self.N))

    def rigidite(self, Dp, Dz):
        return self.assembler(Dp[:, None, None] * self._Kp + Dz[:, None, None] * self._Kz)

    def masse(self, omega):
        """kpde3dmass(p, t, omega) : masse consistante, omega nodal ou scalaire."""
        return kpde3dmass(self.p, self.t, omega)

    def aux_points(self, u):
        """valeurs de u aux points de quadrature, (nt, 4)."""
        return u[self.t] @ self.lam.T

    def vect_quad(self, fq):
        """<f, phi_i> avec f donné aux points de quadrature (nt, 4)."""
        loc = self.wq[:, None] * (fq @ self.lam)                 # (nt, 4 sommets)
        return np.bincount(self.t.ravel(), loc.ravel(), minlength=self.N)

    def masse_quad_loc(self, fq):
        """matrices locales <f phi_j, phi_i> (nt,4,4), f aux points de quadrature."""
        return np.einsum("e,eq,qa,qb->eab", self.wq, fq, self.lam, self.lam)

    def rhs(self, f):
        """kpde3drhs(p, t, f)."""
        return kpde3drhs(self.p, self.t, f)

    def moy(self, v):
        return v[self.t].mean(axis=1)

    def moy_poids(self, phi, w):
        """moyenne_K de phi(psi_j) w_j"""
        return (phi[self.t] * w[self.t]).mean(axis=1)

    def grad(self, u):
        return np.einsum("ejd,ej->ed", self.G, u[self.t])

    def nodal_P0(self, s):
        """sum_K |K|/4 s_K  (contribution de |K| s_K moy_K(v))"""
        return np.bincount(self.t.ravel(), np.repeat(self.vol * s / 4, 4), minlength=self.N)

    def nodal_flux(self, F):
        """sum_K |K| F_K . grad phi_j"""
        loc = self.vol[:, None] * np.einsum("ed,ejd->ej", F, self.G)
        return np.bincount(self.t.ravel(), loc.ravel(), minlength=self.N)


# ======================================================================
#  Solveurs linéaires
# ======================================================================
class Solveur:
    """GMRES préconditionné par ILU (comme solveNonLinearStep.m), tolérance
    relative 1e-12 ; repli sur une LU creuse en cas d'échec."""

    def __init__(self, rtol=1e-12, restart=200, maxiter=20, drop_tol=1e-4):
        self.rtol, self.restart, self.maxiter, self.drop_tol = rtol, restart, maxiter, drop_tol
        self.n_solve, self.t_solve, self.n_repli_lu, self.it_gmres = 0, 0.0, 0, 0

    def __call__(self, A, b, sdp=None, x0=None):
        from scipy.sparse.linalg import spilu, gmres
        t0 = chrono.perf_counter()
        A = A.tocsc()
        x = None
        try:
            il = spilu(A, drop_tol=self.drop_tol, fill_factor=10)
            P = LinearOperator(A.shape, matvec=il.solve)
            compte = [0]
            x, info = gmres(A, b, x0=x0, M=P, rtol=self.rtol, atol=0.0,
                            restart=self.restart, maxiter=self.maxiter,
                            callback=lambda r: compte.__setitem__(0, compte[0] + 1),
                            callback_type="pr_norm")
            self.it_gmres += compte[0]
            if info != 0 or not np.all(np.isfinite(x)):
                x = None
        except RuntimeError:
            x = None
        if x is None:
            self.n_repli_lu += 1
            x = splu(A).solve(b)
        self.n_solve += 1
        self.t_solve += chrono.perf_counter() - t0
        return x


# ======================================================================
#  Problème au pas de temps n
# ======================================================================
class Probleme:
    def __init__(self, mh, lois, solveur=None):
        self.mh, self.lois = mh, lois
        self.solve = solveur or Solveur()
        self.tau = None

    def nouveau_pas(self, up, ubcd, b_f, tau):
        """up : psi^{n-1} ; ubcd : valeurs de Dirichlet du pas n (sur mh.D) ;
        b_f : vecteur nodal (f^n, phi_j) ; tau : pas de temps."""
        self.up, self.tau = up.copy(), tau
        self.th_prev = self.lois.theta(up)     # (pour les diagnostics)
        self.b_f = np.zeros(self.mh.N) if b_f is None else b_f
        u0 = up.copy()
        u0[self.mh.D] = ubcd
        self._cache = {}
        return u0

    # ------------------------------------------------------------ état
    def etat(self, u):
        """Coefficients par élément en u (mis en cache)."""
        k = id(u), u.ctypes.data, float(u.sum())
        if k in self._cache:
            return self._cache[k]
        mh, lo = self.mh, self.lois
        c = lo.coefficients(u)
        g = mh.grad(u)
        gp2 = g[:, 0] ** 2 + g[:, 1] ** 2
        s = dict(c=c, g=g, gp2=gp2,
                 Dp=mh.fp * mh.moy(c["kg1"]), Dz=mh.fz * mh.moy(c["lg2"]),
                 ap=mh.fp * mh.moy(c["kdg1"]), az=mh.fz * mh.moy(c["ldg2"]),
                 ag=mh.fz * mh.moy(c["g2lp"]))
        s["S"] = s["ap"] * gp2 + s["az"] * g[:, 2] ** 2 - s["ag"] * g[:, 2]
        if len(self._cache) > 6:
            self._cache.clear()
        self._cache[k] = s
        return s

    def derivees(self, u):
        s = self.etat(u)
        if "d" not in s:
            s["d"] = self.lois.derivees(u)
        return s["d"]

    # ------------------------------------------------------------ résidu
    # ------------------------------------------------------------ temps
    def W_N(self, u):
        """<Theta'(u) phi_j, phi_i> par quadrature (J_sat de Stokke et al.)."""
        mh = self.mh
        return mh.assembler(mh.masse_quad_loc(_q(self.lois.dtheta, mh.aux_points(u))))

    def W_L(self, Lnod):
        """L M = kpde3dmass(L) (mass_matrix de Stokke et al.)."""
        return self.mh.masse(np.broadcast_to(Lnod, (self.mh.N,)).astype(float))

    def _W(self, omega):
        from scipy.sparse import issparse
        return omega if issparse(omega) else self.W_L(omega)

    def residu(self, u):
        """Vecteur R(u)_j = R(u; phi_j), tous les noeuds. Terme en temps :
        <Theta(u_h) - Theta(u_h^{n-1}), phi_j> par quadrature (Stokke et al.)."""
        mh, s = self.mh, self.etat(u)
        flux = s["g"] * np.c_[s["Dp"], s["Dp"], s["Dz"]]
        thq = _q(self.lois.theta, mh.aux_points(u)) - _q(self.lois.theta, mh.aux_points(self.up))
        return (mh.vect_quad(thq)
                + self.tau * (mh.nodal_flux(flux) + mh.nodal_P0(s["S"])
                              + mh.w * s["c"]["lg2"])
                - self.tau * self.b_f)

    def rigidite(self, u):
        s = self.etat(u)
        if "A" not in s:
            s["A"] = self.mh.rigidite(s["Dp"], s["Dz"])
        return s["A"]

    # ------------------------------------------------------------ jacobien
    def _Bloc(self, u):
        """Matrices locales (nt,4,4) de tau*b_h(u;.,.) hors bord (convection
        des coefficients + dérivée de S). Ligne a = test, colonne b = inconnue."""
        s = self.etat(u)
        if "Bloc" not in s:
            s["Bloc"] = self._Bloc_calc(u)
        return s["Bloc"]

    def _Bloc_calc(self, u):
        mh, s, tau = self.mh, self.etat(u), self.tau
        d = self.derivees(u)
        t, G, vol, g = mh.t, mh.G, mh.vol, s["g"]
        gz = g[:, 2]
        # dérivée de S à gradient fixé, par sommet b
        dS_coef = (mh.fp[:, None] * d["kdg1"][t] * s["gp2"][:, None]
                   + mh.fz[:, None] * (d["ldg2"][t] * gz[:, None] ** 2
                                       - d["g2lp"][t] * gz[:, None])) / 4.0
        beta = np.c_[2 * s["ap"] * g[:, 0], 2 * s["ap"] * g[:, 1],
                     2 * s["az"] * gz - s["ag"]]
        dS_grad = np.einsum("ed,ebd->eb", beta, G)
        Bl = (vol / 4.0)[:, None, None] * np.broadcast_to(
            (dS_coef + dS_grad)[:, None, :], (mh.nt, 4, 4))
        # dérivée des coefficients de diffusion
        dhz = mh.fp[:, None] * d["kg1"][t] / 4.0
        dvz = mh.fz[:, None] * d["lg2"][t] / 4.0
        fu_p = np.einsum("ek,eak->ea", g[:, :2], G[:, :, :2])     # grad_p u . grad_p phi_a
        fu_z = gz[:, None] * G[:, :, 2]
        Bl = Bl + vol[:, None, None] * (fu_p[:, :, None] * dhz[:, None, :]
                                         + fu_z[:, :, None] * dvz[:, None, :])
        return tau * Bl

    def jacobien(self, u):
        s = self.etat(u)
        if "J" not in s:
            s["J"] = self._jacobien(u)
        return s["J"]

    def _jacobien(self, u):
        mh, s = self.mh, self.etat(u)
        d = self.derivees(u)
        loc = (s["Dp"][:, None, None] * mh._Kp + s["Dz"][:, None, None] * mh._Kz) * self.tau
        J = mh.assembler(loc + self._Bloc(u))
        # partie temps : J_sat = <Theta'(u_h) phi_j, phi_i> (Stokke et al.)
        return J + self.W_N(u) + diags(self.tau * mh.w * d["lg2"])

    # ------------------------------------------------------------ normes
    def norme(self, xi, omega, psi):
        """||| xi |||_{omega, psi}"""
        A = self.rigidite(psi)
        Mw = self._W(omega)
        v = float(xi @ (Mw @ xi) + self.tau * xi @ (A @ xi))
        return np.sqrt(max(v, 0.0))

    # ------------------------------------------------------------ pas
    def pas_L(self, u, Lnod):
        """Itération de type L (poids nodal Lnod) depuis u."""
        I = self.mh.I
        R = self.residu(u)
        A = (self.W_L(Lnod) + self.tau * self.rigidite(u)).tocsr()[I][:, I]
        dlt = np.zeros_like(u)
        dlt[I] = self.solve(A, -R[I], sdp=True)
        return u + dlt, dlt

    def pas_N(self, u):
        I = self.mh.I
        R = self.residu(u)
        J = self.jacobien(u).tocsr()[I][:, I]
        dlt = np.zeros_like(u)
        dlt[I] = self.solve(J, -R[I], sdp=False)
        return u + dlt, dlt

    # ------------------------------------------------------------ Lemme 4.1
    def residu_represente(self, X, u_prev, u, dlt, omega_X):
        """(r, F) du Lemme 4.1 : R(u; v) = sum_j r_j v_j + tau sum_K |K| F_K.grad v."""
        mh, lo, tau = self.mh, self.lois, self.tau
        s0, s1 = self.etat(u_prev), self.etat(u)
        chi = 1.0 if X == "N" else 0.0
        dS = s1["S"] - s0["S"]
        dB = s1["c"]["lg2"] - s0["c"]["lg2"]
        D1 = np.c_[s1["Dp"], s1["Dp"], s1["Dz"]]
        D0 = np.c_[s0["Dp"], s0["Dp"], s0["Dz"]]
        F = (D1 - D0) * s1["g"]
        if chi:
            d = self.derivees(u_prev)
            t, g0 = mh.t, s0["g"]
            gd = mh.grad(dlt)
            dS = dS - (mh.fp * mh.moy_poids(d["kdg1"], dlt) * s0["gp2"]
                       + mh.fz * (mh.moy_poids(d["ldg2"], dlt) * g0[:, 2] ** 2
                                  - mh.moy_poids(d["g2lp"], dlt) * g0[:, 2])
                       + 2 * s0["ap"] * (g0[:, 0] * gd[:, 0] + g0[:, 1] * gd[:, 1])
                       + (2 * s0["az"] * g0[:, 2] - s0["ag"]) * gd[:, 2])
            dDp = mh.fp * mh.moy_poids(d["kg1"], dlt)
            dDz = mh.fz * mh.moy_poids(d["lg2"], dlt)
            F = F - np.c_[dDp, dDp, dDz] * g0
            dB = dB - d["lg2"] * dlt
        # partie temps : <Theta(u) - Theta(u_prev), phi> - W_X dlt
        # (W_X = J_sat(u_prev) pour Newton, L M pour le schéma L)
        lin = self._W(omega_X) @ dlt
        thq = _q(lo.theta, mh.aux_points(u)) - _q(lo.theta, mh.aux_points(u_prev))
        r = (mh.vect_quad(thq) - lin
             + tau * mh.nodal_P0(dS) + tau * mh.w * dB)
        return r, F

    # ------------------------------------------------------------ C_N
    def _BE_local(self, u):
        """Matrices locales B_K^s (partie symétrique de tau b_h, bord compris)
        et E_K (norme d'énergie de Newton), (nt,4,4)."""
        mh, s, tau = self.mh, self.etat(u), self.tau
        th = self.lois.dtheta(u)
        Bl = self._Bloc(u).copy()
        if mh.fe.size:
            d = self.derivees(u)
            np.add.at(Bl, (mh.fe, mh.fl, mh.fl), tau * mh.fw * d["lg2"][mh.fn])
        Bs = 0.5 * (Bl + np.swapaxes(Bl, 1, 2))
        E = tau * (s["Dp"][:, None, None] * mh._Kp + s["Dz"][:, None, None] * mh._Kz)
        # partie temps : J_sat local, identique dans le jacobien et la norme
        E = E + mh.masse_quad_loc(_q(self.lois.dtheta, mh.aux_points(u)))
        return Bs, E

    def CN_local(self, u, detail=False):
        """Majorant local : C_N^loc = max_K 2 max(0, -lambda_min(B_K^s, E_K))."""
        mh = self.mh
        Bs, E = self._BE_local(u)
        actif = np.abs(Bs).reshape(mh.nt, -1).max(axis=1) > 0
        CK = np.zeros(mh.nt)
        if actif.any():
            Ea, Ba = E[actif], Bs[actif]
            sc = np.trace(Ea, axis1=1, axis2=2)[:, None, None]
            Ea = Ea + 1e-14 * sc * np.eye(4)
            Li = np.linalg.inv(np.linalg.cholesky(Ea))
            lam = np.linalg.eigvalsh(Li @ Ba @ np.swapaxes(Li, 1, 2))
            CK[actif] = 2 * np.maximum(0.0, -lam[:, 0])
        return (float(CK.max()), CK) if detail else float(CK.max())

    def CN_global(self, u, tol=1e-3, maxiter=200):
        """C_N(u) = 2 max(0, -lambda_min(B^s, E)) sur V_h^0 (Définition 4.3) :
        B^s = partie symétrique de J(u) - E, E = matrice de ||| . |||_{N,u}.
        LOBPCG préconditionné par la diagonale, démarrage à chaud."""
        import warnings
        from scipy.sparse.linalg import lobpcg
        mh, I = self.mh, self.mh.I
        J = self.jacobien(u).tocsr()[I][:, I]
        E = (self.W_N(u) + self.tau * self.rigidite(u)).tocsr()[I][:, I]
        B = J - E
        Bs = (0.5 * (B + B.T)).tocsr()
        sc = E.diagonal().mean()
        E, Bs = E / sc, Bs / sc
        X = getattr(self, "_vec_CN", None)
        if X is None or X.shape[0] != I.size:
            X = np.random.default_rng(0).standard_normal((I.size, 1))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            lam, vec = lobpcg(Bs, X, B=E, M=diags(1.0 / E.diagonal()),
                              largest=False, tol=tol, maxiter=maxiter)
        self._vec_CN = vec
        return float(2 * max(0.0, -lam[0]))

    # ------------------------------------------------------------ Théorème 4.6
    def estimateur(self, X, Y, u_prev, u, dlt, omega_X, omega_Y, CN=None,
                   flux_equilibre=False, eps=0.0):
        """eta^i_{X->Y} et ses parties. omega_Y : poids nodal du schéma
        suivant (L^{i+1} ou Theta'(u))."""
        mh, tau = self.mh, self.tau
        r, F = self.residu_represente(X, u_prev, u, dlt, omega_X)
        I = mh.I
        Wy = self._W(omega_Y).tocsr()
        deg = np.zeros(mh.N, bool)
        deg[I] = Wy.diagonal()[I] <= eps
        nd = np.zeros(mh.N, bool)
        nd[I] = ~deg[I]
        # norme duale exacte : r^T (kpde3dmass(omega_Y))^{-1} r sur les noeuds actifs
        Mw = Wy[nd][:, nd]
        rn = r[nd]
        try:
            pot2 = float(rn @ self.solve(Mw, rn, sdp=True)) if rn.size else 0.0
        except RuntimeError:
            # matrice de masse pondérée singulière (poids nul à certains
            # points de quadrature, cas du Picard modifié) : pseudo-inverse
            from scipy.sparse.linalg import minres
            z, _ = minres(Mw, rn, rtol=1e-12, maxiter=5000)
            pot2 = float(rn @ z)
            self.n_pinv = getattr(self, "n_pinv", 0) + 1
        sig = np.zeros_like(F)
        if flux_equilibre and deg.any():
            A = self.rigidite(u).tocsr()[I][:, I]
            rhs = np.where(deg, r, 0.0)[I]
            g = np.zeros(mh.N)
            g[I] = self.solve(tau * A, rhs, sdp=True)
            s1 = self.etat(u)
            sig = np.c_[s1["Dp"], s1["Dp"], s1["Dz"]] * mh.grad(g)
        s1 = self.etat(u)
        Dd = np.c_[s1["Dp"], s1["Dp"], s1["Dz"]]
        flux2 = float(np.sum(mh.vol[:, None] * (F + sig) ** 2 / Dd))
        eta0 = float(np.sqrt(pot2 + tau * flux2))
        if Y == "N" and CN is not None:
            cY = 2.0 / (2.0 - CN) if CN < 2 else np.inf
        else:
            cY = 1.0
        return dict(eta=cY * eta0, eta0=eta0, pot=np.sqrt(pot2), flux=np.sqrt(flux2),
                    CN=CN, n_deg=int(deg.sum()))


# ======================================================================
#  Résolution d'un pas de temps
# ======================================================================
def poids_L(methode, prob, u, L, M):
    if methode in ("L", "LN", "Ladapt"):
        return np.full(prob.mh.N, L)
    if methode in ("MS", "MSN"):
        th = prob.lois.dtheta(u)
        return np.maximum(th + M * prob.tau, 2 * M * prob.tau)
    if methode in ("P", "PN"):
        # Picard modifié (Celia et al. 1990) : poids Theta'(psi^{i-1}),
        # nul aux noeuds saturés ; la matrice W + tau A reste définie
        # positive grâce au bord de Dirichlet.
        return np.asarray(prob.lois.dtheta(u), float).copy()
    raise ValueError(methode)


def decider(prob, u, eta0, seuil, tC, sens):
    """Décision de basculement en cascade (Section 5 de l'article).
    eta0 = estimateur sans le facteur 2/(2 - C_N) (borne inférieure de
    eta_{X->N}). C_N global (Définition 4.3) seulement si nécessaire : en
    3D, LOBPCG avec le jacobien en cache coûte moins que le majorant local
    élément par élément, qui est de plus très pessimiste (Remarque 4.5).
    Retour : (critère satisfait, C_N utilisé, niveau)."""
    passe = (lambda e: e < seuil) if sens == "<" else (lambda e: e <= seuil)
    if not passe(eta0):
        return False, None, "aucun"          # échoue même avec C_N = 0
    Cg = prob.CN_global(u)
    if Cg < 2 - tC and passe(2 / (2 - Cg) * eta0):
        return True, Cg, "global"
    return False, Cg, "global"


def resoudre_pas(prob, u0, methode, L=None, M=None, tol=1e-7, iter_max=2000,
                 Ctol=1.5, tC=0.0, flux_equilibre=False, eps_deg=0.0,
                 variante="article", journal=False, L_max=None):
    """Résout le pas de temps courant de prob (après prob.nouveau_pas).

    methode : "L" (L constant), "MS", "N" (Newton), "LN" (Algorithme 1),
              "MSN" (Algorithme 1 avec MS), "Ladapt" (Algorithme 2).
    variante : "article" (Algorithme 1 tel quel) ou "code" (comportements
              du code de Stokke et al. : C_N = 0 dans eta_{N->L}, retour au
              dernier itéré L en cas d'échec de Newton, L <- 2L et reprise du
              pas si eta_{L->L} >= eta_lin).
    Retour : u, historique (liste de dict par itération), succès (bool).
    """
    u = u0.copy()
    hist = []
    schema = "N" if methode == "N" else "L"
    t_est = 0.0
    # Algorithme 2
    if methode == "Ladapt":
        L_M = L_max if L_max is not None else L
        L, L_m = L_M / 8.0, L_M / 8.0
    u_L_dernier = u.copy()
    nb_newton_suivi = 0
    for i in range(1, iter_max + 1):
        u_prev = u.copy()
        rec = dict(i=i, schema=schema)
        try:
            if schema == "L":
                Lnod = poids_L(methode if methode != "N" else "L", prob, u_prev, L, M)
                u, dlt = prob.pas_L(u_prev, Lnod)
                omega_X = Lnod
            else:
                u, dlt = prob.pas_N(u_prev)
                omega_X = prob.W_N(u_prev)
        except Exception as ex:                     # système singulier, etc.
            rec["erreur"] = repr(ex)
            hist.append(rec)
            return u_prev, hist, False
        if not np.all(np.isfinite(u)):
            rec["erreur"] = "non fini"
            hist.append(rec)
            return u_prev, hist, False
        eta_lin = prob.norme(dlt, omega_X, u_prev)
        rec["eta_lin"] = eta_lin
        if schema == "L":
            rec["L"] = float(np.mean(Lnod))
        hist.append(rec)
        if journal:
            print(f"  it {i:3d} {schema}  eta_lin = {eta_lin:.3e}")
        if eta_lin < tol:
            break
        if not np.isfinite(eta_lin) or eta_lin > 1e12:
            return u, hist, False
        # ------------------------------------------------ décisions
        t0 = chrono.perf_counter()
        if methode in ("LN", "MSN", "PN"):
            if schema == "L":
                u_L_dernier = u.copy()
                est = prob.estimateur("L", "N", u_prev, u, dlt, omega_X,
                                      prob.W_N(u), CN=None,
                                      flux_equilibre=flux_equilibre, eps=eps_deg)
                ok, CN, niv = decider(prob, u, est["eta0"], Ctol * eta_lin, tC, "<")
                rec.update(CN=CN, CN_niveau=niv, eta0=est["eta0"], pred_pour="N")
                if CN is not None and CN < 2:
                    rec["eta_pred"] = 2 / (2 - CN) * est["eta0"]
                    rec["ratio"] = rec["eta_pred"] / eta_lin
                else:
                    rec["ratio"] = np.inf if CN is not None else est["eta0"] / eta_lin
                if ok:
                    schema = "N"
                    nb_newton_suivi = 0
                if variante == "code" and schema == "L":
                    Lnext = poids_L(methode, prob, u, L, M)
                    eLL = prob.estimateur("L", "L", u_prev, u, dlt, omega_X, Lnext)
                    if eLL["eta"] >= eta_lin:
                        if methode in ("MS", "MSN"):
                            M = 2 * M
                        else:
                            L = 2 * L
                        u = u0.copy()
                        rec["reprise"] = True
            else:
                nb_newton_suivi += 1
                est = prob.estimateur("N", "N", u_prev, u, dlt, omega_X,
                                      prob.W_N(u), CN=None,
                                      flux_equilibre=flux_equilibre, eps=eps_deg)
                if variante == "code":            # C_N = 0 (code de Stokke et al.)
                    ok, CN, niv = est["eta0"] <= eta_lin, 0.0, "zero"
                else:
                    ok, CN, niv = decider(prob, u, est["eta0"], eta_lin, tC, "<=")
                rec.update(CN=CN, CN_niveau=niv, eta0=est["eta0"], pred_pour="N")
                if CN is not None and CN < 2:
                    rec["eta_pred"] = 2 / (2 - CN) * est["eta0"]
                    rec["ratio"] = rec["eta_pred"] / eta_lin
                else:
                    rec["ratio"] = np.inf if CN is not None else est["eta0"] / eta_lin
                if not ok:
                    schema = "L"
                    if variante == "code":
                        u = u_prev.copy() if nb_newton_suivi == 1 else u_L_dernier.copy()
                        rec["rejet"] = True
        elif methode == "Ladapt":
            est = prob.estimateur("L", "L", u_prev, u, dlt, omega_X,
                                  np.full(prob.mh.N, L))
            rec["eta_pred"] = est["eta"]
            rec["ratio"] = est["eta"] / eta_lin
            rec["pred_pour"] = "L"
            if est["eta"] > eta_lin:
                L_m = L
                L = min(np.sqrt(2) * L, L_M)
            elif (len(hist) >= 4 and all(
                    hist[-k]["eta_lin"] > 0.8 * hist[-k - 1]["eta_lin"] for k in (1, 2, 3))):
                L = max(0.9 * L, 1.1 * L_m)
        t_est += chrono.perf_counter() - t0
    else:
        return u, hist, False
    # indices d'efficacité : eta_pred(i) / eta_lin(i+1) si i+1 du type prédit
    for a, b in zip(hist[:-1], hist[1:]):
        if "eta_pred" in a and a.get("pred_pour") == b["schema"] \
                and not a.get("rejet") and not a.get("reprise"):
            b["Ieff"] = a["eta_pred"] / b["eta_lin"]
    hist[0]["t_estimateurs"] = t_est
    return u, hist, True
