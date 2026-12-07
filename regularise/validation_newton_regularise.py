"""
Validation numérique de l'article « Convergence de la méthode de Newton pour
un modèle de Richards en milieu poreux déformable » (Newton régularisé).

Seule la méthode de Newton (jacobien exact, solveurs/newton_exact.py) est
utilisée. La seule modification du modèle porte sur la teneur en eau :

    theta_eps(psi) = theta(psi) + eps * psi,      theta_eps' = theta' + eps,

où theta est la loi de van Genuchten de l'argile (données de Braudeau,
src/physique/physical_parallele.py), avec theta' = 0 en zone saturée
(cas_LN.LoisBraudeauLN). Les coefficients kappa, e, g1, gz, ell sont
inchangés. Le terme de gravité est écrit sous forme de flux,
q_z = kappa_z (dz psi + 1), comme dans l'article (gravite="flux").

Cas (option --config) : cube (0,1)^3 ; nappe (donnée discontinue, lois sans
dimension), modele_hydro (donnée régulière, lois sans dimension),
argile_hydro (lois de l'argile), argile_sec (infiltration dans l'argile
sèche, courbe de Braudeau).

  ordre        : un pas de temps, ordre de convergence observé
  eps          : écart entre solutions régularisées et solution pour eps = 0
  maillage     : influence de h ; contrôle a posteriori de (H4')
  taumax       : plus grand pas de temps admissible
  sec          : infiltration dans l'argile sèche
  espace_temps : raffinement simultané en espace et en temps
  tau          : grands pas de temps

Les commandes exactes de chaque tableau et figure sont dans ../reproduire.py.
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))
from src.FEM.kpde3dumsh import kpde3dumsh
from src.FEM.kpde3drgd import kpde3drgd
from solvers.newton_exact import OperateurNewton
from adaptatif.code.cas_LN import LoisBraudeauLN, LoisModele

SORTIE = RACINE / "regularise" / "resultats"


# ----------------------------------------------------------------------
#  Teneur en eau régularisée (seule modification du modèle)
# ----------------------------------------------------------------------
class LoisRegularisees:
    def __init__(self, base, eps):
        self.b, self.eps = base, eps

    def theta(self, u):
        return self.b.theta(u) + self.eps * np.asarray(u, float)

    def dtheta(self, u):
        return self.b.dtheta(u) + self.eps

    def d2theta(self, u):
        return self.b.d2theta(u)

    def coefficients(self, u):
        return self.b.coefficients(u)

    def derivees(self, u):
        return self.b.derivees(u)


# ----------------------------------------------------------------------
#  Cas de la sphère
# ----------------------------------------------------------------------
def cas(nx, eps, config="nappe", psi_ext=-5.0, psi_centre=-1.0):
    """config = "nappe"  : test 2 de l'article L/N (nappe + zone non saturée,
                           lois sans dimension, Theta = 1/(1+|psi|^3)),
                           Dirichlet psi = -3 en z = 1, flux nul ailleurs ;
       config = "sphere" : argile (données de Braudeau), sphère humide,
                           psi = psi_ext au bord (cas_sphere.py, sans fente)."""
    p, t, *_ = kpde3dumsh(0, 1, 0, 1, 0, 1, nx, nx, nx)
    x, y, z = p.T
    f = np.zeros(len(p))
    if config == "nappe":
        base = LoisModele()
        bord = np.isclose(z, 1.0)
        u0 = np.where(z > 0.25, -3.0, -z + 0.25)
        f = np.where(z > 0.25, 0.006 * np.cos(4 / 3 * np.pi * (z - 1)) * np.sin(2 * np.pi * x), 0.0)
    elif config in ("argile_hydro", "modele_hydro"):
        # nappe en équilibre hydrostatique perturbée : psi = -1/2 en z = 1,
        # flux nul ailleurs ; la solution stationnaire 1/2 - z s'annule en
        # z = 1/2, c'est-à-dire en des noeuds du maillage.
        base = LoisBraudeauLN() if config == "argile_hydro" else LoisModele()
        bord = np.isclose(z, 1.0)
        u0 = 0.5 - z - 0.4 * np.sin(np.pi * x) * np.sin(np.pi * y) * np.sin(np.pi * z)
        u0[bord] = -0.5
    elif config == "argile_sec":
        # infiltration dans l'argile sèche : psi = -200 cm (entre les
        # raccordements SL et AE), psi = -12 cm sur la face z = 1 (entre LM
        # et MS), flux nul ailleurs ; le front traverse les raccordements
        # AE (psi = -128,8 cm) et LM (psi = -15,4 cm).
        base = LoisBraudeauLN()
        bord = np.isclose(z, 1.0)
        u0 = -200.0 + 188.0 * np.exp(-(1.0 - z) / 0.1)
        u0[bord] = -12.0
    else:
        base = LoisBraudeauLN()
        bord = np.any(np.isclose(p, 0.0) | np.isclose(p, 1.0), axis=1)
        r2 = (x - .5)**2 + (y - .5)**2 + (z - .5)**2
        prof = (1 - np.exp(r2 - .1)) / (1 - np.exp(-.1)) * (r2 <= .1)
        u0 = psi_ext + (psi_centre - psi_ext) * prof
        u0[bord] = psi_ext
    ib, ii = np.flatnonzero(bord), np.flatnonzero(~bord)
    lois = LoisRegularisees(base, eps)
    op = OperateurNewton(p, t, lois, gravite="flux")
    A0 = kpde3drgd(p, t, 1.0, 1.0, 1.0)
    return dict(p=p, t=t, ib=ib, ii=ii, u0=u0, lois=lois, op=op, A0=A0,
                f=f, h=1.0 / (nx - 1), nx=nx, config=config)


def _rgd_ok():
    return True


def grad_sup(op, u):
    g = np.einsum("ej,ejk->ek", u[op.t], op.G)
    return float(np.max(np.linalg.norm(g, axis=1)))


def norme_E(c, w, eps, tau, Dm):
    m = c["op"].m
    return float(np.sqrt(max(eps * (w @ (m * w)) + tau * Dm * (w @ (c["A0"] @ w)), 0.0)))


def Dm_sur(c, u):
    co = c["lois"].coefficients(u)
    return float(min(co["kg1"].min(), co["lg2"].min()))


def newton(c, up, tau, iter_max=60, tol=1e-13, garder=False):
    """Newton exact, lambda = 1. Arrêt : correction relative (norme de masse
    condensée) <= tol, ou stagnation au niveau de l'arrondi."""
    op, ii, ib = c["op"], c["ii"], c["ib"]
    u = up.copy()
    u[ib] = up[ib]
    it, hist, ites = 0, [], [u.copy()]
    for it in range(1, iter_max + 1):
        R = op.residu(u, up, tau, c["f"])
        J = op.jacobien(u, up, tau)
        w = np.zeros_like(u)
        w[ii] = spsolve(J[ii, :][:, ii].tocsc(), -R[ii])
        u = u + w
        if not np.all(np.isfinite(u)):
            return None, it, hist, ites
        inc = np.sqrt((w @ (op.m * w)) / max(u @ (op.m * u), 1e-300))
        hist.append(float(inc))
        if garder:
            ites.append(u.copy())
        if inc <= tol:
            return u, it, hist, ites
        if it >= 4 and inc > 1e3 * min(hist):          # divergence
            return None, it, hist, ites
    if len(hist) >= 3 and hist[-1] < 1e-12 and hist[-1] >= 0.1 * hist[-2]:
        return u, it, hist, ites                       # arrondi atteint
    return None, it, hist, ites


def ordres(E):
    E = [e for e in E if e > 0]
    return [float(np.log(E[i + 1] / E[i]) / np.log(E[i] / E[i - 1]))
            for i in range(1, len(E) - 1) if E[i] < E[i - 1]]


# ----------------------------------------------------------------------
#  Expériences
# ----------------------------------------------------------------------
def exp_ordre(nxs, tau, eps_list, centres, config="nappe"):
    res = []
    for psi_c in centres:
        for eps in eps_list:
            for nx in nxs:
                c = cas(nx, eps, config=config, psi_centre=psi_c)
                ref, n_ref, _, _ = newton(c, c["u0"], tau, tol=1e-15, iter_max=80)
                if ref is None:
                    res.append(dict(psi_centre=psi_c, eps=eps, nx=nx, echec=True)); continue
                _, n, hist, ites = newton(c, c["u0"], tau, tol=1e-15, iter_max=80, garder=True)
                Dm = Dm_sur(c, ref)
                E = [norme_E(c, v - ref, eps, tau, Dm) for v in ites]
                # on s'arrête avant le niveau de l'arrondi
                Eu = [e for e in E if e > 1e-11 * max(E[0], 1e-300)]
                o = ordres(Eu)
                r = dict(config=config, psi_centre=psi_c, eps=eps, nx=nx, h=c["h"], tau=tau,
                         E=E, ordres=o, iterations=n,
                         psi_min=float(ref.min()), psi_max=float(ref.max()),
                         dist_sat=float(np.min(np.abs(ref[c["ii"]]))),
                         Dm=Dm, Lambda1=grad_sup(c["op"], ref))
                print(json.dumps({k: r[k] for k in ("psi_centre", "eps", "nx", "ordres", "iterations", "dist_sat")}), flush=True)
                res.append(r)
    return res


def simuler(c, tau, T, ref_eps0=None):
    u = c["u0"].copy()
    its, lam, stab, mx = [], [], [], 0.0      # lam : gradients des solutions
                                              # discrètes psi^n, n >= 1
    for k in range(int(round(T / tau))):
        un, n, hist, _ = newton(c, u, tau, tol=1e-10, iter_max=60)
        if un is None:
            return dict(echec=True, pas_echec=k + 1, iterations=its)
        d = un - u
        stab.append(float(c["lois"].eps * (d @ (c["op"].m * d)) / tau))
        u = un
        its.append(n)
        lam.append(grad_sup(c["op"], u))
    return dict(echec=False, iterations=its, n_moy=float(np.mean(its)), n_max=int(max(its)),
                Lambda1=float(max(lam)), Lambda1_fin=float(lam[-1]), stab_max=float(max(stab)) if stab else 0.0,
                psi_min=float(u.min()), psi_max=float(u.max()), u=u)


def exp_eps(nxs, tau, T, eps_list, centres, config="nappe"):
    """Écart entre solutions régularisées au temps T. La référence est la
    solution pour eps = 0 si elle figure en tête de eps_list et converge,
    sinon la solution pour le plus petit eps de la liste (écart de Cauchy)."""
    res = []
    for psi_c in centres:
        for nx in nxs:
            base, sols = None, {}
            for eps in eps_list:
                c = cas(nx, eps, config=config, psi_centre=psi_c)
                t0 = time.perf_counter()
                r = simuler(c, tau, T)
                r.update(psi_centre=psi_c, nx=nx, eps=eps, tau=tau, T=T,
                         cpu=time.perf_counter() - t0)
                u = r.pop("u", None)
                r["config"] = config
                if u is not None:
                    sols[eps] = (u, c["op"].m)
                if eps == 0 and u is not None:
                    base = u
                if base is not None and u is not None:
                    m = c["op"].m
                    r["ecart_eps0"] = float(np.sqrt(((u - base) @ (m * (u - base))) / (base @ (m * base))))
                    r["ecart_eps0_inf"] = float(np.max(np.abs(u - base)))
                print(json.dumps({k: v for k, v in r.items() if k != "iterations"}), flush=True)
                res.append(r)
            if base is None and sols:                 # écart au plus petit eps
                e_ref = min(sols)
                ub, m = sols[e_ref]
                for r in res[-len(eps_list):]:
                    if r["eps"] in sols and r["eps"] != e_ref:
                        u = sols[r["eps"]][0]
                        r["eps_ref"] = e_ref
                        r["ecart_ref"] = float(np.sqrt(((u - ub) @ (m * (u - ub))) / (ub @ (m * ub))))
                        r["ecart_ref_inf"] = float(np.max(np.abs(u - ub)))
                        print(json.dumps({"eps": r["eps"], "eps_ref": e_ref, "ecart_ref": r["ecart_ref"]}), flush=True)
    return res


def exp_maillage(nxs, tau, T, eps, centres, config="nappe"):
    res = []
    for psi_c in centres:
        for nx in nxs:
            c = cas(nx, eps, config=config, psi_centre=psi_c)
            t0 = time.perf_counter()
            r = simuler(c, tau, T)
            r.pop("u", None)
            r.update(psi_centre=psi_c, nx=nx, h=c["h"], eps=eps, tau=tau, T=T, config=config,
                     cpu=time.perf_counter() - t0)
            print(json.dumps({k: v for k, v in r.items() if k != "iterations"}), flush=True)
            res.append(r)
    return res


def tau_max(c, k_min=-24, k_max=4):
    """Plus grand tau = 10^(k/4) pour lequel le premier pas converge, en
    partant de psi^{n,0} = psi^0, et pour lequel tous les tau plus petits de
    la grille convergent aussi."""
    dernier = None
    for k in range(k_min, k_max + 1):
        tau = 10.0 ** (k / 4)
        u, n, hist, _ = newton(c, c["u0"], tau, tol=1e-10, iter_max=60)
        if u is None:
            return dernier, tau
        dernier = (tau, n)
    return dernier, None


def exp_taumax(nxs, eps_list, config):
    res = []
    for nx in nxs:
        for eps in eps_list:
            c = cas(nx, eps, config=config)
            ok, ko = tau_max(c)
            r = dict(config=config, nx=nx, h=c["h"], eps=eps,
                     tau_max=ok[0] if ok else None, iterations=ok[1] if ok else None,
                     tau_echec=ko)
            print(json.dumps(r), flush=True)
            res.append(r)
    return res


def branche(u):
    """Numéro de la branche de la courbe de retrait de Braudeau (0 à 4)."""
    from src.physique.physical_parallele import SL, AE, LM, MS
    th = LoisBraudeauLN().theta(u)
    return np.searchsorted(np.array([SL, AE, LM, MS]), th)


def exp_sec(nxs, taus, T, eps_list, profils_nx=17, temps_profils=(0, 1, 2, 5, 10)):
    """Infiltration dans l'argile sèche : itérations, ordre observé (déduit
    des corrections successives), noeuds qui changent de branche de la
    courbe de Braudeau pendant les itérations de Newton."""
    res, profils = [], {}
    for nx in nxs:
        for eps in eps_list:
            for tau in taus:
                c = cas(nx, eps, config="argile_sec")
                op, ii = c["op"], c["ii"]
                u = c["u0"].copy()
                p = c["p"]
                axe = np.flatnonzero(np.isclose(p[:, 0], .5) & np.isclose(p[:, 1], .5))
                axe = axe[np.argsort(p[axe, 2])]
                its, ords, trav, trav_it = [], [], [], []
                garder = (nx == profils_nx and eps == eps_list[0] and tau == taus[0])
                if garder:
                    profils["z"] = p[axe, 2].tolist(); profils["psi"] = {"0": u[axe].tolist()}
                t0 = time.perf_counter(); ok = True
                for k in range(int(round(T / tau))):
                    un, n, hist, ites = newton(c, u, tau, tol=1e-10, iter_max=60, garder=True)
                    if un is None:
                        ok = False; break
                    b = [branche(v[ii]) for v in ites]
                    trav_it.append(int(sum(np.count_nonzero(b[j] != b[j - 1]) for j in range(1, len(b)))))
                    trav.append(int(np.count_nonzero(branche(un[ii]) != branche(u[ii]))))
                    h_ = [x for x in hist if x > 1e-14]
                    o = [np.log(h_[i + 1] / h_[i]) / np.log(h_[i] / h_[i - 1])
                         for i in range(1, len(h_) - 1) if h_[i] < h_[i - 1] < 1]
                    ords.append(float(o[-1]) if o else None)
                    its.append(n); u = un
                    tt = round((k + 1) * tau, 6)
                    if garder and any(abs(tt - s_) < 1e-9 for s_ in temps_profils):
                        profils["psi"][str(tt)] = u[axe].tolist()
                r = dict(nx=nx, h=c["h"], eps=eps, tau=tau, T=T, echec=not ok,
                         iterations=its, n_moy=float(np.mean(its)) if its else None,
                         n_max=int(max(its)) if its else None, ordres=ords,
                         traversees_pas=trav, traversees_iterations=trav_it,
                         psi_min=float(u.min()), cpu=time.perf_counter() - t0,
                         hist_premier_pas=None)
                print(json.dumps({k_: v for k_, v in r.items() if k_ not in ("iterations", "ordres", "traversees_pas", "traversees_iterations")}),
                      "ordres", [round(x, 2) if x else None for x in ords][:6], "trav", trav[:6], flush=True)
                res.append(r)
    return res, profils


def exp_espace_temps(niveaux, T, eps, config="argile_sec", tau0=0.1):
    """Raffinement simultané en espace et en temps : h = 1/2^(l+1),
    tau = tau0 * 2^(1-l), l = 1, 2, ... L'écart à la solution du niveau le
    plus fin est mesuré aux noeuds du maillage grossier (maillages emboîtés)."""
    res, sols = [], {}
    for l in niveaux:
        nx, tau = 2 ** (l + 1) + 1, tau0 * 2.0 ** (1 - l)
        c = cas(nx, eps, config=config)
        ii, u = c["ii"], c["u0"].copy()
        its, ords, trav = [], [], []
        t0 = time.perf_counter(); ok = True
        for k in range(int(round(T / tau))):
            un, n, hist, ites = newton(c, u, tau, tol=1e-10, iter_max=60, garder=True)
            if un is None:
                ok = False; break
            if config.startswith("argile"):
                b = [branche(v[ii]) for v in ites]
                trav.append(int(sum(np.count_nonzero(b[j] != b[j - 1]) for j in range(1, len(b)))))
            h_ = [x for x in hist if x > 1e-14]
            o = [np.log(h_[i + 1] / h_[i]) / np.log(h_[i] / h_[i - 1])
                 for i in range(1, len(h_) - 1) if h_[i] < h_[i - 1] < 1]
            ords.append(float(o[-1]) if o else None)
            its.append(n); u = un
        sols[l] = (c["p"], u)
        r = dict(niveau=l, nx=nx, h=c["h"], tau=tau, eps=eps, T=T, config=config, echec=not ok,
                 iterations=its, n_moy=float(np.mean(its)), n_max=int(max(its)),
                 ordres=ords, traversees_iterations=trav, cpu=time.perf_counter() - t0)
        print(json.dumps({k_: v for k_, v in r.items() if k_ not in ("iterations", "ordres", "traversees_iterations")}), flush=True)
        res.append(r)
    pf, uf = sols[max(niveaux)]
    cle = {tuple(np.round(x, 9)): i for i, x in enumerate(pf)}
    for r in res:
        p, u = sols[r["niveau"]]
        idx = np.array([cle[tuple(np.round(x, 9))] for x in p])
        d = u - uf[idx]
        r["ecart_L2"] = float(np.sqrt(np.mean(d ** 2)) / np.sqrt(np.mean(uf[idx] ** 2)))
        r["ecart_Linf"] = float(np.max(np.abs(d)))
    return res


def exp_tau(nx, taus, eps, centres):
    res = []
    for psi_c in centres:
        for tau in taus:
            c = cas(nx, eps, psi_centre=psi_c)
            _, n, hist, _ = newton(c, c["u0"], tau, tol=1e-10, iter_max=100)
            r = dict(psi_centre=psi_c, nx=nx, eps=eps, tau=tau, iterations=n,
                     converge=bool(hist and hist[-1] <= 1e-10), hist=hist)
            print(json.dumps({k: v for k, v in r.items() if k != "hist"}), flush=True)
            res.append(r)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("exp", choices=["ordre", "eps", "maillage", "tau", "taumax", "sec", "espace_temps"])
    ap.add_argument("--nx", type=int, nargs="+", default=[9, 17])
    ap.add_argument("--tau", type=float, nargs="+", default=[0.05])
    ap.add_argument("--T", type=float, default=1.0)
    ap.add_argument("--eps", type=float, nargs="+", default=[1e-3])
    ap.add_argument("--centre", type=float, nargs="+", default=[-1.0, 1.0])
    ap.add_argument("--sortie", default=None)
    ap.add_argument("--config", default="nappe")
    ap.add_argument("--niveaux", type=int, nargs="+", default=[1, 2, 3, 4])
    a = ap.parse_args()
    SORTIE.mkdir(parents=True, exist_ok=True)
    if a.exp == "ordre":
        res = exp_ordre(a.nx, a.tau[0], a.eps, a.centre, a.config)
    elif a.exp == "eps":
        res = exp_eps(a.nx, a.tau[0], a.T, a.eps, a.centre, a.config)
    elif a.exp == "maillage":
        res = exp_maillage(a.nx, a.tau[0], a.T, a.eps[0], a.centre, a.config)
    elif a.exp == "sec":
        res, prof = exp_sec(a.nx, a.tau, a.T, a.eps)
        json.dump(prof, open(SORTIE / "sec_profils.json", "w"))
    elif a.exp == "espace_temps":
        res = exp_espace_temps(a.niveaux, a.T, a.eps[0], a.config)
    elif a.exp == "taumax":
        res = exp_taumax(a.nx, a.eps, a.config)
    else:
        res = exp_tau(a.nx[0], a.tau, a.eps[0], a.centre)
    json.dump(res, open(SORTIE / f"{a.sortie or a.exp}.json", "w"), indent=1)
