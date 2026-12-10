"""Tests numériques des conditions sur le pas de temps, avant toute démonstration.

Test de la nappe (Section 11, lois sans dimension, r = s = 1), premier pas.
(1) Pas admissible tau_max(eps, h), mesuré plus finement que dans le Tableau 2 :
    balayage sur la grille 10^(k/4), puis 3 bissections logarithmiques entre le
    dernier pas qui converge et le premier qui échoue (résolution 10^(1/32)).
    But : mesurer les exposants a, b de tau_max ~ eps^a h^b et les comparer à
    (energie) eps^3 h^3, (norme max) min(eps h^2, eps^2 h), (conjecture) eps h.
(2) Diagnostic des pertes de la preuve en norme d'énergie, à tau = tau_max / 2 :
    le long des itérés de Newton, rapport d'inégalité inverse
        rho_inv = min_k m_k * |eta|_inf^2 / |eta|_h^2   (= 1 si l'erreur est sur un sommet)
    qui mesure combien le facteur h^{-d} est surestimé.

    python conjectures_pessimisme.py          (depuis le dossier regularise)
Sortie : resultats/conjectures_pessimisme.json
"""
import json, sys, time
from multiprocessing import Pool
import numpy as np
import validation_newton_regularise as V

EPS = [1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2]
NXS = [5, 9, 13, 17, 25]


def converge(c, tau):
    u, n, hist, _ = V.newton(c, c["u0"], tau, tol=1e-10, iter_max=60)
    return u is not None, n


def tau_max_fin(c, k_min=-28, k_max=8, bissections=3):
    ok = None
    for k in range(k_min, k_max + 1):
        if converge(c, 10.0 ** (k / 4))[0]:
            ok = k / 4
        else:
            break
    else:
        return None if ok is None else 10.0 ** ok, True          # converge partout
    if ok is None:
        return None, False
    lo, hi = ok, ok + 0.25
    for _ in range(bissections):
        mid = 0.5 * (lo + hi)
        if converge(c, 10.0 ** mid)[0]:
            lo = mid
        else:
            hi = mid
    return 10.0 ** lo, False


def diagnostic(c, tau):
    ref, n, _, _ = V.newton(c, c["u0"], tau, tol=1e-15, iter_max=80)
    if ref is None:
        return None
    _, _, _, ites = V.newton(c, c["u0"], tau, tol=1e-15, iter_max=80, garder=True)
    ii, m = c["ii"], c["op"].m
    rho = []
    for v in ites:
        eta = v - ref
        nh2 = float(eta[ii] @ (m[ii] * eta[ii]))
        if nh2 <= 1e-26:
            break
        rho.append(float(m[ii].min() * np.max(np.abs(eta[ii])) ** 2 / nh2))
    return dict(iterations=n, rho_inv=rho)


def un(arg):
    nx, eps = arg
    c = V.cas(nx, eps, config="nappe")
    t0 = time.time()
    tm, partout = tau_max_fin(c)
    r = dict(nx=nx, h=c["h"], eps=eps, tau_max=tm, converge_partout=partout)
    if tm is not None:
        r["diag"] = diagnostic(c, tm / 2)
    r["cpu"] = time.time() - t0
    print(json.dumps({k: r[k] for k in ("nx", "eps", "tau_max", "converge_partout", "cpu")}), flush=True)
    return r


if __name__ == "__main__":
    cas = sorted([(nx, e) for nx in NXS for e in EPS], key=lambda a: -a[0])
    with Pool(2) as p:
        R = p.map(un, cas, chunksize=1)
    with open(V.Path(__file__).parent / "resultats" / "conjectures_pessimisme.json", "w") as f:
        json.dump(R, f, indent=1)
