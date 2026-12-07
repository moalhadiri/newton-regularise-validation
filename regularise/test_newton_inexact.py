"""Newton inexact : systèmes linéaires résolus par GMRES préconditionné
(ILU) avec une tolérance relative eta sur le résidu linéaire, comparé au
solveur direct. Même cas que les tableaux de l'article.

    python test_newton_inexact.py argile_sec 9 0.05 1.0
"""
import json, sys, time
import numpy as np
import scipy.sparse.linalg as sla
import validation_newton_regularise as V

_direct = V.spsolve
ETA = [None]
NLIN = []


def solveur(A, b):
    if ETA[0] is None:
        return _direct(A, b)
    ilu = sla.spilu(A.tocsc(), drop_tol=1e-4, fill_factor=10)
    M = sla.LinearOperator(A.shape, ilu.solve)
    n = [0]
    def cb(_): n[0] += 1
    x, info = sla.gmres(A, b, M=M, rtol=ETA[0], atol=0.0, restart=50, maxiter=20,
                        callback=cb, callback_type="pr_norm")
    NLIN.append(n[0])
    if info != 0:
        raise RuntimeError("GMRES non convergé")
    return x


V.spsolve = solveur

config, nx, tau, T = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
eps = float(sys.argv[5]) if len(sys.argv) > 5 else (0.0 if config.startswith("argile") else 1e-2)
res = []
ref = None
ETAS = [None if e == "direct" else float(e) for e in sys.argv[6].split(",")] if len(sys.argv) > 6 else [None, 1e-1, 1e-3, 1e-6]
for eta in ETAS:
    ETA[0] = eta; NLIN.clear()
    c = V.cas(nx, eps, config=config)
    u = c["u0"].copy(); its = []; t0 = time.perf_counter(); ok = True
    for k in range(int(round(T / tau))):
        un, n, hist, _ = V.newton(c, u, tau, tol=1e-10, iter_max=60)
        if un is None:
            ok = False; break
        its.append(n); u = un
    cpu = time.perf_counter() - t0
    if ref is None:          # référence : premier calcul de la liste
        ref = u.copy()
    r = dict(config=config, nx=nx, tau=tau, T=T, eps=eps, eta=eta, echec=not ok,
             iterations=its, n_moy=float(np.mean(its)), n_max=int(max(its)),
             gmres_moy=float(np.mean(NLIN)) if NLIN else None, cpu=cpu,
             ecart_direct=float(np.max(np.abs(u - ref))) if ref is not None else None)
    print(json.dumps({k: v for k, v in r.items() if k != "iterations"}), flush=True)
    res.append(r)
with open(f"resultats/inexact_{config}_n{nx}.json", "w") as fic:
    json.dump(res, fic)
