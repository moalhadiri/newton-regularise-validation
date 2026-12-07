"""Illustration du théorème en norme du maximum (Théorème « One time step in
the maximum norm ») sur le test de nappe hydrostatique perturbée de la
Section 11 (premier pas, eps = 1e-3), lois sans dimension et lois de l'argile.

Pour h = 1/8, 1/16, 1/24 et deux pas de temps, tau = eps h^2 (ordre de
grandeur de la condition du théorème, constante non connue) et tau = 0.05
(pas du Tableau des ordres) : erreurs nodales e_i = max |psi^{n,i} - psi^n|
aux sommets libres (jusqu'au niveau de l'arrondi), plus grand rapport e_i / e_{i-1}, et ordres observés
log(e_{i+1}/e_i) / log(e_i/e_{i-1}).

    python norme_max.py          (depuis le dossier regularise)
Sortie : resultats/norme_max.json
"""
import json
import time
import numpy as np
import validation_newton_regularise as V

EPS = 1e-3
res = []
for config in ("modele_hydro", "argile_hydro"):
    for nx in (9, 17, 25):
        h = 1.0 / (nx - 1)
        for tau in (EPS * h * h, 0.05):
            c = V.cas(nx, EPS, config=config, psi_centre=0.0)
            t0 = time.time()
            ref, n, _, ites = V.newton(c, c["u0"], tau, tol=1e-15, iter_max=80, garder=True)
            if ref is None:
                res.append(dict(config=config, nx=nx, tau=tau, echec=True))
                print(config, nx, tau, "échec", flush=True)
                continue
            ii = c["ii"]
            e = [float(np.max(np.abs(v[ii] - ref[ii]))) for v in ites]
            seuil = max(1e-11 * e[0], 1e-12 * max(1.0, float(np.max(np.abs(ref)))))
            eu = [x for x in e if x > seuil]                 # avant l'arrondi
            eu = eu[:next((i for i in range(1, len(eu)) if eu[i] >= eu[i - 1]), len(eu))]
            rapports = [eu[i] / eu[i - 1] for i in range(1, len(eu))]
            r = dict(config=config, nx=nx, h=h, tau=tau, tau_sur_eps_h2=tau / (EPS * h * h),
                     e=e, rapport_max=max(rapports) if rapports else None,
                     ordres=V.ordres(eu), iterations=len(eu),
                     psi_max=float(ref.max()), cpu=time.time() - t0)
            print(json.dumps({k: r[k] for k in ("config", "nx", "tau", "iterations", "rapport_max", "ordres")}),
                  flush=True)
            res.append(r)
with open(V.Path(__file__).parent / "resultats" / "norme_max.json", "w") as f:
    json.dump(res, f, indent=1)
