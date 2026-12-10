"""Constante de consistance C2^n = max_k |theta_eps(psi^n_k) - theta_eps(psi^{n-1}_k)| / tau
(dérivée en temps discrète de la teneur en eau, norme du maximum aux sommets libres),
pas par pas, en fonction de h : c'est la quantité qui intervient dans la condition
tau = O(min{eps h, eps^{1+1/s}}).

    python verif_C2.py
Sortie : resultats/verif_C2.json
"""
import json
import numpy as np
import validation_newton_regularise as V

CAS = [("modele_hydro", 1e-3, 1e-2, 20), ("nappe", 1e-2, 5e-3, 20)]

out = []
for config, eps, tau, N in CAS:
    for nx in (5, 9, 13, 17, 25):
        c = V.cas(nx, eps, config=config)
        ii, th = c["ii"], c["lois"].theta
        u = c["u0"].copy()
        C2, its = [], []
        for n in range(N):
            un, k, _, _ = V.newton(c, u, tau, tol=1e-10, iter_max=60)
            if un is None:
                break
            C2.append(float(np.max(np.abs(th(un[ii]) - th(u[ii]))) / tau)); its.append(k)
            u = un
        r = dict(config=config, eps=eps, tau=tau, nx=nx, h=c["h"], C2=C2, iterations=its)
        print(config, nx, "C2 steps 1,2,5,10,20:", [round(C2[i], 3) for i in (0, 1, 4, 9, len(C2) - 1) if i < len(C2)], flush=True)
        out.append(r)
with open(V.Path(__file__).parent / "resultats" / "verif_C2.json", "w") as f:
    json.dump(out, f, indent=1)
