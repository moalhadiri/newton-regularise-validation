"""Résidu non linéaire à l'arrêt de la méthode de Newton (critère : correction
relative <= 1e-10, comme dans la Section 11). Pour chaque pas de temps, on
calcule, sur les noeuds intérieurs, ||F(psi^{n,fin})|| / ||F(psi^{n,0})||
(norme euclidienne du vecteur résidu) ; on garde le maximum sur les pas.

    python residu_arret.py nappe 17 0.005 0.1 0.01
    python residu_arret.py argile_sec 17 0.025 1.0 0
"""
import json, sys
import numpy as np
import validation_newton_regularise as V

config, nx, tau, T, eps = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5])
c = V.cas(nx, eps, config=config)
op, ii = c["op"], c["ii"]
u = c["u0"].copy()
rel, absolu, its = [], [], []
for k in range(int(round(T / tau))):
    R0 = np.linalg.norm(op.residu(u, u, tau, c["f"])[ii])
    un, n, hist, _ = V.newton(c, u, tau, tol=1e-10, iter_max=60)
    if un is None:
        print("échec au pas", k + 1); break
    R = np.linalg.norm(op.residu(un, u, tau, c["f"])[ii])
    rel.append(R / R0); absolu.append(R); its.append(n)
    u = un
r = dict(config=config, nx=nx, tau=tau, T=T, eps=eps, pas=len(its),
         residu_relatif_max=float(max(rel)), residu_relatif_med=float(np.median(rel)),
         residu_absolu_max=float(max(absolu)), n_moy=float(np.mean(its)))
print(json.dumps(r), flush=True)
with open(f"resultats/residu_{config}_n{nx}.json", "w") as fic:
    json.dump(r, fic, indent=1)
