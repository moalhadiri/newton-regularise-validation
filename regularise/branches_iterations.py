"""Traversées des raccordements de Braudeau itération par itération
(argile sèche, raffinement simultané, eps = 0).

Pour chaque pas de temps : solution du pas u_n (dernier itéré), ensemble
X_i des noeuds intérieurs où l'itéré i n'est pas sur la même branche que
u_n, erreur relative e_i = ||u_i - u_n||_h / ||u_n||_h (norme de masse
condensée), écart nodal max |u_i - u_n|_inf, et rho_h = distance minimale
des valeurs nodales de u_n aux pressions des raccordements.

    python branches_iterations.py 3        (niveau l : h = 1/2^(l+1))
"""
import json, sys
import numpy as np
import validation_newton_regularise as V
from src.physique.physical_parallele import SL, AE, LM, MS

l = int(sys.argv[1])
T, tau0 = 1.0, 0.1
nx, tau = 2 ** (l + 1) + 1, tau0 * 2.0 ** (1 - l)
c = V.cas(nx, 0.0, config="argile_sec")
op, ii = c["op"], c["ii"]
loi = V.LoisBraudeauLN()


def psi_de_theta(t):                       # inverse de theta par dichotomie
    a, b = -1e6, 0.0
    for _ in range(200):
        m = 0.5 * (a + b)
        a, b = (m, b) if loi.theta(np.array([m]))[0] < t else (a, m)
    return 0.5 * (a + b)


psi_j = np.array([psi_de_theta(t) for t in (SL, AE, LM, MS)])
mh = op.m[ii]
nrm = lambda v: np.sqrt(np.sum(mh * v ** 2))
u = c["u0"].copy()
pas = []
for k in range(int(round(T / tau))):
    un, n, hist, ites = V.newton(c, u, tau, tol=1e-10, iter_max=60, garder=True)
    if un is None:
        print("échec au pas", k + 1); break
    bn = V.branche(un[ii])
    X = [int(np.count_nonzero(V.branche(v[ii]) != bn)) for v in ites]
    e = [float(nrm(v[ii] - un[ii]) / nrm(un[ii])) for v in ites]
    dinf = [float(np.max(np.abs(v[ii] - un[ii]))) for v in ites]
    rho = float(np.min(np.abs(un[ii][:, None] - psi_j[None, :])))
    # dernière itération avec traversée, et premier rang où |u_i - u_n|_inf < rho
    dern = max([i for i, x in enumerate(X) if x > 0], default=-1)
    i_rho = next((i for i, d in enumerate(dinf) if d < rho), None)
    pas.append(dict(pas=k + 1, n=n, X=X, e=e, dinf=dinf, rho=rho,
                    derniere_traversee=dern, premier_i_sous_rho=i_rho))
    u = un
coherent = all(p["premier_i_sous_rho"] is None or p["derniere_traversee"] < p["premier_i_sous_rho"] for p in pas)
r = dict(niveau=l, nx=nx, h=1.0 / (nx - 1), tau=tau, psi_raccords=psi_j.tolist(), pas=pas,
         coherent=coherent,
         derniere_traversee_max=max(p["derniere_traversee"] for p in pas),
         iterations_max=max(p["n"] for p in pas), rho_min=min(p["rho"] for p in pas))
print(json.dumps({k: v for k, v in r.items() if k != "pas"}), flush=True)
with open(f"resultats/branches_iterations_n{nx}.json", "w") as f:
    json.dump(r, f)
