"""
Deux vérifications citées dans la Remarque sur (H4') de l'article.

1. Signes du jacobien spatial en un état hydrostatique u = 2 - z, lois
   constantes kappa = 1, kappa~_1 = 0.15, kappa~_z = beta : nombre de
   coefficients extradiagonaux positifs dans les lignes libres, et leur
   valeur multipliée par h après division par m_k (beta/6 attendu).

2. Consistance nodale de l'opérateur spatial assemblé (coefficients moyennés
   par élément, gradients P0) pour des lois affines et
   u = -1 + 0.2 exp(-0.4) prod sin(pi x_j) : écart aux sommets libres entre
   l'opérateur assemblé divisé par m_k et -div q + S, en normes max et L2_h.

Usage : python -m regularise.verifications_H4p   (depuis le dossier code)
Sortie : regularise/resultats/verifications_H4p.json
"""
import json
from pathlib import Path
import numpy as np

from src.FEM.kpde3dumsh import kpde3dumsh
from solvers.newton_exact import OperateurNewton


class LoisConstantes:
    def __init__(self, beta):
        self.beta = beta

    def coefficients(self, u):
        o = np.ones_like(u)
        return {"kg1": o, "lg2": o, "kdg1": 0.15 * o, "ldg2": self.beta * o,
                "g2lp": 0 * o}

    def derivees(self, u):
        z = np.zeros_like(u)
        return {k: z for k in ("kg1", "lg2", "kdg1", "ldg2", "g2lp")}

    def theta(self, u):
        return u

    def dtheta(self, u):
        return np.ones_like(u)


# lois affines a + b u
AFF = {"kg1": (2.0, 0.5), "lg2": (1.5, 0.3), "kdg1": (0.15, 0.05),
       "ldg2": (0.10, 0.02), "g2lp": (0.30, 0.10)}


class LoisAffines:
    def coefficients(self, u):
        return {k: a + b * u for k, (a, b) in AFF.items()}

    def derivees(self, u):
        return {k: b * np.ones_like(u) for k, (a, b) in AFF.items()}

    def theta(self, u):
        return u

    def dtheta(self, u):
        return np.ones_like(u)


def maillage(n):
    p, t, *_ = kpde3dumsh(0, 1, 0, 1, 0, 1, n + 1, n + 1, n + 1)
    p = np.asarray(p, float)
    t = np.asarray(t, int)
    if t.min() == 1:
        t = t - 1
    tol = 1e-12
    libre = np.all((p > tol) & (p < 1 - tol), axis=1)
    return p, t, libre


def signes_jacobien(n, beta):
    p, t, libre = maillage(n)
    op = OperateurNewton(p, t, LoisConstantes(beta))
    u = 2.0 - p[:, 2]
    J = op.jacobien(u, u, 1.0) - op.jacobien(u, u, 0.0)     # partie spatiale
    J = J.tocsr()
    J.eliminate_zeros()
    h = 1.0 / n
    npos, vals = 0, []
    for i in np.where(libre)[0]:
        a, b = J.indptr[i], J.indptr[i + 1]
        for j, v in zip(J.indices[a:b], J.data[a:b]):
            if j != i and v > 1e-14:
                npos += 1
                vals.append(v / op.m[i] * h)
    nlib = int(libre.sum())
    return {"n": n, "beta": beta, "lignes_libres": nlib, "positifs": npos,
            "positifs_par_ligne": npos / nlib,
            "valeur_fois_h_min": min(vals) if vals else None,
            "valeur_fois_h_max": max(vals) if vals else None}


def operateur_exact():
    A = 0.2 * np.exp(-0.4)
    pi = np.pi

    def fu(x, y, z):
        return -1 + A * np.sin(pi * x) * np.sin(pi * y) * np.sin(pi * z)

    def fL(x, y, z):
        sx, sy, sz = np.sin(pi * x), np.sin(pi * y), np.sin(pi * z)
        cx, cy, cz = np.cos(pi * x), np.cos(pi * y), np.cos(pi * z)
        u = -1 + A * sx * sy * sz
        ux, uy, uz = A * pi * cx * sy * sz, A * pi * sx * cy * sz, A * pi * sx * sy * cz
        lap1 = -pi**2 * A * sx * sy * sz              # u_xx = u_yy = u_zz
        c = {k: a + b * u for k, (a, b) in AFF.items()}
        bk, bl = AFF["kg1"][1], AFF["lg2"][1]
        div = (bk * (ux**2 + uy**2) + c["kg1"] * 2 * lap1
               + bl * uz**2 + c["lg2"] * lap1)
        return -div + c["kdg1"] * (ux**2 + uy**2) + c["ldg2"] * uz**2 - c["g2lp"] * uz

    return fu, fL


def consistance(n, fu, fL):
    p, t, libre = maillage(n)
    op = OperateurNewton(p, t, LoisAffines())
    u = fu(p[:, 0], p[:, 1], p[:, 2])
    R = op.residu(u, u, 1.0, np.zeros(len(p)))               # theta(u)-theta(up) = 0
    e = R[libre] / op.m[libre] - fL(p[libre, 0], p[libre, 1], p[libre, 2])
    return {"n": n, "max": float(np.abs(e).max()),
            "L2h": float(np.sqrt(np.sum(op.m[libre] * e**2)))}


def main():
    res = {"jacobien": [], "consistance": []}
    for beta in (0.0, 0.2):
        for n in (4, 8, 16):
            r = signes_jacobien(n, beta)
            res["jacobien"].append(r)
            print(r)
    fu, fL = operateur_exact()
    for n in (4, 8, 16, 32):
        r = consistance(n, fu, fL)
        res["consistance"].append(r)
        print(r)
    c = res["consistance"]
    for a, b in zip(c[:-1], c[1:]):
        print("ordres", np.log2(a["max"] / b["max"]), np.log2(a["L2h"] / b["L2h"]))
    out = Path(__file__).parent / "resultats" / "verifications_H4p.json"
    out.parent.mkdir(exist_ok=True)
    with open(out, "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
