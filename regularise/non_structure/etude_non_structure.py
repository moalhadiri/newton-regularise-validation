"""Maillages non structurés : le gain du Théorème 6.14 (tau = O(eps h)) survit-il ?

Maillages : réseau cubique nx^3 dont les sommets intérieurs sont déplacés
aléatoirement de alpha*h dans chaque direction (graine fixe), puis
tétraédrisation de Delaunay (scipy). Les sommets du bord restent sur le bord.

(a) Défaut de structure de signe : mu_h = h^2 max_k sum_{j != k} max(K_kj, 0) / m_k,
    pour la rigidité de diag(1, 1, a), a = 0.1, 1, 10 (mu_h = 0 sous (H3_s)).
(b) Pas admissible tau_max(eps, h) du premier pas du test de la nappe (même
    protocole que conjectures_pessimisme.py), comparé au maillage structuré.

    python etude_non_structure.py        (depuis ce dossier)
Sortie : resultats/etude_non_structure.json
"""
import json, sys, time
from pathlib import Path
from multiprocessing import Pool
import numpy as np
from scipy.spatial import Delaunay
from scipy.sparse import coo_matrix

ICI = Path(__file__).resolve().parent
sys.path.insert(0, str(ICI.parent)); sys.path.insert(0, str(ICI.parents[1]))
import validation_newton_regularise as V
from conjectures_pessimisme import tau_max_fin
from src.FEM.kpde3dgphi import kpde3dgphi

ALPHAS = [0.15, 0.3]
NXS = [5, 9, 13, 17]
EPS = [1e-4, 1e-3]


def maillage_non_structure(nx, alpha, graine=0):
    h = 1.0 / (nx - 1)
    g = np.linspace(0.0, 1.0, nx)
    X, Y, Z = np.meshgrid(g, g, g, indexing="ij")
    p = np.c_[X.ravel(), Y.ravel(), Z.ravel()]
    inter = np.all((p > 1e-12) & (p < 1 - 1e-12), axis=1)
    rng = np.random.default_rng(graine + nx)
    p[inter] += alpha * h * rng.uniform(-1, 1, size=(inter.sum(), 3))
    t = Delaunay(p).simplices.astype(np.int64)
    d = np.einsum("ij,ij->i", p[t[:, 1]] - p[t[:, 0]],
                  np.cross(p[t[:, 2]] - p[t[:, 0]], p[t[:, 3]] - p[t[:, 0]]))
    t = t[np.abs(d) > 1e-10 * h**3]
    d = d[np.abs(d) > 1e-10 * h**3]
    neg = d < 0
    t[neg, 2], t[neg, 3] = t[neg, 3].copy(), t[neg, 2].copy()
    return p, t


def cas_ns(nx, eps, alpha):
    p, t = maillage_non_structure(nx, alpha)
    ancien = V.kpde3dumsh
    V.kpde3dumsh = lambda *a: (p, t, None, None, None)
    try:
        c = V.cas(nx, eps, config="nappe")
    finally:
        V.kpde3dumsh = ancien
    return c


def defaut_signe(c):
    p, t = c["p"], c["t"]
    vol, g1, g2, g3, g4, _ = kpde3dgphi(p, t)
    G = np.stack([g1, g2, g3, g4], axis=1)
    m = np.bincount(t.ravel(), weights=np.repeat(np.abs(vol) / 4, 4), minlength=len(p))
    ii = c["ii"]; h = c["h"]; out = {}
    for a in (0.1, 1.0, 10.0):
        Ke = np.einsum("eik,k,ejk->eij", G, np.array([1.0, 1.0, a]), G) * np.abs(vol)[:, None, None]
        rows = np.broadcast_to(t[:, :, None], Ke.shape).ravel()
        cols = np.broadcast_to(t[:, None, :], Ke.shape).ravel()
        K = coo_matrix((Ke.ravel(), (rows, cols)), shape=(len(p), len(p))).tocsr()[ii, :][:, ii].tocoo()
        off = (K.row != K.col) & (K.data > 0)
        pos = np.bincount(K.row[off], weights=K.data[off], minlength=len(ii))
        diag = np.asarray(K.diagonal())
        out[str(a)] = dict(mu=float(h * h * np.max(pos / m[ii])),
                           part_positive=float(np.max(pos / diag)),
                           frac_lignes=float(np.mean(pos > 0)))
    return out


def un(arg):
    alpha, nx, eps = arg
    c = cas_ns(nx, eps, alpha)
    t0 = time.time()
    tm, partout = tau_max_fin(c)
    r = dict(alpha=alpha, nx=nx, h=c["h"], eps=eps, n_tetra=len(c["t"]), tau_max=tm,
             converge_partout=partout, cpu=time.time() - t0)
    print(json.dumps(r), flush=True)
    return r


if __name__ == "__main__":
    defauts = []
    for alpha in ALPHAS:
        for nx in NXS:
            d = defaut_signe(cas_ns(nx, 1e-3, alpha))
            defauts.append(dict(alpha=alpha, nx=nx, defaut=d))
            print("alpha", alpha, "nx", nx, {a: {k: round(v, 3) for k, v in x.items()} for a, x in d.items()}, flush=True)
    cas = sorted([(a, nx, e) for a in ALPHAS for nx in NXS for e in EPS], key=lambda z: -z[1])
    with Pool(2) as pool:
        R = pool.map(un, cas, chunksize=1)
    (ICI / "resultats").mkdir(exist_ok=True)
    with open(ICI / "resultats" / "etude_non_structure.json", "w") as f:
        json.dump(dict(defauts=defauts, taumax=R), f, indent=1)
