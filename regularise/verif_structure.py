"""Vérifications numériques des ingrédients d'une condition tau = O(eps h).

(1) Matrice de rigidité de signe : pour le maillage cubique à 6 tétraèdres,
    grad(lambda_i) . D grad(lambda_j) <= 0 (i != j) pour tout D diagonal positif.
(2) Constante C2 = max_k |A_k(psi^0) - B_k| / m_k (résidu spatial au pas
    précédent), en fonction de h, pour la donnée à pli (nappe) et la donnée
    régulière (modele_hydro).
(3) Constante C_B = h * || M^{-1} B ||_inf, où B est la partie du jacobien du
    flux et du terme de volume qui n'est pas la rigidité K (termes d'ordre 1).
(4) tau_max(eps, h) sur la donnée régulière (modele_hydro).

    python verif_structure.py
Sortie : resultats/verif_structure.json
"""
import json
import numpy as np
from scipy.sparse import coo_matrix, diags
import validation_newton_regularise as V
from conjectures_pessimisme import tau_max_fin


def signe_rigidite(c):
    G = c["op"].G
    pire = -np.inf
    for a in (0.01, 1.0, 100.0):
        D = np.array([1.0, 1.0, a])
        Ke = np.einsum("eik,k,ejk->eij", G, D, G)
        off = Ke[:, ~np.eye(4, dtype=bool)]
        pire = max(pire, float(off.max() / np.abs(Ke).max()))
    return pire


def rigidite(c, u):
    op, t = c["op"], c["t"]
    co = c["lois"].coefficients(u)
    hz, vz = V.__dict__.get("_mean", None), None
    m4 = lambda v: (v[t[:, 0]] + v[t[:, 1]] + v[t[:, 2]] + v[t[:, 3]]) / 4.0
    hz, vz = m4(co["kg1"]), m4(co["lg2"])
    G = op.G
    Ke = (hz[:, None, None] * np.einsum("eik,ejk->eij", G[:, :, :2], G[:, :, :2])
          + vz[:, None, None] * G[:, :, None, 2] * G[:, None, :, 2]) * op.vol[:, None, None]
    rows = np.broadcast_to(t[:, :, None], Ke.shape).ravel()
    cols = np.broadcast_to(t[:, None, :], Ke.shape).ravel()
    return coo_matrix((Ke.ravel(), (rows, cols)), shape=(op.n, op.n)).tocsr()


def constantes(c):
    op, ii, u = c["op"], c["ii"], c["u0"]
    R = op.residu(u, u, 1.0, c["f"])                       # = A(u) - B, stockage nul
    C2 = float(np.max(np.abs(R[ii]) / op.m[ii]))
    Jf = op.jacobien(u, u, 1.0) - diags(op.m * c["lois"].dtheta(u))   # K + B
    B = (Jf - rigidite(c, u))[ii, :][:, ii]
    CB = float(c["h"] * np.max(np.asarray(abs(B).sum(axis=1)).ravel() / op.m[ii]))
    K = rigidite(c, u)[ii, :][:, ii].tocoo()
    off = K.data[K.row != K.col]
    return C2, CB, float(off.max()) if off.size else 0.0


if __name__ == "__main__":
    out = dict(constantes=[], taumax_regulier=[])
    for config in ("nappe", "modele_hydro"):
        for nx in (5, 9, 13, 17, 25):
            c = V.cas(nx, 1e-3, config=config)
            C2, CB, offmax = constantes(c)
            r = dict(config=config, nx=nx, h=c["h"], C2=C2, CB=CB, K_offdiag_max=offmax,
                     signe_elementaire=signe_rigidite(c))
            print(json.dumps(r), flush=True)
            out["constantes"].append(r)
    for nx in (5, 9, 13, 17):
        for eps in (1e-4, 1e-3):
            c = V.cas(nx, eps, config="modele_hydro")
            tm, partout = tau_max_fin(c)
            r = dict(nx=nx, h=c["h"], eps=eps, tau_max=tm, converge_partout=partout)
            print(json.dumps(r), flush=True)
            out["taumax_regulier"].append(r)
    with open(V.Path(__file__).parent / "resultats" / "verif_structure.json", "w") as f:
        json.dump(out, f, indent=1)
