"""
Cas physique 3D : sphère humide sans fente (lois de Braudeau).

Repris du cas physique de Parallele/newton_python (physical.py, inchangé,
copié dans src/physique/physical_parallele.py), avec une seule modification
voulue : la condition qui crée la fente (la « porte »)

    (|y - 0.5| > 0.09) | (z > 0.5)

est supprimée. La condition initiale est donc la sphère pleine

    psi_0 = -5 + 4 (1 - exp(r^2 - 0.1)) / (1 - exp(-0.1))  si r^2 <= 0.1,
    psi_0 = -5                                             sinon,

avec r^2 = (x-0.5)^2 + (y-0.5)^2 + (z-0.5)^2, psi = -5 au bord, f = 0.

Lois : version « current » de physical.py (g1 = 1 + e(Theta),
Theta = theta_r + (theta_s - theta_r) Se, gz = (1 + e_SL) / g1).

Usage :
    python cas_sphere.py --nx 9 --dt 0.05 --T 1 --methodes LS MS PS --M 1
    python cas_sphere.py --nx 9 --dt 0.05 --T 1 --psi_ext -100 --M 0.001 0.01
"""

import argparse
import json
import time as chrono

import numpy as np

from src.FEM.kpde3dumsh import kpde3dumsh
from src.FEM.kpde3dmass import kpde3dmass
from src.physique.physical_parallele import laws, ALPHA, N, M as M_VG, TR, TS
from solvers.linearisation import resoudre_pas_de_temps, taux_observe

PSI_BORD = -5.0


class LoisBraudeau:
    """Lois de physical.py exprimées en fonction de psi (dérivées en psi).

    Correction pour psi > 0 (zone saturée) : physical.py calcule la teneur en
    eau qui entre dans e(Theta), g1, gz et ell avec |psi|, ce qui fait
    décroître Theta, e et ell quand la pression devient positive. Ici, toutes
    les lois sont évaluées en min(psi, 0) : en zone saturée, Theta = theta_s,
    e, g1, g2, kappa et ell sont constants et leurs dérivées sont nulles.
    Pour psi <= 0, les valeurs sont exactement celles de physical.py (cas de
    la sphère inchangé)."""

    _DERIVEES = ("dg1", "d2g1", "dgz", "d2gz", "dg2", "d2g2", "khp", "khpp",
                 "ellp", "ellpp", "cp")

    def lois(self, u):
        u = np.asarray(u, dtype=float)
        q = laws(np.minimum(u, 0.0))
        sat = u > 0
        if np.any(sat):
            for k in self._DERIVEES:
                q[k] = np.where(sat, 0.0, q[k])
        return q

    def theta(self, u):
        u = np.asarray(u, dtype=float)
        se = np.where(u < 0, (1 + (ALPHA * np.abs(u))**N)**(-M_VG), 1.0)
        return TR + (TS - TR) * se

    def dtheta(self, u):
        return self.lois(u)["c"]

    def d2theta(self, u):
        return self.lois(u)["cp"]

    def coefficients(self, u):
        q = self.lois(u)
        return dict(kg1=q["kh"] * q["g1"], lg2=q["ell"] * q["g2"],
                    kdg1=q["kh"] * q["dg1"], ldg2=q["ell"] * q["dg2"],
                    g2lp=q["g2"] * q["ellp"])

    def derivees(self, u):
        """Dérivées en psi des coefficients (pour le jacobien de Newton)."""
        q = self.lois(u)
        return dict(kg1=q["khp"] * q["g1"] + q["kh"] * q["dg1"],
                    lg2=q["ellp"] * q["g2"] + q["ell"] * q["dg2"],
                    kdg1=q["khp"] * q["dg1"] + q["kh"] * q["d2g1"],
                    ldg2=q["ellp"] * q["dg2"] + q["ell"] * q["d2g2"],
                    g2lp=q["dg2"] * q["ellp"] + q["g2"] * q["ellpp"])


def condition_initiale_sans_fente(p, psi_ext=PSI_BORD, psi_centre=-1.0):
    """Sphère pleine : psi_centre au centre, psi_ext hors de la sphère.
    Avec psi_ext = -5 et psi_centre = -1, c'est le profil de physical.py
    sans la fente."""
    x, y, z = p.T
    r2 = (x - .5)**2 + (y - .5)**2 + (z - .5)**2
    sphere = r2 <= .1
    profil = (1 - np.exp(r2 - .1)) / (1 - np.exp(-.1))
    return psi_ext + (psi_centre - psi_ext) * profil * sphere


def maillage(nx):
    p, t, *_ = kpde3dumsh(0, 1, 0, 1, 0, 1, nx, nx, nx)
    bord = np.any(np.isclose(p, 0.0) | np.isclose(p, 1.0), axis=1)
    return p, t, np.flatnonzero(bord), np.flatnonzero(~bord)


def simuler(methode, nx, dt, T, L=None, M=None, tol=1e-8, garder_etats=False,
            psi_ext=PSI_BORD, psi_centre=-1.0):
    lois = LoisBraudeau()
    p, t, ibcd, inodes = maillage(nx)
    Mm = kpde3dmass(p, t, 1.0)
    u = condition_initiale_sans_fente(p, psi_ext, psi_centre)
    u[ibcd] = psi_ext
    f = np.zeros(len(p))
    ubcd = np.full(len(ibcd), psi_ext)
    nsteps = int(round(T / dt))
    iterations, taux, etats, historiques = [], [], [u.copy()], []
    debut = chrono.perf_counter()
    for _ in range(nsteps):
        u, hist = resoudre_pas_de_temps(
            methode, p, t, ibcd, inodes, u, ubcd, f, dt, 0.0,
            L=L, M=M, tol=tol, M_masse=Mm, lois=lois)
        iterations.append(len(hist))
        taux.append(taux_observe(hist))
        historiques.append(hist)
        if garder_etats:
            etats.append(u.copy())
    duree = chrono.perf_counter() - debut
    masse_eau = float(np.ones(len(p)) @ (Mm @ lois.theta(u)))
    r = dict(methode=methode, nx=nx, dt=dt, T=T, L=L, M=M,
             psi_ext=psi_ext, psi_centre=psi_centre,
             iterations=iterations, iterations_tot=int(np.sum(iterations)),
             iterations_moy=float(np.mean(iterations)),
             taux_moy=float(np.nanmean(taux)) if np.any(np.isfinite(taux)) else None,
             psi_min=float(u.min()), psi_max=float(u.max()),
             masse_eau_finale=masse_eau, temps_s=duree,
             historiques=historiques)
    return (r, p, t, np.array(etats)) if garder_etats else r


def L_par_defaut(psi_ext=PSI_BORD):
    """sup Theta' sur [psi_ext, 0] : borne de stabilité du schéma L."""
    return float(np.max(LoisBraudeau().dtheta(-np.linspace(1e-6, -psi_ext, 200001))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nx", type=int, nargs="+", default=[9])
    ap.add_argument("--dt", type=float, nargs="+", default=[0.05])
    ap.add_argument("--T", type=float, default=1.0)
    ap.add_argument("--methodes", nargs="+", default=["LS", "MS", "PS"])
    ap.add_argument("--L", type=float, default=None)
    ap.add_argument("--M", type=float, nargs="+", default=[1.0])
    ap.add_argument("--tol", type=float, default=1e-8)
    ap.add_argument("--psi_ext", type=float, default=PSI_BORD,
                    help="psi hors de la sphère et au bord (défaut -5).")
    ap.add_argument("--psi_centre", type=float, default=-1.0)
    ap.add_argument("--sortie", default="resultats_sphere.json")
    a = ap.parse_args()
    L = a.L if a.L is not None else L_par_defaut(a.psi_ext)
    res = []
    for nx in a.nx:
        for dt in a.dt:
            for meth in a.methodes:
                for M in (a.M if meth.upper() == "MS" else [None]):
                    try:
                        r = simuler(meth, nx, dt, a.T,
                                    L=L if meth.upper() == "LS" else None,
                                    M=M, tol=a.tol, psi_ext=a.psi_ext,
                                    psi_centre=a.psi_centre)
                        print(f"{meth:3s} nx={nx:3d} dt={dt:g} "
                              f"{('L=%.3g' % L) if meth.upper()=='LS' else ('M=%g' % M if M is not None else '     ')}"
                              f"  it/pas={r['iterations_moy']:.1f} (tot {r['iterations_tot']})"
                              f"  taux={r['taux_moy']:.4f}  psi in [{r['psi_min']:.3f}, {r['psi_max']:.3f}]"
                              f"  {r['temps_s']:.1f}s")
                    except (RuntimeError, FloatingPointError) as err:
                        r = dict(methode=meth, nx=nx, dt=dt, M=M, echec=str(err))
                        print(f"{meth:3s} nx={nx:3d} dt={dt:g} M={M}  ÉCHEC : {err}")
                    res.append(r)
    with open(a.sortie, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
