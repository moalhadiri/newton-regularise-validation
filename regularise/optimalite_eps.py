"""Proposition 6.16 (the branch eps^(1+1/s) cannot be improved): Newton's method on the
one-vertex problem of the proof, theta(u) = eta*arctan(u/w), eta = tau, w = (tau/gamma)^(1/(1+s)),
started from U0 = 4w, root U* = 0, lambda = eps + 4 tau (mesh of the proposition, k = 4).
For each tau and 2401 values of eps, finds the threshold below which Newton's method fails,
and checks that it converges for every larger eps.

    python optimalite_eps.py
Output: resultats/optimalite_eps.json
"""
import json
from pathlib import Path
import numpy as np


def newton_converge(eps, tau, s, gamma=1.0, k=4.0, iter_max=300):
    eta = tau
    w = (eta / gamma) ** (1.0 / (1.0 + s))
    lam = eps + tau * k
    U = 4.0 * w
    for _ in range(iter_max):
        U = U - (eta * np.arctan(U / w) + lam * U) / (eta / w / (1.0 + (U / w) ** 2) + lam)
        if abs(U) < 1e-12 * w:
            return True
        if not np.isfinite(U):
            return False
    return False


if __name__ == "__main__":
    out = []
    eps_grille = np.logspace(-12, 0, 2401)
    for s in (1.0, 0.5):
        for tau in (1e-3, 1e-4, 1e-5, 1e-6):
            ok = np.array([newton_converge(e, tau, s) for e in eps_grille])
            i = int(np.argmax(ok))
            r = dict(s=s, tau=tau, eps_seuil=float(eps_grille[i]),
                     rapport=float(eps_grille[i] / tau ** (s / (1.0 + s))),
                     converge_au_dessus=bool(ok[i:].all()))
            print(r, flush=True)
            out.append(r)
    rep = Path(__file__).resolve().parent / "resultats"
    rep.mkdir(exist_ok=True)
    with open(rep / "optimalite_eps.json", "w") as f:
        json.dump(out, f, indent=1)
