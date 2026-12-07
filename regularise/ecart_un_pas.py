"""Écart entre problème régularisé et problème original sur un pas de temps
(Section « Regularized problem and computed problem », cas non dégénéré) :
infiltration dans l'argile sèche, premier pas, tau = 0.25 heure.

Pour h = 1/8 et 1/16 et eps = 1e-4 ... 1e-1 : psi (eps = 0) et psi_eps sont
calculés à partir du même psi^{n-1} ; on compare ||psi_eps - psi||_h à la
borne 2 eps ||psi_eps - psi^{n-1}||_h / m_theta, où m_theta est le minimum de
theta' sur l'intervalle des valeurs prises par psi^{n-1}, psi et psi_eps.

    python ecart_un_pas.py      (depuis le dossier regularise)
Sortie : resultats/ecart_un_pas.json
"""
import json
import numpy as np
import validation_newton_regularise as V

TAU = 0.25
res = []
for nx in (9, 17):
    c0 = V.cas(nx, 0.0, config="argile_sec")
    m = c0["op"].m
    nh = lambda w: float(np.sqrt(w @ (m * w)))
    psi, *_ = V.newton(c0, c0["u0"], TAU, tol=1e-14)
    for eps in (1e-4, 1e-3, 1e-2, 1e-1):
        c = V.cas(nx, eps, config="argile_sec")
        pe, *_ = V.newton(c, c["u0"], TAU, tol=1e-14)
        lo, hi = min(psi.min(), pe.min(), c["u0"].min()), max(psi.max(), pe.max(), c["u0"].max())
        grille = np.linspace(lo, hi, 20001)
        m_theta = float(np.min(c0["lois"].dtheta(grille)))
        ecart = nh(pe - psi)
        borne = 2 * eps * nh(pe - c["u0"]) / m_theta
        r = dict(nx=nx, h=1 / (nx - 1), eps=eps, tau=TAU, m_theta=m_theta,
                 ecart=ecart, borne=borne, rapport=ecart / borne,
                 ecart_relatif=ecart / nh(psi))
        print(json.dumps(r), flush=True)
        res.append(r)
with open(V.Path(__file__).parent / "resultats" / "ecart_un_pas.json", "w") as f:
    json.dump(res, f, indent=1)
