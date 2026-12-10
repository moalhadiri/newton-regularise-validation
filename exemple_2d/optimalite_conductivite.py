"""Optimalité de l'ordre 1 + r due à la conductivité (remarque de l'article).
Carré (-1,1)^2 découpé par ses diagonales, un seul sommet intérieur a0,
coefficients moyennés aux sommets de chaque élément (Proposition 7.2),
theta(u) = u, kappa_1 = kappa_z = kappa(u) = 1 + c (u - u*)|u - u*|^r,
S = 0, gravité sous forme de flux. La source est choisie pour que la
solution soit U = u* ; on vérifie que |W_i| / |W_{i-1}|^{1+r} tend vers
beta r u* / alpha, avec W = U - u*.

    python optimalite_conductivite.py
"""
import numpy as np

P = np.array([[0, 0], [1, -1], [1, 1], [-1, 1], [-1, -1]], float)
T = [(0, 1, 2), (0, 2, 3), (0, 3, 4), (0, 4, 1)]


def elem(t):
    X = P[list(t)]; B = np.c_[np.ones(3), X]; C = np.linalg.inv(B)
    return abs(np.linalg.det(B)) / 2, C[1:, :]            # aire, gradients des 3 fonctions de base


r, c, eps, tau, us = 0.3, 0.2, 1e-2, 0.1, 0.5
kap = lambda u: 1 + c * (u - us) * abs(u - us) ** r
dkap = lambda u: c * (1 + r) * abs(u - us) ** r
m0 = sum(elem(t)[0] for t in T) / 3
k = sum(elem(t)[0] * (elem(t)[1][:, 0] @ elem(t)[1][:, 0]) for t in T)
Up = 0.55                                                  # valeur au pas précédent (point de départ)


def flux(U):     # sum_K |K| kbar_K (grad psi + e_z) . grad phi0, kbar_K = (kappa(U) + 2 kappa(0)) / 3
    s = 0.0
    for t in T:
        A, G = elem(t); g0 = G[:, 0]
        kb = (kap(U) + 2 * kap(0.0)) / 3
        s += A * kb * (U * g0 @ g0 + g0[1])
    return s


def dflux(U):
    return sum(elem(t)[0] * (dkap(U) / 3 * (U * elem(t)[1][:, 0] @ elem(t)[1][:, 0] + elem(t)[1][1, 0])
                              + (kap(U) + 2 * kap(0.0)) / 3 * elem(t)[1][:, 0] @ elem(t)[1][:, 0]) for t in T)


f1 = (m0 * (1 + eps) * (us - Up) + tau * flux(us)) / (tau * m0)   # source : solution U = u*
G = lambda U: m0 * (1 + eps) * (U - Up) + tau * flux(U) - tau * f1 * m0
dG = lambda U: m0 * (1 + eps) + tau * dflux(U)
alpha = m0 * (1 + eps) + tau * k * (1 + 2 * kap(0.0)) / 3
beta = tau * k * c / 3
print("G(u*) =", G(us), " limite prévue beta r u*/alpha =", beta * r * us / alpha)
U = Up
for i in range(1, 9):
    Un = U - G(U) / dG(U)
    W0, W1 = U - us, Un - us
    print(i, f"{W1:.3e}", f"{abs(W1) / abs(W0) ** (1 + r):.6f}" if W0 != 0 else "")
    U = Un
    if abs(W1) < 1e-15: break
