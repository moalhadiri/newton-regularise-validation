"""Proposition de l'optimalité : exemple à un seul sommet intérieur (carré
découpé par ses diagonales), assemblé avec la quadrature de Gauss à 3 points.
Le rapport U_i / U_{i-1}^{1+r} tend vers b r / a.

    python optimalite.py
"""
import numpy as np
# maillage : carré (-1,1)^2 découpé par ses diagonales, sommet intérieur a0 = (0,0)
P = np.array([[0,0],[1,-1],[1,1],[-1,1],[-1,-1]], float)
T = [(0,1,2),(0,2,3),(0,3,4),(0,4,1)]
g = [(1/6,1/6,2/3),(1/6,2/3,1/6),(2/3,1/6,1/6)]           # Gauss 3 points (barycentriques), poids |K|/3
def elem(t):
    X = P[list(t)]; B = np.c_[np.ones(3), X]; C = np.linalg.inv(B)   # phi_j = C[0,j]+C[1,j]x+C[2,j]z
    return abs(np.linalg.det(B))/2, C[1:,:]                          # aire, gradients (2x3)
r, c, eps, tau = 0.3, 2.0, 1e-2, 0.1
theta  = lambda u: u + c*u*abs(u)**r
dtheta = lambda u: 1 + c*(1+r)*abs(u)**r
m0 = sum(elem(t)[0] for t in T)/3
U0 = 0.5
th_eps = lambda u: theta(u) + eps*u
f1 = -th_eps(U0)/tau
def F(U):        # <F(U phi0), phi0>, kappa1 = kappaz = 1, S = 0, gravité sous forme de flux
    s = m0*(th_eps(U) - th_eps(U0))
    for t in T:
        A, G = elem(t); gp = G[:,0]                          # gradient de phi0 (sommet local 0)
        grad = U*gp
        s += tau*A*(grad[0]*gp[0] + (grad[1] + 1)*gp[1])     # flux q = (d_x psi, d_z psi + 1)
        s -= tau*f1*sum(A/3*b[0] for b in g)                 # quadrature de f1 phi0
    return s
def dF(U):
    k = sum(elem(t)[0]*(elem(t)[1][:,0]@elem(t)[1][:,0]) for t in T)
    return m0*(dtheta(U) + eps) + tau*k
print("F(0) =", F(0.0))
k = sum(elem(t)[0]*(elem(t)[1][:,0]@elem(t)[1][:,0]) for t in T)
a, b = m0*(1+eps) + tau*k, m0*c
print("limite prévue br/a =", b*r/a, " m0 =", m0, " k =", k)
U = U0
for i in range(1, 9):
    Un = U - F(U)/dF(U)
    print(i, Un, Un/U**(1+r) if U > 0 else None)
    U = Un
