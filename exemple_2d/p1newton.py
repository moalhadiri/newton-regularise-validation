"""
Vérification numérique indépendante de la démonstration (article Newton, modèle déformable).
Discrétisation P1 en 2D (x = direction horizontale, y = z verticale), masse condensée
pour le stockage, quadrature de Gauss à 6 points (degré 4, poids positifs) pour le flux
et le terme volumique : c'est exactement la formulation (F) de l'article.
"""
import numpy as np

# ---------------------------------------------------------------- maillage
def mesh(N):
    xs = np.linspace(0, 1, N + 1)
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    P = np.c_[X.ravel(), Y.ravel()]
    idx = lambda i, j: i * (N + 1) + j
    T = []
    for i in range(N):
        for j in range(N):
            a, b, c, d = idx(i, j), idx(i + 1, j), idx(i + 1, j + 1), idx(i, j + 1)
            T += [[a, b, c], [a, c, d]]
    T = np.array(T)
    v0, v1, v2 = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]
    A = 0.5 * np.abs((v1[:, 0] - v0[:, 0]) * (v2[:, 1] - v0[:, 1]) - (v2[:, 0] - v0[:, 0]) * (v1[:, 1] - v0[:, 1]))
    # gradients des fonctions de base (constants par élément) : G[K, a, :]
    G = np.zeros((len(T), 3, 2))
    for K in range(len(T)):
        M = np.c_[np.ones(3), P[T[K]]]
        C = np.linalg.inv(M)          # colonnes : coefficients des fonctions de base
        G[K] = C[1:, :].T
    dirichlet = np.isclose(P[:, 1], 0.0)   # bord z = 0
    free = ~dirichlet
    m = np.zeros(len(P))
    for a in range(3):
        np.add.at(m, T[:, a], A / 3.0)     # masse condensée m_k = |omega_k|/(d+1)
    h = np.sqrt(2.0) / N                   # diamètre des éléments
    return dict(P=P, T=T, A=A, G=G, free=free, m=m, h=h, N=N)

# quadrature de Gauss à 6 points, degré 4, poids positifs (somme = 1)
_a, _b = 0.445948490915965, 0.091576213509771
QL = np.array([[_a, _a, 1 - 2 * _a], [_a, 1 - 2 * _a, _a], [1 - 2 * _a, _a, _a],
               [_b, _b, 1 - 2 * _b], [_b, 1 - 2 * _b, _b], [1 - 2 * _b, _b, _b]])
QW = np.array([0.223381589678011] * 3 + [0.109951743655322] * 3)

# ---------------------------------------------------------------- lois synthétiques (H1)-(H2), r = 1
class LoisLisses:
    r = 1.0
    th = staticmethod(lambda u: 0.3 + 0.2 * np.tanh(u))
    dth = staticmethod(lambda u: 0.2 * (1 - np.tanh(u) ** 2))
    k1 = staticmethod(lambda u: 1.0 + 0.3 * np.sin(u))
    dk1 = staticmethod(lambda u: 0.3 * np.cos(u))
    kz = staticmethod(lambda u: 1.2 + 0.4 * np.cos(u))
    dkz = staticmethod(lambda u: -0.4 * np.sin(u))
    kt1 = staticmethod(lambda u: 0.5 * np.cos(2 * u))
    dkt1 = staticmethod(lambda u: -np.sin(2 * u))
    ktz = staticmethod(lambda u: 0.1 + 0.3 * np.sin(u))
    dktz = staticmethod(lambda u: 0.3 * np.cos(u))
    # constantes des hypothèses
    gamma_th = 0.4 * 2 / (3 * np.sqrt(3))   # sup|theta''|
    gamma_k = 2.0                            # max des constantes de Lipschitz des dérivées
    C1 = 1.6
    Dm = 0.7

class LoisHolder(LoisLisses):
    """theta' hölderienne d'ordre r en 0 seulement (les autres lois restent lisses)."""
    def __init__(self, r, c=0.3):
        self.r, self.c = r, c
        self.gamma_th = None   # calculée plus bas pour l'intervalle utile
    def th(self, u):
        s = np.where(np.real(u) >= 0, 1.0, -1.0)
        return 0.3 + 0.2 * np.tanh(u) + self.c * s * (s * u) ** (1 + self.r)
    def dth(self, u):
        return 0.2 * (1 - np.tanh(u) ** 2) + self.c * (1 + self.r) * np.abs(u) ** self.r

# ---------------------------------------------------------------- assemblage
def _champs(msh, U):
    T, G = msh["T"], msh["G"]
    UK = U[T]                                   # (nK,3)
    grad = np.einsum("ka,kad->kd", UK, G)       # (nK,2)
    uq = UK @ QL.T                              # (nK,6) valeurs aux points de quadrature
    return UK, grad, uq

def residu(msh, L, U, Uold, tau, eps, src=None):
    """Vecteur F(U) sur tous les noeuds (seules les composantes libres comptent)."""
    T, A, G, m = msh["T"], msh["A"], msh["G"], msh["m"]
    UK, grad, uq = _champs(msh, U)
    gx, gz = grad[:, 0][:, None], grad[:, 1][:, None]
    qx = L.k1(uq) * gx                           # flux horizontal aux points (nK,6)
    qz = L.kz(uq) * (gz + 1.0)                   # flux vertical
    S = L.kt1(uq) * gx ** 2 + L.ktz(uq) * (gz + 1.0) * gz
    w = QW[None, :] * A[:, None]
    Qx = (w * qx).sum(1); Qz = (w * qz).sum(1)  # intégrales des flux par élément
    R = np.zeros(len(U), dtype=np.result_type(U, float))
    for a in range(3):
        contrib = tau * (Qx * G[:, a, 0] + Qz * G[:, a, 1] + (w * S * QL[None, :, a]).sum(1))
        np.add.at(R, T[:, a], contrib)
    R += m * (L.th(U) + eps * U - L.th(Uold) - eps * Uold)
    if src is not None:
        R -= src
    return R

def jacobien(msh, L, U, tau, eps):
    """Matrice de J(U) donnée par la formule (8)-(9) de l'article, sur tous les noeuds."""
    T, A, G, m = msh["T"], msh["A"], msh["G"], msh["m"]
    n = len(U)
    UK, grad, uq = _champs(msh, U)
    gx, gz = grad[:, 0][:, None], grad[:, 1][:, None]
    w = QW[None, :] * A[:, None]
    J = np.zeros((n, n))
    for a in range(3):
        for b in range(3):
            lb = QL[None, :, b]; la = QL[None, :, a]
            Gbx, Gbz = G[:, b, 0][:, None], G[:, b, 1][:, None]
            Gax, Gaz = G[:, a, 0][:, None], G[:, a, 1][:, None]
            val = (L.dk1(uq) * lb * gx * Gax + L.k1(uq) * Gbx * Gax
                   + L.dkz(uq) * lb * (gz + 1) * Gaz + L.kz(uq) * Gbz * Gaz
                   + (L.dkt1(uq) * lb * gx ** 2 + 2 * L.kt1(uq) * gx * Gbx
                      + L.dktz(uq) * lb * (gz + 1) * gz + L.ktz(uq) * (2 * gz + 1) * Gbz) * la)
            np.add.at(J, (T[:, a], T[:, b]), tau * (w * val).sum(1))
    J[np.diag_indices(n)] += m * (L.dth(U) + eps)
    return J

def matrices_normes(msh):
    """Masse condensée ML (diagonale), masse exacte M et raideur K."""
    T, A, G, m = msh["T"], msh["A"], msh["G"], msh["m"]
    n = len(m)
    K = np.zeros((n, n)); M = np.zeros((n, n))
    for a in range(3):
        for b in range(3):
            np.add.at(K, (T[:, a], T[:, b]), A * (G[:, a, :] * G[:, b, :]).sum(1))
            np.add.at(M, (T[:, a], T[:, b]), A * (2.0 if a == b else 1.0) / 12.0)
    return np.diag(m), M, K

def normes_reste(msh, eta, r):
    """Sigma_theta, N_r, P, Q de la démonstration, calculés avec la même quadrature."""
    T, A, G, m = msh["T"], msh["A"], msh["G"], msh["m"]
    UK, grad, uq = _champs(msh, eta)
    w = QW[None, :] * A[:, None]
    g2 = (grad ** 2).sum(1)
    Sig = (m * np.abs(eta) ** (2 + 2 * r)).sum()
    Nr = (w * np.abs(uq) ** (2 + 2 * r)).sum()
    P = (w * uq ** 2 * g2[:, None]).sum()
    Q = (A * g2 ** 2).sum()
    return Sig, Nr, P, Q

def grad_inf(msh, U):
    _, grad, _ = _champs(msh, U)
    return np.sqrt((grad ** 2).sum(1)).max()
