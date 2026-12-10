"""
Assemblage de la matrice de rigidité 3D avec
trois coefficients différents.

Traduction Python de kpde3drgd.m.
"""

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix

from src.FEM.kpde3dgphi import kpde3dgphi


def kpde3drgd(p, t, nu1, nu2, nu3):
    """
    Assemble la matrice de rigidité 3D.

    Parameters
    ----------
    p : ndarray, shape (np_nodes, 3)
        Coordonnées des noeuds.

    t : ndarray, shape (nt, 4)
        Connectivité des tétraèdres.

    nu1, nu2, nu3 :
        Coefficients suivant les directions x, y et z.
        Ils peuvent être :
        - des scalaires ;
        - définis par élément (longueur nt) ;
        - définis par noeud (longueur np_nodes).

    Returns
    -------
    R : scipy.sparse.csr_matrix
        Matrice de rigidité globale.
    """

    np_nodes = p.shape[0]
    nt = t.shape[0]

    # ---------------------------------------------------------
    # Conversion en tableaux NumPy
    # ---------------------------------------------------------

    nu1 = np.asarray(nu1).reshape(-1)
    nu2 = np.asarray(nu2).reshape(-1)
    nu3 = np.asarray(nu3).reshape(-1)

    # ---------------------------------------------------------
    # 1. Vérification des tailles
    # ---------------------------------------------------------

    for name, nu in (("nu1", nu1), ("nu2", nu2), ("nu3", nu3)):
        if len(nu) not in (1, nt, np_nodes):
            raise ValueError(
                f"{name} doit être de longueur 1, np={np_nodes} "
                f"ou nt={nt}"
            )

    # ---------------------------------------------------------
    # 2. Coefficients aux centres de masse
    # ---------------------------------------------------------

    def coefficient_centre(nu):
        if len(nu) == 1:
            return np.full(nt, nu[0], dtype=float)

        if len(nu) == nt:
            return nu.astype(float)

        # nu est défini aux noeuds
        return (
            nu[t[:, 0]]
            + nu[t[:, 1]]
            + nu[t[:, 2]]
            + nu[t[:, 3]]
        ) / 4.0

    c1 = coefficient_centre(nu1)
    c2 = coefficient_centre(nu2)
    c3 = coefficient_centre(nu3)

    # ---------------------------------------------------------
    # 3. Gradients des fonctions de base
    # ---------------------------------------------------------

    vol, g1, g2, g3, g4, _ = kpde3dgphi(p, t)

    g = [g1, g2, g3, g4]

    # ---------------------------------------------------------
    # 4. Assemblage des termes sous-diagonaux
    # ---------------------------------------------------------

    R = csr_matrix((np_nodes, np_nodes), dtype=float)

    for i in range(4):
        for j in range(i):

            grad_prod = (
                c1 * g[i][:, 0] * g[j][:, 0]
                + c2 * g[i][:, 1] * g[j][:, 1]
                + c3 * g[i][:, 2] * g[j][:, 2]
            )

            valeurs = vol * grad_prod

            Rij = coo_matrix(
                (
                    valeurs,
                    (t[:, i], t[:, j]),
                ),
                shape=(np_nodes, np_nodes),
            ).tocsr()

            R = R + Rij

    # ---------------------------------------------------------
    # 5. Transposition
    # ---------------------------------------------------------

    R = R + R.T

    # ---------------------------------------------------------
    # 6. Assemblage des termes diagonaux
    # ---------------------------------------------------------

    for i in range(4):

        grad_sq = (
            c1 * g[i][:, 0] ** 2
            + c2 * g[i][:, 1] ** 2
            + c3 * g[i][:, 2] ** 2
        )

        valeurs = vol * grad_sq

        Rii = coo_matrix(
            (
                valeurs,
                (t[:, i], t[:, i]),
            ),
            shape=(np_nodes, np_nodes),
        ).tocsr()

        R = R + Rii

    return R.tocsr()