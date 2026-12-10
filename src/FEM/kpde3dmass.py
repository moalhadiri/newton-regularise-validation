import numpy as np
from scipy.sparse import coo_matrix, csr_matrix

from src.FEM.kpde3dgphi import kpde3dgphi


def kpde3dmass(p, t, alfa):
    """
    Assemblage de la matrice de masse P1 en 3D.

    Parameters
    ----------
    p : array_like, shape (np_nodes, 3)
        Coordonnées des noeuds.

    t : array_like, shape (nt, 4)
        Connectivité des tétraèdres.
        Indices Python : 0-based.

    alfa : float ou array_like
        - scalaire : coefficient constant
        - taille nt : coefficient défini par tétraèdre
        - taille np_nodes : coefficient défini aux noeuds

    Returns
    -------
    M : scipy.sparse.csr_matrix
        Matrice de masse.
    """

    p = np.asarray(p, dtype=float)
    t = np.asarray(t, dtype=int)

    np_nodes = p.shape[0]
    nt = t.shape[0]

    alfa = np.asarray(alfa, dtype=float)

    # Même logique que MATLAB
    if alfa.size == 1:
        c = np.full(nt, float(alfa.reshape(-1)[0]))

    elif alfa.size == nt:
        c = alfa.reshape(-1).copy()

    elif alfa.size == np_nodes:
        alfa = alfa.reshape(-1)

        c = (
            alfa[t[:, 0]]
            + alfa[t[:, 1]]
            + alfa[t[:, 2]]
            + alfa[t[:, 3]]
        ) / 4.0

    else:
        raise ValueError(
            "alfa doit être un scalaire, un vecteur de taille nt "
            "ou un vecteur de taille np."
        )

    # Volumes des tétraèdres
    vol, *_ = kpde3dgphi(p, t)

    c = c * vol / 20.0

    rows = []
    cols = []
    data = []

    # ---------------------------------------------------------
    # Termes hors diagonale
    # MATLAB :
    # M(t_i,t_j) += c
    # puis M = M + M.'
    # ---------------------------------------------------------
    for i in range(4):
        for j in range(i):
            rows.extend(t[:, i])
            cols.extend(t[:, j])
            data.extend(c)

            rows.extend(t[:, j])
            cols.extend(t[:, i])
            data.extend(c)

    # ---------------------------------------------------------
    # Diagonale : 2*c
    # ---------------------------------------------------------
    for i in range(4):
        rows.extend(t[:, i])
        cols.extend(t[:, i])
        data.extend(2.0 * c)

    M = coo_matrix(
        (data, (rows, cols)),
        shape=(np_nodes, np_nodes)
    ).tocsr()

    return M