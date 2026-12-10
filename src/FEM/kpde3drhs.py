"""
Assemblage du second membre pour les éléments finis P1 en 3D.

Traduction Python de kpde3drhs.m.
"""

import numpy as np

from src.FEM.kpde3dgphi import kpde3dgphi


def kpde3drhs(p, t, f):
    """
    Assemble le second membre P1.

    Parameters
    ----------
    p : ndarray, shape (np_nodes, 3)
        Coordonnées des noeuds.

    t : ndarray, shape (nt, 4)
        Sommets des tétraèdres.

    f : scalar or ndarray
        Terme source :
        - scalaire ;
        - longueur np_nodes : défini aux noeuds ;
        - longueur nt : défini sur les tétraèdres.

    Returns
    -------
    b : ndarray, shape (np_nodes,)
        Second membre global.
    """

    p = np.asarray(p, dtype=float)
    t = np.asarray(t, dtype=int)
    f = np.asarray(f, dtype=float).reshape(-1)

    np_nodes = p.shape[0]
    nt = t.shape[0]

    # =========================================================
    # 1. Valeur de f sur chaque tétraèdre
    # =========================================================

    # MATLAB :
    # if (m1==1 || m1==nt)
    #     ff = f;
    # else
    #     ff = (f(t(:,1))+...+f(t(:,4)))/4;
    # end

    if f.size == 1:
        ff = np.full(nt, f[0], dtype=float)

    elif f.size == nt:
        ff = f.copy()

    elif f.size == np_nodes:
        ff = (
            f[t[:, 0]]
            + f[t[:, 1]]
            + f[t[:, 2]]
            + f[t[:, 3]]
        ) / 4.0

    else:
        raise ValueError(
            f"f doit être un scalaire ou un vecteur "
            f"de longueur np={np_nodes} ou nt={nt}."
        )

    # =========================================================
    # 2. Volume des tétraèdres
    # =========================================================

    vol, _, _, _, _, _ = kpde3dgphi(p, t)

    # MATLAB :
    # ff = ff .* vol / 4;

    ff = ff * vol / 4.0

    # =========================================================
    # 3. Assemblage du second membre
    # =========================================================

    b = np.zeros(np_nodes, dtype=float)

    # MATLAB :
    # for i=1:4
    #     b=b+sparse(t(:,i),1,ff,np,1);
    # end

    for i in range(4):
        np.add.at(b, t[:, i], ff)

    return b