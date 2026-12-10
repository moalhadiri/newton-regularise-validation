"""
Calcul du gradient d'une fonction P1 sur chaque tétraèdre.

Traduction Python de edp3dgrad.m.
"""

import numpy as np

from src.FEM.kpde3dgphi import kpde3dgphi


def edp3dgrad(p, t, u):
    """
    Calcule les trois composantes du gradient de u
    sur chaque tétraèdre.

    Parameters
    ----------
    p : ndarray, shape (np_nodes, 3)
        Coordonnées des noeuds.

    t : ndarray, shape (nt, 4)
        Connectivité des tétraèdres.

    u : ndarray, shape (np_nodes,)
        Valeurs de u aux noeuds.

    Returns
    -------
    dxu : ndarray, shape (nt,)
        Dérivée de u suivant x.

    dyu : ndarray, shape (nt,)
        Dérivée de u suivant y.

    dzu : ndarray, shape (nt,)
        Dérivée de u suivant z.
    """

    p = np.asarray(p, dtype=float)
    t = np.asarray(t, dtype=int)
    u = np.asarray(u, dtype=float).reshape(-1)

    # MATLAB :
    # it1=t(:,1);
    # it2=t(:,2);
    # it3=t(:,3);
    # it4=t(:,4);

    it1 = t[:, 0]
    it2 = t[:, 1]
    it3 = t[:, 2]
    it4 = t[:, 3]

    # MATLAB :
    # ut1=u(it1);
    # ut2=u(it2);
    # ut3=u(it3);
    # ut4=u(it4);

    ut1 = u[it1]
    ut2 = u[it2]
    ut3 = u[it3]
    ut4 = u[it4]

    # MATLAB :
    # [~,g1,g2,g3,g4]=kpde3dgphi(p,t);

    _, g1, g2, g3, g4, _ = kpde3dgphi(p, t)

    # MATLAB :
    # dxu = ut1.*g1(:,1)+ut2.*g2(:,1)
    #      +ut3.*g3(:,1)+ut4.*g4(:,1);

    dxu = (
        ut1 * g1[:, 0]
        + ut2 * g2[:, 0]
        + ut3 * g3[:, 0]
        + ut4 * g4[:, 0]
    )

    # MATLAB :
    # dyu = ut1.*g1(:,2)+ut2.*g2(:,2)
    #      +ut3.*g3(:,2)+ut4.*g4(:,2);

    dyu = (
        ut1 * g1[:, 1]
        + ut2 * g2[:, 1]
        + ut3 * g3[:, 1]
        + ut4 * g4[:, 1]
    )

    # MATLAB :
    # dzu = ut1.*g1(:,3)+ut2.*g2(:,3)
    #      +ut3.*g3(:,3)+ut4.*g4(:,3);

    dzu = (
        ut1 * g1[:, 2]
        + ut2 * g2[:, 2]
        + ut3 * g3[:, 2]
        + ut4 * g4[:, 2]
    )

    return dxu, dyu, dzu