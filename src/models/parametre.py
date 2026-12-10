"""
Paramètres physiques du modèle.

Traduction Python de parametre.m.
"""


def parametre(interactif=True):
    """
    Retourne les paramètres de référence du modèle.

    Le paramètre `interactif` est conservé pour respecter
    l'interface MATLAB fournie, mais il n'est pas utilisé
    dans la version MATLAB actuelle.
    """

    # =========================================================
    # ÉCHANTILLON DE RÉFÉRENCE
    # =========================================================

    Theta_r = 0.0
    Theta_s = 1.26

    alpha_0 = 0.0262
    n = 2.088
    Ks = 0.0095

    m = 1.0 - 1.0 / n

    # =========================================================
    # Paramètres de la courbe de retrait de Braudeau
    # =========================================================

    Theta_SL = 0.191
    e_SL = 0.32

    Theta_AE = 0.37
    e_AE = 0.42

    Theta_LM = 1.15
    e_LM = 1.221

    Theta_MS = 1.195
    e_MS = 1.276

    Kr = 1.039
    K0 = 1.134

    # =========================================================
    # Même ordre de sortie que MATLAB
    # =========================================================

    return (
        Theta_SL,
        e_SL,
        Theta_AE,
        e_AE,
        Theta_LM,
        e_LM,
        Theta_MS,
        e_MS,
        alpha_0,
        Kr,
        K0,
        Theta_r,
        Theta_s,
        n,
        m,
        Ks,
    )