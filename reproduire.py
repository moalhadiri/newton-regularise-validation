"""Commands that produce every table and figure of the article
"Convergence of Newton's method for a Richards model in deformable porous
media discretized by P1 finite elements" (A. Moelevou). Numbers refer to
the submitted version; S refers to the supplementary material.

    python reproduire.py               list of the targets and commands
    python reproduire.py taumax        rerun one target (results in regularise/resultats)
    python reproduire.py figures       redraw all the figures from the stored results

Requirements: Python >= 3.10, NumPy, SciPy, Matplotlib (requirements.txt).
The raw results used in the article are stored in regularise/resultats, so
that "figures" redraws every figure without recomputing. Times are those of
one core of an Intel Xeon at 2.1 GHz (Python 3.13, NumPy 2.5, SciPy 1.18);
targets marked (long) take several hours.
"""
import subprocess, sys
from pathlib import Path

ICI = Path(__file__).resolve().parent
V = [sys.executable, "regularise/validation_newton_regularise.py"]
I = [sys.executable, "test_newton_inexact.py"]

CIBLES = {
    "ordres_2d": ("Table 1 (Section 10, 2D example with imposed solution), a few seconds",
                  [[sys.executable, "tableau_ordres.py"]], "exemple_2d"),
    "taumax": ("Table 2 and Fig. 2 (water table test, largest time step); h = 1/32 is long",
               [V + ["taumax", "--config", "nappe", "--nx", "5", "9", "17", "25",
                     "--eps", "0", "1e-4", "1e-3", "1e-2", "0.1"],
                V + ["taumax", "--config", "nappe", "--nx", "33", "--eps", "0", "0.1", "1e-4",
                     "--sortie", "taumax_n33a"],
                V + ["taumax", "--config", "nappe", "--nx", "33", "--eps", "1e-2", "1e-3",
                     "--sortie", "taumax_n33b"]], "."),
    "nappe": ("Table 3 (water table test as a function of h)",
              [V + ["maillage", "--config", "nappe", "--nx", "5", "9", "17", "25", "--tau", "0.005",
                    "--T", "0.1", "--eps", "0.01", "--centre", "0.0"]], "."),
    "donnee_reguliere": ("Table 4 (perturbed hydrostatic water table, smooth initial datum)",
                         [V + ["maillage", "--config", "modele_hydro", "--nx", "5", "9", "17", "25",
                               "--tau", "0.005", "--T", "0.1", "--eps", "0.01", "--centre", "0.0",
                               "--sortie", "maillage_regulier"]], "."),
    "ordres_3d": ("Table 5 and Fig. 3 (observed orders on the 3D deformable model)",
                  [V + ["ordre", "--config", "modele_hydro", "--nx", "9", "17", "25", "--tau", "0.05",
                        "--eps", "1e-3", "--centre", "0.0", "--sortie", "ordre_modele"],
                   V + ["ordre", "--config", "argile_hydro", "--nx", "9", "17", "25", "--tau", "0.05",
                        "--eps", "1e-3", "--centre", "0.0", "--sortie", "ordre_argile"]], "."),
    "argile_seche": ("Fig. 4 (infiltration into the dry clay)",
                     [V + ["sec", "--nx", "9", "17", "25", "--tau", "0.5", "0.25", "--T", "10",
                           "--eps", "0", "1e-4"]], "."),
    "espace_temps": ("Table S1, Figs. S1 and S2 (dry clay, simultaneous refinement); h = 1/32 is long",
                     [V + ["espace_temps", "--config", "argile_sec", "--niveaux", "1", "2", "3", "4",
                           "--T", "1.0", "--eps", "0", "--sortie", "espace_temps_sec"]], "."),
    "ecart_eps": ("Table S4 (difference between regularized and original problems)",
                  [V + ["eps", "--config", "argile_sec", "--nx", "9", "17", "--tau", "0.25", "--T", "2.0",
                        "--eps", "0", "1e-4", "1e-3", "1e-2", "0.1", "--centre", "0.0",
                        "--sortie", "eps_sec"],
                   V + ["eps", "--config", "argile_hydro", "--nx", "9", "17", "--tau", "0.05", "--T", "0.5",
                        "--eps", "0.1", "0.01", "1e-3", "1e-4", "1e-5", "--centre", "0.0",
                        "--sortie", "eps_hydro"]], "."),
    "newton_inexact": ("Table S3 (inexact Newton method); h = 1/32 is long",
                       [I + ["argile_sec", "9", "0.05", "1.0"],
                        I + ["argile_sec", "17", "0.025", "1.0"],
                        I + ["argile_sec", "33", "0.0125", "1.0"],
                        I + ["nappe", "17", "0.005", "0.1"]], "regularise"),
    "optimalite": ("Proposition 6.3 (single-vertex example, optimality of the order 1 + r)",
                   [[sys.executable, "optimalite.py"]], "exemple_2d"),
    "optimalite_conductivite": ("Remark 6.4 (optimality through the conductivity)",
                                [[sys.executable, "optimalite_conductivite.py"]], "exemple_2d"),
    "branches": ("Table S2 (junction crossings per iteration, dry clay); h = 1/32 takes about 1 h 15",
                 [[sys.executable, "branches_iterations.py", str(l)] for l in (1, 2, 3, 4)], "regularise"),
    "verifications_H4p": ("Remark 6.7 on (H4'): signs of the Jacobian and nodal consistency, a few seconds",
                          [[sys.executable, "-m", "regularise.verifications_H4p"]], "."),
    "norme_max": ("Table 6 (Theorem 7.1, nodal errors of the Newton iterates), about 6 min",
                  [[sys.executable, "norme_max.py"]], "regularise"),
    "ecart_un_pas": ("Section S2 (one-step bound on the regularization error), a few seconds",
                     [[sys.executable, "ecart_un_pas.py"]], "regularise"),
    "residu": ("Section 11 (nonlinear residual at the stopping criterion)",
               [[sys.executable, "residu_arret.py", "nappe", "17", "0.005", "0.1", "0.01"],
                [sys.executable, "residu_arret.py", "modele_hydro", "17", "0.005", "0.1", "0.01"],
                [sys.executable, "residu_arret.py", "argile_sec", "9", "0.05", "1.0", "0"],
                [sys.executable, "residu_arret.py", "argile_sec", "17", "0.025", "1.0", "0"]], "regularise"),
    "taumax_fin": ("Table 7 (tau_max / eps, resolution 10^(1/32)) and the inverse-inequality ratio of Section 12, about 40 min",
                   [[sys.executable, "conjectures_pessimisme.py"]], "regularise"),
    "structure_signe": ("Section 11 (sign structure of the stiffness, Lemma 7.3, tau_max for the smooth datum), about 2 min",
                        [[sys.executable, "verif_structure.py"]], "regularise"),
    "constante_C2": ("Table 8 (consistency constant of Theorem 7.4, step by step), about 5 min",
                     [[sys.executable, "verif_C2.py"]], "regularise"),
    "non_structure": ("Table 9 (unstructured Delaunay meshes: sign defect and tau_max), about 2 min",
                      [[sys.executable, "etude_non_structure.py"]], "regularise/non_structure"),
    "optimalite_eps": ("Proposition 7.6 and Remark 7.7 (the branch eps^(1+1/s) cannot be improved), a few seconds",
                       [[sys.executable, "optimalite_eps.py"]], "regularise"),
    "figures": ("Figs. 1 to 4 and S1, S2 from the stored results (English in figures_en, French in figures)",
                [[sys.executable, "regularise/figures_regularise.py", "figures", "fr"],
                 [sys.executable, "regularise/figures_regularise.py", "figures_en", "en"]], "."),
}

if __name__ == "__main__":
    if len(sys.argv) == 1:
        for nom, (quoi, cmds, rep) in CIBLES.items():
            print(f"{nom:18s} {quoi}")
            for c in cmds:
                print(f"{'':18s}   (in {rep}) " + " ".join(Path(x).name if x == sys.executable else x for x in c))
        sys.exit(0)
    for nom in sys.argv[1:]:
        quoi, cmds, rep = CIBLES[nom]
        print(f"== {nom} : {quoi}", flush=True)
        for c in cmds:
            subprocess.run(c, cwd=ICI / rep, check=True)
