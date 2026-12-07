# Newton method for a Richards model in deformable porous media

Supplementary code for the article *Convergence of Newton's method for a
Richards model in deformable porous media discretized by P1 finite elements*
(A. Moelevou).

The repository contains the two-dimensional examples, the three-dimensional
P1 finite element implementation, numerical validation scripts, and the
stored numerical results used to produce the tables and figures.
The regularization is `theta_eps(psi) = theta(psi) + eps * psi`;
`eps = 0` recovers the original problem.

## Contents

| Path | Description |
| --- | --- |
| `reproduire.py` | Commands associated with the tables and figures of the article |
| `exemple_2d/` | Two-dimensional examples and observed convergence orders |
| `regularise/` | Numerical validation of the regularized Newton method |
| `regularise/resultats/` | Stored reference results in JSON format |
| `solvers/newton_exact.py` | Newton method with the exact discrete Jacobian |
| `solvers/linearisation.py` | Linearization routines and validation laws |
| `src/FEM/` | Three-dimensional P1 finite element mesh and assembly routines |
| `src/models/` | Constitutive laws and derivatives |
| `src/physique/` | Physical parameters and constitutive relations |
| `adaptatif/` | Test configurations and supporting solver routines |
| `cas_sphere.py` | Spherical wet-region configuration |

## Installation

Use Python 3.10 or later. From the root of this repository, install the
dependencies:

```console
python -m pip install -r requirements.txt
```

The numerical dependencies are NumPy, SciPy, and Matplotlib.

## Reproduction

Run every command below from the root of the repository, where
`reproduire.py` and `requirements.txt` are located.

List all available targets and the underlying commands:

```console
python reproduire.py
```

Regenerate the figures using the supplied JSON results, without rerunning
the numerical simulations:

```console
python reproduire.py figures
```

This creates PDF figures in `figures/` (French labels) and `figures_en/`
(English labels). These directories are generated on demand.

Run the two-dimensional examples:

```console
python reproduire.py ordres_2d optimalite optimalite_conductivite
```

Other targets include:

| Target | Calculation |
| --- | --- |
| `taumax` | Largest admissible time step in the water-table test |
| `nappe` | Mesh dependence in the water-table test |
| `donnee_reguliere` | Smooth initial datum |
| `ordres_3d` | Observed convergence orders in three dimensions |
| `argile_seche` | Infiltration into dry clay |
| `espace_temps` | Simultaneous refinement in space and time |
| `ecart_eps` | Difference between regularized and original solutions |
| `newton_inexact` | Inexact Newton method using preconditioned GMRES |
| `branches` | Constitutive-law branch crossings during Newton iterations |
| `verifications_H4p` | Jacobian signs and nodal consistency |
| `norme_max` | Maximum-norm errors of the Newton iterates |
| `ecart_un_pas` | One-step regularization error |
| `residu` | Nonlinear residual at the stopping criterion |

For example:

```console
python reproduire.py ecart_un_pas
```

Several targets accept multiple mesh levels and run for hours on fine
three-dimensional meshes. See the descriptions printed by `reproduire.py`.
Commands that recompute an experiment write to `regularise/resultats/`
and can replace the corresponding supplied JSON files; keep a copy if
comparing newly computed results with the stored reference results.

The `regularise/test_newton_inexact.py` file is a numerical experiment
invoked by `python reproduire.py newton_inexact`, rather than a pytest test.

## Reference results

The JSON files supplied with the original supplementary archive are retained.
Computation times depend on the machine, numerical-library versions, and
thread settings. Table and section numbers in `reproduire.py` refer to the
manuscript version associated with the supplementary archive.

## Checks performed on the prepared package

Checked with Python 3.13.15, NumPy 2.5.3, SciPy 1.18.1, and Matplotlib 3.11.2.
The following commands completed successfully:

```console
python reproduire.py ordres_2d optimalite optimalite_conductivite ecart_un_pas
python reproduire.py verifications_H4p
python reproduire.py figures
```

All 61 Python files passed syntax parsing and all 28 stored JSON files were
read successfully. Figure generation produced six PDFs per language.
The full set of long-running simulations was not rerun.
