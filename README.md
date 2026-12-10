# newton-regularise-validation

Code and data for the article

> A. Moelevou, *Convergence of Newton's method for a Richards model in
> deformable porous media discretized by P1 finite elements*.

The code computes every table and figure of the article and of its
supplementary material.

## Requirements

Python 3.10 or later, with NumPy, SciPy and Matplotlib:

    pip install -r requirements.txt

## Usage

Run the commands from the root of the repository.

    python reproduire.py              # list of the targets and their commands
    python reproduire.py taumax       # rerun one target
    python reproduire.py figures      # redraw all the figures from the stored results

The raw results used in the article are stored in `regularise/resultats`
and `regularise/non_structure/resultats`, so `figures` redraws every figure
without recomputing. Some targets take several hours (see the list).

## Contents

| Folder | Content |
|---|---|
| `exemple_2d/` | two-dimensional example with imposed solution (Section 10), optimality examples |
| `regularise/` | three-dimensional deformable model: tests of Sections 7 and 11 and of the supplementary material |
| `regularise/non_structure/` | unstructured Delaunay meshes (Table 9) |
| `solvers/` | Newton's method with exact Jacobian (`newton_exact.py`), laws of the 3D model (`lois3d.py`) |
| `src/FEM/` | P1 assembly routines (mass, stiffness, right-hand side, meshes) |
| `src/models/`, `src/physique/` | van Genuchten–Mualem laws and Braudeau shrinkage curve of the clay |
| `cas_sphere.py` | Braudeau laws written as functions of the pressure |
