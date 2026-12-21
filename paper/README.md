# Paper examples

The studies used in the paper live in [`experiments/`](experiments/), with one
runnable module per study. Each file contains the problem setup, solver calls,
checks and figure/table generation. Shared output and plotting utilities are in
the files whose names start with `_`.

Install JAXIGA and Matplotlib from the repository root. The full set of
examples also uses Gmsh, VTK output and PyVista.

```bash
python -m pip install -e . matplotlib
# Include the optional dependencies for the full driver
python -m pip install -e '.[post,plot,gmsh]'
```

Run a single example from the repository root:

```bash
python -m paper.experiments.method_comparison
```

The driver can select a single example or run all 18 registered modules.

```bash
python paper/generate_results.py --list
python paper/generate_results.py --example method_comparison
python paper/generate_results.py
```

`--help` shows usage without running a study. To run from another directory,
use the absolute path to `paper/generate_results.py`. If you have not installed
the library, set `PYTHONPATH` to the absolute path of the repository's `src/`.

## Suggested reading order

Start with `poisson_problem` in
[`poisson_convergence.py`](experiments/poisson_convergence.py). It shows the
basic sequence: create a geometry, build a function space, prescribe boundary
conditions and define a source. For a small first solve, run this from the
repository root:

```python
import jaxiga as jx
from paper.experiments.poisson_convergence import poisson_problem

problem, exact = poisson_problem(dim=2, deg=2, refine=2)
solution = jx.solve(problem, params={"a0": 1.0})
print("Relative L2 error:", jx.errornorm(solution, exact, "L2"))
```

Then read `method_comparison.py` to see how the same problem can use three
solution methods. The inverse and adaptive examples build on that workflow.
Importing an example does not execute its study.

| Module in `paper.experiments` | What it demonstrates |
| --- | --- |
| [`poisson_convergence`](experiments/poisson_convergence.py) | Manufactured solutions and convergence in 1D, 2D and 3D |
| [`imported_geometry`](experiments/imported_geometry.py) | All-quad perforated CAD plate and all-hex native NURBS connecting rod; mesh and cell-average stress |
| [`method_comparison`](experiments/method_comparison.py) | Galerkin, energy minimisation and collocation on the same problem |
| [`plate_with_hole`](experiments/plate_with_hole.py) | Linear elasticity, the Kirsch solution, adaptivity and independent reference solvers |
| [`differentiability`](experiments/differentiability.py) | Material, source and geometry gradients checked against finite differences |
| [`implicit_differentiation`](experiments/implicit_differentiation.py) | Adjoint gradients across methods, including nonlinear collocation |
| [`darcy_inverse`](experiments/darcy_inverse.py) | Recovering permeability from pressure measurements |
| [`full_waveform_inversion`](experiments/full_waveform_inversion.py) | Recovering a stiffness inclusion through a time integration loop |
| [`adaptive_lshape`](experiments/adaptive_lshape.py) | Local refinement around a corner singularity |
| [`kirchhoff_plate`](experiments/kirchhoff_plate.py) | Fourth-order plate bending with smooth splines |
| [`kirchhoff_love_shell`](experiments/kirchhoff_love_shell.py) | Kirchhoff–Love shell: flat-plate consistency and the Scordelis–Lo roof |
| [`capabilities`](experiments/capabilities.py) | Matrix-free and chunked assembly, batching and dynamics |
| [`phase_field`](experiments/phase_field.py) | Brittle fracture in a notched plate under tension |
| [`adaptive_fracture`](experiments/adaptive_fracture.py) | Crack-following refinement compared with predefined meshes |
| [`fracture_3d`](experiments/fracture_3d.py) | A notched 3D specimen and its two-dimensional limits |
| [`fracture_3d_render`](experiments/fracture_3d_render.py) | 3D views of the notched specimen (needs PyVista; runs `examples/phase_field/adaptive_fracture.py` with VTK output) |
| [`linear_solver_3d`](experiments/linear_solver_3d.py) | Sparse direct versus conjugate-gradient solvers |
| [`timings`](experiments/timings.py) | Setup, solve, compilation and differentiation costs |

These modules retain the paper's mesh sizes and parameter sweeps. A full study
can take substantially longer than the small solve above. Fresh fracture runs
can take hours on a GPU, and the 3D cases need substantial memory.

The [standalone L-shape example](../examples/adaptive/Poisson2D_LShape_adaptive.py)
uses `DirichletBC(..., projection="l2")` and 16 adaptive solves at each
degree. The estimator omits the boundary error. The paper module also
runs the control-point sampling comparison. On each finest projected
uniform mesh it integrates the same solution with the default `p + 3`
Gauss points per direction and again with twelve points. The Darcy
experiment reports both a domain integral and a separate relative error on
the 39 × 39 interior grid.

The linear collocation rows in `method_comparison` measure forward errors.
The JSON records both the equation residual and the stationarity norm.
On fine meshes the latter can exceed the default tolerance even for a
small equation residual. Use `implicit_differentiation` for the separate
adjoint checks, which require converged stationary points.

The [supplementary fracture checks](experiments/fracture_checks.py) run
separately. The 2D command measures damage decreases during each load
increment. The 3D command compares the block and the scaled planar limits
with matching supports at `ell = 1/16`. Use `3d-free` for the minimal pins
alone. The finer rendered block uses `ell = 1/32` and a refinement buffer
of `1.5 * ell`. The coarser comparisons use `ell` as the buffer.

```bash
python -m paper.experiments.fracture_checks 2d
python -m paper.experiments.fracture_checks 3d
```

The manuscript and the MNIST inverse experiment are maintained outside
this driver. The repository does not include the MNIST scripts or raw runs.

## Outputs and cached results

All output locations are relative to `paper/`, regardless of the working
directory:

- `tables/*.tex` and `figures/*.pdf`: the study's paper tables and figures.
- `results/<example>.json`: results and environment provenance from a single
  example, written by either single-example command above. These local run
  summaries are ignored by Git.
- `results_summary.json` and `tables/provenance.tex`: written only by a complete
  run of `generate_results.py`.
- `figdata/*.json` and `figdata/*.npz` hold locally generated simulation results
  and plotting arrays. The first run computes them. Later
  runs reuse them unless `JAXIGA_RECOMPUTE_FIGURES=1` is set.

Individual examples regenerate their own tables and figures. The complete
summary keeps the provenance and data of the last full run, so individual
results can be newer. Use the per-example JSON when checking a rerun.
The manuscript figures use a one-point crop margin, as in
`pdfcrop --margins 1 input.pdf output.pdf`.
To recompute a fracture study, set the following environment variable.

```bash
JAXIGA_RECOMPUTE_FIGURES=1 python -m paper.experiments.adaptive_fracture
```

For the imported plate and connecting rod use
`python -m paper.experiments.imported_geometry`. A fresh solve needs the
`gmsh` extra. On macOS use `OMP_NUM_THREADS=1`. The standalone examples
also export VTK for ParaView.

## Plate benchmark

Run these commands from the repository root. The first needs only the Python
standard library. The second runs the JAXIGA plate study and uses the
supplied sweeps to draw the work–precision plot and write the table.

```bash
python paper/matched_solvers_table.py
python -m paper.experiments.plate_with_hole
```

| Input under `paper/` | Measurement |
|---|---|
| `machine_timings.json` | JAXIGA on EPYC 7J13 and A100, 18 meshes per backend, five timed repetitions per route |
| `fenicsx_reference.json` | FEniCSx on CPU with MUMPS analysis reuse, including the fine probe solution |
| `jaxfem_reference.json` | JAX-FEM on GPU with Jacobi-preconditioned BiCGSTAB |
| `results/solver_matched_epyc/fenicsx_*_fresh.json` | CPU SuperLU and Jacobi CG, plus a separate MUMPS run with fresh analysis |
| `results/solver_matched_epyc/jaxfem_*.json` | CPU SuperLU and Jacobi CG on CPU and GPU |
| `plate_gauge_check.json` | Effect of removing rigid motions from the displacement error |

Each cell gives the fastest median among meshes with relative displacement
error strictly below the target. A dash means no mesh reached that target.
The requested CG tolerance is distinct from the recomputed residual. The
archived JAX-FEM CG sweeps omit those residuals. The archived JAXIGA sweeps
store one error per mesh and the difference between solutions. New runs
record the JAX-FEM CG residuals and JAXIGA errors for each solver route.

### Repeating the measurements

Use a separate working copy for new timings. Repeat all sweeps on the same
machine before comparing them. The archived plate runs used JAX 0.12.1.
The repository's CPU development lock file pins JAX 0.11.1. The
[JAX-FEM environment](jaxfem-environment.yml) pins its own dependencies
and JAX-FEM revision. FEniCSx needs a separate DOLFINx interpreter with
PETSc, MUMPS and SuperLU.

For a quick CPU check, write to temporary files so the full sweeps stay intact.

```bash
mamba env create -f paper/jaxfem-environment.yml
python paper/reference_machine.py /tmp/jaxiga-cpu.json --backend cpu --max-refine 1
JAX_PLATFORMS=cpu JAXFEM_LINEAR=cg conda run -n jaxfem-benchmark \
  python paper/reference_jaxfem.py /tmp/jaxfem-cpu.json --quick
```

For the complete sweeps, set `JAXIGA_FENICSX_PYTHON` and
`JAXIGA_JAXFEM_PYTHON` to the two Python executables. The last command
regenerates both default references and the JAXIGA CPU and GPU sweeps.
It requires a CUDA GPU and a CUDA-enabled JAX installation in both JAX
environments. Leave the two interpreter variables unset to reuse the
supplied references.

```bash
out=paper/results/solver_matched_epyc
for solver in superlu cg mumps; do
  FENICSX_SOLVER="$solver" FENICSX_FACTOR=fresh FENICSX_REFERENCE=0 \
    "$JAXIGA_FENICSX_PYTHON" paper/reference_fenicsx.py "$out/fenicsx_${solver}_fresh.json"
done
for solver in superlu cg; do
  JAX_PLATFORMS=cpu JAXFEM_LINEAR="$solver" "$JAXIGA_JAXFEM_PYTHON" \
    paper/reference_jaxfem.py "$out/jaxfem_${solver}_cpu.json"
done
JAX_PLATFORMS=cuda JAXFEM_LINEAR=cg "$JAXIGA_JAXFEM_PYTHON" \
  paper/reference_jaxfem.py "$out/jaxfem_cg_gpu.json"
JAXIGA_REMEASURE_MACHINE=1 python -m paper.experiments.plate_with_hole
```
