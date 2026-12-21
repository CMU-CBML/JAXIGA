"""GPU CG solve of the FEniCSx plate systems with PETSc's CUDA backend.

The CUDA builds of PETSc on conda-forge are linked against OpenMPI and cannot
be installed together with DOLFINx 0.9, so the FEniCSx GPU timing is split in
two steps:

1. ``FENICSX_EXPORT=<dir> python paper/reference_fenicsx.py ...`` (CPU
   DOLFINx env) writes each assembled system (matrix, right-hand side, direct
   solution) and its CPU assembly time;
2. this script (an env with a CUDA PETSc and petsc4py of the same PETSc
   version) times the solve on the GPU with the solver of
   ``FENICSX_SOLVER=cg_gpu``: Jacobi-preconditioned CG stopped at an
   unpreconditioned relative residual of 1e-12, aijcusparse matrix, CUDA
   vectors.

Every timed solve copies the host matrix and right-hand side to the device
and the solution back, as ``cg_gpu`` in reference_fenicsx.py does (DOLFINx
assembles on the CPU). The estimate adds the CPU assembly median to the
GPU transfer-and-solve median. No end-to-end sample was measured. The
displacement errors and full CPU timing samples belong to the exported
reference solution and are retained separately.

    python paper/petsc_gpu_solve.py <export dir> <output.json>
"""
from __future__ import annotations

import glob
import json
import os
import sys
import time

import numpy as np
import petsc4py

# single process: GPU-aware MPI is not needed (the conda-forge OpenMPI is
# not built with CUDA support, which PETSc otherwise refuses at start-up)
petsc4py.init(sys.argv[:1] + ["-use_gpu_aware_mpi", "0"])
from petsc4py import PETSc  # noqa: E402

REPEATS = 5
OPTIONS = {"ksp_type": "cg", "pc_type": "jacobi", "ksp_rtol": 1e-12,
           "ksp_atol": 0.0, "ksp_norm_type": "unpreconditioned",
           "ksp_max_it": 1000000}


def solve(stem):
    with open(stem + ".json") as fh:
        rec = json.load(fh)
    viewer = PETSc.Viewer().createBinary(stem + ".petsc", "r")
    A = PETSc.Mat().load(viewer)
    b = PETSc.Vec().load(viewer)
    x_direct = PETSc.Vec().load(viewer)
    viewer.destroy()
    x = b.duplicate()

    opts = PETSc.Options()
    for k, v in OPTIONS.items():
        opts[f"gpu_{k}"] = v
    ksp = PETSc.KSP().create()
    ksp.setOptionsPrefix("gpu_")
    ksp.setFromOptions()

    def run():
        Ad = A.convert("aijcusparse", PETSc.Mat())   # new device copy (out=None converts in place)
        bd, xd = Ad.createVecRight(), Ad.createVecLeft()
        b.copy(bd)
        ksp.setOperators(Ad)
        ksp.solve(bd, xd)
        xd.copy(x)                               # device -> host (synchronizes)
        x.getArray(readonly=True)
        op_type = Ad.getType()
        Ad.destroy()
        bd.destroy()
        xd.destroy()
        return op_type

    op_type = run()                              # warm-up (CUDA context, cuSPARSE)
    if "cusparse" not in op_type:
        raise RuntimeError(f"operator type {op_type} is not a CUDA matrix")
    times = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        run()
        times.append(time.perf_counter() - t0)
    if ksp.getConvergedReason() <= 0:
        raise RuntimeError(f"KSP did not converge ({ksp.getConvergedReason()})")

    r = b.duplicate()
    A.mult(x, r)
    r.axpy(-1.0, b)
    d = x.copy()
    d.axpy(-1.0, x_direct)
    gpu = float(np.median(times))
    out = {k: rec[k] for k in ("degree", "nth", "nt", "cells", "dofs", "pins", "assemble")}
    out.update({
        "cpu_reference": rec,
        "estimated_total": rec["assemble"] + gpu,
        "time_gpu_solve": gpu,
        "time_gpu_solve_runs": times,
        "solver": "cg_gpu",
        "factor": "n/a",
        "iterations": int(ksp.getIterationNumber()),
        "residual": float(r.norm() / b.norm()),
        "diff_to_direct": float(d.norm() / x_direct.norm()),
        "operator_type": op_type,
    })
    return out


def main(export_dir, path):
    stems = sorted(p[:-len(".petsc")] for p in glob.glob(os.path.join(export_dir, "*.petsc")))
    stems.sort(key=lambda s: (int(os.path.basename(s)[1]), int(s.split("_nt")[1])))
    runs = []
    for stem in stems:
        r = solve(stem)
        runs.append(r)
        print(f"  P{r['degree']} {r['dofs']:7d} dofs  assembly {r['assemble']:.4f}s  "
              f"gpu solve {r['time_gpu_solve']:.4f}s  estimated total {r['estimated_total']:.4f}s  "
              f"{r['iterations']} it  residual {r['residual']:.1e}  "
              f"diff to direct {r['diff_to_direct']:.1e}", flush=True)
    data = {
        "runs": runs,
        "solver": "cg_gpu",
        "petsc_options": OPTIONS,
        "versions": {"petsc": ".".join(map(str, PETSc.Sys.getVersion())),
                     "petsc4py": petsc4py.__version__,
                     "python": sys.version.split()[0], "numpy": np.__version__},
        "note": "assembly on the CPU (DOLFINx 0.9, see 'assemble'), "
                "transfer and CG solve on the GPU (PETSc CUDA backend)",
    }
    with open(path, "w") as fh:
        json.dump(data, fh)
    print(f"  wrote {path}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
