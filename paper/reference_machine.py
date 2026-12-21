"""Plate-with-a-hole timings on the machine and backend this is launched with.

Run once per backend; the backend is selected before JAX is imported, since a
process that has already initialised CUDA cannot be talked out of it:

    python3 reference_machine.py out.json --backend gpu
    python3 reference_machine.py out.json --backend cpu

The sweep covers degrees two to four and several refinement levels. Each
level records, for the selected backend:

* ``assemble``: the compiled assembly of the reduced CSR values (element
  tangents and the single scatter). The context is built before this timing,
  so it EXCLUDES the setup stage (Bezier extraction, sparsity pattern and
  scatter map) and the evaluation of the basis functions, geometry and
  quadrature weights at the quadrature points;
* ``time`` (library default route), ``time_direct`` (SuperLU on the host) and
  ``time_cg`` (Jacobi-preconditioned CG at the tolerance the default GPU route
  uses, SciPy on a CPU and JAX on an accelerator): complete ``jx.solve`` calls,
  i.e. basis evaluation, assembly, load vector, boundary conditions and the
  linear solve, excluding tracing and compilation (one warm-up call);
* every repeat (``*_runs``), so the spread is available, the relative
  residual ``|r(u)|/|r(0)|`` of each route's solution, and the number of CG
  iterations needed by SciPy's CG with the same preconditioner and tolerance;
* the assembly workload: local element entries before constraints, entries
  retained after removing constrained and padded rows/columns, and unique
  nonzeros of the reduced matrix.

All rows of one invocation share a ``run_id``, which is also written to the
provenance block together with the thread and affinity settings.
"""

import argparse
import json
import os
import platform
import subprocess
import sys
import time
import uuid

parser = argparse.ArgumentParser()
parser.add_argument("out")
parser.add_argument("--backend", choices=("cpu", "gpu"), required=True)
parser.add_argument("--max-refine", type=int, default=6)
args = parser.parse_args()

# Select CPU before importing JAX, including on hosts with a CUDA plugin.
if args.backend == "cpu":
    os.environ["JAX_PLATFORMS"] = "cpu"

import numpy as np

import jax
import jax.numpy as jnp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Refuse to measure on a backend other than the one requested. Without a usable
# CUDA plugin JAX falls back to the CPU silently, and the result would then be
# filed under "gpu" by the sweep aggregator.
_actual = jax.default_backend()
if _actual != args.backend:
    sys.exit(f"requested --backend {args.backend}, but JAX selected {_actual!r} "
             f"(devices: {jax.devices()}); refusing to record a mislabelled run")

import jaxiga as jx
from jaxiga.methods._common import build_context, residual
from jaxiga.methods.galerkin import assemble_csr_values, default_linear
from jaxiga.solvers.linear import LinearOptions

from generate_results import build_plate, plate_l2_error, strain_energies

PARAMS = {"E": 1e5, "nu": 0.3}
REPEATS = 5
DIRECT = LinearOptions(method="scipy")
# The tolerance of the default accelerator route (galerkin.default_linear).
CG = LinearOptions(method="cg", preconditioner="jacobi", tol=1e-12)
RUN_ID = f"{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}-{uuid.uuid4().hex[:8]}"


def runs_of(fn, repeats=REPEATS):
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return ts


def median_of(fn, repeats=REPEATS):
    return float(np.median(runs_of(fn, repeats)))


def timed_solve(problem, linear):
    """Warm solve times (all repeats), tracing and compilation excluded."""
    jx.solve(problem, params=PARAMS, linear=linear).u.block_until_ready()
    return runs_of(
        lambda: jx.solve(problem, params=PARAMS, linear=linear).u.block_until_ready()
    )


def relative_residual(ctx, sol):
    """``|r(u)| / |r(0)|`` on the free dofs, independent of the solver route."""
    free = ctx.dofmap.free
    r = residual(sol.u[free], PARAMS, ctx)
    r0 = residual(jnp.zeros(len(free)), PARAMS, ctx)
    return float(jnp.linalg.norm(r) / jnp.linalg.norm(r0))


def host_cg_iterations(ctx, tol=CG.tol):
    """Iterations of SciPy's Jacobi-preconditioned CG on the assembled system."""
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla

    pat = ctx.assembly
    vals = np.asarray(assemble_csr_values(ctx, PARAMS))
    n = len(ctx.dofmap.free)
    A = sp.csr_matrix((vals, np.asarray(pat.column_indices), np.asarray(pat.indptr)), shape=(n, n))
    b = -np.asarray(residual(jnp.zeros(n), PARAMS, ctx))
    M = sp.diags(1.0 / A.diagonal())
    count = [0]
    spla.cg(A, b, rtol=tol, atol=0.0, M=M, maxiter=100 * n,
            callback=lambda _: count.__setitem__(0, count[0] + 1))
    return count[0]


def assembly_counts(problem, ctx):
    """Local entries before constraints, retained entries, unique nonzeros."""
    space = problem.space
    n_loc = int(space.n_local) * int(space.vec)
    return {
        "local_entries": int(space.n_elems) * n_loc * n_loc,
        "retained_entries": int(np.count_nonzero(
            np.asarray(ctx.assembly.scatter) < ctx.assembly.nnz)),
        "nnz": int(ctx.assembly.nnz),
    }


def thread_info():
    info = {k: os.environ.get(k) for k in (
        "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "XLA_FLAGS",
        "JAX_PLATFORMS")}
    try:
        info["affinity_cpus"] = len(os.sched_getaffinity(0))
    except AttributeError:
        info["affinity_cpus"] = None
    try:
        from threadpoolctl import threadpool_info
        info["threadpools"] = [
            {k: d.get(k) for k in ("user_api", "internal_api", "num_threads")}
            for d in threadpool_info()
        ]
    except ImportError:
        info["threadpools"] = "threadpoolctl not installed"
    info["jax_cpu_devices"] = len(jax.devices("cpu"))
    return info


def cpu_model():
    try:
        with open("/proc/cpuinfo") as fh:
            for line in fh:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def gpu_model():
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True, text=True, check=True,
        ).stdout.strip().splitlines()
        return out[0] if out else "unknown"
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


# Every degree is carried the full range: the interesting part of the curve is
# where the system is large enough for the iterative route to pay, and stopping
# the lower degrees at the cross-code range would cut them off before it.
levels = [(deg, r) for deg in (2, 3, 4) for r in range(1, args.max_refine + 1)]

rows = []
for deg, refine in levels:
    problem, exact_disp, exact_stress = build_plate(deg, refine)
    ctx = build_context(problem, PARAMS)

    assemble_csr_values(ctx, PARAMS).block_until_ready()
    asm_runs = runs_of(lambda: assemble_csr_values(ctx, PARAMS).block_until_ready())

    default = default_linear(problem, n_free=len(ctx.dofmap.free))
    default_runs = timed_solve(problem, default)
    direct_runs = timed_solve(problem, DIRECT)
    cg_runs = timed_solve(problem, CG)

    sol = jx.solve(problem, params=PARAMS)
    sol_direct = jx.solve(problem, params=PARAMS, linear=DIRECT)
    sol_cg = jx.solve(problem, params=PARAMS, linear=CG)
    for route, solution in (("default", sol), ("direct", sol_direct), ("CG", sol_cg)):
        if not bool(solution.stats["converged"]):
            raise RuntimeError(f"p={deg} r={refine}: {route} failed the residual check")
    row = {
        "run_id": RUN_ID,
        "deg": deg,
        "refine": refine,
        "spans_per_patch": 2 ** refine,
        "dofs": int(problem.space.n_dofs),
        "free_dofs": int(len(ctx.dofmap.free)),
        "elems": int(problem.space.n_elems),
        **assembly_counts(problem, ctx),
        "l2": plate_l2_error(sol, exact_disp),
        "l2_direct": plate_l2_error(sol_direct, exact_disp),
        "l2_cg": plate_l2_error(sol_cg, exact_disp),
        "converged_direct": bool(sol_direct.stats["converged"]),
        "converged_cg": bool(sol_cg.stats["converged"]),
        "energy": float(
            jx.errornorm(sol, exact_disp, "energy", exact_grad=exact_stress)
        ),
        "strain_energy": strain_energies(sol, exact_stress)[0],
        "strain_energy_exact": strain_energies(sol, exact_stress)[1],
        "default_route": default.method,
        "time": float(np.median(default_runs)),
        "time_direct": float(np.median(direct_runs)),
        "time_cg": float(np.median(cg_runs)),
        "assemble": float(np.median(asm_runs)),
        "time_runs": default_runs,
        "time_direct_runs": direct_runs,
        "time_cg_runs": cg_runs,
        "assemble_runs": asm_runs,
        "residual_direct": relative_residual(ctx, sol_direct),
        "residual_cg": relative_residual(ctx, sol_cg),
        "cg_direct_difference": float(
            jnp.linalg.norm(sol_cg.u - sol_direct.u) / jnp.linalg.norm(sol_direct.u)),
        "cg_iterations_host": host_cg_iterations(ctx),
    }
    rows.append(row)
    print(f"    p={deg} r={refine}: dofs {row['dofs']:6d}  default "
          f"({row['default_route']}) {row['time']:7.3f}s  direct {row['time_direct']:8.3f}s  "
          f"CG {row['time_cg']:7.3f}s ({row['cg_iterations_host']} it, res "
          f"{row['residual_cg']:.1e})  assemble {row['assemble']:7.4f}s  "
          f"entries {row['local_entries']}/{row['retained_entries']}/{row['nnz']}  "
          f"L2 {row['l2']:.4e}", flush=True)

devices = jax.devices()
info = {
    "run_id": RUN_ID,
    "repeats": REPEATS,
    "threads": thread_info(),
    "backend": jax.default_backend(),
    "devices": [str(d) for d in devices],
    "device_name": gpu_model() if jax.default_backend() == "gpu" else cpu_model(),
    "cpu": cpu_model(),
    "cpu_count": os.cpu_count(),
    "jaxiga": jx.__version__,
    "jax": jax.__version__,
    "jaxlib": getattr(__import__("jaxlib"), "__version__", "unknown"),
    "numpy": np.__version__,
    "scipy": __import__("scipy").__version__,
    "python": platform.python_version(),
    "platform": platform.platform(),
    "x64_enabled": bool(jax.config.jax_enable_x64),
    "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
}

with open(args.out, "w") as fh:
    json.dump({"versions": info, "runs": rows}, fh, indent=2, default=float)
print(f"  wrote {args.out} ({info['backend']}, {info['device_name']})")
