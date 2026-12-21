"""Measure assembly, solution, gradient, dispatch and compilation costs on Poisson problems.

Run from the repository root::

    python -m paper.experiments.timings

See paper/README.md for outputs, caching and the suggested reading order.

Columns of the table (all medians of ``REPEATS`` synchronised calls, in
seconds, double precision, SciPy SuperLU on the host):

* ``assembly``: the compiled assembly of the reduced CSR values from a
  context built beforehand. It therefore EXCLUDES the setup stage (extraction,
  sparsity pattern, scatter map) and the evaluation of the basis at the
  quadrature points.
* ``solution``: ``jax.jit`` of the map ``a0 -> u`` (basis evaluation, assembly,
  load vector, constraints and the sparse solve).
* ``gradient``: ``jax.jit(jax.grad(J))`` with ``J(a0) = |u(a0)|^2``; includes the
  solution.
* ``uncompiled``: a warm call of the public ``jx.solve`` without compiling the
  whole map, i.e. including Python dispatch of the individual operations.
* ``compilation``: tracing, lowering and XLA compilation of the solution map
  (``jit(f).lower(a0).compile()``), measured after clearing the caches
  (median of ``COMPILE_REPEATS`` measurements).
* ``first call``: the first call of the compiled solution after clearing the
  caches, i.e. compilation plus one execution (median of ``COMPILE_REPEATS``).
"""

import time

import jax
import jax.numpy as jnp
import numpy as np

import jaxiga as jx
from jaxiga.methods._common import build_context
from jaxiga.methods.galerkin import assemble_csr_values

from ._common import RESULTS, run_example, write_table
from .poisson_convergence import poisson_problem

REPEATS = 5
COMPILE_REPEATS = 3


def _median(fn, n=REPEATS):
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts)), ts


def timings():
    print("[7] Timings")
    rows = []
    for deg in (2, 3, 4):
        for r in (4, 6, 8):
            problem, _ = poisson_problem(2, deg, r)
            a0 = jnp.asarray(1.0)

            solve_map = lambda a: jx.solve(problem, params={"a0": a}).u  # noqa: E731
            loss = lambda a: jnp.sum(solve_map(a) ** 2)  # noqa: E731

            # compilation alone, then the first call, each from a cleared cache;
            # XLA compilation times vary between runs, so take medians
            compiles, firsts = [], []
            for _ in range(COMPILE_REPEATS):
                jax.clear_caches()
                t0 = time.perf_counter()
                jax.jit(solve_map).lower(a0).compile()
                compiles.append(time.perf_counter() - t0)
                jax.clear_caches()
                jitted = jax.jit(solve_map)
                t0 = time.perf_counter()
                jitted(a0).block_until_ready()
                firsts.append(time.perf_counter() - t0)
            t_compile = float(np.median(compiles))
            t_first = float(np.median(firsts))

            ctx = build_context(problem, {"a0": 1.0})
            asm = jax.jit(lambda a: assemble_csr_values(ctx, {"a0": a}))
            asm(a0).block_until_ready()
            grad = jax.jit(jax.grad(loss))
            grad(a0).block_until_ready()
            jx.solve(problem, params={"a0": 1.0}).u.block_until_ready()

            t_asm, _ = _median(lambda: asm(a0).block_until_ready())
            t_sol, sol_runs = _median(lambda: jitted(a0).block_until_ready())
            t_grad, _ = _median(lambda: grad(a0).block_until_ready())
            t_eager, _ = _median(
                lambda: jx.solve(problem, params={"a0": 1.0}).u.block_until_ready())

            rows.append(dict(deg=deg, refine=r, dofs=int(problem.space.n_dofs),
                             elems=int(problem.space.n_elems), assembly=t_asm,
                             solution=t_sol, gradient=t_grad, ratio=t_grad / t_sol,
                             uncompiled=t_eager, compilation=t_compile, first_call=t_first,
                             compilation_runs=compiles, first_call_runs=firsts,
                             solution_runs=sol_runs))
            m = rows[-1]
            print(f"    p={deg} r={r}: {m['dofs']} dofs  asm {t_asm:.4f}  sol {t_sol:.4f}  "
                  f"grad {t_grad:.4f} (x{m['ratio']:.2f})  uncompiled {t_eager:.3f}  "
                  f"compile {t_compile:.2f}  first call {t_first:.2f}", flush=True)

    lines = [
        r"\begin{tabular}{c r r r r r c r r r}", r"\hline",
        r"$p$ & unknowns & elements & assembly & solution & gradient & "
        r"$\frac{\text{gradient}}{\text{solution}}$ & uncompiled & compilation & first call \\",
        r" & & & [s] & [s] & [s] & & solution [s] & [s] & [s] \\",
        r"\hline",
    ]
    fmt = lambda t: f"{t:.2g}" if t < 0.01 else (f"{t:.3f}" if t < 1 else f"{t:.2f}")  # noqa: E731
    for m in rows:
        lines.append(
            f"{m['deg']} & {m['dofs']:,} & {m['elems']:,} & {fmt(m['assembly'])} & "
            f"{fmt(m['solution'])} & {fmt(m['gradient'])} & {m['ratio']:.2f} & "
            f"{fmt(m['uncompiled'])} & {fmt(m['compilation'])} & {fmt(m['first_call'])} \\\\")
    lines += [r"\hline", r"\end{tabular}"]
    write_table("timings", "\n".join(lines))
    RESULTS["timings"] = rows
    RESULTS["max_grad_ratio"] = max(r["ratio"] for r in rows)
    RESULTS["min_grad_ratio"] = min(r["ratio"] for r in rows)


if __name__ == "__main__":
    run_example("timings", timings)
