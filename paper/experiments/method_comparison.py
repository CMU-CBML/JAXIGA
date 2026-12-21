"""Solve the same Poisson problem with Galerkin, energy and collocation methods.

Run from the repository root::

    python -m paper.experiments.method_comparison

See paper/README.md for outputs, caching and the suggested reading order.

Two tables are written. ``method_comparison`` gives the discretization errors
of the three methods. ``energy_minimization`` separates the accuracy of the
L-BFGS minimiser from the implicit correction of the energy solver: for a
quadratic energy the correction ``u - A^{-1} r(u)`` is an exact Newton step,
so the corrected coefficients coincide with the Galerkin ones whatever the
minimiser returned. The raw minimiser (``implicit=False``) is therefore
reported separately, with its residual, coefficient difference and iteration
count, together with the time of both variants.

Timing protocol. Each method is timed as one persistent ``jax.jit``-compiled
function of the coefficient ``a0`` (median of repeated calls after a warm-up
call), so compilation is excluded once and for all. A direct call of
``jx.solve`` is not compiled as a whole: its loops (Newton, L-BFGS) are staged
again on later calls, and the energy route then recompiles its optimisation
loop on every call. Those public-call times are recorded as well
(``*_public``), but they include this recurrent compilation and are not used
in the table.
"""

import time

import jax
import jax.numpy as jnp
import numpy as np

import jaxiga as jx

from ._common import RESULTS, run_example, write_table
from .poisson_convergence import poisson_problem

MAX_STEPS = 4000
TOL = 1e-10


def _median_time(fn, repeats=3):
    fn()  # warm-up: tracing and compilation excluded
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts))


def method_comparison():
    print("[2] Method comparison")
    rows, em_rows, collocation_rows = [], [], []
    params = {"a0": 1.0}
    for deg in (2, 3, 4):
        for r in (3, 4, 5):
            problem, exact = poisson_problem(2, deg, r)
            g = jx.solve(problem, params=params)
            e = jx.solve(problem, params=params, method="energy",
                         max_steps=MAX_STEPS, tol=TOL)
            raw = jx.solve(problem, params=params, method="energy",
                           max_steps=MAX_STEPS, tol=TOL, implicit=False)
            # This table measures the forward error of a square linear system.
            # J.T @ F can exceed the stationarity tolerance on a fine mesh
            # even when F is small. Preserve both diagnostics. Gradient checks
            # in implicit_differentiation require a converged stationary point.
            c = jx.solve(problem, params=params, method="collocation", system="square")
            collocation_rows.append(dict(
                deg=deg, refine=r, dofs=int(problem.space.n_dofs),
                residual=float(c.stats["residual"]),
                grad_norm=float(c.stats["grad_norm"]),
                converged=bool(c.stats["converged"]),
                implicit_correction=bool(c.stats["implicit_correction"]),
            ))
            scale = float(jnp.max(jnp.abs(g.u)))
            rows.append((
                deg, r, problem.space.n_dofs,
                jx.errornorm(g, exact, "L2"),
                jx.errornorm(e, exact, "L2"),
                jx.errornorm(c, exact, "L2"),
                float(jnp.max(jnp.abs(e.u - g.u))) / scale,
            ))

            routes = {
                "galerkin": dict(),
                "raw": dict(method="energy", max_steps=MAX_STEPS, tol=TOL, implicit=False),
                "corrected": dict(method="energy", max_steps=MAX_STEPS, tol=TOL),
            }
            times, public = {}, {}
            for name, kw in routes.items():
                compiled = jax.jit(
                    lambda a, kw=kw: jx.solve(problem, params={"a0": a}, **kw).u)
                a0 = jnp.asarray(params["a0"])
                times[name] = _median_time(lambda: compiled(a0).block_until_ready())
                public[name] = _median_time(
                    lambda kw=kw: jx.solve(problem, params=params, **kw).u.block_until_ready())
            t_gal, t_raw, t_cor = times["galerkin"], times["raw"], times["corrected"]
            em_rows.append(dict(
                deg=deg, refine=r, dofs=int(problem.space.n_dofs),
                steps=int(raw.stats["steps"]),
                raw_residual=float(raw.stats["grad_norm"]),
                raw_converged=bool(raw.stats["minimizer_converged"]),
                raw_coeff=float(jnp.max(jnp.abs(raw.u - g.u))) / scale,
                raw_l2=jx.errornorm(raw, exact, "L2"),
                corrected_residual=float(e.stats["grad_norm"]),
                corrected_coeff=rows[-1][6],
                galerkin_l2=rows[-1][3],
                t_galerkin=t_gal, t_raw=t_raw, t_corrected=t_cor,
                t_galerkin_public=public["galerkin"], t_raw_public=public["raw"],
                t_corrected_public=public["corrected"],
            ))
            m = em_rows[-1]
            print(f"    p={deg} r={r}: gal {rows[-1][3]:.3e} col {rows[-1][5]:.3e} | "
                  f"L-BFGS {m['steps']} steps |r| {m['raw_residual']:.1e} "
                  f"coef {m['raw_coeff']:.1e} L2 {m['raw_l2']:.3e} | corrected coef "
                  f"{m['corrected_coeff']:.1e} | jit t gal {t_gal:.4f} raw {t_raw:.4f} "
                  f"corr {t_cor:.4f} | public gal {public['galerkin']:.3f} raw "
                  f"{public['raw']:.3f} corr {public['corrected']:.3f}", flush=True)

    lines = [
        r"\begin{tabular}{c c r l c l c c}", r"\hline",
        r"$p$ & ref. & dofs & Galerkin & rate & collocation & rate & "
        r"$\delta_{\mathrm{EM}}$ \\",
        r"\hline",
    ]
    prev = None
    for deg, r, n, eg, ee, ec, agree in rows:
        if prev is None or prev[0] != deg:
            rg = rc = "---"
        else:
            rg, rc = f"{np.log2(prev[3] / eg):.2f}", f"{np.log2(prev[5] / ec):.2f}"
        lines.append(f"{deg} & {r} & {n:,} & {eg:.3e} & {rg} & {ec:.3e} & {rc} & "
                     f"{agree:.1e} \\\\")
        prev = (deg, r, n, eg, ee, ec)
    lines += [r"\hline", r"\end{tabular}"]
    write_table("method_comparison", "\n".join(lines))

    lines = [
        r"\begin{tabular}{c c r r c c l r r r}", r"\hline",
        r"& & & \multicolumn{4}{c}{L-BFGS, no correction} & "
        r"\multicolumn{3}{c}{time [s]} \\",
        r"\cmidrule(lr){4-7}\cmidrule(lr){8-10}",
        r"$p$ & ref. & dofs & steps & $\|\nabla_{\bm d}\Pi\|$ & "
        r"$\delta_{\mathrm{raw}}$ & $L^2$ error & Galerkin & raw & corrected \\",
        r"\hline",
    ]
    for m in em_rows:
        lines.append(
            f"{m['deg']} & {m['refine']} & {m['dofs']:,} & {m['steps']} & "
            f"{m['raw_residual']:.1e} & {m['raw_coeff']:.1e} & {m['raw_l2']:.3e} & "
            f"{m['t_galerkin']:.4f} & {m['t_raw']:.4f} & {m['t_corrected']:.4f} \\\\"
        )
    lines += [r"\hline", r"\end{tabular}"]
    write_table("energy_minimization", "\n".join(lines))

    RESULTS["max_em_galerkin_disagreement"] = max(r[6] for r in rows)
    RESULTS["energy_minimization_raw"] = em_rows
    RESULTS["linear_collocation"] = collocation_rows


if __name__ == "__main__":
    run_example("method_comparison", method_comparison)
