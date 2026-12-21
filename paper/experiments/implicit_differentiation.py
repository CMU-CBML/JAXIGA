"""Check implicit gradients across Galerkin, energy and collocation methods.

Run from the repository root::

    python -m paper.experiments.implicit_differentiation

See paper/README.md for outputs, caching and the suggested reading order.
"""

import jax
import jax.numpy as jnp
import numpy as np

import jaxiga as jx
from jaxiga.solvers.linear import SOLVE_COUNTER, reset_solve_counter

from ._common import ALL, RESULTS, run_example, write_table

# Stationarity tolerance of the nonlinear collocation runs. The gradient
# ``J^T F`` of the least-squares objective cannot be resolved below a floor set
# by rounding: moving every converged coefficient to a neighbouring float
# changes the gradient by a norm of the order of 1e-9 for this problem
# (|J| ~ 1.4e3, |F| between 2.8 and 9.2), so 1e-10 would demand a state finer
# than float64 can represent. 1e-8 lies above that floor; the floor itself is
# re-measured and recorded by _collocation_details (_rounding_floor).
COLLOCATION_TOL = 1e-8


def implicit_differentiation():
    """Gradient, adjoint-solve count and jit-ability, per solution method."""
    print("[7b] implicit differentiation, per method")

    lin_V = jx.FunctionSpace(jx.primitives.rectangle(0, 0, 1, 1).elevate(2).refine(2))
    linear = jx.Poisson(
        lin_V,
        dirichlet=[jx.DirichletBC(0.0, where=ALL)],
        source=lambda x, p: p["f"] * jnp.sin(jnp.pi * x[0]) * jnp.sin(jnp.pi * x[1]),
    )
    col_V = jx.FunctionSpace(jx.primitives.rectangle(0, 0, 1, 1).elevate(3).refine(2))
    collocated = jx.Poisson(
        col_V,
        dirichlet=[jx.DirichletBC(0.0, where=ALL)],
        source=lambda x, p: p["f"] * jnp.sin(jnp.pi * x[0]) * jnp.sin(jnp.pi * x[1]),
    )
    # A nonlinear, overdetermined collocation system: three Dirichlet sides and
    # one Neumann side, so the least-squares residual does not vanish. Both
    # conditions are needed for the Gauss-Newton gap of eq (gauss_newton_gap)
    # to be non-zero.
    class _NonlinearPoisson(jx.Problem):
        is_linear = False

        def energy(self, grad_u, u, x, params):
            return 0.5 * (1.0 + params["k"] * u[0] ** 2) * jnp.sum(grad_u**2)

    nlc_V = jx.FunctionSpace(jx.primitives.rectangle(0, 0, 1, 1).elevate(3).refine(2))
    nonlinear_collocation = _NonlinearPoisson(
        nlc_V,
        dirichlet=[
            jx.DirichletBC(0.0, where="left"),
            jx.DirichletBC(0.0, where="right"),
            jx.DirichletBC(0.0, where="bottom"),
        ],
        neumann=[jx.Neumann(lambda x, n, p: jnp.array([p["g"]]), where="top")],
        source=lambda x, p: p["f"] * jnp.sin(jnp.pi * x[0]),
    )

    nl_V = jx.FunctionSpace(
        jx.primitives.rectangle(0, 0, 1, 1).elevate(2).refine(2), vec=2
    )
    nonlinear = jx.Hyperelasticity(
        nl_V,
        dirichlet=[jx.DirichletBC([0.0, 0.0], where="left")],
        neumann=[
            jx.Neumann(
                lambda x, n, p: jnp.array([p["load"], 0.3 * p["load"]]), where="right"
            )
        ],
    )

    cases = [
        ("Galerkin, linear", linear, {"a0": 1.3, "f": 2.0}, "f", dict()),
        (
            "Galerkin, Newton",
            nonlinear,
            {"E": 200.0, "nu": 0.3, "load": 5.0},
            "load",
            dict(),
        ),
        (
            "energy minimisation",
            linear,
            {"a0": 1.3, "f": 2.0},
            "f",
            dict(method="energy", tol=1e-12, max_steps=3000),
        ),
        (
            "energy, nonlinear",
            nonlinear,
            {"E": 200.0, "nu": 0.3, "load": 5.0},
            "load",
            dict(method="energy", tol=1e-11, max_steps=6000),
        ),
        ("collocation", collocated, {"a0": 1.0, "f": 2.0}, "f", dict(method="collocation")),
        (
            "collocation, nonlinear",
            nonlinear_collocation,
            {"k": 3.0, "f": 40.0, "g": 5.0},
            "g",
            dict(method="collocation", max_steps=40, tol=COLLOCATION_TOL),
        ),
    ]

    rows = []
    iterations = {}
    for name, problem, params, key, kwargs in cases:
        # A sensitivity is only meaningful at a converged state: check the
        # solver's own status before differentiating.
        status = jx.solve(problem, params=params, **kwargs).stats
        if not bool(status.get("converged", True)):
            raise RuntimeError(f"{name}: the solve did not converge, {dict(status)}")
        if "iterations" in status or "steps" in status:
            iterations[name] = int(status.get("iterations", status.get("steps")))
            print(f"    {name}: {iterations[name]} iterations")
        loss = lambda p: jnp.sum(jx.solve(problem, params=p, **kwargs).u ** 2)  # noqa: E731

        reset_solve_counter()
        adjoint = float(jax.grad(loss)(params)[key])
        n_adjoint = SOLVE_COUNTER["adjoint"]

        h = 1e-6 * max(1.0, abs(params[key]))
        up = dict(params, **{key: params[key] + h})
        dn = dict(params, **{key: params[key] - h})
        fd = float((loss(up) - loss(dn)) / (2 * h))

        compiled = float(jax.jit(jax.grad(loss))(params)[key])
        jit_gap = abs(compiled - adjoint) / max(abs(adjoint), 1e-30)

        rows.append((name, key, adjoint, fd, abs(adjoint - fd) / abs(fd), n_adjoint, jit_gap))
        print(
            f"    {name:22s} d/d{key:5s} rel.diff {rows[-1][4]:.1e}  "
            f"adjoint solves {n_adjoint}  jit gap {jit_gap:.1e}"
        )

    lines = [
        r"\begin{tabular}{l l l l c c}", r"\hline",
        r"method & param. & adjoint & central diff. & rel. diff. & adjoint solves \\",
        r"\hline",
    ]
    for name, key, ad, fd, rel, n_adj, _ in rows:
        lines.append(
            f"{name} & \\texttt{{{key}}} & {ad:.6e} & {fd:.6e} & {rel:.1e} & {n_adj} \\\\"
        )
    gn_error = _gauss_newton_gap(nonlinear_collocation, {"k": 3.0, "f": 40.0, "g": 5.0},
                                 tol=COLLOCATION_TOL)
    print(f"    Gauss-Newton would give {gn_error:.1e} relative error on the last "
          f"row (exact Jacobian: {rows[-1][4]:.1e})")

    lines += [
        r"\hline",
        r"\multicolumn{6}{l}{\footnotesize Every gradient also agrees with its "
        r"\texttt{jax.jit} compilation to "
        + f"{max(r[6] for r in rows):.0e}"
        + r" relative, so the whole} \\",
        r"\multicolumn{6}{l}{\footnotesize solve is one traced program. On the "
        r"last row the Gauss--Newton Jacobian $J^{\top}J$ would give} \\",
        r"\multicolumn{6}{l}{\footnotesize "
        + f"{gn_error:.1e}"
        + r" relative error instead of "
        + f"{rows[-1][4]:.1e}"
        + r"; see eq.~(\ref{eq:gauss_newton_gap}).} \\",
        r"\hline", r"\end{tabular}",
    ]
    write_table("implicit_differentiation", "\n".join(lines))

    _collocation_details(nonlinear_collocation, {"k": 3.0, "f": 40.0, "g": 5.0},
                         tol=COLLOCATION_TOL)

    RESULTS["collocation_gauss_newton_error"] = gn_error
    RESULTS["implicit_iterations"] = iterations
    RESULTS["max_adjoint_solves"] = max(r[5] for r in rows)
    RESULTS["max_method_grad_error"] = max(r[4] for r in rows)
    RESULTS["max_jit_gap"] = max(r[6] for r in rows)


def _collocation_details(problem, params, scales=(0.5, 1.0, 2.0), key="g", h=1e-6,
                         tol=COLLOCATION_TOL, max_steps=40):
    """Residual norms and the dependence of the sensitivity on the row weights.

    The nonlinear collocation system is overdetermined (strong-form rows at the
    interior Greville points and Neumann rows on the top edge), so its
    least-squares solution, and hence any sensitivity of it, depends on how the
    two kinds of rows are weighted. Strong-form rows carry the units of the
    source and Neumann rows those of the flux, so there is no natural common
    scale. The weights are the ``block_scales`` of the collocation driver; all
    other rows keep unit weight. The objective is the squared coefficient norm
    ``J = |c|^2``, a test functional chosen only to exercise the adjoint.
    """
    out = []
    for w in scales:
        kw = dict(method="collocation", max_steps=max_steps, tol=tol,
                  block_scales={"boundary:top": w})
        sol = jx.solve(problem, params=params, **kw)
        st = sol.stats
        if not (bool(st["iteration_converged"]) and bool(st["converged"])):
            raise RuntimeError(
                f"collocation, Neumann weight {w}: not converged "
                f"(|J^T F| {float(st['iteration_grad_norm']):.2e} before and "
                f"{float(st['grad_norm']):.2e} after the implicit correction, tol {tol:g})")
        loss = lambda p: jnp.sum(jx.solve(problem, params=p, **kw).u ** 2)  # noqa: E731
        full = float(jax.grad(loss)(params)[key])
        fd = float((loss(dict(params, **{key: params[key] + h}))
                    - loss(dict(params, **{key: params[key] - h}))) / (2 * h))
        gn = _gauss_newton_derivative(problem, params, {"boundary:top": w}, key, tol)
        floor, _ = _rounding_floor(problem, params, {"boundary:top": w}, sol)
        out.append(dict(
            neumann_weight=w, n_equations=int(st["n_equations"]), n_free=int(st["n_free"]),
            F_norm=float(st["residual"]),
            JtF_norm_iteration=float(st["iteration_grad_norm"]),
            JtF_norm=float(st["grad_norm"]),
            JtF_rounding_floor=floor,
            converged=bool(st["converged"]),
            steps=int(st["steps"]), objective=float(jnp.sum(sol.u ** 2)),
            dJ_full=full, dJ_gauss_newton=gn, dJ_fd=fd, fd_step=h, tol=tol,
        ))
        r = out[-1]
        print(f"    collocation, Neumann weight {w}: {r['n_equations']} equations, "
              f"{r['n_free']} unknowns, |F| {r['F_norm']:.3e}, |J^T F| "
              f"{r['JtF_norm_iteration']:.1e} / {r['JtF_norm']:.1e} (floor "
              f"{r['JtF_rounding_floor']:.1e}), "
              f"{r['steps']} Gauss-Newton steps, J {r['objective']:.6e}, dJ/dg full "
              f"{full:.8f}, Gauss-Newton {gn:.8f}, central diff {fd:.8f}")

    lines = [
        r"\begin{tabular}{c c c c c c l l l}", r"\hline",
        r"& & \multicolumn{2}{c}{$\|\bm J^{\top}\bm F\|$} & & & & & \\",
        r"Neumann weight & $\|\bm F\|$ & iterate & corrected & steps & $J$ & "
        r"$\mathrm{d}J/\mathrm{d}g$, full & Gauss--Newton & central diff. \\",
        r"\hline",
    ]
    for r in out:
        lines.append(
            f"{r['neumann_weight']:g} & {r['F_norm']:.3f} & {r['JtF_norm_iteration']:.1e} & "
            f"{r['JtF_norm']:.1e} & {r['steps']} & "
            f"{r['objective']:.4f} & {r['dJ_full']:.6f} & {r['dJ_gauss_newton']:.6f} & "
            f"{r['dJ_fd']:.6f} \\\\"
        )
    lines += [r"\hline", r"\end{tabular}"]
    write_table("collocation_details", "\n".join(lines))
    RESULTS["collocation_details"] = out


def _rounding_floor(problem, params, block_scales, sol, samples=20, seed=0):
    """Change of ``J^T F`` when the solution moves to a neighbouring float.

    Each free coefficient is replaced by one of its two representable
    neighbours (``nextafter`` towards plus or minus infinity, chosen at
    random), so every coefficient moves by exactly one unit in the last place.
    Returned is the median over ``samples`` draws of ``|g(u') - g(u)|``, the
    norm of the change of the least-squares gradient ``g = J^T F``, together
    with the gradient norm ``|g(u)|`` at the unperturbed state. A stationarity
    tolerance much below the former cannot be met reliably: it would test the
    representation of the coefficients rather than the iteration.
    """
    from jaxiga.methods._common import build_context
    from jaxiga.methods.collocation import _block_residual, build_blocks

    ctx = build_context(problem, params)
    blocks = build_blocks(problem, params, ctx, block_scales)

    def residual_vector(u_free):
        u = ctx.dofmap.lift(u_free)
        return jnp.concatenate([
            (_block_residual(problem, b, u, params, "d2R") * b.scale)
            .reshape(-1)[np.flatnonzero(b.comp_mask.reshape(-1))]
            for b in blocks
        ])

    grad = jax.jit(jax.grad(lambda v: 0.5 * jnp.sum(residual_vector(v) ** 2)))
    u_star = np.asarray(sol.u[ctx.dofmap.free], dtype=np.float64)
    g0 = np.asarray(grad(jnp.asarray(u_star)))
    rng = np.random.default_rng(seed)
    changes = []
    for _ in range(samples):
        towards = np.where(rng.random(u_star.shape) < 0.5, -np.inf, np.inf)
        neighbour = np.nextafter(u_star, towards)
        changes.append(float(np.linalg.norm(np.asarray(grad(jnp.asarray(neighbour))) - g0)))
    return float(np.median(changes)), float(np.linalg.norm(g0))


def _gauss_newton_derivative(problem, params, block_scales, key, tol=COLLOCATION_TOL):
    """Implicit derivative of ``|c|^2`` with ``J^T J`` in place of the Hessian."""
    from jaxiga.methods._common import build_context
    from jaxiga.methods.collocation import _block_residual, build_blocks

    sol = jx.solve(problem, method="collocation", params=params, max_steps=40,
                   block_scales=block_scales, tol=tol)
    ctx = build_context(problem, params)
    blocks = build_blocks(problem, params, ctx, block_scales)

    def residual_vector(u_free, p):
        u = ctx.dofmap.lift(u_free)
        return jnp.concatenate([
            (_block_residual(problem, b, u, p, "d2R") * b.scale)
            .reshape(-1)[np.flatnonzero(b.comp_mask.reshape(-1))]
            for b in blocks
        ])

    u_star = sol.u[ctx.dofmap.free]
    J = np.asarray(jax.jacfwd(lambda v: residual_vector(v, params))(u_star))
    lam = np.linalg.solve(J.T @ J, 2.0 * np.asarray(u_star))
    _, vjp = jax.vjp(
        lambda p: jax.grad(lambda v: 0.5 * jnp.sum(residual_vector(v, p) ** 2))(u_star), params)
    (pbar,) = vjp(jnp.asarray(lam))
    return -float(pbar[key])


def _gauss_newton_gap(problem, params, tol=COLLOCATION_TOL):
    """Relative gradient error the Gauss-Newton Jacobian would introduce.

    Computes the implicit derivative twice at the converged solution, once with
    the exact Hessian of the least-squares objective and once with ``J^T J``,
    and reports how far the latter falls from a central difference.
    """
    from jaxiga.methods._common import build_context
    from jaxiga.methods.collocation import (
        _block_residual,
        _rows_and_columns,
        build_blocks,
    )

    key = "g"
    sol = jx.solve(problem, method="collocation", params=params, max_steps=40, tol=tol)
    ctx = build_context(problem, params)
    blocks = build_blocks(problem, params, ctx, None)
    layout, _ = _rows_and_columns(problem, blocks, ctx)

    def residual_vector(u_free, p):
        u = ctx.dofmap.lift(u_free)
        out = []
        for block, _ in zip(blocks, layout):
            r = _block_residual(problem, block, u, p, "d2R") * block.scale
            out.append(r.reshape(-1)[np.flatnonzero(block.comp_mask.reshape(-1))])
        return jnp.concatenate(out)

    u_star = sol.u[ctx.dofmap.free]
    J = np.asarray(jax.jacfwd(lambda v: residual_vector(v, params))(u_star))
    A_gn = J.T @ J

    lam = np.linalg.solve(A_gn.T, 2.0 * np.asarray(u_star))
    _, vjp = jax.vjp(lambda p: jax.grad(lambda v: 0.5 * jnp.sum(residual_vector(v, p) ** 2))(u_star), params)
    (pbar,) = vjp(jnp.asarray(lam))
    gn_grad = -float(pbar[key])

    loss = lambda p: jnp.sum(  # noqa: E731
        jx.solve(problem, method="collocation", params=p, max_steps=40, tol=tol).u ** 2
    )
    h = 1e-6 * max(1.0, abs(params[key]))
    fd = float(
        (loss(dict(params, **{key: params[key] + h}))
         - loss(dict(params, **{key: params[key] - h}))) / (2 * h)
    )
    return abs(gn_grad - fd) / abs(fd)


if __name__ == "__main__":
    run_example("implicit_differentiation", implicit_differentiation)
