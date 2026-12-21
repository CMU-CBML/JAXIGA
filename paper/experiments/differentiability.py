"""Differentiate through elasticity and Poisson solves and check parameter and shape gradients.

Run from the repository root::

    python -m paper.experiments.differentiability

See paper/README.md for outputs, caching and the suggested reading order.

Every objective is the compliance, i.e. the work of the prescribed loads on the
discrete solution (:func:`jaxiga.external_work`), evaluated with the traced
geometry so that the derivative includes the geometry dependence of the load
vector. The last three rows use the refined four-patch NURBS plate and vary a
rational weight on the hole, a weight shared by two patches, and a control
point shared by two patches; the interface coefficients are single global
entries, so one perturbation moves both patches consistently.
"""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np

import jaxiga as jx
from jaxiga.solvers.linear import SOLVE_COUNTER, reset_solve_counter

from ._common import ALL, RESULTS, run_example, write_table
from .plate_with_hole import build_plate, plate_problem, plate_space

PLATE = {"E": 1e5, "nu": 0.3}


def _central(fn, x, i, h, order=2):
    """Central difference of ``fn`` in entry ``i`` of ``x``; ``order`` 2 or 4."""
    flat = x.reshape(-1)
    f = lambda s: fn(flat.at[i].add(s * h).reshape(x.shape))  # noqa: E731
    if order == 4:
        return float((-f(2) + 8 * f(1) - 8 * f(-1) + f(-2)) / (12 * h))
    return float((f(1) - f(-1)) / (2 * h))


def _shared_index(V, condition):
    """A scalar basis index used by elements of two patches, meeting ``condition``."""
    dofs = np.asarray(V.elem_dofs)
    patch = np.asarray(V.elem_patch)
    owners = {}
    for e in range(V.n_elems):
        for d in dofs[e]:
            if d < V.n_scalar_basis:
                owners.setdefault(int(d), set()).add(int(patch[e]))
    cpts = np.asarray(V.cpts)
    for d in sorted(owners):
        if len(owners[d]) >= 2 and condition(cpts[d]):
            return d, sorted(owners[d])
    raise RuntimeError("no shared control point satisfies the condition")


def differentiability():
    print("[4] Differentiability")
    rows = []

    # (a) material parameters, four-patch plate (coarse)
    problem, _, _ = build_plate(2, 1)

    def compliance(theta):
        sol = jx.solve(problem, params={"E": theta[0], "nu": theta[1]})
        return jx.external_work(sol)

    theta = jnp.array([1e5, 0.3])
    g = jax.grad(compliance)(theta)
    for i, (name, h) in enumerate([("material $E$", 1.0), (r"material $\nu$", 1e-6)]):
        fd = (compliance(theta.at[i].add(h)) - compliance(theta.at[i].add(-h))) / (2 * h)
        rows.append((name, float(g[i]), float(fd), h))

    # (b) source amplitude, square
    V = jx.FunctionSpace(jx.primitives.rectangle(0, 0, 1, 1).elevate(2).refine(2))
    pr = jx.Poisson(V, dirichlet=[jx.DirichletBC(0.0, where=ALL)],
                    source=lambda x, p: p["amp"] * jnp.sin(jnp.pi*x[0]) * jnp.sin(jnp.pi*x[1]))

    def src_loss(a):
        return jx.external_work(jx.solve(pr, params={"a0": 1.0, "amp": a}))

    h = 1e-5
    rows.append(("source amplitude", float(jax.grad(src_loss)(3.0)),
                 float((src_loss(3.0 + h) - src_loss(3.0 - h)) / (2 * h)), h))

    # (c) one control point of a single B-spline patch
    Vg = jx.FunctionSpace(jx.primitives.rectangle(0, 0, 1, 1).elevate(2).refine(1))
    base = jx.Poisson(Vg, dirichlet=[jx.DirichletBC(0.0, where=ALL)],
                      source=lambda x, p: 1.0)

    def geo(cpts):
        return jx.external_work(jx.solve(
            base.with_space(dataclasses.replace(Vg, cpts=cpts)), params={"a0": 1.0}))

    gg = np.asarray(jax.grad(geo)(Vg.cpts)).reshape(-1)
    rows.append(("control point, one patch", float(gg[5]), _central(geo, Vg.cpts, 5, 1e-6), 1e-6))

    # (d) rational weights and shared control points, refined four-patch plate
    Vp = plate_space(2, 3)
    plate = plate_problem(Vp)

    def plate_work(space):
        return jx.external_work(jx.solve(plate.with_space(space), params=PLATE))

    by_weight = lambda w: plate_work(dataclasses.replace(Vp, wgts=w))  # noqa: E731
    by_cpts = lambda c: plate_work(dataclasses.replace(Vp, cpts=c))  # noqa: E731
    gw = np.asarray(jax.grad(by_weight)(Vp.wgts))
    gc = np.asarray(jax.grad(by_cpts)(Vp.cpts)).reshape(-1)

    wgts, cpts = np.asarray(Vp.wgts), np.asarray(Vp.cpts)
    radius = np.hypot(cpts[:, 0], cpts[:, 1])
    arc = int(np.flatnonzero((wgts < 1 - 1e-9) & (radius < 1.5))[0])
    shared_w, owners_w = _shared_index(Vp, lambda x: True)
    shared_c, owners_c = _shared_index(
        Vp, lambda x: 1.2 < np.hypot(*x) < 3.5)
    # The derivatives here are 1e-5 to 1e-8 of the objective, so a second-order
    # difference with a small step loses most digits to cancellation; a
    # fourth-order stencil with a larger step balances truncation and round-off.
    h = 1e-4
    rows.append(("weight on hole arc", float(gw[arc]),
                 _central(by_weight, Vp.wgts, arc, h, order=4), h))
    rows.append((f"weight shared by patches {owners_w[0]},{owners_w[1]}", float(gw[shared_w]),
                 _central(by_weight, Vp.wgts, shared_w, h, order=4), h))
    k = 2 * shared_c  # x coordinate
    rows.append((f"control point shared by patches {owners_c[0]},{owners_c[1]}",
                 float(gc[k]), _central(by_cpts, Vp.cpts, k, h, order=4), h))
    print(f"    plate: {Vp.n_elems} elements, {Vp.n_dofs} dofs; weight index {arc} "
          f"(w={wgts[arc]:.4f}), shared weight {shared_w} (w={wgts[shared_w]:.4f}), "
          f"shared control point {shared_c} at {cpts[shared_c]}")

    # adjoint solve count, for a plate weight gradient
    reset_solve_counter()
    jax.grad(by_weight)(Vp.wgts)
    n_solves = dict(SOLVE_COUNTER)

    lines = [
        r"\begin{tabular}{l l l l l}", r"\hline",
        r"differentiated w.r.t. & adjoint & central differences & step $h$ & rel. difference \\",
        r"\hline",
    ]
    for name, ad, fd, step in rows:
        rel = abs(ad - fd) / max(abs(fd), 1e-30)
        lines.append(f"{name} & {ad:.8e} & {fd:.8e} & {step:.0e} & {rel:.1e} \\\\")
        print(f"    {name:40s} adjoint {ad: .8e}  fd {fd: .8e}  rel {rel:.1e}")
    lines += [r"\hline", r"\end{tabular}"]
    write_table("gradient_verification", "\n".join(lines))
    print(f"    solves per gradient: {n_solves}")
    RESULTS["solves_per_gradient"] = n_solves
    RESULTS["gradient_rows"] = [dict(name=n, adjoint=a, fd=f, step=s) for n, a, f, s in rows]
    RESULTS["max_grad_rel_error"] = max(
        abs(a - f) / max(abs(f), 1e-30) for _, a, f, _ in rows
    )


def _owners_all(V):
    dofs = np.asarray(V.elem_dofs)
    patch = np.asarray(V.elem_patch)
    owners = {}
    for e in range(V.n_elems):
        for d in dofs[e]:
            if d < V.n_scalar_basis:
                owners.setdefault(int(d), set()).add(int(patch[e]))
    return owners


if __name__ == "__main__":
    run_example("differentiability", differentiability)
