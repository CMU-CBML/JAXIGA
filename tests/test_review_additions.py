"""Tests for the additions made in response to the first review.

* boundary L2 projection of Dirichlet data (``DirichletBC(projection="l2")``);
* the load work ``external_work`` used as the compliance objective;
* gradients with respect to rational weights and to control points shared by
  two patches of a refined multipatch NURBS space;
* the error-norm quadrature default and the full/semi H1 norms;
* the raw-minimiser statistics of the energy solver.
"""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jaxiga as jx

ALL = lambda X: np.ones(len(X), dtype=bool)  # noqa: E731


def _square(deg=2, refine=2, vec=1):
    return jx.FunctionSpace(jx.primitives.rectangle(0, 0, 1, 1).elevate(deg).refine(refine),
                            vec=vec)


def _plate_space(deg, refine):
    return jx.FunctionSpace(
        [jx.primitives.plate_with_hole_sector(1.0, 4.0, k).elevate(deg).refine(refine)
         for k in range(4)], vec=2)


def _central(fn, x, i, h, order=4):
    flat = x.reshape(-1)
    f = lambda s: fn(flat.at[i].add(s * h).reshape(x.shape))  # noqa: E731
    if order == 4:
        return float((-f(2) + 8 * f(1) - 8 * f(-1) + f(-2)) / (12 * h))
    return float((f(1) - f(-1)) / (2 * h))


# -- projected Dirichlet data ------------------------------------------------

@pytest.mark.parametrize("value", [1, True])
def test_projection_returns_floating_coefficients(value):
    V = _square()
    bc = jx.DirichletBC(lambda x, p: value, "left", projection="l2")
    problem = jx.Poisson(V, dirichlet=[bc])
    for coeffs in (problem.resolve_dirichlet()[1],
                   jax.jit(lambda: problem.resolve_dirichlet()[1])()):
        assert jnp.issubdtype(coeffs.dtype, jnp.floating)
        np.testing.assert_allclose(coeffs, 1., atol=1e-13, rtol=0.)


def test_projection_reproduces_data_in_the_trace_space():
    V = _square(2, 2)
    exact = lambda x: x[0] ** 2 + 0.5 * x[1] ** 2  # noqa: E731
    errs = {}
    for proj in (None, "l2"):
        pr = jx.Poisson(V, dirichlet=[jx.DirichletBC(lambda x, p: exact(x), where=ALL,
                                                     projection=proj)],
                        source=lambda x, p: -3.0)
        errs[proj] = jx.errornorm(jx.solve(pr, params={"a0": 1.0}), exact, "L2")
    assert errs["l2"] < 1e-13
    assert errs[None] > 1e-4  # interpolation at control points is not exact


def test_projection_on_hierarchical_multipatch_space():
    patches = [jx.primitives.rectangle(0.0, 0.0, 1.0, 1.0).elevate(2).refine(1),
               jx.primitives.rectangle(-1.0, 0.0, 0.0, 1.0).elevate(2).refine(1)]
    V = jx.FunctionSpace(patches)
    V = jx.refine_elements(V, [0])
    assert V.is_hierarchical
    exact = lambda x: 1.0 + 2.0 * x[0] - x[1]  # noqa: E731
    pr = jx.Poisson(V, dirichlet=[jx.DirichletBC(lambda x, p: exact(x), where=ALL,
                                                 projection="l2")])
    assert jx.errornorm(jx.solve(pr, params={"a0": 1.0}), exact, "L2") < 1e-12


def test_projected_data_is_differentiable():
    V = _square(2, 2)
    pr = jx.Poisson(V, dirichlet=[jx.DirichletBC(
        lambda x, p: p["c"] * jnp.sin(3 * x[0]) * jnp.cos(x[1]), where=ALL, projection="l2")])
    loss = lambda c: jnp.sum(jx.solve(pr, params={"a0": 1.0, "c": c}).u ** 2)  # noqa: E731
    h = 1e-6
    fd = (loss(1.3 + h) - loss(1.3 - h)) / (2 * h)
    assert abs(float(jax.grad(loss)(1.3)) - float(fd)) < 1e-7 * abs(float(fd))


def test_unknown_projection_is_rejected():
    with pytest.raises(ValueError):
        jx.DirichletBC(0.0, where="left", projection="h1")


# -- external work / compliance ---------------------------------------------

def test_external_work_is_minus_twice_the_potential():
    from jaxiga.methods._common import build_context, total_energy

    V = _square(2, 2)
    pr = jx.Poisson(V, dirichlet=[jx.DirichletBC(0.0, where=ALL)],
                    source=lambda x, p: 1.0 + x[0])
    sol = jx.solve(pr, params={"a0": 1.0})
    ctx = build_context(pr, {"a0": 1.0})
    pi = total_energy(sol.u[ctx.dofmap.free], {"a0": 1.0}, ctx)
    assert abs(float(jx.external_work(sol)) + 2 * float(pi)) < 1e-14


def test_compliance_shape_gradient():
    V = _square(2, 1)
    base = jx.Poisson(V, dirichlet=[jx.DirichletBC(0.0, where=ALL)], source=lambda x, p: 1.0)

    def compliance(cpts):
        sol = jx.solve(base.with_space(dataclasses.replace(V, cpts=cpts)), params={"a0": 1.0})
        return jx.external_work(sol)

    g = np.asarray(jax.grad(compliance)(V.cpts)).reshape(-1)
    for i in (5, 11):
        fd = _central(compliance, V.cpts, i, 1e-6, order=2)
        assert abs(g[i] - fd) < 1e-7 * abs(fd)


# -- weights and shared control points on a refined multipatch mesh -----------

def test_weight_and_shared_control_point_gradients_multipatch():
    V = _plate_space(2, 2)
    c = 1.0 / np.sqrt(2.0)
    at = lambda px, py: (lambda x: np.hypot(x[:, 0] - px, x[:, 1] - py) < 1e-9)  # noqa: E731
    problem = jx.LinearElasticity(
        V, plane="stress",
        dirichlet=[jx.DirichletBC(0.0, where=at(-c, c)),
                   jx.DirichletBC(0.0, where=at(c, c), component=1)],
        neumann=[jx.Neumann(lambda x, n, p: 10.0 * jnp.array([n[0], 0.0]), where="outer")],
    )
    params = {"E": 1e5, "nu": 0.3}
    work = lambda space: jx.external_work(jx.solve(problem.with_space(space), params=params))  # noqa: E731
    by_w = lambda w: work(dataclasses.replace(V, wgts=w))  # noqa: E731
    by_c = lambda x: work(dataclasses.replace(V, cpts=x))  # noqa: E731

    # a basis function shared by two patches and not on the hole
    dofs, patch = np.asarray(V.elem_dofs), np.asarray(V.elem_patch)
    owners = {}
    for e in range(V.n_elems):
        for d in dofs[e]:
            owners.setdefault(int(d), set()).add(int(patch[e]))
    cpts, wgts = np.asarray(V.cpts), np.asarray(V.wgts)
    shared = next(d for d in sorted(owners)
                  if len(owners[d]) == 2 and 1.2 < np.hypot(*cpts[d]) < 3.5)
    rational = int(np.flatnonzero(wgts < 1 - 1e-9)[0])

    gw = np.asarray(jax.grad(by_w)(V.wgts))
    gc = np.asarray(jax.grad(by_c)(V.cpts)).reshape(-1)
    for ad, fd in ((gw[rational], _central(by_w, V.wgts, rational, 1e-4)),
                   (gw[shared], _central(by_w, V.wgts, shared, 1e-4)),
                   (gc[2 * shared], _central(by_c, V.cpts, 2 * shared, 1e-4))):
        assert abs(ad - fd) < 1e-5 * max(abs(fd), 1e-12)


# -- norms ------------------------------------------------------------------

def test_default_error_quadrature_is_converged():
    V = _square(2, 4)
    k = 2 * jnp.pi
    exact = lambda x: jnp.sin(k * x[0]) * jnp.sin(k * x[1])  # noqa: E731
    pr = jx.Poisson(V, dirichlet=[jx.DirichletBC(0.0, where=ALL)],
                    source=lambda x, p: 2 * k**2 * exact(x))
    sol = jx.solve(pr, params={"a0": 1.0})
    default = jx.errornorm(sol, exact, "L2")
    reference = jx.errornorm(sol, exact, "L2", quad=12)
    assembly_rule = jx.errornorm(sol, exact, "L2", quad=3)
    assert abs(default / reference - 1) < 1e-4
    assert abs(assembly_rule / reference - 1) > 1e-2  # the p+1 rule underestimates


def test_full_and_semi_h1_norms():
    V = _square(2, 3)
    pr = jx.Poisson(V, dirichlet=[jx.DirichletBC(0.0, where=ALL)], source=lambda x, p: 1.0)
    sol = jx.solve(pr, params={"a0": 1.0})
    zero = lambda x: jnp.zeros(1)  # noqa: E731
    zero_grad = lambda x: jnp.zeros((1, 2))  # noqa: E731
    semi = jx.errornorm(sol, zero, "H1_semi", exact_grad=zero_grad, relative=False)
    full = jx.errornorm(sol, zero, "H1", exact_grad=zero_grad, relative=False)
    l2 = jx.errornorm(sol, zero, "L2", relative=False)
    assert abs(full**2 - semi**2 - l2**2) < 1e-12 * full**2
    assert abs(jx.norm(sol, "H1_semi") - semi) < 1e-12
    assert abs(jx.norm(sol, "H1") - full) < 1e-12


# -- energy solver statistics -----------------------------------------------

def test_energy_solver_reports_raw_minimiser():
    V = _square(3, 2)
    pr = jx.Poisson(V, dirichlet=[jx.DirichletBC(0.0, where=ALL)],
                    source=lambda x, p: 1.0 + x[0] * x[1])
    g = jx.solve(pr, params={"a0": 1.0})
    raw = jx.solve(pr, params={"a0": 1.0}, method="energy", tol=1e-8, implicit=False)
    cor = jx.solve(pr, params={"a0": 1.0}, method="energy", tol=1e-8)
    assert not raw.stats["implicit_correction"] and cor.stats["implicit_correction"]
    assert float(raw.stats["raw_grad_norm"]) <= 1e-8
    assert int(raw.stats["steps"]) > 1
    scale = float(jnp.max(jnp.abs(g.u)))
    # the correction is an exact Newton step for a quadratic energy
    assert float(jnp.max(jnp.abs(cor.u - g.u))) / scale < 1e-12
    assert float(jnp.max(jnp.abs(raw.u - g.u))) / scale > 1e-12


# -- second review: corrections ------------------------------------------------

def test_projection_keeps_selected_points_without_trace():
    """A selected point whose basis has no trace on a projected face.

    The left edge plus the bottom point (0.125, 0): the point's element touches
    the left edge, but its basis function vanishes there. It used to put a zero
    row into the boundary mass solve (NaN); it now keeps its interpolated value.
    """
    V = _square(2, 2)
    X = np.asarray(V.cpts)

    def where(P):
        P = np.asarray(P)
        return (np.abs(P[:, 0]) < 1e-9) | ((np.abs(P[:, 0] - 0.125) < 1e-9)
                                           & (np.abs(P[:, 1]) < 1e-9))

    g = lambda x, p: jnp.cos(3 * x[1]) + x[0]  # noqa: E731
    pr = jx.Poisson(V, dirichlet=[jx.DirichletBC(g, where=where, projection="l2")],
                    source=lambda x, p: 1.0)
    edge_only = jx.Poisson(
        V, dirichlet=[jx.DirichletBC(g, where=lambda P: np.abs(np.asarray(P)[:, 0]) < 1e-9,
                                     projection="l2")],
        source=lambda x, p: 1.0)
    u = jx.solve(pr, params={}).u
    u_jit = jax.jit(lambda a: jx.solve(pr, params={"a": a}).u)(1.0)
    assert bool(jnp.all(jnp.isfinite(u))) and bool(jnp.all(jnp.isfinite(u_jit)))
    point = int(np.flatnonzero((np.abs(X[:, 0] - 0.125) < 1e-9) & (np.abs(X[:, 1]) < 1e-9))[0])
    assert abs(float(u[point]) - 1.125) < 1e-14
    left = np.flatnonzero(np.abs(X[:, 0]) < 1e-9)
    ref = jx.solve(edge_only, params={}).u
    assert float(jnp.max(jnp.abs(u[left] - ref[left]))) < 1e-13


def test_external_work_uses_the_quadrature_of_the_solve():
    V = _square(2, 2)
    src = lambda x, p: jnp.exp(15.0 * (x[0] - 1.0))  # noqa: E731
    bc = [jx.DirichletBC(0.0, where=ALL)]
    by_solve = jx.solve(jx.Poisson(V, dirichlet=bc, source=src), params={}, quadrature=8)
    by_problem = jx.solve(jx.Poisson(V, dirichlet=bc, source=src, quadrature=8), params={})
    w_solve, w_problem = float(jx.external_work(by_solve)), float(jx.external_work(by_problem))
    assert abs(w_solve - w_problem) < 1e-12 * abs(w_problem)


def test_energy_statistics_report_a_skipped_correction():
    V = _square(2, 2)
    pr = jx.Poisson(V, dirichlet=[jx.DirichletBC(0.0, where=ALL)], source=lambda x, p: 1.0)
    with pytest.warns(RuntimeWarning):
        sol = jx.solve(pr, params={"a0": 1.0}, method="energy", max_steps=1)
    assert not bool(sol.stats["minimizer_converged"])
    assert not bool(sol.stats["implicit_correction"])


def test_collocation_rejects_matrix_free():
    pr = jx.Poisson(_square(), dirichlet=[jx.DirichletBC(0., "left")])
    with pytest.raises(ValueError, match="matrix_free"):
        jx.solve(pr, method="collocation", linear=jx.LinearOptions(method="cg", matrix_free=True))


def test_collocation_reports_norms_before_and_after_the_correction():
    V = _square(3, 2)
    pr = jx.Poisson(V, dirichlet=[jx.DirichletBC(0.0, where=ALL)],
                    source=lambda x, p: 2.0 * jnp.sin(jnp.pi * x[0]))
    st = jx.solve(pr, params={"a0": 1.0}, method="collocation").stats
    for key in ("iteration_grad_norm", "iteration_converged", "implicit_correction"):
        assert key in st
    assert bool(st["iteration_converged"]) and bool(st["implicit_correction"])
    assert bool(st["converged"])
    raw = jx.solve(pr, params={"a0": 1.0}, method="collocation", implicit=False).stats
    assert not bool(raw["implicit_correction"])


def test_adapt_history_keeps_the_former_h1_key():
    from jaxiga.post.estimators import _HistoryEntry

    entry = _HistoryEntry({"L2": 1.0, "H1_semi": 2.0})
    with pytest.warns(DeprecationWarning):
        assert entry["H1"] == 2.0
    with pytest.warns(DeprecationWarning):
        assert entry.get("H1") == 2.0
    assert "H1" in entry and "H1" not in entry.keys()
    assert entry.get("H2", 7) == 7 and "H2" not in entry
    with pytest.raises(KeyError):
        entry["H2"]
    assert "H1" not in _HistoryEntry({"L2": 1.0})


def _edges_problem(order, value):
    V = _square(2, 2)
    left = jx.DirichletBC(value, where=lambda P: np.abs(np.asarray(P)[:, 0]) < 1e-9,
                          projection="l2")
    bottom = jx.DirichletBC(value, where=lambda P: np.abs(np.asarray(P)[:, 1]) < 1e-9,
                            projection="l2")
    bcs = [left, bottom] if order == "lb" else [bottom, left]
    return jx.Poisson(V, dirichlet=bcs, source=lambda x, p: 1.0)


def test_projected_conditions_do_not_depend_on_their_order():
    """Two projected edges share the corner coefficient: one joint projection."""
    g = lambda x, p: p["a"] * (jnp.exp(4.0 * x[0]) + x[1])  # noqa: E731
    out = {}
    for order in ("lb", "bl"):
        pr = _edges_problem(order, g)
        out[order] = (jx.solve(pr, params={"a": 1.0}).u,
                      jax.jit(lambda a, pr=pr: jx.solve(pr, params={"a": a}).u)(1.0))
    for u in (out["lb"][1], out["bl"][0], out["bl"][1]):
        assert float(jnp.max(jnp.abs(u - out["lb"][0]))) < 1e-12


def test_projected_conditions_still_detect_conflicting_data():
    V = _square(2, 2)
    left = jx.DirichletBC(lambda x, p: 1.0 + x[1], projection="l2",
                          where=lambda P: np.abs(np.asarray(P)[:, 0]) < 1e-9)
    bottom = jx.DirichletBC(lambda x, p: 2.0 + x[0], projection="l2",
                            where=lambda P: np.abs(np.asarray(P)[:, 1]) < 1e-9)
    with pytest.raises(ValueError, match="conflicting Dirichlet"):
        jx.solve(jx.Poisson(V, dirichlet=[left, bottom], source=lambda x, p: 1.0), params={})


def test_repeated_projected_edge_has_unit_weight_per_component():
    V = _square(vec=2)
    g = lambda x, p: jnp.array([jnp.exp(4 * x[0]) + x[1], 2.0])
    edges = [jx.DirichletBC(g, side, projection="l2") for side in ("left", "bottom")]
    repeat = jx.DirichletBC(lambda x, p: g(x, p)[0], "left", component=0, projection="l2")
    ref = jx.Problem(V, dirichlet=edges).resolve_dirichlet()[1]
    for bcs in (edges + [repeat], [repeat] + edges):
        np.testing.assert_allclose(jx.Problem(V, dirichlet=bcs).resolve_dirichlet()[1], ref,
                                   rtol=1e-12, atol=1e-12)


def test_projected_conflicts_between_control_points_and_under_jit():
    V = _square(refine=0)
    # This function vanishes at all three control points on the edge.
    def bubble(x, p):
        y = x[1]
        return p * (y * (y - .5) * (y - 1))**2

    left = jx.DirichletBC(lambda x, p: 0., "left", projection="l2")
    for side, fn in (("left", bubble), ("bottom", lambda x, p: p + x[0])):
        other = jx.DirichletBC(fn, side, projection="l2")
        problem = jx.Poisson(V, dirichlet=[left, other])
        with pytest.raises(ValueError, match="conflicting Dirichlet"):
            problem.resolve_dirichlet(1.)
        compiled = jax.jit(lambda p: problem.resolve_dirichlet(p)[1])
        assert np.isfinite(compiled(0.)).all()
        with pytest.raises((ValueError, RuntimeError), match="conflicting Dirichlet"):
            compiled(1.).block_until_ready()


def test_projected_conditions_meet_on_the_physical_nurbs_arc():
    from jaxiga.geometry.nurbs import Patch

    base = jx.primitives.quarter_annulus(1., 2.)
    net = np.vstack([np.column_stack((base.ctrl_pts, np.full(len(base.ctrl_pts), z)))
                     for z in (0., 1.)])
    volume = Patch.create((*base.knots, (0, 0, 1, 1)), (*base.degree, 1),
                          net, np.tile(base.weights, 2), labels={"u0": "inner", "w0": "cap"})
    V = jx.FunctionSpace(volume)
    inner = jx.DirichletBC(0., "inner", projection="l2")
    cap = jx.DirichletBC(lambda x, p: x[0]**2 + x[1]**2 - 1, "cap", projection="l2")
    coeffs = jx.Poisson(V, dirichlet=[inner, cap]).resolve_dirichlet()[1]
    assert np.isfinite(coeffs).all()


def test_projection_with_a_small_positive_weight_is_the_least_squares_fit():
    """A tiny NURBS weight must not remove its coefficient from the projection."""
    from jaxiga.space.evaluation import evaluate

    V = _square(2, 2)
    X = np.asarray(V.cpts)
    left = np.flatnonzero(np.abs(X[:, 0]) < 1e-9)
    w = np.asarray(V.wgts).copy()
    w[left[len(left) // 2]] = 1e-8
    V = dataclasses.replace(V, wgts=jnp.asarray(w))
    bc = jx.DirichletBC(lambda x, p: x[1] ** 2, projection="l2",
                        where=lambda P: np.abs(np.asarray(P)[:, 0]) < 1e-9)
    pr = jx.Poisson(V, dirichlet=[bc], source=lambda x, p: 1.0)
    sol = jx.solve(pr, params={})
    ps, _ = pr._dirichlet_projection[0]
    b = evaluate(V, ps)
    R, d, W, y = (np.asarray(b.R), np.asarray(b.dofs), np.asarray(b.w),
                  np.asarray(b.x)[..., 1])
    err = float(np.sqrt(np.sum(W * (np.asarray(sol.at(basis=b))[..., 0] - y**2) ** 2)))
    cols = sorted(set(d.ravel()) & set(left.tolist()))
    A = np.zeros((R.shape[0] * R.shape[1], len(cols)))
    for f in range(R.shape[0]):
        for a in range(R.shape[2]):
            if d[f, a] in cols:
                A[f * R.shape[1]:(f + 1) * R.shape[1], cols.index(d[f, a])] += R[f, :, a]
    sw = np.sqrt(W).ravel()
    c = np.linalg.lstsq(A * sw[:, None], (y**2).ravel() * sw, rcond=None)[0]
    best = float(np.sqrt(np.sum(W.ravel() * (A @ c - (y**2).ravel()) ** 2)))
    assert abs(err - best) < 1e-8 * max(best, 1e-12) + 1e-12


def test_external_work_keeps_the_chunking_of_the_solve():
    V = _square(2, 3)
    pr = jx.Poisson(V, dirichlet=[jx.DirichletBC(0.0, where="left")],
                    source=lambda x, p: p["f"] * jnp.sin(3.0 * x[0]),
                    neumann=[jx.Neumann(lambda x, n, p: jnp.array([1.0]), where="right")])
    whole = jx.solve(pr, params={"f": 2.0})
    chunked = jx.solve(pr, params={"f": 2.0}, chunk=7)
    assert chunked.chunk == 7
    assert abs(float(jx.external_work(chunked)) - float(jx.external_work(whole))) < 1e-12
    g = jax.grad(lambda f: jx.external_work(jx.solve(pr, params={"f": f}, chunk=7)))(2.0)
    g0 = jax.grad(lambda f: jx.external_work(jx.solve(pr, params={"f": f})))(2.0)
    assert abs(float(g) - float(g0)) < 1e-10 * abs(float(g0))
