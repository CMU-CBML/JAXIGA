"""Problem definition: pointwise physics plus boundary conditions.

A problem is defined by a pointwise energy density ``psi(grad_u, u, x, params)``.
Everything the solution methods need is derived from it by automatic
differentiation, so one definition serves the Galerkin, energy-minimization and
collocation paths.

Nonvariational problems may override ``flux`` and ``mass`` for collocation.
Galerkin and energy minimisation require ``energy``; their residuals and
tangents are derivatives of the discrete potential.
"""

from __future__ import annotations

import dataclasses
from typing import Callable, Sequence

import jax
import jax.numpy as jnp
import numpy as np


@dataclasses.dataclass(frozen=True)
class DirichletBC:
    """Prescribe solution values on part of the boundary.

    Parameters
    ----------
    value : float or callable
        A constant, or ``g(x, params)`` returning the value at a physical point.
    where : str or callable
        A boundary label, or a predicate ``pred(x) -> bool array`` over
        physical coordinates.
    component : int or None
        Which solution component to constrain; ``None`` constrains all of them.
    projection : {None, "l2"}
        How the prescribed value is turned into control coefficients. The
        default (``None``) evaluates it at the control points, which is exact
        for constant data but only approximates non-constant data, since the
        basis is not interpolatory. ``"l2"`` computes the boundary
        :math:`L^2` projection instead: the selected coefficients minimise
        :math:`\\int_\\Gamma (u_h - g)^2\\,d\\Gamma` over the boundary faces
        on which every non-vanishing basis function is selected. Selected dofs
        on no such face (single-point constraints) keep the interpolated
        value. Several projected conditions are projected jointly, so a
        coefficient they share (a corner) does not depend on their order.
        Shared faces are integrated once per component. Prescriptions must
        agree at the sampled physical overlap, including edges and corners. A
        coefficient that a pointwise condition also prescribes keeps that
        value. The projection is traced, so ``g`` may depend on parameters and
        on the geometry. Tensor-product and hierarchical spaces only, and not
        on embedded surfaces (shells), whose boundary evaluation raises
        ``NotImplementedError`` when the problem is constructed.

    Note on ``where`` predicates: for Dirichlet conditions the predicate is
    evaluated at the **control points** of boundary dofs and selects dofs,
    not elements. Dirichlet data lives on dofs, and dof granularity is what
    makes single-point constraints (used to remove rigid-body modes)
    expressible. Neumann predicates select elements, since they are integrated.
    """

    value: float | Callable
    where: str | Callable
    component: int | None = None
    projection: str | None = None

    def __post_init__(self):
        if self.projection not in (None, "l2"):
            raise ValueError(f"unknown Dirichlet projection {self.projection!r}; use None or 'l2'")


@dataclasses.dataclass(frozen=True)
class ClampedBC(DirichletBC):
    """Clamp a boundary of a second-gradient problem: value *and* slope.

    A C^1 discretization needs two layers of control points constrained to fix
    the normal derivative, not one. This resolves to the boundary dofs plus the
    adjacent tensor-grid layer, which is exactly a zero normal slope for an
    open knot vector. Only homogeneous clamping is supported.
    """

    value: float | Callable = 0.0
    where: str = ""
    component: int | None = None

    def __post_init__(self):
        if self.projection is not None:
            raise ValueError("ClampedBC is homogeneous and takes no projection")
        if not isinstance(self.where, str):
            raise TypeError("ClampedBC takes a boundary label, not a predicate")
        if callable(self.value) or float(self.value) != 0.0:
            raise ValueError(
                "only homogeneous clamping is supported; a non-zero slope needs "
                "the second control-point layer positioned explicitly"
            )


@dataclasses.dataclass(frozen=True)
class Neumann:
    """Prescribe a traction or flux on part of the boundary.

    ``value`` is ``t(x, n, params)`` returning a ``(vec,)`` array, where ``n``
    is the outward unit normal.
    """

    value: Callable
    where: str | Callable


class Problem:
    """Base class. Subclass and override :meth:`energy` (or ``flux``/``mass``)."""

    fields: dict = {}
    is_linear: bool = False
    # Opt-in for automatic CG selection, assuming admissible material
    # coefficients and boundary conditions that remove the nullspace.
    is_positive_definite: bool = False
    # Second-gradient problems (Kirchhoff-Love plates and shells, strain
    # gradient elasticity). When True the interior Gauss set is evaluated at
    # order 2 and ``energy`` also receives ``hess_u`` of shape ``(vec, n_d2)``
    # in Voigt order. C^1 continuity comes free inside a patch at p >= 2, which
    # is the capability that separates IGA from standard FEM here.
    needs_hessian: bool = False

    def __init__(
        self,
        space,
        *,
        dirichlet: Sequence[DirichletBC] = (),
        neumann: Sequence[Neumann] = (),
        source: Callable | None = None,
        quadrature: int | None = None,
    ):
        if space.cell_type in {"simplex", "mixed"} and self.needs_hessian:
            raise NotImplementedError("simplex spaces are C0; fourth-order forms require C1 coupling")
        self.space = space
        self.dirichlet = tuple(dirichlet)
        self.neumann = tuple(neumann)
        self.source = source
        self.quadrature = quadrature

        for bc in self.dirichlet:
            if bc.component is not None and not (0 <= bc.component < space.vec):
                raise ValueError(
                    f"DirichletBC component {bc.component} is out of range for a "
                    f"space with vec={space.vec}"
                )

        # Which dofs each condition constrains is fixed at construction, using
        # concrete control-point locations: `where` predicates are setup-time
        # by contract (they cannot depend on params, and must not change under
        # tracing). Only the prescribed *values* are recomputed per solve, so
        # they may be traced and carry gradients.
        cpts = np.asarray(space.cpts)
        self._dirichlet_dofs = tuple(
            (bc, _resolve_dirichlet_dofs(space, bc, cpts)) for bc in self.dirichlet
        )
        # Boundary faces and quadrature for projected Dirichlet data, fixed at
        # setup like the dof selection itself.
        self._dirichlet_projection = {
            i: _projection_faces(space, dofs)
            for i, (bc, dofs) in enumerate(self._dirichlet_dofs)
            if bc.projection == "l2"
        }
        self._projection_overlaps = _projection_overlaps(
            space, self._dirichlet_dofs, self._dirichlet_projection
        )
        # Neumann selections are stored on the problem, never written back into
        # the space: two problems may select different parts of the same labeled
        # side, and a registry keyed by anything less than the selection itself
        # would let one silently overwrite the other.
        self._neumann_sets = tuple(
            (bc, _resolve_neumann_set(space, bc.where)) for bc in self.neumann
        )

    # -- pointwise kernels -------------------------------------------------

    def energy(self, grad_u, u, x, params, hess_u=None):
        """Energy density at one material point.

        ``grad_u`` is ``(vec, dim)``, ``u`` is ``(vec,)``, ``x`` is ``(dim,)``.
        ``hess_u`` is ``(vec, n_d2)`` in Voigt order, and is passed only when
        the problem sets ``needs_hessian``.
        """
        raise NotImplementedError(
            f"{type(self).__name__} defines neither energy() nor flux()/mass(); "
            "override energy() to use the Galerkin or energy methods"
        )

    def flux(self, grad_u, u, x, params):
        """``d psi / d grad_u``, shape ``(vec, dim)`` (JAX-FEM tensor map)."""
        return jax.grad(self.energy, argnums=0)(grad_u, u, x, params)

    def mass(self, grad_u, u, x, params):
        """``d psi / d u``, shape ``(vec,)`` (JAX-FEM mass map)."""
        return jax.grad(self.energy, argnums=1)(grad_u, u, x, params)

    # -- problem rebinding -------------------------------------------------

    def with_space(self, space) -> "Problem":
        """A copy of this problem on a different (same-connectivity) space.

        Used for shape derivatives: the geometry changes, the physics does not.
        """
        clone = object.__new__(type(self))
        clone.__dict__.update(self.__dict__)
        clone.space = space
        return clone

    # -- boundary condition resolution (setup stage) ----------------------

    def resolve_dirichlet(self, params=None):
        """Prescribed global dof indices and their values.

        By default, values are interpolated at control points, which is exact
        for constant data. Non-constant data is then only approximated; a
        condition with ``projection="l2"`` uses the boundary :math:`L^2`
        projection instead (see :class:`DirichletBC`).
        """
        space = self.space
        # Traced-safe: under a shape derivative these are tracers.
        cpts = space.cpts

        entries = {}  # global dof -> value (possibly traced)
        provenance = {}  # global dof -> (bc index, scalar dof) for error messages

        setups = getattr(self, "_dirichlet_projection", {})
        joint = {}
        if setups:
            # Pointwise values first: a coefficient that a pointwise condition
            # prescribes is known data for the projection, whatever the order.
            fixed = {}
            for bc_idx, (bc, scalar_dofs) in enumerate(self._dirichlet_dofs):
                if bc_idx in setups:
                    continue
                comps = range(space.vec) if bc.component is None else [bc.component]
                for sd in scalar_dofs:
                    val = (jnp.atleast_1d(jnp.asarray(bc.value(cpts[sd], params)))
                           if callable(bc.value)
                           else np.atleast_1d(np.asarray(bc.value, dtype=float)))
                    for c in comps:
                        fixed.setdefault(c, {})[int(sd)] = (
                            val[c] if val.shape[0] == space.vec else val[0])
            joint = _project_dirichlet(
                space,
                [(i, bc, sd, setups[i]) for i, (bc, sd) in enumerate(self._dirichlet_dofs)
                 if i in setups],
                fixed, params, self._projection_overlaps,
            )

        for bc_idx, (bc, scalar_dofs) in enumerate(self._dirichlet_dofs):
            comps = range(space.vec) if bc.component is None else [bc.component]

            projected = joint.get(bc_idx)

            for k_sd, sd in enumerate(scalar_dofs):
                if projected is not None:
                    val = projected[k_sd]
                elif callable(bc.value):
                    # may legitimately depend on params, so it can be traced
                    val = jnp.atleast_1d(jnp.asarray(bc.value(cpts[sd], params)))
                else:
                    # a literal stays concrete: wrapping it in jnp inside a jit
                    # trace would turn a constant into a tracer for no reason
                    val = np.atleast_1d(np.asarray(bc.value, dtype=float))

                for c in comps:
                    g = int(space.vec * sd + c)
                    v = val[c] if val.shape[0] == space.vec else val[0]

                    if g in entries:
                        prev_bc, prev_sd = provenance[g]
                        if _conflicts(entries[g], v):
                            raise ValueError(
                                f"conflicting Dirichlet conditions on dof {g} "
                                f"(component {c} of scalar basis {sd}): boundary "
                                f"conditions {prev_bc} and {bc_idx} prescribe "
                                f"different values"
                            )
                    entries[g] = v
                    provenance[g] = (bc_idx, sd)

        if not entries:
            return np.zeros(0, dtype=int), jnp.zeros(0)

        dofs = np.array(sorted(entries), dtype=int)
        vals = [entries[int(d)] for d in dofs]
        # keep an all-constant set concrete; mixed sets promote to traced
        if any(isinstance(v, jax.core.Tracer) or isinstance(v, jnp.ndarray) for v in vals):
            values = jnp.stack([jnp.asarray(v) for v in vals])
        else:
            values = np.asarray(vals, dtype=float)
        return dofs, values

    def resolve_neumann(self):
        """``(condition, BoundarySet)`` for each Neumann condition."""
        return list(self._neumann_sets)


def _unit_weight_space(space):
    """The same space with unit NURBS weights, for structural support tests.

    Positive weights do not change where a rational basis function vanishes,
    but small ones make its values small; the support is therefore read from
    the B-spline (unit-weight) basis, whose nonzero values are not scaled.
    """
    import dataclasses

    try:
        return dataclasses.replace(space, wgts=np.ones(np.shape(space.wgts)))
    except (TypeError, ValueError):  # pragma: no cover - spaces without a wgts field
        return space


def _projection_faces(space, scalar_dofs, n_quad=None):
    """Boundary faces, Gauss points and trace support for projected Dirichlet data.

    A face is used when every basis function that does not vanish on it is
    among the selected dofs, so the projection never has to move an
    unconstrained coefficient. Returns ``None`` when no face qualifies, else
    ``(pointset, support)`` with ``support[f, a]`` true when local basis
    function ``a`` of face ``f`` does not vanish on that face. Setup stage:
    concrete arrays only.
    """
    from jaxiga.space import pointset as P
    from jaxiga.space.evaluation import evaluate
    from jaxiga.space.function_space import BoundarySet

    if space.cell_type in {"simplex", "mixed"}:
        raise NotImplementedError("projected Dirichlet data needs a tensor-product or THB space")
    faces = {}
    for b in space.boundaries.values():
        for e, sd in zip(np.asarray(b.elems), np.asarray(b.sides)):
            faces[(int(e), int(sd))] = None
    if not faces:
        raise ValueError("the space has no boundary faces to project onto")
    elems = np.array([f[0] for f in faces], dtype=int)
    sides = np.array([f[1] for f in faces], dtype=int)
    n = (max(space.degree) + 3) if n_quad is None else int(n_quad)
    every = BoundarySet(elems=elems, sides=sides, dofs=np.asarray(scalar_dofs))
    unit = _unit_weight_space(space)
    basis = evaluate(unit, P.boundary_gauss(unit, every, n))
    # B-spline values at interior Gauss points of a face are either exactly
    # zero (no support there) or bounded well away from zero.
    nonzero = np.abs(np.asarray(basis.R)).max(axis=1) > 1e-12  # (faces, n_local)
    dofs = np.asarray(basis.dofs)
    selected = set(int(d) for d in np.asarray(scalar_dofs))
    keep = np.array([
        all(int(d) in selected for d in dofs[f][nonzero[f]])
        for f in range(len(elems))
    ], dtype=bool)
    if not keep.any():
        return None
    pointset = P.boundary_gauss(
        space, BoundarySet(elems=elems[keep], sides=sides[keep],
                           dofs=np.asarray(scalar_dofs)), n
    )
    return pointset, nonzero[keep]


def _projection_overlaps(space, conditions, setups):
    """Locate common face, edge and corner samples while geometry is concrete.

    The tensor rule includes endpoints so that adjacent faces share samples
    even across patch interfaces. Keep reference points for the traced solve.
    A NURBS control point need not lie on the physical boundary.
    """
    if len(setups) < 2:
        return {}

    from itertools import combinations, product
    from scipy.spatial import cKDTree
    from jaxiga.space.evaluation import evaluate
    from jaxiga.space.pointset import PointSet, gauss_1d

    samples = {}

    def trace(i):
        if i not in samples:
            ps, _ = setups[i]
            nodes = np.r_[-1., gauss_1d(max(space.degree) + 3)[0], 1.]
            refs = []
            for side in ps.sides:
                axis, end = divmod(int(side), 2)
                axes = [nodes] * space.dim
                axes[axis] = [2 * end - 1]
                refs.append(list(product(*axes)))
            points = PointSet(ps.elems, np.asarray(refs))
            basis = evaluate(space, points)
            x = np.asarray(basis.x).reshape(-1, space.dim_phys)
            samples[i] = points, x, basis
        return samples[i]

    overlaps = {}
    for i, j in combinations((k for k in setups if setups[k] is not None), 2):
        left, a = conditions[i]
        right, b = conditions[j]
        if (left.component is not None and right.component is not None
                and left.component != right.component):
            continue
        if not np.intersect1d(a, b).size:
            continue
        points, x, basis = trace(i)
        _, y, _ = trace(j)
        distance, _ = cKDTree(y).query(x)
        shared = np.flatnonzero(distance <= 1e-12 * max(1., np.abs(x).max()))
        if shared.size:
            f, q = np.divmod(shared, points.n_q)
            active = np.asarray(basis.R)[f, q] != 0
            shared_dofs = set(np.asarray(basis.dofs)[f][active])
            overlaps[i, j] = (PointSet(points.elems[f], points.ref[f, q, None, :]), shared_dofs)
    return overlaps


def _check_projected_values(a, b, message):
    """Check traced boundary data at execution time as well as in eager calls."""
    def check(ok):
        if not ok:
            raise ValueError(message)

    ok = jnp.all(jnp.abs(jnp.asarray(a, float) - jnp.asarray(b, float)) <= 1e-12)
    if isinstance(ok, jax.core.Tracer):
        jax.lax.cond(ok, lambda: None, lambda: jax.debug.callback(check, ok))
    else:
        check(ok)


def _project_dirichlet(space, projected, fixed, params, overlaps):
    """Joint boundary L2 projection of all projected Dirichlet conditions.

    ``projected`` lists ``(bc_idx, bc, scalar_dofs, setup)`` for the
    conditions with ``projection="l2"``; ``fixed[c]`` maps scalar dofs whose
    component ``c`` is prescribed pointwise by another condition to that value.
    Returns ``{bc_idx: (n_selected, vec)}`` coefficients.

    The conditions are projected together, one component at a time: a
    coefficient shared by two conditions (the corner of two projected edges)
    is one unknown of one least-squares problem over the faces of both, so the
    result does not depend on the order of the conditions. A coefficient that a
    pointwise condition also prescribes keeps that value and enters the
    projection as known data. Selected coefficients whose basis function has no
    trace on any projected face (single-point constraints, or an isolated point
    next to a projected edge) keep their interpolated value.
    """
    from jaxiga.space.evaluation import evaluate

    vec = space.vec
    cpts = space.cpts
    out = {}
    per_bc = {}

    def prescribed(bc, x):
        val = bc.value(x, params) if callable(bc.value) else bc.value
        return jnp.atleast_1d(jnp.asarray(val, dtype=float))

    for bc_idx, bc, sdofs, setup in projected:
        sdofs = np.asarray(sdofs)
        interp = jax.vmap(lambda x: prescribed(bc, x))(cpts[sdofs])
        faces = None
        if setup is not None:
            pointset, support = setup
            basis = evaluate(space, pointset)
            g = jax.vmap(jax.vmap(lambda x: prescribed(bc, x)))(basis.x)
            faces = (basis, g, support, list(zip(pointset.elems, pointset.sides)))
        per_bc[bc_idx] = (bc, sdofs, interp, faces)
        # A floating-point projection can have fractional coefficients even
        # when the prescribed function returns integers or booleans.
        out[bc_idx] = jnp.zeros((len(sdofs), vec), dtype=jnp.result_type(float))

    def comp_of(arr, c):
        return arr[..., c] if arr.shape[-1] == vec else arr[..., 0]

    for (i, j), (points, _) in overlaps.items():
        x = evaluate(space, points).x[:, 0]
        left, right = per_bc[i][0], per_bc[j][0]
        a = jax.vmap(lambda xx: prescribed(left, xx))(x)
        b = jax.vmap(lambda xx: prescribed(right, xx))(x)
        for c in range(vec):
            if left.component in (None, c) and right.component in (None, c):
                _check_projected_values(
                    comp_of(a, c), comp_of(b, c),
                    f"conflicting Dirichlet conditions {i} and {j} on component {c}"
                )

    for c in range(vec):
        members = [k for k, (bc, *_) in per_bc.items()
                   if bc.component is None or bc.component == c]
        if not members:
            continue
        union = np.unique(np.concatenate([per_bc[k][1] for k in members]))
        nu = len(union)
        loc = np.full(int(space.n_scalar_basis) + 1, nu, dtype=int)
        loc[union] = np.arange(nu)

        # Compare at control points only for isolated point constraints.
        # Face data have already been checked on the physical trace.
        value = [None] * nu
        owner = [None] * nu
        for k in members:
            bc, sdofs, interp, _ = per_bc[k]
            for i, sd in enumerate(sdofs):
                v = comp_of(interp[i], c)
                u = loc[sd]
                overlap = overlaps.get((owner[u], k))
                if value[u] is not None and (overlap is None or sd not in overlap[1]):
                    _check_projected_values(
                        value[u], v,
                        f"conflicting Dirichlet conditions on component {c} of "
                        f"scalar basis {int(sd)}: boundary conditions {owner[u]} and "
                        f"{k} prescribe different values"
                    )
                if value[u] is None:
                    value[u], owner[u] = v, k
        known = np.zeros(nu, dtype=bool)
        for sd, v in fixed.get(c, {}).items():
            u = loc[sd] if sd < len(loc) - 1 else nu
            if u < nu:
                _check_projected_values(
                    value[u], v,
                    f"conflicting Dirichlet conditions on component {c} of "
                    f"scalar basis {int(sd)}: a projected and a pointwise "
                    "condition prescribe different values"
                )
                value[u], known[u] = v, True
        vals = jnp.stack([jnp.asarray(v, dtype=jnp.result_type(float)) for v in value])

        M = jnp.zeros((nu + 1, nu + 1))
        b = jnp.zeros(nu + 1)
        on_face = np.zeros(nu, dtype=bool)
        seen = set()
        for k in members:
            faces = per_bc[k][3]
            if faces is None:
                continue
            basis, g, support, keys = faces
            # A repeated prescription must not change the relative weight of
            # an edge in the joint projection at a corner.
            fresh = np.array([key not in seen for key in keys])
            seen.update(keys)
            if not fresh.any():
                continue
            weights = basis.w * fresh[:, None]
            idx = loc[np.asarray(basis.dofs)]
            # Structural trace support, not a numerical threshold: a tiny but
            # positive NURBS weight leaves its coefficient in the projection.
            idx = np.where(support, idx, nu)
            on_face[np.unique(idx[idx < nu])] = True
            R = jnp.where(jnp.asarray(support)[:, None, :], basis.R, 0.0)
            M = M.at[idx[:, :, None], idx[:, None, :]].add(
                jnp.einsum("fq,fqa,fqb->fab", weights, R, R))
            b = b.at[idx].add(jnp.einsum("fq,fqa,fq->fa", weights, R, comp_of(g, c)))
        M, b = M[:nu, :nu], b[:nu]

        unknown = on_face & ~known
        if unknown.any():
            u_ix, k_ix = np.flatnonzero(unknown), np.flatnonzero(~unknown)
            rhs = b[u_ix] - M[np.ix_(u_ix, k_ix)] @ vals[k_ix]
            M_uu = M[np.ix_(u_ix, u_ix)]
            # Symmetric diagonal scaling: small weights give small mass entries
            # without making the projection ill-posed.
            scale = 1.0 / jnp.sqrt(jnp.diagonal(M_uu))
            y = jnp.linalg.solve(M_uu * scale[:, None] * scale[None, :], rhs * scale)
            vals = vals.at[u_ix].set(y * scale)

        for k in members:
            sdofs = per_bc[k][1]
            out[k] = out[k].at[:, c].set(vals[loc[sdofs]])
    return out


def _conflicts(a, b) -> bool:
    """Whether two prescribed values disagree, skipping the check when traced."""
    try:
        return abs(float(a) - float(b)) > 1e-12
    except Exception:
        # Traced values cannot be compared at trace time; the setup-stage run
        # that built this problem already validated the concrete case.
        return False


def _clamped_dofs(space, label) -> np.ndarray:
    """Boundary dofs of a label plus the adjacent control-point layer."""
    from jaxiga.geometry.multipatch import side_indices

    if space.cell_type in {"simplex", "mixed"}:
        raise NotImplementedError("ClampedBC requires C1 continuity; simplex spaces are C0")
    if space.is_hierarchical:
        raise NotImplementedError(
            "ClampedBC on a hierarchical space is not supported: the second "
            "control-point layer is not a single tensor-grid layer once levels "
            "mix. Clamp on a tensor-product space, or use a simply supported edge."
        )
    if space.patches is None:
        raise ValueError("ClampedBC needs a space built from patches")

    dofs = set(int(d) for d in np.asarray(space.boundary(label).dofs))
    found = False
    for i, patch in enumerate(space.patches):
        labels = patch.label_map
        for d in range(patch.dim):
            for end in (0, 1):
                side = f"{'uvw'[d]}{end}"
                if labels.get(side, f"patch{i}/{side}") != label:
                    continue
                found = True
                inner = side_indices(patch, side, offset=1)
                dofs.update(
                    int(g) for g in np.asarray(space.topology.local_to_global[i])[inner]
                )
    if not found:
        raise KeyError(f"no patch side carries the label {label!r}")
    return np.array(sorted(dofs), dtype=int)


def _resolve_dirichlet_dofs(space, bc, cpts) -> np.ndarray:
    if isinstance(bc, ClampedBC):
        return _clamped_dofs(space, bc.where)
    if isinstance(bc.where, str):
        return np.asarray(space.boundary(bc.where).dofs)

    # predicate over the union of boundary dofs, evaluated at control points
    all_boundary = np.unique(
        np.concatenate([np.asarray(b.dofs) for b in space.boundaries.values()])
    )
    mask = np.asarray(bc.where(cpts[all_boundary]), dtype=bool)
    if mask.shape != all_boundary.shape:
        raise ValueError(
            f"Dirichlet predicate returned shape {mask.shape}, expected "
            f"{all_boundary.shape} (one bool per boundary control point)"
        )
    selected = all_boundary[mask]
    if selected.size == 0:
        raise ValueError("Dirichlet predicate selected no boundary dofs")
    return selected


def _resolve_neumann_set(space, where):
    """The boundary elements a Neumann condition acts on.

    ``where`` is a label, or a predicate selecting boundary *elements* by the
    physical centre of the side each presents. Granularity is per element rather
    than per label because a traction is integrated, and must be able to cover
    part of a labeled side -- one edge of a square outer boundary that carries a
    single label, for instance.

    Returns a :class:`~jaxiga.space.function_space.BoundarySet`, which the
    caller keeps. Nothing is registered on the space: a selection is a property
    of the problem that made it.
    """
    from jaxiga.space.function_space import BoundarySet

    if isinstance(where, str):
        return space.boundary(where)

    elems, sides = [], []
    for bset in space.boundaries.values():
        elems.append(np.asarray(bset.elems))
        sides.append(np.asarray(bset.sides))
    if not elems:
        raise ValueError("the space has no boundary sets")

    elems = np.concatenate(elems)
    sides = np.concatenate(sides)
    # A boundary element can carry two labels where labeled sides meet, so
    # deduplicate before evaluating the predicate.
    _, unique = np.unique(np.stack([elems, sides], axis=1), axis=0, return_index=True)
    elems, sides = elems[np.sort(unique)], sides[np.sort(unique)]

    centres = _boundary_side_centres(space, elems, sides)
    mask = np.asarray(where(centres), dtype=bool).ravel()
    if mask.shape != elems.shape:
        raise ValueError(
            f"Neumann predicate returned shape {mask.shape}, expected {elems.shape} "
            f"(one bool per boundary element side centre)"
        )
    if not mask.any():
        raise ValueError(
            "Neumann predicate selected no boundary elements; it is evaluated at "
            "the physical centre of each boundary element side"
        )

    kept_elems, kept_sides = elems[mask], sides[mask]
    dofs = _dofs_of_sides(space, kept_elems, kept_sides)
    return BoundarySet(elems=kept_elems, sides=kept_sides, dofs=dofs)


def _dofs_of_sides(space, elems, sides) -> np.ndarray:
    """Scalar dofs supported on the given (element, side) pairs."""
    elem_dofs = np.asarray(space.elem_dofs)
    dofs = set()
    for e in elems:
        dofs.update(int(d) for d in elem_dofs[int(e)])
    return np.array(sorted(dofs), dtype=int)


def _boundary_side_centres(space, elems, sides) -> np.ndarray:
    """Physical centre of the side each boundary element presents.

    Evaluated through the geometry map, so it is exact for curved boundaries
    rather than a control-point average.
    """
    from jaxiga.space.evaluation import evaluate
    from jaxiga.space.pointset import PointSet

    dim = space.dim
    ref = np.zeros((len(elems), 1, dim))
    for i, code in enumerate(sides):
        direction, end = divmod(int(code), 2)
        ref[i, 0, direction] = -1.0 if end == 0 else 1.0
    ps = PointSet(
        elems=np.asarray(elems), ref=ref, sides=np.asarray(sides), tag="side-centres"
    )
    return np.asarray(evaluate(space, ps).x)[:, 0, :]
