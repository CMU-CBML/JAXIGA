"""Error norms and integrals (Firedrake naming).

One dimension-generic implementation replaces the legacy ``comp_error_norm``,
``comp_error_norm_elast`` and their 1D/3D variants. Norms are **relative** by
default, matching those functions.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from jaxiga.space import pointset as P
from jaxiga.space.evaluation import evaluate


def _eval_user_fn(fn, x):
    """Evaluate a user function over points ``(n_e, n_q, dim)``.

    Accepts either a vectorized function or one written for a single point.
    """
    flat = x.reshape(-1, x.shape[-1])
    try:
        out = fn(flat)
        out = jnp.asarray(out)
        if out.shape[0] != flat.shape[0]:
            raise ValueError
    except Exception:
        out = jax.vmap(fn)(flat)
        out = jnp.asarray(out)
    return out.reshape(*x.shape[:-1], -1)


def integrate(fn, space, quad: int | None = None) -> float:
    """``\\int_\\Omega fn(x) dOmega`` using a Gauss point set."""
    basis = evaluate(space, P.gauss(space, quad))
    vals = _eval_user_fn(fn, basis.x)
    return float(jnp.sum(basis.w[..., None] * vals))


def default_error_quadrature(space) -> int:
    """Gauss points per direction used by the norms when none is requested.

    On the smooth 32x32 Poisson benchmark the assembly rule (``p + 1``)
    underestimates the quadratic Galerkin L2 error by 16% relative to a
    12-point rule. The default ``p + 3`` agrees with that reference to at
    least four digits for degrees 2 through 4. Check quadrature convergence
    separately for singular fields such as the L-shaped domain's gradient.
    """
    return int(max(space.degree)) + 3


def norm(sol, norm: str = "L2", quad: int | None = None) -> float:
    """Norm of the solution field itself (``"L2"``, ``"H1"`` or ``"H1_semi"``).

    ``"H1"`` is the full norm, including the :math:`L^2` part; ``"H1_semi"``
    is the seminorm of the gradient alone.
    """
    if quad is None:
        quad = default_error_quadrature(sol.space)
    basis = evaluate(sol.space, P.gauss(sol.space, quad))
    u = sol.at(basis=basis)

    if norm == "L2":
        return float(jnp.sqrt(jnp.sum(basis.w * jnp.sum(u**2, axis=-1))))
    if norm in ("H1", "H1_semi"):
        g = sol.grad(basis=basis)
        l2 = jnp.sum(u**2, -1) if norm == "H1" else 0.0
        return float(jnp.sqrt(jnp.sum(basis.w * (l2 + jnp.sum(g**2, axis=(-1, -2))))))
    raise ValueError(f"unknown norm {norm!r}")


def errornorm(
    sol,
    exact,
    norm: str = "L2",
    exact_grad=None,
    quad: int | None = None,
    relative: bool = True,
) -> float:
    """Error against an exact solution.

    Parameters
    ----------
    sol : Solution
    exact : callable
        ``u_exact(x)`` returning ``(vec,)`` for a point, or a vectorized
        equivalent over ``(n, dim)``.
    norm : {"L2", "H1", "H1_semi", "energy"}
        ``"H1"`` is the full :math:`H^1` norm (values and gradients) and
        ``"H1_semi"`` the seminorm of the gradient alone; for the Poisson
        problem with unit coefficient the seminorm is the energy norm.

        Migration: ``"H1"`` formerly returned the gradient seminorm. Code that
        relied on that value must request ``"H1_semi"``.
        ``"energy"`` uses the problem's energy density as the inner product and
        requires ``exact_grad``; for elasticity that is the exact stress, given
        in Voigt form, matching ``comp_error_norm_elast``.
    exact_grad : callable, optional
        Needed by the ``H1``, ``H1_semi`` and ``energy`` norms.
    quad : int, optional
        Gauss points per direction; defaults to
        :func:`default_error_quadrature` (``p + 3``).
    relative : bool
        Divide by the norm of the exact field (the legacy default).
    """
    space = sol.space
    if quad is None:
        quad = default_error_quadrature(space)
    basis = evaluate(space, P.gauss(space, quad))

    u_h = sol.at(basis=basis)
    u_ex = _eval_user_fn(exact, basis.x).reshape(u_h.shape)
    w = basis.w

    if norm == "L2":
        num = jnp.sum(w * jnp.sum((u_h - u_ex) ** 2, axis=-1))
        den = jnp.sum(w * jnp.sum(u_ex**2, axis=-1))
    elif norm in ("H1", "H1_semi", "energy"):
        if exact_grad is None:
            raise ValueError(f"the {norm!r} norm needs exact_grad")
        g_h = sol.grad(basis=basis)
        g_ex = _eval_user_fn(exact_grad, basis.x)

        if norm in ("H1", "H1_semi"):
            g_ex = g_ex.reshape(g_h.shape)
            num = jnp.sum(w * jnp.sum((g_h - g_ex) ** 2, axis=(-1, -2)))
            den = jnp.sum(w * jnp.sum(g_ex**2, axis=(-1, -2)))
            if norm == "H1":
                num = num + jnp.sum(w * jnp.sum((u_h - u_ex) ** 2, axis=-1))
                den = den + jnp.sum(w * jnp.sum(u_ex**2, axis=-1))
        else:
            num, den = _energy_norm(sol, basis, g_h, g_ex, w)
    else:
        raise ValueError(f"unknown norm {norm!r}")

    if not relative:
        return float(jnp.sqrt(num))
    return float(jnp.sqrt(num / den))


def _energy_norm(sol, basis, grad_h, exact_voigt, w):
    """Energy-norm numerator/denominator via the problem's constitutive law.

    ``exact_voigt`` is the exact stress in Voigt form. The strain energy of the
    error is ``1/2 (s_h - s_ex) : C^{-1} : (s_h - s_ex)``, computed here as
    ``1/2 de : C : de`` with ``de`` the corresponding strain difference.
    """
    from jaxiga.forms import materials

    problem = sol.problem
    if not hasattr(problem, "C"):
        raise ValueError(
            f"the energy norm needs a problem with a constitutive matrix; "
            f"{type(problem).__name__} has none"
        )

    C = problem.C(sol.params)
    Cinv = jnp.linalg.inv(C)

    strain_h = jax.vmap(jax.vmap(materials.strain_voigt))(grad_h)
    stress_h = jnp.einsum("ij,eqj->eqi", C, strain_h)
    stress_ex = exact_voigt.reshape(stress_h.shape)

    diff = stress_h - stress_ex
    num = jnp.sum(w * jnp.einsum("eqi,ij,eqj->eq", diff, Cinv, diff))
    den = jnp.sum(w * jnp.einsum("eqi,ij,eqj->eq", stress_ex, Cinv, stress_ex))
    return num, den
