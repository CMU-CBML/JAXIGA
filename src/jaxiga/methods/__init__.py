"""Solution methods and the top-level ``solve`` entry point."""

from __future__ import annotations

from jaxiga.solvers.linear import LinearOptions

_IMPLEMENTED = {"galerkin", "energy", "collocation"}


def solve(
    problem,
    *,
    method: str = "galerkin",
    params=None,
    linear: LinearOptions | None = None,
    initial_guess=None,
    **method_opts,
):
    """Solve a problem and return a :class:`~jaxiga.post.solution.Solution`.

    Parameters
    ----------
    problem : Problem
    method : {"galerkin", "energy", "collocation"}
    params : pytree
        Passed unchanged to every kernel; anything inside it is differentiable.
    linear : LinearOptions
        Options for Galerkin tangent solves, the energy minimizer's implicit
        correction, collocation normal equations and the corresponding adjoints.
        Matrix-free iterative solves are available for Galerkin and energy.
    initial_guess : array, optional
        Starting vector on the free degrees of freedom for Newton, energy
        minimization or collocation.
    **method_opts
        For nonlinear Galerkin solves, ``tol`` and ``max_steps`` control Newton
        iteration. For linear Galerkin solves, configure the linear solver
        with ``linear=LinearOptions(...)``. Collocation accepts the residual
        variants ``"d2R"`` and ``"autodiff"`` via ``variant``.
    """
    from jaxiga.post.solution import Solution

    if method not in _IMPLEMENTED:
        raise ValueError(f"unknown method {method!r}; expected one of {sorted(_IMPLEMENTED)}")

    if method == "energy":
        from jaxiga.methods.energy import solve_energy

        u, ctx, stats = solve_energy(
            problem, params, linear=linear, initial_guess=initial_guess, **method_opts
        )
    elif method == "collocation":
        from jaxiga.methods.collocation import solve_collocation

        u, ctx, stats = solve_collocation(
            problem, params, linear=linear, initial_guess=initial_guess, **method_opts
        )
    else:
        from jaxiga.methods.galerkin import solve_galerkin

        u, ctx, stats = solve_galerkin(
            problem, params, linear=linear, initial_guess=initial_guess, **method_opts
        )

    return Solution(
        space=problem.space, u=u, params=params, problem=problem, stats=stats,
        quadrature=method_opts.get("quadrature"), chunk=method_opts.get("chunk"),
    )


__all__ = ["solve", "LinearOptions"]
