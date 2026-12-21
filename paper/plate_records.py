"""Check the plate study protocols before labelling a plot or table.

Keep this module independent of the three solver environments so that the
matched-solver table can be regenerated with the Python standard library.
"""

import math
import statistics


def _require(condition, label, detail):
    if not condition:
        raise ValueError(f"{label}: {detail}")


def _timing(row, label, key="time", samples="time_runs"):
    ts = row[samples]
    _require(len(ts) == 5 and all(math.isfinite(t) and t > 0 for t in ts),
             label, f"expected five positive, finite samples for {key}")
    _require(math.isclose(row[key], statistics.median(ts)), label, f"incorrect median for {key}")


def _errors(row, label):
    for key in ("l2", "energy"):
        _require(math.isfinite(row[key]) and row[key] >= 0, label, f"invalid {key} error")


def validate_reference(data, code, solver, backend="cpu", factor="fresh"):
    """Validate a four-pin reference sweep, including the archived default runs."""
    label = f"{code} {solver} on {backend}"
    _require(data["problem"] == dict(rad=1., side=4., traction=10., E=1e5, nu=0.3),
             label, "unexpected plate parameters")
    if code == "JAX-FEM":
        protocol, versions = data["protocol"], data["versions"]
        # The first BiCGSTAB export predates the separate 'linear' field.
        linear = protocol.get("linear")
        if linear is None and "bicgstab" in protocol["solver"].lower():
            linear = "jax"
        _require(linear == solver and versions["backend"] == backend, label,
                 f"found {linear} on {versions['backend']}")
        description = protocol["solver"].lower()
        expected = {"jax": "bicgstab", "cg": "jacobi cg", "superlu": "splu"}
        _require(expected[solver] in description, label, "inconsistent solver description")
        if solver == "cg":
            _require("1e-12" in description, label, "expected a requested tolerance of 1e-12")
        _require(versions["x64_enabled"] and protocol["warmup_excluded"]
                 and protocol["repeats"] == 5 and protocol["quadrature_order"] == 8,
                 label, "wrong precision, warm-up, repeats or quadrature")
        degrees, samples = (2,), "timings"
    else:
        _require(code == "FEniCSx" and backend == "cpu" and data["solver"] == solver
                 and data["factor"] == factor, label, f"expected {factor} protocol")
        opts = data["petsc_options"]
        if solver == "cg":
            _require(opts["ksp_type"] == "cg" and opts["pc_type"] == "jacobi"
                     and opts["ksp_rtol"] == 1e-12, label, "expected Jacobi CG at 1e-12")
        else:
            _require(opts["pc_factor_mat_solver_type"] == solver, label, "wrong factorization")
        degrees, samples = (1, 2, 3), "time_runs"

    runs = data["runs"]
    expected = {(d, n) for d in degrees for n in (4, 8, 16, 32)}
    _require(len(runs) == len(expected) and {(r["degree"], r["nt"]) for r in runs} == expected,
             label, "incomplete or duplicated mesh sweep")
    for row in runs:
        n = row["nt"]
        _require(row["pins"] == "four" and row["nth"] == 4*n and row["cells"] == 8*n*n,
                 label, "wrong pins or mesh")
        if code == "FEniCSx":
            _require(row["solver"] == solver and row["factor"] == factor,
                     label, "inconsistent solver in sweep")
            _require(math.isfinite(row["residual"]), label, "nonfinite residual")
        else:
            _require(row["element"] == "TRI6", label, "expected TRI6")
            if "cg_residuals" in row:
                _require(row["cg_residuals"] and all(math.isfinite(x) and x <= 1e-11
                                                     for x in row["cg_residuals"]),
                         label, "invalid CG residuals")
        _timing(row, label, samples=samples)
        _errors(row, label)


def validate_machine(machine):
    """Check that the two complete JAXIGA sweeps use the advertised routes."""
    for backend in ("cpu", "gpu"):
        sweep = machine[backend]
        info, runs = sweep["versions"], sweep["runs"]
        label = f"JAXIGA {backend}"
        _require(info["backend"] == backend and info["x64_enabled"] and info["repeats"] == 5,
                 label, "wrong backend, precision or repeats")
        expected = {(d, r) for d in (2, 3, 4) for r in range(1, 7)}
        _require(len(runs) == len(expected)
                 and {(r["deg"], r["refine"]) for r in runs} == expected,
                 label, "incomplete or duplicated mesh sweep")
        for row in runs:
            _require(row["run_id"] == info["run_id"] and row["free_dofs"] == row["dofs"] - 3,
                     label, "wrong run ID or constraints")
            route = "cg" if backend == "gpu" and row["free_dofs"] >= 3000 else "scipy"
            _require(row["default_route"] == route, label, f"expected {route} as default")
            _errors(row, label)
            for key in ("time", "time_direct", "time_cg", "assemble"):
                _timing(row, label, key, key + "_runs")
            for route in ("direct", "cg"):
                _require(math.isfinite(row["residual_" + route]), label, "nonfinite residual")
                _require(row.get("converged_" + route, True), label, f"{route} failed")
                err = row.get("l2_" + route, row["l2"])
                _require(math.isfinite(err) and err >= 0, label, f"invalid {route} error")
