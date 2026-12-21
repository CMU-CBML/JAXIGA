"""Table of the plate benchmark with the same linear solvers in all three codes.

For each code and solver, the shortest measured time for which some mesh of
the sweep reaches a relative L2 error below 1e-4, 1e-5, 1e-6 and 1e-7. The
inputs are the JSON files written by ``reference_fenicsx.py``,
``reference_jaxfem.py`` (in ``results/solver_matched_epyc/``) and the JAXIGA sweep in
``machine_timings.json``; the default-solver rows use the references of
Figure 3. CG on the GPU is compared for the two JAX-based codes only; the
FEniCSx/PETSc CUDA solve (``petsc_gpu_solve.py``, ``fenicsx_cg_gpu.json``) is
measured but not part of the table. Writes ``tables/matched_solvers.tex``.

    python paper/matched_solvers_table.py
"""
import json
import os

if __package__:
    from .plate_records import validate_machine, validate_reference
else:
    from plate_records import validate_machine, validate_reference

HERE = os.path.dirname(os.path.abspath(__file__))
MATCHED = os.path.join(HERE, "results", "solver_matched_epyc")
TARGETS = (1e-4, 1e-5, 1e-6, 1e-7)


def _load(path):
    with open(path) as f:
        return json.load(f)


def _runs(name, code, solver, backend="cpu", factor="fresh", base=MATCHED):
    data = _load(os.path.join(base, name))
    validate_reference(data, code, solver, backend, factor)
    return [(r["l2"], r["time"]) for r in data["runs"]]


def _cell(runs, target):
    ok = [t for l2, t in runs if l2 < target]
    if not ok:
        return "---"
    t = min(ok)
    return f"{t:.3f}" if t < 0.1 else f"{t:.2f}"


def rows():
    machine = _load(os.path.join(HERE, "machine_timings.json"))
    validate_machine(machine)

    def jaxiga(backend, route=""):
        # The archived sweep stores one error per mesh and the difference
        # between the solutions. New sweeps store each route's own error.
        return [(r.get("l2" + route, r["l2"]), r["time" + route])
                for r in machine[backend]["runs"]]

    return [
        ("SuperLU", "CPU", [
            ("FEniCSx", _runs("fenicsx_superlu_fresh.json", "FEniCSx", "superlu")),
            ("JAX-FEM", _runs("jaxfem_superlu_cpu.json", "JAX-FEM", "superlu")),
            ("JAXIGA", jaxiga("cpu", "_direct"))]),
        ("CG", "CPU", [
            ("FEniCSx", _runs("fenicsx_cg_fresh.json", "FEniCSx", "cg")),
            ("JAX-FEM", _runs("jaxfem_cg_cpu.json", "JAX-FEM", "cg")),
            ("JAXIGA", jaxiga("cpu", "_cg"))]),
        ("CG", "GPU", [
            ("JAX-FEM", _runs("jaxfem_cg_gpu.json", "JAX-FEM", "cg", "gpu")),
            ("JAXIGA", jaxiga("gpu", "_cg"))]),
        ("default", "", [
            ("FEniCSx (MUMPS, CPU)", _runs("fenicsx_reference.json", "FEniCSx", "mumps",
                                          factor="reuse", base=HERE)),
            ("JAX-FEM (BiCGSTAB, GPU)", _runs("jaxfem_reference.json", "JAX-FEM", "jax",
                                             "gpu", base=HERE)),
            ("JAXIGA (automatic, GPU)", jaxiga("gpu"))]),
    ]


def main():
    lines = [r"\begin{tabular}{l l r r r r}", r"\hline",
             r" & & \multicolumn{4}{c}{relative $L^2$ error below} \\",
             r"Solver & Code & $10^{-4}$ & $10^{-5}$ & $10^{-6}$ & $10^{-7}$ \\",
             r"\hline"]
    groups = rows()
    for i, (solver, device, entries) in enumerate(groups):
        for j, (code, runs) in enumerate(entries):
            label = (f"{solver}, {device}" if device else "default solver") if j == 0 else ""
            cells = " & ".join(_cell(runs, t) for t in TARGETS)
            lines.append(f"{label} & {code} & {cells} \\\\")
        if i < len(groups) - 1:
            lines.append(r"\hline")
    lines += [r"\hline", r"\end{tabular}"]
    out = os.path.join(HERE, "tables", "matched_solvers.tex")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
