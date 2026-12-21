"""Paper entry points, shared results and cached figures after modularisation."""

import importlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def paper(monkeypatch):
    pytest.importorskip("matplotlib")
    monkeypatch.syspath_prepend(str(ROOT))
    driver = importlib.import_module("paper.generate_results")
    driver.RESULTS.clear()
    yield driver
    driver.RESULTS.clear()


def test_legacy_driver_imports_share_helpers_and_results(paper, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "paper"))
    legacy = importlib.import_module("generate_results")
    common = importlib.import_module("paper.experiments._common")
    assert legacy.RESULTS is paper.RESULTS is common.RESULTS
    for name, module in (
        ("build_plate", "plate_with_hole"),
        ("plate_l2_error", "plate_with_hole"),
        ("_run_fracture", "_fracture_common"),
        ("_fracture_case", "_fracture_common"),
        ("_phase_field_figure", "phase_field"),
        ("_adaptive_fracture_figure", "adaptive_fracture"),
        ("_cube3d_figure", "fracture_3d"),
    ):
        example = importlib.import_module(f"paper.experiments.{module}")
        assert getattr(legacy, name) is getattr(example, name)
    assert Path(common.HERE) == ROOT / "paper"


def test_selected_example_keeps_complete_summary(paper, monkeypatch, tmp_path):
    common = importlib.import_module("paper.experiments._common")
    monkeypatch.setattr(common, "HERE", str(tmp_path))
    monkeypatch.setattr(common, "provenance", lambda: {"backend": "test"})
    full_summary = tmp_path / "results_summary.json"
    full_summary.write_text('{"previous": true}')
    monkeypatch.setattr(
        paper, "method_comparison", lambda: paper.RESULTS.update(agreement=1e-12)
    )
    paper.RESULTS["stale"] = 1

    assert paper.main(["--example", "method_comparison"]) == 0

    result = json.loads((tmp_path / "results/method_comparison.json").read_text())
    assert result == {"agreement": 1e-12, "provenance": {"backend": "test"}}
    assert full_summary.read_text() == '{"previous": true}'


def test_complete_run_preserves_order_and_aggregates(paper, monkeypatch, tmp_path):
    common = importlib.import_module("paper.experiments._common")
    monkeypatch.setattr(common, "HERE", str(tmp_path))
    monkeypatch.setattr(common, "provenance", lambda: {"backend": "test"})
    provenance_tables = []
    monkeypatch.setattr(common, "_write_provenance_table", provenance_tables.append)
    calls = []
    for name in paper.EXAMPLES:
        def compute(name=name):
            calls.append(name)
            paper.RESULTS[name] = len(calls)
        monkeypatch.setattr(paper, name, compute)

    assert paper.main([]) == 0

    assert calls == list(paper.EXAMPLES)
    result = json.loads((tmp_path / "results_summary.json").read_text())
    assert list(result) == list(paper.EXAMPLES) + ["provenance"]
    assert provenance_tables == [{"backend": "test"}]


def test_unserialisable_result_preserves_previous_summary(paper, monkeypatch, tmp_path):
    common = importlib.import_module("paper.experiments._common")
    monkeypatch.setattr(common, "HERE", str(tmp_path))
    monkeypatch.setattr(common, "provenance", lambda: {})
    path = tmp_path / "results_summary.json"
    path.write_text('{"previous": true}')
    paper.RESULTS["live_solver_object"] = object()
    with pytest.raises(TypeError):
        common.save_results()
    assert path.read_text() == '{"previous": true}'


@pytest.mark.parametrize("name,filename", [
    ("phase_field", "phase_field.pdf"),
    ("adaptive_fracture", "adaptive_fracture.pdf"),
    ("fracture_3d", "cube3d.pdf"),
])
def test_cached_example_runs_without_solving(paper, monkeypatch, tmp_path, name, filename):
    common = importlib.import_module("paper.experiments._common")
    example = importlib.import_module(f"paper.experiments.{name}")
    # Saved simulation outputs are intentionally absent from the public tree.
    if not all((Path(common.FIGDATA) / f"{name}{suffix}").exists()
               for suffix in (".json", ".npz")):
        pytest.skip("requires locally generated figure data")
    monkeypatch.delenv("JAXIGA_RECOMPUTE_FIGURES", raising=False)
    monkeypatch.setattr(example, "FIGURES", str(tmp_path))
    monkeypatch.setattr(common, "HERE", str(tmp_path))
    monkeypatch.setattr(common, "provenance", lambda: {"backend": "test"})
    monkeypatch.setattr(
        example, f"_{name}_compute", lambda: pytest.fail("cached data should avoid solving")
    )

    common.run_example(name, getattr(example, name), argv=[])

    assert (tmp_path / filename).read_bytes().startswith(b"%PDF")
    result = json.loads((tmp_path / "results" / f"{name}.json").read_text())
    cached = json.loads((Path(common.FIGDATA) / f"{name}.json").read_text())
    if name == "fracture_3d":
        for key in ("plate_stress", "plate_strain"):
            # Legacy records left the endpoint at unit thickness.
            curve = cached["curves"][key]["f"]
            assert result[name][key]["peak_force"] == pytest.approx(max(curve))
            cached["results"][key]["final_force"] = curve[-1]
    assert result[name] == cached["results"]


def test_cli_entry_points(paper, tmp_path):
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ROOT), str(ROOT / "src")]))
    for command, expected in (
        ([str(ROOT / "paper/generate_results.py"), "--list"], "poisson_convergence"),
        (["-m", "paper.experiments.method_comparison", "--help"], "usage:"),
        (["-m", "paper.experiments.fracture_checks", "--help"], "3d-free"),
    ):
        result = subprocess.run(
            [sys.executable, *command], cwd=tmp_path, env=env,
            capture_output=True, text=True, timeout=60, check=True,
        )
        assert expected in result.stdout
        assert "RuntimeWarning" not in result.stderr


def test_poisson_setup_solves_and_converges(paper):
    import jaxiga as jx

    errors = []
    for refine in (2, 3):
        problem, exact = paper.poisson_problem(dim=1, deg=2, refine=refine)
        solution = jx.solve(problem, params={"a0": 1.0})
        errors.append(float(jx.errornorm(solution, exact, "L2")))
    assert 0 < errors[1] < errors[0] / 4


def test_matched_solvers_from_clean_directory(tmp_path):
    """No JAX installation, pre-existing tables or other local results needed."""
    src = ROOT / "paper"
    for name in ("matched_solvers_table.py", "plate_records.py", "fenicsx_reference.json",
                 "jaxfem_reference.json", "machine_timings.json"):
        shutil.copy(src / name, tmp_path)
    matched = Path("results/solver_matched_epyc")
    (tmp_path / matched).mkdir(parents=True)
    for name in ("fenicsx_superlu_fresh", "fenicsx_cg_fresh", "fenicsx_mumps_fresh",
                 "jaxfem_superlu_cpu", "jaxfem_cg_cpu", "jaxfem_cg_gpu"):
        shutil.copy(src / matched / (name + ".json"), tmp_path / matched)
    cmd = [sys.executable, "-S", str(tmp_path / "matched_solvers_table.py")]
    subprocess.run(cmd, check=True)
    table = tmp_path / "tables/matched_solvers.tex"
    assert "SuperLU, CPU & FEniCSx & 0.44 & 0.56 & 4.56 & ---" in table.read_text()
    assert "CG, GPU & JAX-FEM & 0.60 & --- & --- & ---" in table.read_text()
    assert "& JAXIGA & 0.40 & 0.46 & 0.61 & 1.10" in table.read_text()

    # A new sweep can have a different CG error. The CG row must use it.
    path = tmp_path / "machine_timings.json"
    data = json.loads(path.read_text())
    for row in data["gpu"]["runs"]:
        row["l2_cg"] = 1e-4
    path.write_text(json.dumps(data))
    subprocess.run(cmd, check=True)
    assert "& JAXIGA & --- & --- & --- & ---" in table.read_text()


def test_reference_protocols_reject_substitutions(paper, monkeypatch, tmp_path):
    from paper.experiments import plate_with_hole as plate
    from paper.plate_records import validate_reference, validate_machine

    src = ROOT / "paper"
    monkeypatch.delenv("JAXIGA_JAXFEM_PYTHON", raising=False)
    monkeypatch.setattr(plate, "HERE", str(tmp_path))
    shutil.copy(src / "results/solver_matched_epyc/jaxfem_cg_cpu.json",
                tmp_path / "jaxfem_reference.json")
    with pytest.raises(ValueError, match="found cg on cpu"):
        plate.jaxfem_reference()

    # An unexpected backend during regeneration must leave the archive intact.
    archived = src / "jaxfem_reference.json"
    original = tmp_path / archived.name
    shutil.copy(archived, original)
    monkeypatch.setenv("JAXIGA_JAXFEM_PYTHON", sys.executable)

    def wrong_run(command, **kwargs):
        shutil.copy(src / "results/solver_matched_epyc/jaxfem_cg_cpu.json", command[-1])

    monkeypatch.setattr(plate.subprocess, "run", wrong_run)
    with pytest.raises(ValueError, match="found cg on cpu"):
        plate.jaxfem_reference()
    assert original.read_bytes() == archived.read_bytes()

    fx = json.loads((src / "fenicsx_reference.json").read_text())
    fx["runs"][0]["pins"] = "three"
    with pytest.raises(ValueError, match="pins"):
        validate_reference(fx, "FEniCSx", "mumps", factor="reuse")
    data = json.loads((src / "machine_timings.json").read_text())
    data["cpu"]["runs"][0]["time_cg_runs"].pop()
    with pytest.raises(ValueError, match="five"):
        validate_machine(data)
    data["cpu"]["runs"].pop()
    with pytest.raises(ValueError, match="incomplete"):
        validate_machine(data)


def test_cache_reader_can_reuse_fresh_block_during_recompute(paper, monkeypatch, tmp_path):
    from paper.experiments import _common

    monkeypatch.setattr(_common, "FIGDATA", str(tmp_path))
    monkeypatch.setenv("JAXIGA_RECOMPUTE_FIGURES", "1")
    paper.figure_data("fracture_3d", lambda: ({"steps": 57}, {"mesh": [1, 2]}))
    record, arrays = paper.figure_data("fracture_3d", None)
    assert record["steps"] == 57 and arrays["mesh"].tolist() == [1, 2]


def test_planar_force_units_on_legacy_cache(paper, monkeypatch):
    """The cached curve already accounts for the 0.2 mm thickness."""
    block = importlib.import_module("paper.experiments.fracture_3d")
    record = {
        "curves": {"plate_stress": {"f": [10., 0.5]}, "plate_strain": {"f": [12., 0.6]}},
        "results": {"plate_stress": {"final_force": 2.5}, "plate_strain": {"final_force": 3.},
                    "brackets": True},
    }
    monkeypatch.setattr(block, "figure_data", lambda *args: (record, {}))
    monkeypatch.setattr(block, "_damage_slice", lambda arrays: (arrays, "1/16"))
    monkeypatch.setattr(block, "_cube3d_figure", lambda *args: None)
    for _ in range(2):
        block.fracture_3d()
        assert paper.RESULTS["fracture_3d"]["plate_stress"]["final_force"] == 0.5
        assert paper.RESULTS["fracture_3d"]["plate_strain"]["final_force"] == 0.6
