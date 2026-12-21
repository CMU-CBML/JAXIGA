"""Supplementary fracture checks requested in review.

Run from the repository root::

    python -m paper.experiments.fracture_checks [2d] [3d | 3d-free]

``2d``: the two crack-following runs of :mod:`adaptive_fracture` (tension and
shear), repeated to record the irreversibility diagnostic of the staggered
solver: the largest decrease of the damage at the quadrature points during one
load increment, relative to the field at the start of the increment, which is
transferred to the new mesh when the mesh changes.

``3d``: the notched block of :mod:`fracture_3d` at ``ell = 1/16`` and its two
thickness-scaled planar limits, with *matched* supports. The published runs
used different supports in 3D (rollers on the faces ``y = 0`` and ``x = 0``,
lateral motion of the loaded faces free) and in 2D (both components fixed on
the loaded edges). The following variants are computed here:

* ``free``: only the loaded component is prescribed on the loaded faces/edges,
  and rigid motions are removed by minimal corner pins. Use ``3d-free`` to
  run only this comparison.
* ``free_line`` additionally constrains the x displacement along an edge.
* ``clamped``: all components are prescribed on the loaded faces/edges, in 3D
  and in 2D.

Material data are those of :mod:`fracture_3d`: E = 20.8 GPa, nu = 0.3,
Gc = 0.5 N/mm (unlike the 2D study of :mod:`phase_field`, which uses
E = 210 GPa and Gc = 2.7 N/mm).
"""

import argparse
import json
import os

import numpy as np

import jaxiga as jx

from ._common import HERE, RESULTS, run_example
from ._fracture_common import _fracture_case, _run_fracture, _summary_only

THICK = 0.2
SCHEDULE = [(12, 5e-4), (20, 1e-4), (600, 2.5e-5)]


def _at(**coords):
    """Predicate selecting control points with the given coordinates."""
    axes = {"x": 0, "y": 1, "z": 2}

    def pred(X):
        mask = np.ones(len(X), dtype=bool)
        for name, value in coords.items():
            mask &= np.abs(X[:, axes[name]] - value) < 1e-9
        return mask

    return pred


def _cube(ell, supports):
    from jaxiga.solvers.phase_field import Material

    if supports == "free":
        # Minimal pins. With u_z prescribed on z=0 the remaining rigid motions
        # are the translations in x and y and the rotation about z: u_x at the
        # two corners (1,0,0) and (1,0.2,0) removes the x translation and the
        # rotation, u_y at (1,0,0) the y translation. Nothing else is held.
        bcs = [jx.DirichletBC(0.0, where="back", component=2),
               jx.DirichletBC(1.0, where="front", component=2),
               jx.DirichletBC(0.0, where=_at(x=1.0, y=0.0, z=0.0), component=0),
               jx.DirichletBC(0.0, where=_at(x=1.0, y=THICK, z=0.0), component=0),
               jx.DirichletBC(0.0, where=_at(x=1.0, y=0.0, z=0.0), component=1)]
    elif supports == "free_line":
        # The first version of the "free" variant: u_x is held on every control
        # point of the edge x=1, z=0 (four through the thickness on the initial
        # mesh), which also restrains the through-thickness variation of u_x
        # along that edge.
        bcs = [jx.DirichletBC(0.0, where="back", component=2),
               jx.DirichletBC(1.0, where="front", component=2),
               jx.DirichletBC(0.0, where=_at(x=1.0, z=0.0), component=0),
               jx.DirichletBC(0.0, where=_at(x=1.0, y=0.0, z=0.0), component=1)]
    elif supports == "clamped":
        bcs = [jx.DirichletBC([0.0, 0.0, 0.0], where="back"),
               jx.DirichletBC([0.0, 0.0, 1.0], where="front")]
    else:  # as published
        bcs = [jx.DirichletBC(0.0, where="back", component=2),
               jx.DirichletBC(1.0, where="front", component=2),
               jx.DirichletBC(0.0, where="bottom", component=1),
               jx.DirichletBC(0.0, where="left", component=0)]
    c = _fracture_case(f"cube-{supports}", ell, bcs, ("front", 2), (0, 2),
                       ((0.0, 0.0, 0.0), (1.0, 0.2, 1.0)), (1, 0.25, 1),
                       Material(E=20.8e3, nu=0.3, plane="strain"), SCHEDULE,
                       stop_below=0.05)
    c["Gc"] = 0.5
    return c


def _plate(ell, plane, supports):
    from jaxiga.solvers.phase_field import Material

    if supports in ("free", "free_line"):
        bcs = [jx.DirichletBC(0.0, where="bottom", component=1),
               jx.DirichletBC(1.0, where="top", component=1),
               jx.DirichletBC(0.0, where=_at(x=1.0, y=0.0), component=0)]
    else:  # clamped, as published
        bcs = [jx.DirichletBC([0.0, 0.0], where="bottom"),
               jx.DirichletBC([0.0, 1.0], where="top")]
    c = _fracture_case(f"plate-{plane}-{supports}", ell, bcs, ("top", 1), (0, 1),
                       ((0.0, 0.0), (1.0, 1.0)), (1, 1),
                       Material(E=20.8e3, nu=0.3, plane=plane), SCHEDULE,
                       stop_below=0.05)
    c["Gc"] = 0.5
    return c


def checks_3d(ell=1 / 16, variants=("free", "clamped")):
    out = {}
    for supports in variants:
        res = {}
        for plane in ("stress", "strain"):
            info, *_ = _run_fracture(_plate(ell, plane, supports), 8, 2, dilate=1.0,
                                     label=f"2D plane {plane}, {supports}")
            info = _summary_only(info)
            # The planar solver reports force per unit thickness (N/mm);
            # scale every force entry to the block thickness, so that all
            # forces of this record are in N.
            for key in ("peak_force", "final_force"):
                info[key] *= THICK
            info["force_unit"] = f"N (planar force per mm times thickness {THICK} mm)"
            res[f"plate_{plane}"] = info
        info, *_ = _run_fracture(_cube(ell, supports), 8, 2, dilate=1.0,
                                 label=f"3D block, {supports}")
        res["cube"] = dict(_summary_only(info), force_unit="N")
        lo, hi = sorted([res["plate_stress"]["peak_force"], res["plate_strain"]["peak_force"]])
        res["brackets"] = bool(lo < res["cube"]["peak_force"] < hi)
        print(f"    {supports}: plane stress {res['plate_stress']['peak_force']:.2f} N, "
              f"3D {res['cube']['peak_force']:.2f} N, plane strain "
              f"{res['plate_strain']['peak_force']:.2f} N, bracketed: {res['brackets']}")
        out[supports] = res
    return out


def checks_2d():
    from jaxiga.solvers.phase_field import Material

    tension = _fracture_case(
        "tension", 0.0125,
        [jx.DirichletBC([0.0, 0.0], where="bottom"),
         jx.DirichletBC([0.0, 1.0], where="top")],
        ("top", 1), (0, 1), ((0.0, 0.0), (1.0, 1.0)), (1, 1),
        Material(E=210e3, nu=0.3, plane="strain"), [(45, 1e-4), (1155, 1e-6)])
    tension["Gc"] = 2.7
    shear = _fracture_case(
        "shear", 0.015,
        [jx.DirichletBC([0.0, 0.0], where="bottom"),
         jx.DirichletBC(1.0, where="top", component=0),
         jx.DirichletBC(0.0, where="top", component=1),
         jx.DirichletBC(0.0, where="left", component=1),
         jx.DirichletBC(0.0, where="right", component=1)],
        ("top", 0), (0, 1), ((0.0, 0.0), (1.0, 1.0)), (1, 1),
        Material(E=210e3, nu=0.3, plane="strain"), [(80, 1e-4), (620, 1e-5)])
    shear["Gc"] = 2.7
    out = {}
    for name, case in (("tension_adaptive", tension), ("shear_adaptive", shear)):
        info, *_ = _run_fracture(case, 20, 3, adaptive=True, dilate=1.0, label=name)
        out[name] = _summary_only(info)
        print(f"    {name}: peak {info['peak_force']:.2f} N, {info['remeshes']} remeshes, "
              f"max damage decrease {info['max_damage_decrease']:.2e} "
              f"(in increments with a mesh change {info['max_damage_decrease_remeshed']:.2e})")
    return out


def fracture_checks(which=("2d", "3d")):
    """Run the requested damage and support checks and retain previous variants."""
    path = os.path.join(HERE, "results", "fracture_checks_record.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    record = {}
    if os.path.exists(path):
        with open(path) as fh:
            record = json.load(fh)

    def save():
        with open(path, "w") as fh:
            json.dump(record, fh, indent=2, default=float)

    if "2d" in which:
        record["2d"] = checks_2d()
        save()
    if "3d" in which:
        record["3d"] = checks_3d(variants=("free", "free_line", "clamped"))
        save()
    elif "3d-free" in which:
        # Only the minimal-pin variant; the other entries are kept.
        record.setdefault("3d", {}).update(checks_3d(variants=("free",)))
        save()
    RESULTS["fracture_checks"] = {key: record[key] for key in ("2d", "3d") if key in which}
    if "3d-free" in which:
        RESULTS["fracture_checks"].setdefault("3d", {})["free"] = record["3d"]["free"]
    print(f"  wrote {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checks", nargs="*", choices=("2d", "3d", "3d-free"),
                        help="default: 2d and 3d")
    which = parser.parse_args().checks or ("2d", "3d")
    run_example("fracture_checks", lambda: fracture_checks(which), argv=[])
