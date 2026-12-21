"""Three-dimensional views of the notched block (lower row of the 3D figure).

Run from the repository root::

    python -m paper.experiments.fracture_3d_render

The computation is the finer notched block of :mod:`fracture_3d`,
``ell = 1/32`` (base mesh 8 x 2 x 8, three levels, refinement within 1.5
``ell`` of the damage), run with ``examples/phase_field/adaptive_fracture.py``
so that the full 3D fields are written as a VTK series at every load
increment. The series is kept in
``paper/results/fracture_3d_vtu_l32_all`` and the run (about 20 minutes on a
laptop) is repeated only if it is missing. Two views are rendered with PyVista
(an optional dependency, used only here): the damage and the adapted mesh on
the faces of the block, and the crack plane ``z = 0.5`` coloured by the
prescribed displacement at which the damage first exceeds 0.5, with the crack
front at a few loads. The block is drawn undeformed: in a phase-field model the
opening is spread over the damage band, so a magnified displacement would also
widen the band in the picture. The mid-thickness damage slice of the last
increment is extracted as well, in the format of the right panel of
``cube3d.pdf``, which is redrawn with it, so that all damage pictures of the
figure show the same computation. The rendered images are cached in
``paper/figdata`` like the data of the other figures, and the row is drawn at
the width of ``cube3d.pdf`` so that the type sizes match.

See paper/README.md for outputs, caching and the suggested reading order.
"""

import os
import re
import subprocess
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.patches import Patch

from ._common import FIGDATA, FIGURES, HERE, RESULTS, figure_data, run_example

VTU_DIR = os.path.join(HERE, "results", "fracture_3d_vtu_l32_all")
EXAMPLE = os.path.join(HERE, "..", "examples", "phase_field", "adaptive_fracture.py")
# The l = 1/32 case of fracture_3d: same mesh, levels and refinement radius.
EXAMPLE_ARGS = ["cube", "--ell", "0.03125", "--base", "8", "--levels", "3",
                "--dilate", "1.5", "--vtk", "--vtk-every", "1"]
ELL = "1/32"
VIEW_TIP = 0.75           # left view: the snapshot with the crack tip nearest x = 0.75
N_FRONTS = 5              # crack fronts drawn in the right view
# A snapshot is written at every load increment, so that the colour of the crack
# plane is the displacement of the first increment with phi > 0.5, not that of
# the first saved snapshot. The colour scale starts at the peak load; the small
# region cracked before it is drawn in the lowest colour (marked on the bar).
CAMERA = [(2.3, -2.6, 1.55), (0.5, 0.1, 0.5), (0, 0, 1)]
CAMERA_PLANE = [(1.9, -2.3, 2.9), (0.5, 0.1, 0.5), (0, 0, 1)]


def _series():
    """(load, file) of the VTK snapshots, running the example if they are missing."""
    pvd = os.path.join(VTU_DIR, "vtu", "cube.pvd")
    if not os.path.exists(pvd):
        print("  running the 3D example with VTK output (a few minutes)")
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join(
            [os.path.join(HERE, "..", "src"), env.get("PYTHONPATH", "")])
        subprocess.run([sys.executable, EXAMPLE, *EXAMPLE_ARGS, "--out", VTU_DIR],
                       check=True, env=env)
    text = open(pvd).read()
    return [(float(t), os.path.join(VTU_DIR, "vtu", f))
            for t, f in re.findall(r'timestep="([^"]+)"[^>]*file="([^"]+)"', text)]


def _render(plotter_setup, camera):
    """Render one view off screen and return it as an RGBA uint8 array."""
    import pyvista as pv

    p = pv.Plotter(off_screen=True, window_size=(1400, 1400))
    plotter_setup(p)
    p.camera_position = camera
    p.camera.zoom(1.25)
    p.set_background("white")
    p.add_axes(line_width=4, labels_off=False, viewport=(0.0, 0.0, 0.22, 0.22))
    img = p.screenshot(None, transparent_background=True, return_img=True)
    p.close()
    rows, cols = np.where(img[..., 3] > 0)
    return img[rows.min():rows.max() + 1, cols.min():cols.max() + 1]


def _tips(series, read):
    """x of the crack tip (phi > 0.5 on z = 0.5) at y = 0, 0.05, ..., 0.2, per snapshot."""
    import pyvista as pv

    xs = np.linspace(0, 1, 801)
    ys = np.array([0.0, 0.05, 0.1, 0.15, 0.2])
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    line = pv.PolyData(np.c_[X.ravel(), np.clip(Y.ravel(), 1e-6, 0.2 - 1e-6),
                             np.full(X.size, 0.5)])
    tips = []
    for _, f in series:
        d = np.asarray(line.sample(read(f))["damage"]).reshape(X.shape)
        tips.append([float(xs[np.nonzero(d[:, j] > 0.5)[0].max()])
                     if (d[:, j] > 0.5).any() else None for j in range(len(ys))])
    return ys, tips


def _slice(g, n_grid=200, cut=0.1):
    """Damage and element edges on y = cut, in the format of the cube3d right panel."""
    import pyvista as pv

    g0 = np.linspace(0.0, 1.0, n_grid)
    G0, G1 = np.meshgrid(g0, g0, indexing="ij")
    pts = pv.PolyData(np.c_[G0.ravel(), np.full(G0.size, cut), G1.ravel()])
    field = np.asarray(pts.sample(g)["damage"]).reshape(G0.shape)
    # y = 0.1 is an element face of the base mesh: cut just inside the lower cells.
    edges = g.slice(normal=(0, 1, 0), origin=(0.5, cut - 1e-7, 0.5)).extract_all_edges()
    lines = edges.lines.reshape(-1, 3)[:, 1:]
    seg = edges.points[:, [0, 2]][lines]
    return {"field": field.astype(np.float32), "mesh": seg.astype(np.float32),
            "extent": np.array([0.0, 1.0, 0.0, 1.0]), "cut": np.array(cut)}


def _forces():
    """(u in um, F in N) of the run, from its load-displacement file."""
    data = np.loadtxt(os.path.join(VTU_DIR, "load_displacement.csv"), delimiter=",",
                      skiprows=1, usecols=(0, 1))
    return np.column_stack([data[:, 0] * 1e3, data[:, 1]])


def _render_compute():
    import pyvista as pv

    series = _series()
    read = lambda f: pv.read(f).clean(tolerance=1e-9)
    ys, tips = _tips(series, read)
    mid = [t[2] if t[2] is not None else 0.0 for t in tips]      # tip at y = 0.1

    # Left: damage and mesh on the faces of the block, mid-way through the growth.
    view = int(np.argmin([abs(x - VIEW_TIP) if x < 0.999 else 9.0 for x in mid]))
    u_view, f_view = series[view]
    surf = read(f_view).extract_surface(algorithm="dataset_surface")
    left = _render(lambda p: p.add_mesh(
        surf, scalars="damage", cmap="viridis", clim=(0, 1), show_edges=True,
        edge_color="#b0b0b0", line_width=0.5, show_scalar_bar=False), CAMERA)

    # Right: the crack plane, coloured by the load at which phi first exceeds 0.5.
    plane = pv.Plane(center=(0.5, 0.1, 0.5), direction=(0, 0, 1), i_size=1.0,
                     j_size=0.2, i_resolution=800, j_resolution=80).triangulate()
    pts = plane.points.copy()
    pts[:, 1] = np.clip(pts[:, 1], 1e-6, 0.2 - 1e-6)
    probe = pv.PolyData(pts)
    first = np.full(plane.n_points, np.nan)
    for t, f in series:
        d = np.asarray(probe.sample(read(f))["damage"])
        first[(d > 0.5) & np.isnan(first)] = t * 1e3
    loads = np.array([t * 1e3 for t, _ in series])
    u_seed = loads[0]
    # snapshots during the growth: the tip has left the seed and not yet reached x = 1
    growing = [k for k in range(1, len(series)) if mid[k] > mid[0] + 0.01 and mid[k] < 0.999]
    # The crack hardly grows before the peak: draw fronts at increments spread
    # evenly over the growth after the peak, and colour from the peak load.
    forces = _forces()
    u_peak = float(forces[np.argmax(forces[:, 1]), 0])
    post = [k for k in growing if loads[k] >= u_peak - 1e-9]
    pick = sorted(set(np.linspace(0, len(post) - 1, min(N_FRONTS, len(post)))
                      .round().astype(int)))
    front_k = [post[i] for i in pick]
    # the boundary of the region cracked by snapshot k lies between loads k and k+1
    levels = [0.5 * (loads[k] + loads[k + 1]) for k in front_k]
    u_range = (u_peak, float(loads[-1]))
    plane["first"] = np.nan_to_num(first, nan=99.0)
    seed = plane.threshold(value=(0, u_seed + 1e-9), scalars="first")
    grown = plane.threshold(value=(u_seed + 1e-9, 50.0), scalars="first")
    grown["u_plot"] = np.clip(grown["first"], *u_range)
    fronts = plane.contour(levels, scalars=np.where(np.isnan(first), 50.0, first))
    box = pv.Box(bounds=(0, 1, 0, 0.2, 0, 1))

    def right_setup(p):
        p.add_mesh(box, style="wireframe", color="#555555", line_width=2)
        p.add_mesh(box, color="#cccccc", opacity=0.10)
        p.add_mesh(seed, color="#9a9a9a")
        p.add_mesh(grown, scalars="u_plot", cmap="viridis", clim=u_range,
                   show_scalar_bar=False)
        p.add_mesh(fronts, color="white", line_width=3)

    right = _render(right_setup, CAMERA_PLANE)
    final = _slice(read(series[-1][1]))
    record = {"ell": ELL, "u_view_um": float(u_view * 1e3),
              "fronts_um": [float(loads[k]) for k in front_k],
              "u_range_um": list(u_range), "snapshots_um": loads.tolist(),
              "u_first_crack_um": float(np.nanmin(np.where(first > u_seed + 1e-9,
                                                           first, np.nan))),
              "tip_x_at_y": {"y": ys.tolist(), "tips": tips}}
    arrays = {"left": left, "right": right}
    arrays.update({"slice_" + k: v for k, v in final.items()})
    return record, arrays


def _render_figure(record, arrays):
    fig = plt.figure(figsize=(9.6, 3.6))
    ax1 = fig.add_axes([0.02, 0.02, 0.36, 0.86])
    ax1.imshow(arrays["left"], interpolation="lanczos")
    ax1.axis("off")
    ax1.set_title(rf"damage + mesh, $u={record['u_view_um']:.3f}\,\mu$m"
                  rf" ($\ell={record['ell']}$)", fontsize=10)
    c1 = fig.add_axes([0.40, 0.17, 0.012, 0.62])
    fig.colorbar(ScalarMappable(Normalize(0, 1), "viridis"), cax=c1,
                 label=r"damage $\phi$").ax.tick_params(labelsize=9)

    ax2 = fig.add_axes([0.52, 0.02, 0.36, 0.86])
    ax2.imshow(arrays["right"], interpolation="lanczos")
    ax2.axis("off")
    ax2.set_title(rf"crack growth on the plane $z=0.5$ ($\ell={record['ell']}$)",
                  fontsize=10)
    ax2.legend(handles=[Patch(color="#9a9a9a", label="seeded crack")],
               loc="lower right", fontsize=8.5, frameon=False)
    c2 = fig.add_axes([0.90, 0.17, 0.012, 0.62])
    lo, hi = record["u_range_um"]
    # extend="min": the region cracked before the peak load is in the lowest colour
    fig.colorbar(ScalarMappable(Normalize(lo, hi), "viridis"), cax=c2, extend="min",
                 label=r"$u$ at which $\phi>0.5$ [$\mu$m]").ax.tick_params(labelsize=9)
    path = os.path.join(FIGURES, "cube3d_render.pdf")
    # Not cropped: at the full 9.6 in, the row has the width of cube3d.pdf and
    # its type is set at the same size when both are scaled to the text width.
    with plt.rc_context({"savefig.bbox": "standard"}):
        fig.savefig(path, dpi=300)
    plt.close(fig)
    print(f"  wrote {path}")


def fracture_3d_render():
    """Three-dimensional views of the notched block."""
    print("[8b] Phase-field fracture in three dimensions: 3D views")
    record, arrays = figure_data("fracture_3d_render", _render_compute)
    RESULTS["fracture_3d_render"] = {"fronts_um": record["fronts_um"],
                                     "u_view_um": record["u_view_um"],
                                     "tip_x_at_y": record["tip_x_at_y"]}
    _render_figure(record, arrays)
    # Redraw cube3d.pdf with the mid-thickness slice of this computation.
    from .fracture_3d import _cube3d_figure, _damage_slice

    if all(os.path.exists(os.path.join(FIGDATA, "fracture_3d" + ext))
           for ext in (".json", ".npz")):
        cube_record, cube_arrays = figure_data("fracture_3d", None)
        _cube3d_figure(cube_record, *_damage_slice(cube_arrays))
    else:
        print("    run paper.experiments.fracture_3d to generate the upper row")


if __name__ == "__main__":
    run_example("fracture_3d_render", fracture_3d_render)
