"""Figures of a characterized bell crank dataset, from the folder that analyze_dataset.py writes (<dataset>/analysis).

matplotlib is not in the project env, so run it in a throwaway one, on the laptop after copying the folder from MSI:
    pixi exec -s matplotlib -s numpy python src/plot_dataset.py data/bellcrank_600_analysis
    pixi exec -s matplotlib -s numpy python src/plot_dataset.py data/bellcrank_600_analysis --load-cases raised_123

Writes into <folder>/figures:
    gallery.png              16 designs (8 per variant) spread over the parameter space, top views at one scale
    parameters.png           distribution of 8 sampled parameters over the accepted designs (Latin hypercube coverage)
    coverage.png             pairs of the parameters the stress depends on most: how their combinations are covered
    mesh_solver.png          dofs, element quality, CG iterations and solve time
    outputs.png              peak von Mises, max displacement, mass and worst-case safety factor
    fields_von_mises.png     von Mises stress on the surface of the representative geometries, one colour scale
    fields_displacement.png  displacement magnitude on the deformed surface, one magnification and colour scale
    load_cases_<id>.png      one geometry under its 4 load cases, with the pin forces
The mesh convergence results stay as tables (data/bellcrank_convergence/convergence_table.md).

Colours: flat and raised are categorical slots 1 and 2 of the reference palette (validated for colour-vision
deficiency; every chart has a legend, and the CSVs are the table view); magnitudes use its single-hue blue ramp, and
material above the yield strength is drawn in its "critical" red.
"""
import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from plot_bellcranks import AXIS, COLOURS, GRID, INK, INK_2, LABELS, SURFACE, circle_points, compound_path  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402  (plot_bellcranks selected the Agg backend)
from matplotlib.cm import ScalarMappable  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_rgba  # noqa: E402
from matplotlib.patches import Circle, Patch, PathPatch  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Poly3DCollection  # noqa: E402

VARIANTS = ("flat", "raised")
CRITICAL = "#dc3c3d"  # status "critical": material above yield
BLUE_RAMP = ["#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced", "#257de0", "#2370cd",
             "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"]
SEQUENTIAL = LinearSegmentedColormap.from_list("blue", BLUE_RAMP)
DPI = 200
LIGHT = np.array([-0.35, -0.55, 0.76]) / np.linalg.norm([-0.35, -0.55, 0.76])  # for the shading of 3D surfaces

HISTOGRAMS = [("L_p", "pushrod arm length $L_p$ (mm)"), ("m", "arm ratio $L_d/L_p$"),
              ("beta", "angle between the arms (°)"), ("t", "plate thickness $t$ (mm)"), ("web", "web width (mm)"),
              ("r_c", "pocket corner radius (mm)"), ("d_pivot", "pivot bore diameter (mm)"),
              ("eta", "boss height / $t$ (raised)")]
PAIRS = [("L_p", "$L_p$ (mm)"), ("beta", "arm angle (°)"), ("t", "$t$ (mm)"), ("web", "web (mm)")]
GALLERY_PARAMETERS = ["L_p", "m", "beta", "t", "d_pivot", "d_pushrod", "d_damper", "web", "r_c"]


######################
# HELPERS
######################
def read(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def values(rows, key, keep=lambda r: True):
    return np.array([float(r[key]) for r in rows if keep(r) and r.get(key) not in ("", None, "nan")])


def is_true(value):
    return value == "True"


def style(ax, xlabel, ylabel=None):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.spines["bottom"].set_linewidth(0.8)
    ax.tick_params(colors=INK_2, labelsize=7.5, length=0, pad=3)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.set_xlabel(xlabel, fontsize=8.5, color=INK_2)
    ax.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=8, color=INK_2)


def stacked_histogram(ax, data, bins):
    """Bars per variant stacked, flat at the bottom, with a surface-coloured gap between all fills."""
    bottom = np.zeros(len(bins) - 1)
    for v in VARIANTS:
        if len(data.get(v, [])):
            counts = np.histogram(data[v], bins)[0]
            ax.bar(bins[:-1], counts, width=np.diff(bins), bottom=bottom, align="edge", color=COLOURS[v],
                   edgecolor=SURFACE, linewidth=1.0, label=LABELS[v])
            bottom = bottom + counts
    return bottom


HEADER = 0.95  # inches at the top of every figure for the title, subtitle and legend


def below_header(fig, extra=0.0):
    """Figure fraction where the plots may start, below the header (and `extra` inches for panel titles)."""
    return 1 - (HEADER + extra) / fig.get_figheight()


def variant_legend(fig):
    handles = [Patch(facecolor=COLOURS[v], label=LABELS[v]) for v in VARIANTS]
    fig.legend(handles=handles, loc="upper right", ncol=2, frameon=False, fontsize=8.5, labelcolor=INK,
               bbox_to_anchor=(0.995, 1 - 0.08 / fig.get_figheight()), handlelength=1.2)


def title(fig, text, subtitle=None):
    h = fig.get_figheight()
    fig.text(0.01, 1 - 0.12 / h, text, ha="left", va="top", fontsize=11, color=INK, weight="bold")
    if subtitle:
        fig.text(0.01, 1 - 0.45 / h, subtitle, ha="left", va="top", fontsize=8, color=INK_2)


def save(fig, path):
    fig.savefig(path, dpi=DPI, facecolor=SURFACE)
    plt.close(fig)
    print(f"wrote {path}")


######################
# 1. GEOMETRY
######################
def spread_picks(rows, names, ranges, n):
    """n designs spread over the parameter space: the one nearest the centre, then farthest-point sampling."""
    u = np.array([[(float(r[k]) - ranges[k][0]) / (ranges[k][1] - ranges[k][0]) for k in names] for r in rows])
    order = [int(np.argmin(np.linalg.norm(u - 0.5, axis=1)))]
    distance = np.linalg.norm(u - u[order[0]], axis=1)
    while len(order) < min(n, len(rows)):
        k = int(np.argmax(distance))
        order.append(k)
        distance = np.minimum(distance, np.linalg.norm(u - u[k], axis=1))
    return [rows[k] for k in order]


def centres(r):
    half = math.radians(float(r["beta"])) / 2
    L_p, L_d = float(r["L_p"]), float(r["L_d"])
    return np.array([[0.0, 0.0], [L_p * math.cos(half), -L_p * math.sin(half)], [L_d * math.cos(half), L_d * math.sin(half)]])


def plot_gallery(folder, geometries, summary, out, per_variant=8):
    outlines = dict(np.load(folder / "outlines.npz"))
    ranges = {k: summary["parameters"][k]["range"] for k in GALLERY_PARAMETERS}
    accepted = [r for r in geometries if r["status"] == "ok" and f"{r['id']}__outer" in outlines]
    picks = {v: sorted(spread_picks([r for r in accepted if r["variant"] == v], GALLERY_PARAMETERS, ranges,
                                    per_variant), key=lambda r: float(r["volume_mm3"])) for v in VARIANTS}
    shown = [r for v in VARIANTS for r in picks[v]]
    boxes = {r["id"]: (outlines[f"{r['id']}__outer"].min(0), outlines[f"{r['id']}__outer"].max(0)) for r in shown}
    span = max(np.max(hi - lo) for lo, hi in boxes.values()) * 1.04

    cols = 4
    rows_per_variant = math.ceil(per_variant / cols)
    fig, axes = plt.subplots(2 * rows_per_variant, cols, figsize=(cols * 2.3, 2 * rows_per_variant * 2.35 + 1.3),
                             facecolor=SURFACE)
    for ax in axes.flat:
        ax.set_axis_off()
    for i, v in enumerate(VARIANTS):
        for j, r in enumerate(picks[v]):
            ax = axes[i * rows_per_variant + j // cols, j % cols]
            radii = [float(r[f"d_{pin}"]) / 2 for pin in ("pivot", "pushrod", "damper")]
            C = centres(r)
            holes = [outlines[f"{r['id']}__pocket"]] + [circle_points(c, rb) for c, rb in zip(C, radii)]
            ax.add_patch(PathPatch(compound_path(outlines[f"{r['id']}__outer"], holes), facecolor=COLOURS[v],
                                   edgecolor="none"))
            if v == "raised":
                for c, pin in zip(C, ("pivot", "pushrod", "damper")):
                    ax.add_patch(Circle(c, float(r[f"rho_{pin}"]), fill=False, edgecolor=INK, linewidth=0.7))
            lo, hi = boxes[r["id"]]
            mid = (lo + hi) / 2
            ax.set_xlim(mid[0] - span / 2, mid[0] + span / 2)
            ax.set_ylim(mid[1] - span / 2, mid[1] + span / 2)
            ax.set_aspect("equal")
            mass = float(r["mass_g"] or "nan")
            size = f"{mass:.0f} g" if mass == mass else f"{float(r['volume_mm3']) / 1e3:.0f} cm³"
            ax.set_title(f"{r['id']}\n{size}, t {float(r['t']):.1f} mm", fontsize=7.5,
                         color=INK_2, pad=0, linespacing=1.3)
    title(fig, "Bell crank designs spread over the parameter space",
          f"{per_variant} per variant by farthest-point sampling of {len(accepted)} accepted designs; lightest to "
          "heaviest; top views at one scale; raised bosses outlined")
    variant_legend(fig)
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.01, top=below_header(fig, 0.35), wspace=0.05,
                        hspace=0.32)
    # 50 mm scale bar beside the legend: a tile's width corresponds to `span` mm
    bar = 50 / span * axes.flat[0].get_position().width
    y = 1 - 0.2 / fig.get_figheight()
    x0 = 0.56
    fig.add_artist(plt.Line2D([x0, x0 + bar], [y, y], color=INK, linewidth=1.5, transform=fig.transFigure))
    fig.text(x0 + bar + 0.006, y, "50 mm", ha="left", va="center", fontsize=7.5, color=INK)
    save(fig, out / "gallery.png")


def plot_parameters(geometries, summary, out):
    accepted = [r for r in geometries if r["status"] == "ok"]
    fig, axes = plt.subplots(2, 4, figsize=(11, 5.2), facecolor=SURFACE)
    for ax, (name, label) in zip(axes.flat, HISTOGRAMS):
        lo, hi = summary["parameters"][name]["range"]
        bins = np.linspace(lo, hi, 11)
        data = {v: values(accepted, name, lambda r, v=v: r["variant"] == v) for v in VARIANTS}
        stacked_histogram(ax, data, bins)
        n = sum(len(d) for d in data.values())
        ax.axhline(n / 10, color=INK_2, linewidth=0.9)
        ax.set_xlim(lo, hi)
        ax.set_ylim(0, 1.3 * max(ax.get_ylim()[1], n / 10))
        ax.text(hi, n / 10, "uniform ", ha="right", va="bottom", fontsize=7, color=INK_2)
        style(ax, label, "designs" if ax in axes[:, 0] else None)
    title(fig, "Accepted designs per tenth of each sampled range",
          f"{len(accepted)} accepted designs; a flat histogram means the Latin hypercube coverage survived the "
          "rejection of infeasible designs")
    variant_legend(fig)
    fig.subplots_adjust(left=0.06, right=0.99, bottom=0.1, top=below_header(fig, 0.1), wspace=0.25, hspace=0.45)
    save(fig, out / "parameters.png")


def plot_coverage(geometries, summary, out):
    accepted = [r for r in geometries if r["status"] == "ok"]
    pairs = [(a, b) for i, a in enumerate(PAIRS) for b in PAIRS[i + 1:]]
    fig, axes = plt.subplots(2, 3, figsize=(10, 6.2), facecolor=SURFACE)
    for ax, ((x, xl), (y, yl)) in zip(axes.flat, pairs):
        for v in VARIANTS:
            sel = [r for r in accepted if r["variant"] == v]
            ax.scatter(values(sel, x), values(sel, y), s=11, color=COLOURS[v], edgecolor=SURFACE, linewidth=0.35,
                       label=LABELS[v], zorder=3)
        ax.set_xlim(*summary["parameters"][x]["range"])
        ax.set_ylim(*summary["parameters"][y]["range"])
        style(ax, xl, yl)
        ax.grid(axis="x", color=GRID, linewidth=0.6)
    title(fig, "Coverage of parameter pairs", f"{len(accepted)} accepted designs; axes span the sampled ranges")
    variant_legend(fig)
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.09, top=below_header(fig, 0.1), wspace=0.3, hspace=0.38)
    save(fig, out / "coverage.png")


######################
# 2. MESH, SOLVER, OUTPUTS
######################
def histogram_panel(ax, rows, key, label, scale=1.0, bins=24, ylabel=None):
    data = {v: values(rows, key, lambda r, v=v: r["variant"] == v) * scale for v in VARIANTS}
    everything = np.concatenate([d for d in data.values() if len(d)])
    edges = np.histogram_bin_edges(everything, bins)
    stacked_histogram(ax, data, edges)
    style(ax, label, ylabel)
    return everything


def plot_mesh_solver(geometries, cases, out):
    solved = [r for r in geometries if is_true(r["solved"]) and r.get("num_dofs")]
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 6.4), facecolor=SURFACE)
    histogram_panel(axes[0, 0], solved, "num_dofs", "displacement dofs (thousands): size of $K$", 1e-3,
                    ylabel="geometries")
    histogram_panel(axes[0, 1], solved, "min_sicn", "worst element quality per mesh (min SICN; 1 = regular)",
                    ylabel="geometries")
    histogram_panel(axes[1, 0], cases, "iterations", "CG iterations (stopping tolerance rtol $10^{-10}$)",
                    ylabel="load cases")
    histogram_panel(axes[1, 1], cases, "solve_seconds", "solve time per load case (s, one core)",
                    ylabel="load cases")
    title(fig, "Mesh and solver statistics",
          f"{len(solved)} geometries, {len(cases)} load cases; P2 tetrahedra, CG with algebraic multigrid (GAMG)")
    variant_legend(fig)
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.09, top=below_header(fig, 0.3), wspace=0.22, hspace=0.42)
    save(fig, out / "mesh_solver.png")


def plot_outputs(geometries, cases, out, yield_mpa):
    valid_cases = [c for c in cases if is_true(c["valid"])]
    valid = [r for r in geometries if is_true(r["valid"])]
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 6.4), facecolor=SURFACE)

    vm = histogram_panel(axes[0, 0], valid_cases, "max_vm_MPa", "peak von Mises stress (MPa)", ylabel="load cases")
    above = np.mean(vm > yield_mpa)
    axes[0, 0].axvline(yield_mpa, color=INK, linewidth=1.0)
    axes[0, 0].text(yield_mpa, axes[0, 0].get_ylim()[1], f" yield {yield_mpa:.0f} MPa\n {above:.0%} of load cases "
                    "above", ha="left", va="top", fontsize=7.5, color=INK)
    histogram_panel(axes[0, 1], valid_cases, "max_disp_mm", "largest displacement relative to the pivot pin (mm)",
                    ylabel="load cases")
    histogram_panel(axes[1, 0], valid, "mass_g", "mass (g)", ylabel="geometries")
    sf = histogram_panel(axes[1, 1], valid, "min_safety_factor", "worst-case yield safety factor (4 load cases)",
                         ylabel="geometries")
    axes[1, 1].axvline(1.0, color=INK, linewidth=1.0)
    axes[1, 1].text(1.0, axes[1, 1].get_ylim()[1], f" yield\n {np.mean(sf >= 1):.0%} of geometries stay elastic "
                    "in all 4", ha="left", va="top", fontsize=7.5, color=INK)
    title(fig, "Physical outputs", f"{len(valid_cases)} valid load cases on {len(valid)} geometries; Al 7075-T6, "
          f"yield strength {yield_mpa:.0f} MPa")
    variant_legend(fig)
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.09, top=below_header(fig, 0.3), wspace=0.22, hspace=0.42)
    save(fig, out / "outputs.png")


######################
# 3. FIELDS
######################
def load_surface(folder, design):
    with np.load(folder / "surfaces" / f"{design}.npz") as z:
        s = {key: z[key] for key in z.files if key != "metadata"}
        s["meta"] = json.loads(str(z["metadata"]))
    return s


def draw_surface(ax, xyz, triangles, nodal, norm, cmap, extent=None, zoom=1.3):
    """Boundary triangles coloured by the mean of their nodal values, shaded by their angle to the light."""
    verts = xyz[triangles]
    rgba = cmap(norm(nodal[triangles].mean(axis=1)))
    n = np.cross(verts[:, 1] - verts[:, 0], verts[:, 2] - verts[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    rgba[:, :3] *= (0.7 + 0.3 * np.abs(n @ LIGHT))[:, None]
    # 3D axes are square while the panels are wide: draw past the square instead of cutting long parts off
    surface = Poly3DCollection(verts, facecolors=rgba, edgecolors="none", linewidths=0, zorder=1)
    surface.set_clip_on(False)
    ax.add_collection3d(surface)
    lo, hi = extent if extent is not None else (xyz.min(0), xyz.max(0))
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.set_zlim(lo[2], hi[2])
    ax.set_box_aspect(hi - lo, zoom=zoom)
    ax.view_init(elev=40, azim=-65)
    ax.computed_zorder = False
    ax.set_axis_off()


def worst_case(meta):
    return max(range(len(meta["load_cases"])), key=lambda k: meta["load_cases"][k]["max_vm_MPa"])


def colourbar(fig, rect, norm, cmap, label, extend="neither"):
    cax = fig.add_axes(rect)
    bar = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal", extend=extend)
    bar.outline.set_visible(False)
    bar.ax.tick_params(colors=INK_2, labelsize=7.5, length=0)
    bar.set_label(label, fontsize=8, color=INK_2)


def plot_von_mises(folder, picks, out, yield_mpa):
    surfaces = {d: load_surface(folder, d) for d in picks}
    norm = Normalize(0, yield_mpa)
    cmap = SEQUENTIAL.with_extremes(over=CRITICAL)
    fig = plt.figure(figsize=(12, 7.4), facecolor=SURFACE)
    for i, (design, why) in enumerate(picks.items()):
        s = surfaces[design]
        k = worst_case(s["meta"])
        case = s["meta"]["load_cases"][k]
        ax = fig.add_subplot(2, 3, i + 1, projection="3d", facecolor=SURFACE)
        draw_surface(ax, s["points"], s["triangles"], s["von_mises"][k], norm, cmap)
        ax.set_title(f"{design} ({why})\nload case {k}: $F_p$ {case['F_p'] / 1e3:.1f} kN, peak "
                     f"{case['max_vm_MPa']:.0f} MPa, safety factor {1 / case['yield_ratio']:.2f}", fontsize=8,
                     color=INK, pad=-4)
    title(fig, "Von Mises stress of representative geometries (worst of their 4 load cases)",
          "Lowest, median and highest peak stress of each variant; one colour scale; red: above the yield strength; "
          "nodal averages of the stored corner values")
    colourbar(fig, [0.3, 0.06, 0.4, 0.018], norm, cmap,
              f"von Mises stress (MPa); red above yield, {yield_mpa:.0f} MPa", extend="max")
    fig.subplots_adjust(left=0.0, right=1.0, bottom=0.1, top=below_header(fig, 0.4), wspace=0.0, hspace=0.15)
    save(fig, out / "fields_von_mises.png")


def nice(x):
    """Largest of 1, 2, 5 x 10^k not above x."""
    k = 10 ** math.floor(math.log10(x))
    return max(m * k for m in (1, 2, 5) if m * k <= x)


def plot_displacement(folder, picks, out):
    surfaces = {d: load_surface(folder, d) for d in picks}
    worst = {d: worst_case(s["meta"]) for d, s in surfaces.items()}
    magnitude = {d: np.linalg.norm(s["displacement"][worst[d]], axis=1) for d, s in surfaces.items()}
    biggest = max(m.max() for m in magnitude.values())
    size = max(np.ptp(s["points"][:, :2], axis=0).max() for s in surfaces.values())
    scale = nice(0.06 * size / biggest)  # the largest displacement shows as about 6% of the largest part
    norm = Normalize(0, biggest)
    fig = plt.figure(figsize=(12, 7.4), facecolor=SURFACE)
    for i, (design, why) in enumerate(picks.items()):
        s = surfaces[design]
        k = worst[design]
        ax = fig.add_subplot(2, 3, i + 1, projection="3d", facecolor=SURFACE)
        draw_surface(ax, s["points"] + scale * s["displacement"][k], s["triangles"], magnitude[design], norm,
                     SEQUENTIAL)
        ax.set_title(f"{design} ({why})\nload case {k}: largest displacement {magnitude[design].max():.2f} mm",
                     fontsize=8, color=INK, pad=-4)
    title(fig, f"Displacement of representative geometries, deformation magnified {scale:g} times",
          "Same load cases as the von Mises figure; displacement relative to the pivot pin; one colour scale")
    colourbar(fig, [0.3, 0.06, 0.4, 0.018], norm, SEQUENTIAL, "displacement magnitude (mm)")
    fig.subplots_adjust(left=0.0, right=1.0, bottom=0.1, top=below_header(fig, 0.4), wspace=0.0, hspace=0.15)
    save(fig, out / "fields_displacement.png")


def plot_load_cases(folder, design, out, yield_mpa):
    s = load_surface(folder, design)
    meta = s["meta"]
    norm = Normalize(0, yield_mpa)
    cmap = SEQUENTIAL.with_extremes(over=CRITICAL)
    C = np.array(meta["centres_mm"])
    top = s["points"][:, 2].max() + 0.5
    span = np.ptp(s["points"][:, :2], axis=0).max()
    biggest = max(np.linalg.norm(f) for c in meta["load_cases"] for f in c["pin_force_N"].values())
    fig = plt.figure(figsize=(10, 9.2), facecolor=SURFACE)
    for k, case in enumerate(meta["load_cases"]):
        ax = fig.add_subplot(2, 2, k + 1, projection="3d", facecolor=SURFACE)
        draw_surface(ax, s["points"], s["triangles"], s["von_mises"][k], norm, cmap, zoom=1.35)
        for (pin, force), c in zip(case["pin_force_N"].items(), C):
            f = np.array(force) / biggest * 0.25 * span   # arrow of the force the pin applies to the part
            arrow = ax.quiver(c[0], c[1], top, f[0], f[1], 0, color=INK, linewidth=1.4, arrow_length_ratio=0.25,
                              zorder=5)
            arrow.set_clip_on(False)
            if k == 0:
                ax.text(c[0] + 1.4 * f[0], c[1] + 1.4 * f[1], top, pin, fontsize=7.5, color=INK, zorder=6,
                        ha="center", va="center")
        forces = {pin: np.linalg.norm(f) / 1e3 for pin, f in case["pin_force_N"].items()}
        ax.set_title(f"load case {k}: pushrod {forces['pushrod']:.1f} kN at {case['theta_p']:+.0f}°, damper "
                     f"{forces['damper']:.1f} kN at {case['theta_d']:+.0f}°\npivot reaction {forces['pivot']:.1f} kN; "
                     f"peak {case['max_vm_MPa']:.0f} MPa", fontsize=8, color=INK, pad=-4)
    title(fig, f"One geometry, four load cases: {design}",
          "Arrows: the forces the pins apply to the part, to one scale (angles relative to the nominal pushrod and "
          "damper directions); von Mises on one colour scale, red above yield")
    colourbar(fig, [0.3, 0.06, 0.4, 0.016], norm, cmap, f"von Mises stress (MPa); red above yield, {yield_mpa:.0f} MPa",
              extend="max")
    fig.subplots_adjust(left=0.0, right=1.0, bottom=0.1, top=below_header(fig, 0.4), wspace=0.0, hspace=0.15)
    save(fig, out / f"load_cases_{design}.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", type=Path, help="the analysis folder written by analyze_dataset.py")
    parser.add_argument("--load-cases", help="design for the four-load-case figure (default: the median raised one)")
    args = parser.parse_args()
    folder, out = args.folder, args.folder / "figures"
    out.mkdir(exist_ok=True)
    geometries = read(folder / "geometry_statistics.csv")
    cases = read(folder / "simulation_statistics.csv")
    summary = json.loads((folder / "dataset_summary.json").read_text())

    plot_gallery(folder, geometries, summary, out)
    plot_parameters(geometries, summary, out)
    plot_coverage(geometries, summary, out)
    if not cases:
        print("no solved load cases yet: skipped the solver, output and field figures")
        return
    plot_mesh_solver(geometries, cases, out)
    picks = {d: why for d, why in summary["surfaces"].items() if (folder / "surfaces" / f"{d}.npz").exists()}
    yield_mpa = (load_surface(folder, next(iter(picks)))["meta"]["yield_strength_MPa"] if picks
                 else 503.0)
    plot_outputs(geometries, cases, out, yield_mpa)
    if picks:
        plot_von_mises(folder, picks, out, yield_mpa)
        plot_displacement(folder, picks, out)
        design = args.load_cases or next((d for d, why in picks.items() if why.startswith("raised, median")),
                                         next(iter(picks)))
        if not (folder / "surfaces" / f"{design}.npz").exists():
            sys.exit(f"no surface file for {design}: on MSI run  pixi run python src/analyze_dataset.py surfaces "
                     f"{design} --dataset <dataset>  and copy analysis/surfaces/{design}.npz")
        plot_load_cases(folder, design, out, yield_mpa)


if __name__ == "__main__":
    main()
