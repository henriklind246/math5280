"""Overview figures for a generated bell crank family (output of bellcrank_generator.py).

matplotlib is not in the project env, so run it in a throwaway one:
    pixi exec -s matplotlib -s numpy python src/plot_bellcranks.py data/bellcrank_lhs

Writes into the dataset folder:
    family.png       top view of every valid design, all at the same scale
    parameters.png   where each design sits in every sampled range (Latin hypercube coverage)
"""
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Patch, PathPatch
from matplotlib.path import Path as MplPath

# colours: categorical slots 1-2 of the reference palette (validated for colour-vision deficiency) and its chart
# chrome; plot_dataset.py uses the same
SURFACE, INK, INK_2, GRID, AXIS = "#ffffff", "#191919", "#666666", "#e7e7e7", "#c2c2c2"
COLOURS = {"flat": "#257de0", "raised": "#f47230"}
LABELS = {"flat": "Flat plate", "raised": "Raised bosses"}

# sampled parameters in plotting order, with their display names and units
PARAMS = [("L_p", "pushrod arm $L_p$", "mm"), ("m", "arm ratio $L_d/L_p$", ""), ("beta", "arm angle $\\beta$", "°"),
          ("t", "plate thickness $t$", "mm"), ("d_pivot", "pivot bore Ø", "mm"), ("d_pushrod", "pushrod bore Ø", "mm"),
          ("d_damper", "damper bore Ø", "mm"), ("w_pivot", "pivot wall", "mm"), ("w_pushrod", "pushrod wall", "mm"),
          ("w_damper", "damper wall", "mm"), ("web", "web width", "mm"), ("r_c", "pocket corner radius", "mm"),
          ("eta", "boss height / $t$", ""), ("r_f", "boss fillet radius", "mm")]


def compound_path(outer, holes):
    """Filled outline with holes (holes reversed so the non-zero fill rule leaves them empty)."""
    rings = [outer] + [h[::-1] for h in holes]
    verts = np.concatenate([np.vstack([r, r[:1]]) for r in rings])
    codes = np.concatenate([[MplPath.MOVETO] + [MplPath.LINETO] * (len(r) - 1) + [MplPath.CLOSEPOLY] for r in rings])
    return MplPath(verts, codes)


def circle_points(c, r, n=96):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.column_stack([c[0] + r * np.cos(a), c[1] + r * np.sin(a)])


def plot_family(out, rows, outlines):
    ok = [r for r in rows if r["status"] == "ok"]
    sides = {r["id"]: json.loads((out / "json" / f"{r['id']}.json").read_text()) for r in ok}
    # one window size for every tile, so the parts are comparable in size
    boxes = {r["id"]: (outlines[f"{r['id']}__outer"].min(0), outlines[f"{r['id']}__outer"].max(0)) for r in ok}
    span = max(np.max(hi - lo) for lo, hi in boxes.values()) * 1.06

    cols = 10
    nrows = int(np.ceil(len(ok) / cols))
    fig, axes = plt.subplots(nrows, cols, figsize=(cols * 1.45, nrows * 1.6 + 0.9), facecolor=SURFACE)
    for ax in axes.flat:
        ax.set_axis_off()
    for ax, r in zip(axes.flat, ok):
        side = sides[r["id"]]
        holes = [outlines[f"{r['id']}__pocket"]] + [circle_points(c, rb) for c, rb in zip(side["centres"], side["bore_radii"])]
        ax.add_patch(PathPatch(compound_path(outlines[f"{r['id']}__outer"], holes), facecolor=COLOURS[r["variant"]],
                               edgecolor="none"))
        if side["raised_boss_radii"]:
            for c, rb in zip(side["centres"], side["raised_boss_radii"]):
                ax.add_patch(Circle(c, rb, fill=False, edgecolor=INK, linewidth=0.6))
        lo, hi = boxes[r["id"]]
        mid = (lo + hi) / 2
        ax.set_xlim(mid[0] - span / 2, mid[0] + span / 2)
        ax.set_ylim(mid[1] - span / 2, mid[1] + span / 2)
        ax.set_aspect("equal")
        ax.set_title(r["id"] + ("  · meshed" if r.get("n_tets") else ""), fontsize=6, color=INK_2, pad=1)

    counts = {v: sum(r["variant"] == v for r in ok) for v in COLOURS}
    handles = [Patch(facecolor=COLOURS[v], label=f"{LABELS[v]} ({counts[v]})") for v in COLOURS]
    handles.append(Patch(facecolor="none", edgecolor=INK, linewidth=0.6, label="raised boss (fillet foot outside it)"))
    fig.legend(handles=handles, loc="upper left", ncol=3, frameon=False, fontsize=8, bbox_to_anchor=(0.01, 0.995),
               labelcolor=INK)
    fig.suptitle("Bell crank family, top views at one scale", x=0.99, y=0.99, ha="right", fontsize=10, color=INK)
    fig.subplots_adjust(left=0.005, right=0.995, bottom=0.005, top=1 - 0.75 / fig.get_figheight(), wspace=0.04, hspace=0.25)
    # 50 mm scale bar in the header: a tile's width in figure units corresponds to `span` mm
    bar = 50 / span * axes.flat[0].get_position().width
    y = 1 - 0.3 / fig.get_figheight()
    fig.add_artist(plt.Line2D([0.62, 0.62 + bar], [y, y], color=INK, linewidth=1.5, transform=fig.transFigure))
    fig.text(0.62 + bar + 0.005, y, "50 mm", ha="left", va="center", fontsize=8, color=INK)
    fig.savefig(out / "family.png", dpi=160, facecolor=SURFACE)
    plt.close(fig)


def plot_parameters(out, rows, summary):
    ranges = summary["ranges"]["common"] | summary["ranges"]["raised"]
    ok = [r for r in rows if r["status"] == "ok"]
    fig, ax = plt.subplots(figsize=(8.5, 6.2), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    for k, (name, label, unit) in enumerate(PARAMS):
        lo, hi = ranges[name]
        for v, offset in (("flat", 0.16), ("raised", -0.16)):
            values = np.array([float(r[name]) for r in ok if r["variant"] == v and r.get(name)])
            if values.size:
                ax.scatter((values - lo) / (hi - lo), np.full(values.size, k + offset), s=22, color=COLOURS[v],
                           edgecolor=SURFACE, linewidth=0.6, zorder=3)
        ax.text(-0.02, k, f"{label}", ha="right", va="center", fontsize=8, color=INK)
        ax.text(1.02, k, f"{lo:g}–{hi:g} {unit}".strip(), ha="left", va="center", fontsize=7.5, color=INK_2)
    ax.set_ylim(len(PARAMS) - 0.5, -0.5)
    ax.set_xlim(-0.01, 1.01)
    ax.set_yticks([])
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_xticklabels(["low end", "", "middle", "", "high end"], fontsize=7.5, color=INK_2)
    ax.tick_params(length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.6, zorder=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    handles = [plt.Line2D([], [], linestyle="none", marker="o", markersize=5, color=COLOURS[v], label=LABELS[v])
               for v in COLOURS]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, fontsize=8,
              labelcolor=INK)
    ax.set_title("Position of each design in every sampled range", fontsize=10, color=INK, pad=26, loc="left")
    fig.text(0.01, 0.01, "The boss fillet radius is drawn from a range capped at 0.75 × boss height, so its dots "
             "are placed against the nominal 1.5–3 mm range.", fontsize=7, color=INK_2)
    fig.subplots_adjust(left=0.2, right=0.86, top=0.9, bottom=0.07)
    fig.savefig(out / "parameters.png", dpi=160, facecolor=SURFACE)
    plt.close(fig)


def main():
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "data/bellcrank_lhs")
    rows = list(csv.DictReader(open(out / "manifest.csv")))
    outlines = dict(np.load(out / "outlines.npz"))
    summary = json.loads((out / "summary.json").read_text())
    plot_family(out, rows, outlines)
    plot_parameters(out, rows, summary)
    print(f"wrote {out / 'family.png'} and {out / 'parameters.png'}")


if __name__ == "__main__":
    main()
