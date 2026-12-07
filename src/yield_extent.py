"""How large are the regions above yield? Measure the volume, shape and location of every region of a sample where the
von Mises stress exceeds the yield strength, to tell a stress spread over a substantial part of the rocker from one
confined to a few elements.

Run with pixi, after generate_dataset.py has written the samples:
    pixi run python src/yield_extent.py                   # every sample in data/bellcrank_lhs/samples
    pixi run python src/yield_extent.py flat_003 raised_004

METHOD. The stress is evaluated from the stored P2 displacement (exactly, as generate_dataset.verify does) at the
centroids of the 64 equal-volume subtetrahedra of each cell (two levels of regular refinement of the reference cell),
each point weighted by its share of the curved cell's volume. A point counts as yielded if its von Mises stress
exceeds the yield strength. Yielded cells (at least one yielded point or corner) that share a face form one region.
  V_yield    volume of the yielded points, also as a percentage of the part's volume
  V90        volume where von Mises exceeds 90% of the peak (the "highly stressed volume")
  sigma_1mm3 the von Mises level exceeded in exactly 1 mm^3 of the part; close to the peak means a broad maximum
  region     the largest region by volume: its cell count, its extents along its principal axes (mm), how much of
             the plate thickness it spans, the median edge length of its cells, its surfaces and where it sits
  F_yield    pushrod force at first yield for this geometry and pair of angles: the solution is linear in F_p
The extents come from the sample points, so they are accurate to about a quarter of a cell.

Outputs in data/bellcrank_lhs: yield_extent.csv (one row per sample and load case) and yield_extent.md (tables).
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

sys.path.insert(0, str(Path(__file__).parent))
from generate_dataset import DATASET, TET_FACES, p2, von_mises  # noqa: E402
from mesh_convergence import table  # noqa: E402

SUBDIVISIONS = 2    # levels of regular refinement of the reference cell: 8**levels sample points per cell
CHUNK = 8000        # cells per batch, to bound memory
REFERENCE_VOLUME = 1e-9  # m^3 (1 mm^3), for sigma_1mm3
SIDES = (("pivot", "pushrod", 0, 1), ("pivot", "damper", 0, 2), ("pushrod", "damper", 1, 2))


def subtetrahedron_centroids(levels):
    """Centroids of the 8**levels equal-volume subtetrahedra of the reference tetrahedron (Bey's regular refinement)."""
    tets = [np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float)]
    for _ in range(levels):
        children = []
        for x0, x1, x2, x3 in tets:
            m01, m02, m03, m12, m13, m23 = (x0 + x1) / 2, (x0 + x2) / 2, (x0 + x3) / 2, (x1 + x2) / 2, (x1 + x3) / 2, (x2 + x3) / 2
            children += [np.array(t) for t in ([x0, m01, m02, m03], [m01, x1, m12, m13], [m02, m12, x2, m23],
                                               [m03, m13, m23, x3], [m01, m02, m03, m13], [m01, m02, m12, m13],
                                               [m02, m03, m13, m23], [m02, m12, m13, m23])]
        tets = children
    return np.array([t.mean(axis=0) for t in tets])


def face_neighbours(cells):
    """Pairs of cells that share a face, (n_pairs, 2)."""
    faces = np.sort(cells[:, :4][:, TET_FACES], axis=2).reshape(-1, 3).astype(np.int64)
    n = int(cells.max()) + 1
    key = (faces[:, 0] * n + faces[:, 1]) * n + faces[:, 2]
    order = np.argsort(key, kind="stable")
    same = key[order][1:] == key[order][:-1]
    return np.stack([order[:-1][same] // 4, order[1:][same] // 4], axis=1)


def point_stress(x, cells, displacement, mu, lam, points, weights):
    """Von Mises stress (n_cases, n_cells, n_points) and volume weights (n_cells, n_points) at reference points."""
    import basix
    tab = p2(basix.CellType.tetrahedron).tabulate(1, points)
    d = tab[1:, :, :, 0]                                               # (3, n_points, 10)
    n_cases, n_cells = displacement.shape[0], len(cells)
    vm = np.empty((n_cases, n_cells, len(points)), np.float32)
    volume = np.empty((n_cells, len(points)))
    for start in range(0, n_cells, CHUNK):
        c = cells[start:start + CHUNK]
        J = np.einsum("dpi,nia->npad", d, x[c])
        inverse = np.linalg.inv(J)
        volume[start:start + CHUNK] = np.abs(np.linalg.det(J)) * weights
        for k in range(n_cases):
            grad = np.einsum("dpi,nia->npad", d, displacement[k][c]) @ inverse
            eps = 0.5 * (grad + grad.swapaxes(-1, -2))
            sigma = 2 * mu * eps + lam * np.trace(eps, axis1=-2, axis2=-1)[..., None, None] * np.eye(3)
            vm[k, start:start + CHUNK] = von_mises(sigma[..., [0, 1, 2, 1, 0, 0], [0, 1, 2, 2, 2, 1]])
    return vm, volume, tab[0, :, :, 0]


def level_exceeded_in(vm, volume, target):
    """The von Mises level exceeded in a volume `target` (m^3)."""
    order = np.argsort(vm, axis=None)[::-1]
    cumulative = np.cumsum(volume.ravel()[order])
    return float(vm.ravel()[order][min(np.searchsorted(cumulative, target), len(order) - 1)])


def where(xy, centres):
    """The side of the pin triangle nearest to a point, and the position along it from the first pin (0 to 1)."""
    best = None
    for a, b, i, j in SIDES:
        side = centres[j] - centres[i]
        s = np.clip((xy - centres[i]) @ side / (side @ side), 0.0, 1.0)
        dist = np.linalg.norm(xy - centres[i] - s * side)
        if best is None or dist < best[0]:
            best = (dist, f"{a}-{b} side at {s:.2f}")
    return best[1]


def analyse_sample(path):
    with np.load(path) as z:
        meta = json.loads(str(z["metadata"]))
        x, cells, displacement = z["x"], z["cells"], z["displacement"]
        corner_vm = z["von_mises"]
        facet_cell, facet_tag, facet_area = z["facet_cell"], z["facet_tag"], z["facet_area"]
    E, nu, sigma_y = meta["material"]["E"], meta["material"]["nu"], meta["material"]["yield_strength"]
    mu, lam = E / (2 * (1 + nu)), nu * E / ((1 + nu) * (1 - 2 * nu))
    points = subtetrahedron_centroids(SUBDIVISIONS)
    vm, volume, shape = point_stress(x, cells, displacement, mu, lam, points, np.full(len(points), 1 / 6 / len(points)))
    pairs = face_neighbours(cells)
    tag_name = {v: k for k, v in meta["surface_tags"].items()}
    geometry = meta["geometry"]
    centres = np.array(geometry["centres"])  # mm
    t = geometry["plate_thickness"]
    edge = 1e3 * (6 * np.sqrt(2) * volume.sum(axis=1)) ** (1 / 3)  # mm, edge of the regular tetrahedron of equal volume

    rows = []
    for k, case in enumerate(meta["load_cases"]):
        peak = float(corner_vm[k].max())
        above = vm[k] > sigma_y
        yielded = above.any(axis=1) | (corner_vm[k] > sigma_y).any(axis=1)
        row = {"id": meta["id"], "variant": meta["variant"], "case": k, "F_p": case["F_p"],
               "theta_p": case["theta_p"], "theta_d": case["theta_d"], "web": geometry["sampled"]["web"],
               "t": t, "yield_ratio": peak / sigma_y, "F_yield": case["F_p"] * sigma_y / peak,
               "V_yield_mm3": float(volume[above].sum() * 1e9),
               "V_yield_pct": float(100 * volume[above].sum() / meta["volume"]),
               "V90_mm3": float(volume[vm[k] > 0.9 * peak].sum() * 1e9),
               "sigma_1mm3_over_peak": level_exceeded_in(vm[k], volume, REFERENCE_VOLUME) / peak,
               "cells_yielded": int(yielded.sum()), "regions": 0}
        if yielded.any():
            index = np.flatnonzero(yielded)
            local = -np.ones(len(cells), int)
            local[index] = np.arange(len(index))
            keep = yielded[pairs[:, 0]] & yielded[pairs[:, 1]]
            a, b = local[pairs[keep, 0]], local[pairs[keep, 1]]
            graph = coo_matrix((np.ones(len(a)), (a, b)), shape=(len(index), len(index)))
            n_regions, label = connected_components(graph, directed=False)
            region_volume = np.bincount(label, weights=(volume[index] * above[index]).sum(axis=1), minlength=n_regions)
            largest = index[label == np.argmax(region_volume)]
            mask = above[largest]
            xs = np.einsum("pi,nia->npa", shape, x[cells[largest]])[mask] * 1e3  # yielded points, mm
            w = volume[largest][mask]
            if len(xs) == 0:  # only corners above yield
                xs, w = x[cells[largest, :4]].reshape(-1, 3) * 1e3, np.ones(4 * len(largest))
            centre = np.average(xs, axis=0, weights=w)
            axes = np.linalg.eigh(np.cov((xs - centre).T, aweights=w) if len(xs) > 3 else np.eye(3))[1]
            extent = np.sort(np.ptp((xs - centre) @ axes, axis=0))[::-1] if len(xs) > 1 else np.zeros(3)
            on = np.isin(facet_cell, largest)
            area = {}
            for tag, a_ in zip(facet_tag[on], facet_area[on]):
                area[tag_name[tag]] = area.get(tag_name[tag], 0.0) + a_
            row |= {"regions": int(n_regions),
                    "region_V_mm3": float(region_volume.max() * 1e9),
                    "region_cells": int(len(largest)),
                    "region_length": float(extent[0]), "region_width": float(extent[1]),
                    "region_depth": float(extent[2]),
                    "region_z_span_over_t": float(np.ptp(xs[:, 2]) / t),
                    "region_edge": float(np.median(edge[largest])),
                    "region_surfaces": " ".join(sorted(area, key=area.get, reverse=True)),
                    "region_where": where(centre[:2], centres),
                    "region_x": float(centre[0]), "region_y": float(centre[1]), "region_z": float(centre[2])}
        rows.append(row)
    return rows


def report(rows, out):
    over = [r for r in rows if r["yield_ratio"] > 1]
    fields = list(dict.fromkeys(key for r in rows for key in r))
    with open(out / "yield_extent.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    def pct(values, q):
        return float(np.percentile(values, q)) if values else float("nan")

    lines = ["# Extent of the regions above yield", "",
             f"{len(over)} of {len(rows)} load cases exceed yield. Volumes in mm^3, lengths in mm, forces in kN. "
             "Written by src/yield_extent.py; method in its docstring.", ""]
    summary = []
    for variant in sorted({r["variant"] for r in rows}):
        v = [r for r in over if r["variant"] == variant]
        n = sum(r["variant"] == variant for r in rows)
        for label, key in (("yielded volume (mm^3)", "V_yield_mm3"), ("yielded volume (% of part)", "V_yield_pct"),
                           ("cells in largest region", "region_cells"), ("largest region length (mm)", "region_length"),
                           ("largest region z span / t", "region_z_span_over_t"),
                           ("length / median cell edge", None)):
            values = [r[key] for r in v] if key else [r["region_length"] / r["region_edge"] for r in v]
            summary.append([f"{variant} ({len(v)}/{n})", label, f"{pct(values, 0):.3g}", f"{pct(values, 50):.3g}",
                            f"{pct(values, 100):.3g}"])
    lines += ["## Summary of the load cases above yield", "",
              table(["variant (over/all)", "quantity", "min", "median", "max"], summary), ""]

    case_rows = [[f"{r['id']}/{r['case']}", f"{r['F_p'] / 1e3:.2f}", f"{r['yield_ratio']:.2f}",
                  f"{r['F_yield'] / 1e3:.2f}", f"{r['web']:.1f}", f"{r['t']:.1f}", f"{r['V_yield_mm3']:.1f}",
                  f"{r['V_yield_pct']:.2f}", f"{r['V90_mm3']:.1f}", f"{r['sigma_1mm3_over_peak']:.2f}",
                  f"{r['regions']}", f"{r['region_cells']}",
                  f"{r['region_length']:.1f} x {r['region_width']:.1f} x {r['region_depth']:.1f}",
                  f"{r['region_z_span_over_t']:.2f}", f"{r['region_edge']:.2f}", r["region_where"],
                  r["region_surfaces"]] for r in sorted(over, key=lambda r: -r["yield_ratio"])]
    lines += ["## Every load case above yield, worst first", "",
              "F_yield: pushrod force at first yield. V90: volume above 90% of the peak. s1/peak: the von Mises level "
              "exceeded in 1 mm^3, over the peak. The region columns describe the largest yielded region: its cells, "
              "its extents along its principal axes, its height over the plate thickness, the median edge of its "
              "cells, where it sits (0 = first pin, 1 = second) and the surfaces its cells touch, largest first.", "",
              table(["sample/case", "F_p", "peak/yield", "F_yield", "web", "t", "V_yield", "% vol", "V90",
                     "s1/peak", "regions", "cells", "L x W x D", "z/t", "edge", "where", "surfaces"], case_rows), ""]
    (out / "yield_extent.md").write_text("\n".join(lines))
    print("\n".join(lines[:8]))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("designs", nargs="*", help="sample ids (default: all)")
    parser.add_argument("--dataset", type=Path, default=DATASET)
    args = parser.parse_args()
    paths = sorted((args.dataset / "samples").glob("*.npz"))
    if args.designs:
        paths = [p for p in paths if p.stem in args.designs]
    rows = []
    for path in paths:
        sample = analyse_sample(path)
        rows += sample
        worst = max(sample, key=lambda r: r["yield_ratio"])
        print(f"{path.stem}: worst peak/yield {worst['yield_ratio']:.2f}, yielded {worst['V_yield_mm3']:.1f} mm^3 "
              f"({worst['V_yield_pct']:.2f}%), {worst['regions']} region(s)", flush=True)
    report(rows, args.dataset)


if __name__ == "__main__":
    main()
