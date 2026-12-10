"""Characterize a bell crank dataset: what is in it, how reliable it is, and what the solutions look like.

One pass over the generator's manifest and every sample file (numpy only, no FE solve) writes the tables behind the
dataset slides; plot_dataset.py turns them into figures. It works on a partly solved dataset too: whatever is missing
is reported, not an error.

RUN (with pixi, from the project folder; on MSI as a job: bash slurm/submit_dataset.sh analyze)
    pixi run python src/analyze_dataset.py --dataset /scratch.global/$USER/bellcrank_600
    pixi run python src/analyze_dataset.py surfaces flat_012 raised_101 --dataset ...   # more surface files only

OUTPUTS in <dataset>/analysis (a few MB: copy this folder to the laptop for plot_dataset.py)
    geometry_statistics.csv    one row per sampled design, rejected ones too: sampled and derived parameters, how far
                               it got (CAD, mesh, solve, verify), mesh and solver statistics, sample file and size,
                               validity flags. This is also the dataset manifest: ids, file paths, validation status.
    simulation_statistics.csv  one row per geometry and load case: loads, outputs, numerical checks, flags
    dataset_summary.md, .json  the tables: counts and success rates, size and cost, parameter coverage, mesh and
                               solver statistics, physical outputs, yield, sample contents, integrity problems
    surfaces/<id>.npz          boundary of a few representative geometries with the von Mises stress and the
                               displacement of every load case, for the field figures (mm, MPa)
    outlines.npz               copy of the generator's top-view outlines, for the gallery

FLAGS. Numerical validity and physical feasibility are kept apart:
    valid                 the sample file is complete and consistent (shapes, indices, finite values, one entry per
                          load case), every load case passes CHECK_LIMITS, and generate_dataset.py verify did not
                          fail it. A geometry that verify has not read yet counts as valid when the rest passes; the
                          summary says how many were verified.
    below_yield           peak von Mises under the yield strength (per load case); all_cases_below_yield per geometry

STRESS PERCENTILES AND YIELDED VOLUME are estimated from the stored corner values, each weighted by a quarter of its
cell's volume, so they are good to about a cell; yield_extent.py evaluates the yielded volume exactly for chosen
samples. The peak von Mises is the solver's (largest corner value).
"""
import argparse
import csv
import json
import math
import re
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from generate_dataset import DATASET, N_CASES, PINS, meshed_designs, sample_files  # noqa: E402
from mesh_convergence import REPRESENTATIVE_DESIGNS, peak_groups  # noqa: E402

ROOT = Path(__file__).parent.parent
PILOT = ROOT / "data" / "bellcrank_lhs"   # design family of the mesh convergence designs (mesh_convergence.py)

# a load case is numerically valid when its checks are below these (absolute values). The solver runs to rtol 1e-10;
# the pilot's worst values were 2e-8, 1.4e-4, 2.2e-5 and 2.5e-5, so these flag real failures, not round-off.
CHECK_LIMITS = {"relative_residual": 1e-6, "imbalance_force": 1e-3, "imbalance_moment": 1e-3, "energy_balance": 1e-3}

# sampled parameters: label and unit (manifest values are in mm and degrees)
PARAMETERS = {"L_p": ("pushrod arm length L_p", "mm"), "m": ("arm ratio L_d / L_p", ""),
              "beta": ("angle between the arms", "deg"), "t": ("plate thickness t", "mm"),
              "d_pivot": ("pivot bore diameter", "mm"), "d_pushrod": ("pushrod bore diameter", "mm"),
              "d_damper": ("damper bore diameter", "mm"), "w_pivot": ("wall around the pivot bore", "mm"),
              "w_pushrod": ("wall around the pushrod bore", "mm"), "w_damper": ("wall around the damper bore", "mm"),
              "web": ("web width", "mm"), "r_c": ("pocket corner radius", "mm"),
              "eta": ("boss height / t (raised)", ""), "r_f": ("boss fillet radius (raised)", "mm")}
DERIVED = {"L_d": ("damper arm length L_d", "mm"), "h": ("boss height (raised)", "mm"),
           "volume_mm3": ("volume", "mm^3"), "mass_g": ("mass", "g")}
BINS = 10  # equal-width bins per sampled range, for the coverage columns

# what one sample file holds (generate_dataset.py has the full description)
CONTENTS = {"x": ("(n_nodes, 3)", "P2 mesh nodes, m"),
            "cells": ("(n_cells, 10)", "nodes of each curved tetrahedron"),
            "cell_volume": ("(n_cells,)", "volume of each cell, m^3"),
            "facets": ("(n_facets, 6)", "boundary triangles (P2)"),
            "facet_cell": ("(n_facets,)", "cell of each boundary triangle"),
            "facet_local": ("(n_facets,)", "local face of that cell"),
            "facet_tag": ("(n_facets,)", "surface group: bores, faces, walls, fillets"),
            "facet_area": ("(n_facets,)", "area of each boundary triangle, m^2"),
            "facet_normal": ("(n_facets, 6, 3)", "outward unit normal at the triangle's nodes"),
            "traction": ("(n_cases, n_facets, 6, 3)", "applied bearing traction at the triangle's nodes, Pa"),
            "displacement": ("(n_cases, n_nodes, 3)", "P2 displacement, m (the primary field)"),
            "stress": ("(n_cases, n_cells, 4, 6)", "Cauchy stress at the cell corners, Voigt, Pa"),
            "von_mises": ("(n_cases, n_cells, 4)", "von Mises stress at the cell corners, Pa"),
            "metadata": ("JSON string", "material, parameters, loads, scalar outputs, checks, mesh and solver stats")}

N_SURFACES = 3  # representative geometries per variant for the field figures: lowest, median and highest peak stress


######################
# HELPERS
######################
def table(header, rows, text=()):
    """Markdown table, readable as plain text too: the first column and the columns in `text` left-aligned, the rest
    (numbers) right-aligned."""
    cells = [[str(c) for c in row] for row in [header] + rows]
    widths = [max(len(row[j]) for row in cells) for j in range(len(header))]
    left = {0, *text}

    def line(row):
        return "| " + " | ".join(c.ljust(w) if j in left else c.rjust(w)
                                 for j, (c, w) in enumerate(zip(row, widths))) + " |"

    rule = "|" + "|".join("-" * (w + 2) if j in left else "-" * (w + 1) + ":" for j, w in enumerate(widths)) + "|"
    return "\n".join([line(cells[0]), rule] + [line(row) for row in cells[1:]])


def num(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def finite(values):
    v = np.array([num(x) for x in values], float)
    return v[np.isfinite(v)]


def percentiles(values, qs=(0, 5, 50, 95, 100)):
    v = finite(values)
    return [float(np.percentile(v, q)) if v.size else math.nan for q in qs]


def fmt(value, digits=4):
    if isinstance(value, (bool, np.bool_)):
        return "yes" if value else "no"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "-"
    return f"{value:.{digits}g}"


def share(k, n):
    return f"{k} ({k / n:.1%})" if n else str(k)


def weighted_quantiles(values, weights, qs):
    order = np.argsort(values)
    cumulative = np.cumsum(weights[order])
    cumulative /= cumulative[-1]
    return [float(values[order][min(int(np.searchsorted(cumulative, q)), len(values) - 1)]) for q in qs]


def folder_size(path, pattern="*"):
    return sum(p.stat().st_size for p in path.glob(pattern) if p.is_file()) if path.exists() else 0


def write_csv(path, rows):
    columns = []
    for row in rows:
        columns += [key for key in row if key not in columns]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: (f"{v:.8g}" if isinstance(v, float) else v) for key, v in row.items()})


######################
# 1. ONE SAMPLE FILE
######################
def characterize(path):
    """Mesh statistics, file checks and per-case outputs of one sample file: (geometry dict, [case dicts])."""
    problems = []
    with np.load(path) as z:
        meta = json.loads(str(z["metadata"]))
        a = {key: z[key] for key in z.files if key != "metadata"}
    x, cells, facets = a.get("x"), a.get("cells"), a.get("facets")
    n = len(meta["load_cases"])
    shapes = {"x": (len(x), 3), "cells": (len(cells), 10), "cell_volume": (len(cells),),
              "facets": (len(facets), 6), "facet_cell": (len(facets),), "facet_local": (len(facets),),
              "facet_tag": (len(facets),), "facet_area": (len(facets),), "facet_normal": (len(facets), 6, 3),
              "traction": (n, len(facets), 6, 3), "displacement": (n, len(x), 3), "stress": (n, len(cells), 4, 6),
              "von_mises": (n, len(cells), 4)}
    for key, shape in shapes.items():
        if key not in a:
            problems.append(f"no {key} array")
        elif a[key].shape != shape:
            problems.append(f"{key} has shape {a[key].shape}, expected {shape}")
    for key in ("cells", "facets"):
        if a[key].size and (a[key].min() < 0 or a[key].max() >= len(x)):
            problems.append(f"{key} points to nodes that do not exist")
    nonfinite = [key for key, v in a.items() if v.dtype.kind == "f" and not np.isfinite(v).all()]
    if nonfinite:
        problems.append("non-finite values in " + ", ".join(nonfinite))
    if meta.get("id") != path.stem:
        problems.append(f"metadata id {meta.get('id')} differs from the file name")
    if n != N_CASES:
        problems.append(f"{n} load cases, expected {N_CASES}")

    geometry = {"n_nodes": len(x), "n_cells": len(cells), "n_boundary_facets": len(facets),
                "num_dofs": meta["mesh"]["num_dofs"], "volume_mm3": meta["volume"] * 1e9, "mass_g": meta["mass"] * 1e3,
                "setup_seconds": meta["solver"]["setup_seconds"],
                "solve_seconds_total": sum(c["solve_seconds"] for c in meta["load_cases"]),
                "peak_rss_gb": meta["solver"]["peak_rss_gb"], "sample_mb": path.stat().st_size / 1e6}
    fields = [{} for _ in range(n)]
    if not problems:
        corners = x[cells[:, :4]]
        edges = np.linalg.norm(corners[:, [0, 0, 0, 1, 1, 2]] - corners[:, [1, 2, 3, 2, 3, 3]], axis=-1)
        geometry |= {"min_edge_mm": float(edges.min() * 1e3), "median_edge_mm": float(np.median(edges) * 1e3)}
        weight = np.repeat(a["cell_volume"] / 4, 4)
        sigma_y = meta["material"]["yield_strength"]
        for k in range(n):
            vm = a["von_mises"][k].ravel().astype(float)
            q50, q95, q99 = weighted_quantiles(vm, weight, (0.5, 0.95, 0.99))
            fields[k] = {"vm_median_MPa": q50 / 1e6, "vm_p95_MPa": q95 / 1e6, "vm_p99_MPa": q99 / 1e6,
                         "yielded_volume_pct": float(100 * weight[vm > sigma_y].sum() / weight.sum())}

    cases = []
    for c, f in zip(meta["load_cases"], fields):
        force = {pin: float(np.linalg.norm(c["pin_force"][pin])) for pin in PINS}
        failed = [key for key, limit in CHECK_LIMITS.items() if not abs(c["checks"][key]) <= limit]
        cases.append({
            "id": meta["id"], "variant": meta["variant"], "case": c["case"],
            "F_pushrod_kN": force["pushrod"] / 1e3, "F_damper_kN": force["damper"] / 1e3,
            "F_pivot_kN": force["pivot"] / 1e3, "theta_p_deg": c["theta_p"], "theta_d_deg": c["theta_d"],
            **{f"p_bearing_{pin}_MPa": c["peak_bearing_pressure"][pin] / 1e6 for pin in PINS},
            "max_vm_MPa": c["max_vm"] / 1e6, "max_vm_node_mean_MPa": c["max_vm_node_mean"] / 1e6,
            **{key: f.get(key, math.nan) for key in ("vm_p99_MPa", "vm_p95_MPa", "vm_median_MPa")},
            "peak_at": peak_groups(c["max_vm"], c["max_vm_near"]), "vm_peak_spread": c["vm_peak_spread"],
            "yield_ratio": c["yield_ratio"], "safety_factor": 1 / c["yield_ratio"],
            "yielded_volume_pct": f.get("yielded_volume_pct", math.nan),
            "max_disp_mm": c["max_disp"] * 1e3, "pin_travel_pushrod_mm": c["pin_travel"]["pushrod"] * 1e3,
            "pin_travel_damper_mm": c["pin_travel"]["damper"] * 1e3,
            "compliance_J": c["compliance"], "strain_energy_J": c["strain_energy"],
            **{key: c["checks"][key] for key in ("iterations", *CHECK_LIMITS)},
            "solve_seconds": c["solve_seconds"], "checks_failed": " ".join(failed),
            "below_yield": c["yield_ratio"] < 1})
    return geometry | {"file_problems": "; ".join(problems)}, cases, meta


######################
# 2. SURFACES FOR THE FIELD FIGURES
######################
def export_surface(path, out):
    """Boundary triangles (corner nodes) of one sample with the node-averaged von Mises stress and the displacement
    of every load case, in mm and MPa."""
    with np.load(path) as z:
        meta = json.loads(str(z["metadata"]))
        x, cells, facets, tag = z["x"], z["cells"], z["facets"], z["facet_tag"]
        displacement, vm = z["displacement"], z["von_mises"]
    corner = cells[:, :4].ravel()
    count = np.bincount(corner, minlength=len(x))
    nodes, triangles = np.unique(facets[:, :3], return_inverse=True)
    vm_nodes = np.array([np.bincount(corner, weights=v.ravel(), minlength=len(x))[nodes] / count[nodes] for v in vm])
    geometry = meta["geometry"]
    info = {"id": meta["id"], "variant": meta["variant"], "units": "mm, MPa, N",
            "von_mises": "average over the cells meeting at each node of the stored corner values",
            "yield_strength_MPa": meta["material"]["yield_strength"] / 1e6, "mass_g": meta["mass"] * 1e3,
            "centres_mm": geometry["centres"], "bore_radii_mm": geometry["bore_radii"],
            "plate_thickness_mm": geometry["plate_thickness"], "boss_height_mm": geometry["boss_height"],
            "surface_tags": meta["surface_tags"],
            "load_cases": [{"case": c["case"], "F_p": c["F_p"], "theta_p": c["theta_p"], "theta_d": c["theta_d"],
                            "F_d": c["F_d"], "pin_force_N": c["pin_force"], "max_vm_MPa": c["max_vm"] / 1e6,
                            "yield_ratio": c["yield_ratio"], "max_disp_mm": c["max_disp"] * 1e3}
                           for c in meta["load_cases"]]}
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"{meta['id']}.npz", points=(x[nodes] * 1e3).astype(np.float32),
                        triangles=triangles.reshape(-1, 3).astype(np.int32), facet_tag=tag.astype(np.int16),
                        von_mises=(vm_nodes / 1e6).astype(np.float32),
                        displacement=(displacement[:, nodes] * 1e3).astype(np.float32),
                        metadata=np.array(json.dumps(info)))
    return out / f"{meta['id']}.npz"


def pick_surfaces(geometries, n_per_variant=N_SURFACES):
    """Valid geometries with the lowest, median and highest worst-case peak stress of each variant."""
    picks = {}
    for variant in ("flat", "raised"):
        ranked = sorted((g for g in geometries if g["variant"] == variant and g["valid"] is True),
                        key=lambda g: g["worst_yield_ratio"])
        if ranked:
            index = np.unique(np.linspace(0, len(ranked) - 1, n_per_variant).round().astype(int))
            for i, role in zip(index, ("lowest", "median", "highest") if len(index) == 3 else map(str, index)):
                picks[ranked[i]["id"]] = f"{variant}, {role} peak stress"
    return picks


######################
# 3. TABLES
######################
def slurm_cost(path):
    """CPU-hours per job name from `sacct -X -P --format=JobID,JobName,State,Elapsed,AllocCPUS,CPUTimeRAW`."""
    if not path.exists():
        return {}
    cost = {}
    for row in csv.DictReader(open(path), delimiter="|"):
        if not row.get("CPUTimeRAW", "").isdigit():
            continue
        entry = cost.setdefault(row["JobName"], {"jobs": 0, "cpu_hours": 0.0, "states": Counter()})
        entry["jobs"] += 1
        entry["cpu_hours"] += int(row["CPUTimeRAW"]) / 3600
        entry["states"][row["State"].split()[0]] += 1
    return {name: {**e, "states": dict(e["states"])} for name, e in cost.items()}


def analyze(args):
    dataset, out = args.dataset, args.out or args.dataset / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    manifest = list(csv.DictReader(open(dataset / "manifest.csv")))
    generator = json.loads((dataset / "summary.json").read_text()) if (dataset / "summary.json").exists() else {}
    verification = json.loads((dataset / "verification.json").read_text()) \
        if (dataset / "verification.json").exists() else {}
    meshed = set(meshed_designs(dataset))
    samples = {p.stem: p for p in sample_files(dataset)}
    problems = []

    # integrity of the design list
    counts = Counter(r["id"] for r in manifest)
    problems += [f"{design}: listed {k} times in manifest.csv" for design, k in counts.items() if k > 1]
    problems += [f"{design}: sample file but no manifest row" for design in sorted(set(samples) - set(counts))]
    leftovers = sorted(p.name for p in (dataset / "samples").glob("*.tmp.npz"))
    problems += [f"{name}: unfinished sample file (a task was stopped while writing)" for name in leftovers]

    geometries, cases, example = [], [], None
    for k, r in enumerate(manifest):
        design = r["id"]
        g = {"id": design, "variant": r["variant"], "status": r["status"], "reason": r.get("reason", ""),
             **{name: num(r.get(name)) for name in PARAMETERS},
             "L_d": num(r.get("L_d")), "h": num(r.get("h")) if r["variant"] == "raised" else math.nan,
             **{f"rho_{pin}": num(r.get(f"rho_{pin}")) for pin in PINS},  # raised boss radii (mm), for the gallery
             "volume_mm3": num(r.get("volume_cad")), "mass_g": math.nan,
             "cad_built": r["status"] == "ok" or (r["status"] == "failed" and r.get("cad_seconds", "") != ""),
             "meshed": design in meshed, "solved": design in samples,
             "verified": "" if design not in verification else bool(verification[design]["passed"]),
             "n_tets": num(r.get("n_tets")), "min_sicn": num(r.get("min_sicn")), "mean_sicn": num(r.get("mean_sicn")),
             "min_sj": num(r.get("min_sj")), "h_bulk_mm": num(r.get("h_bulk")),
             "cad_seconds": num(r.get("cad_seconds")), "mesh_seconds": num(r.get("mesh_seconds")),
             "sample_file": f"samples/{design}.npz" if design in samples else ""}
        if design in samples:
            try:
                stats, rows, meta = characterize(samples[design])
            except Exception as err:  # unreadable file
                stats, rows, meta = {"file_problems": f"cannot read the file: {err}"}, [], None
            g |= stats
            if meta and example is None and not stats["file_problems"]:
                example = (design, samples[design])
            failed = [f"case {c['case']}: {c['checks_failed']}" for c in rows if c["checks_failed"]]
            g["checks_failed"] = "; ".join(failed)
            g["valid"] = not stats["file_problems"] and not failed and len(rows) == N_CASES and g["verified"] is not False
            g["worst_yield_ratio"] = max((c["yield_ratio"] for c in rows), default=math.nan)
            g["best_yield_ratio"] = min((c["yield_ratio"] for c in rows), default=math.nan)
            g["min_safety_factor"] = 1 / g["worst_yield_ratio"] if rows else math.nan
            g["all_cases_below_yield"] = bool(rows) and all(c["below_yield"] for c in rows)
            for c in rows:
                c["valid"] = g["valid"] and not c["checks_failed"]
            cases += rows
            if stats["file_problems"]:
                problems.append(f"{design}: {stats['file_problems']}")
            problems += [f"{design} {f}" for f in failed]
            if g["verified"] is False:
                problems.append(f"{design}: failed verification (see verification.md)")
        else:
            g["valid"] = False
            if design in meshed:
                problems.append(f"{design}: meshed but no sample file (not solved yet, or its solve failed)")
        geometries.append(g)
        if (k + 1) % 100 == 0:
            print(f"  {k + 1} of {len(manifest)} designs read, {time.perf_counter() - start:.0f} s", flush=True)

    # mass of designs without a sample file, from the CAD volume and the density of the solved ones
    density = None
    if example:
        with np.load(example[1]) as z:
            density = json.loads(str(z["metadata"]))["material"]["density"]
    for g in geometries:
        if math.isnan(g["mass_g"]) and density and not math.isnan(g["volume_mm3"]):
            g["mass_g"] = g["volume_mm3"] * 1e-9 * density * 1e3

    write_csv(out / "geometry_statistics.csv", geometries)
    write_csv(out / "simulation_statistics.csv", cases)
    if (dataset / "outlines.npz").exists():
        shutil.copy(dataset / "outlines.npz", out / "outlines.npz")

    # surfaces of representative geometries
    picks = pick_surfaces(geometries)
    for design in picks:
        if not (out / "surfaces" / f"{design}.npz").exists():
            export_surface(samples[design], out / "surfaces")

    summary = summarize(dataset, out, manifest, generator, geometries, cases, problems, picks, example)
    print(f"wrote {out} in {time.perf_counter() - start:.0f} s: {len(geometries)} designs, {len(cases)} load cases, "
          f"{len(problems)} integrity problems")
    return summary


def summarize(dataset, out, manifest, generator, geometries, cases, problems, picks, example):
    variants = ("flat", "raised")
    md = ["# Bell crank dataset: characterization", "",
          f"Generated {time.strftime('%Y-%m-%d %H:%M')} by src/analyze_dataset.py from `{dataset}`. Per-design and "
          "per-load-case values are in geometry_statistics.csv and simulation_statistics.csv next to this file.", ""]
    summary = {"dataset": str(dataset), "created": time.strftime("%Y-%m-%d %H:%M:%S"), "check_limits": CHECK_LIMITS}

    # A. COUNTS AND SUCCESS RATES
    # each stage as a share of the one before; the last two are shares of the solved geometries
    stages = [("sampled (Latin hypercube)", lambda g: True, None),
              ("passed the design rules", lambda g: g["status"] != "rejected", 0),
              ("CAD built", lambda g: g["cad_built"], 1), ("meshed", lambda g: g["meshed"], 2),
              ("solved (sample file written)", lambda g: g["solved"], 3),
              ("valid (file and solver checks)", lambda g: g["valid"] is True, 4),
              ("verified from the saved file", lambda g: g["verified"] is True, 4)]
    funnel, totals, rows = {}, [], []
    for label, test, base in stages:
        n = {v: sum(1 for g in geometries if g["variant"] == v and test(g)) for v in variants}
        n["all"] = n["flat"] + n["raised"]
        funnel[label] = n
        totals.append(n["all"])
        rows.append([label, n["flat"], n["raised"], n["all"],
                     f"{n['all'] / totals[base]:.1%}" if base is not None and totals[base] else "-"])
    n_valid_cases = sum(1 for c in cases if c["valid"])
    md += ["## Overview", "", "Geometries at each stage; the last column is the share of the stage before (for "
           "the last two rows, of the solved geometries). A geometry has 4 load cases, so the geometry-load samples "
           "are 4 times the geometries. Valid: the file is complete and consistent, every load case passes the "
           "solver checks, and verification did not fail it (files it has not read yet count).", "",
           table(["stage", "flat", "raised", "all", "share"], rows), "",
           f"Geometry-load samples: {len(cases)} solved, {n_valid_cases} valid. Load cases per geometry: {N_CASES}. "
           f"Unverified sample files: {sum(1 for g in geometries if g['solved'] and g['verified'] == '')}.", ""]
    reasons = Counter(re.sub(r"\d+", "#", g["reason"]) for g in geometries if g["status"] in ("rejected", "failed"))
    if reasons:
        md += ["Why designs were rejected (design rules) or failed (CAD kernel or mesher):", "",
               table(["reason", "designs"], [[reason, k] for reason, k in reasons.most_common()]), ""]
    summary["funnel"] = funnel
    summary["geometry_load_samples"] = {"solved": len(cases), "valid": n_valid_cases}
    summary["rejection_reasons"] = dict(reasons)

    # size and cost
    sizes = {"sample files": folder_size(dataset / "samples", "*.npz"), "meshes (.msh)": folder_size(dataset / "msh"),
             "CAD (.step)": folder_size(dataset / "step"), "solver inputs (.json)": folder_size(dataset / "json")}
    sizes["all"] = sum(sizes.values())
    hours = {"CAD": np.nansum([g["cad_seconds"] for g in geometries]) / 3600,
             "meshing": np.nansum([g["mesh_seconds"] for g in geometries]) / 3600,
             "solver setup (matrix, multigrid)": np.nansum([g.get("setup_seconds", math.nan) for g in geometries]) / 3600,
             "solves": np.nansum([c["solve_seconds"] for c in cases]) / 3600}
    hours["all"] = sum(hours.values())
    slurm = slurm_cost(out / "slurm_jobs.txt")
    per_case = finite(c["solve_seconds"] for c in cases)
    per_geometry = finite(g.get("setup_seconds", math.nan) + g.get("solve_seconds_total", math.nan) for g in geometries)
    mesh_times = finite(g["mesh_seconds"] for g in geometries)
    md += ["## Size and computational cost", "",
           table(["files", "GB"], [[k, f"{v / 1e9:.2f}"] for k, v in sizes.items()]), "",
           "Compute time recorded by the code (one core). It leaves out process start-up, form compilation, reading "
           "and writing files and verification; the Slurm accounting below has the CPU time that was billed.", "",
           table(["step", "CPU-hours"], [[k, f"{v:.2f}"] for k, v in hours.items()]), "",
           table(["time", "median", "mean", "95th percentile", "max"],
                 [[label, *(fmt(v, 3) for v in (np.median(t), t.mean(), np.percentile(t, 95), t.max()))]
                  for label, t in (("solve per load case (s)", per_case),
                                   ("setup + 4 solves per geometry (s)", per_geometry),
                                   ("meshing per geometry (s)", mesh_times)) if t.size]), ""]
    if slurm:
        md += ["Slurm accounting (`sacct`, CPU time = elapsed time x allocated cores, every job of these names "
               "since the date in slurm_jobs.txt, including ones that were cancelled or ran out of time):", "",
               table(["job", "jobs", "CPU-hours", "states"], text=(3,), rows=
                     [[name, e["jobs"], f"{e['cpu_hours']:.1f}", ", ".join(f"{s} {k}" for s, k in e["states"].items())]
                      for name, e in slurm.items()] + [["all", sum(e["jobs"] for e in slurm.values()),
                                                         f"{sum(e['cpu_hours'] for e in slurm.values()):.1f}", ""]]),
               ""]
    summary["size_gb"] = {k: v / 1e9 for k, v in sizes.items()}
    summary["recorded_cpu_hours"] = hours
    summary["slurm"] = slurm
    summary["seconds_per_load_case"] = {"median": float(np.median(per_case)), "mean": float(per_case.mean()),
                                        "p95": float(np.percentile(per_case, 95))} if per_case.size else {}

    # B. GEOMETRIC DIVERSITY
    ranges = generator.get("ranges", {})
    nominal = ranges.get("common", {}) | ranges.get("raised", {})
    accepted = [g for g in geometries if g["status"] == "ok"]
    rows, params = [], {}
    for name, (label, unit) in list(PARAMETERS.items()) + list(DERIVED.items()):
        v = finite(g.get(name) for g in accepted)
        if not v.size:
            continue
        scale = 1e-3 if name == "volume_mm3" else 1.0
        label, unit = ("volume", "cm^3") if name == "volume_mm3" else (label, unit)
        entry = {"min": float(v.min()), "max": float(v.max()), "mean": float(v.mean()), "std": float(v.std(ddof=1)),
                 "n": int(v.size)}
        coverage = "-"
        if name in nominal:
            lo, hi = nominal[name]
            if name == "r_f":  # drawn from a range capped by the boss height, so its bins are not uniform
                coverage = "capped range"
            else:
                bins = np.histogram(v, bins=BINS, range=(lo, hi))[0]
                entry["bin_counts"] = bins.tolist()
                coverage = f"{bins.min()}-{bins.max()} (expect {v.size / BINS:.0f})"
            entry["range"] = [lo, hi]
        params[name] = entry
        rows.append([label, unit, f"{nominal[name][0]:g}-{nominal[name][1]:g}" if name in nominal else "derived",
                     v.size, *(fmt(entry[k] * scale, 4) for k in ("min", "max", "mean")), fmt(entry["std"] * scale, 3),
                     coverage])
    md += ["## Geometric diversity (accepted designs)", "",
           f"Accepted designs: {len(accepted)}. The flat and raised variants are separate Latin hypercube designs; "
           f"rejection removes designs, so the coverage column checks that the accepted ones still fill every part "
           f"of each range: the fewest and most accepted designs in each of {BINS} equal bins.", "",
           table(["parameter", "unit", "sampled range", "n", "min", "max", "mean", "std", f"per bin ({BINS} bins)"],
                 rows, text=(1,)), ""]
    summary["parameters"] = params

    # C. MESH AND SOLVER
    solved = [g for g in geometries if g["solved"] and not g.get("file_problems")]
    quantiles = ["min", "5th pct", "median", "95th pct", "max"]
    mesh_rows = [("tetrahedra (P2)", [g.get("n_cells") for g in solved], 0),
                 ("mesh nodes", [g.get("n_nodes") for g in solved], 0),
                 ("displacement dofs (size of K)", [g.get("num_dofs") for g in solved], 0),
                 ("boundary triangles", [g.get("n_boundary_facets") for g in solved], 0),
                 ("min element quality (SICN)", [g["min_sicn"] for g in solved], 3),
                 ("mean element quality (SICN)", [g["mean_sicn"] for g in solved], 3),
                 ("min scaled Jacobian", [g["min_sj"] for g in solved], 3),
                 ("shortest edge (mm)", [g.get("min_edge_mm") for g in solved], 3),
                 ("median edge (mm)", [g.get("median_edge_mm") for g in solved], 3),
                 ("bulk element size (mm)", [g["h_bulk_mm"] for g in solved], 3),
                 ("CG iterations", [c["iterations"] for c in cases], 0),
                 ("relative residual", [abs(c["relative_residual"]) for c in cases], 2),
                 ("force imbalance / F_p", [abs(c["imbalance_force"]) for c in cases], 2),
                 ("moment imbalance / (F_p L_p)", [abs(c["imbalance_moment"]) for c in cases], 2),
                 ("compliance vs 2 x strain energy", [abs(c["energy_balance"]) for c in cases], 2),
                 ("solve per load case (s)", [c["solve_seconds"] for c in cases], 3),
                 ("solver setup per geometry (s)", [g.get("setup_seconds") for g in solved], 3),
                 ("peak memory per geometry (GB)", [g.get("peak_rss_gb") for g in solved], 3),
                 ("sample file (MB)", [g.get("sample_mb") for g in solved], 3)]
    rows, mesh = [], {}
    for label, values, digits in mesh_rows:
        q = percentiles(values)
        mesh[label] = dict(zip(quantiles, q))
        rows.append([label, *(fmt(int(round(v)) if digits == 0 and not math.isnan(v) else v, digits or 4)
                              for v in q)])
    md += ["## Mesh and solver", "",
           f"Over {len(solved)} solved geometries (mesh rows) and {len(cases)} load cases (solver rows). SICN is "
           "gmsh's signed inverse condition number (1 for a regular tetrahedron); the shortest edge is between cell "
           "vertices. A load case is flagged when a check exceeds: "
           + ", ".join(f"{k} {v:g}" for k, v in CHECK_LIMITS.items()) + ".", "",
           table(["quantity", *quantiles], rows), ""]
    for v in variants:
        dofs = percentiles([g.get("num_dofs") for g in solved if g["variant"] == v], (0, 50, 100))
        if not math.isnan(dofs[1]):
            md.append(f"- {v}: {fmt(int(dofs[0]))} to {fmt(int(dofs[2]))} dofs, median {fmt(int(dofs[1]))}")
    md.append("")
    summary["mesh_and_solver"] = mesh

    # D. PHYSICAL OUTPUTS
    outputs = [("pushrod force", "kN", "F_pushrod_kN"), ("damper force", "kN", "F_damper_kN"),
               ("pivot reaction", "kN", "F_pivot_kN"), ("pushrod angle", "deg", "theta_p_deg"),
               ("damper angle", "deg", "theta_d_deg"),
               ("peak bearing pressure (largest pin)", "MPa",
                lambda c: max(c[f"p_bearing_{pin}_MPa"] for pin in PINS)),
               ("max displacement", "mm", "max_disp_mm"), ("pushrod pin travel", "mm", "pin_travel_pushrod_mm"),
               ("peak von Mises", "MPa", "max_vm_MPa"), ("peak von Mises, node average", "MPa", "max_vm_node_mean_MPa"),
               ("99th pct von Mises (by volume)", "MPa", "vm_p99_MPa"),
               ("median von Mises (by volume)", "MPa", "vm_median_MPa"),
               ("yield safety factor", "", "safety_factor"), ("volume above yield", "%", "yielded_volume_pct"),
               ("strain energy", "J", "strain_energy_J"), ("compliance", "J", "compliance_J")]
    valid_cases = [c for c in cases if c["valid"]]
    rows, physics = [], {}
    for label, unit, key in outputs:
        get = key if callable(key) else (lambda c, key=key: c[key])
        q = percentiles([get(c) for c in valid_cases])
        med = {v: percentiles([get(c) for c in valid_cases if c["variant"] == v], (50,))[0] for v in variants}
        physics[label] = {"unit": unit, **dict(zip(quantiles, q)), **{f"{v} median": m for v, m in med.items()}}
        rows.append([label, unit, *(fmt(v) for v in q), *(fmt(med[v]) for v in variants)])
    valid_geometries = [g for g in geometries if g["valid"] is True]
    for label, unit, key in (("mass", "g", "mass_g"), ("volume", "cm^3", "volume_mm3")):
        scale = 1e-3 if key == "volume_mm3" else 1.0
        q = percentiles([g.get(key) * scale for g in valid_geometries])
        med = {v: percentiles([g.get(key) * scale for g in valid_geometries if g["variant"] == v], (50,))[0]
               for v in variants}
        physics[label] = {"unit": unit, **dict(zip(quantiles, q)), **{f"{v} median": m for v, m in med.items()}}
        rows.append([label + " (per geometry)", unit, *(fmt(v) for v in q), *(fmt(med[v]) for v in variants)])
    md += ["## Physical outputs", "",
           f"Over the {len(valid_cases)} valid geometry-load samples ({len(valid_geometries)} geometries for mass "
           "and volume). The safety factor is yield strength / peak von Mises. The by-volume percentiles and the "
           "volume above yield use the stored corner values (good to about a cell).", "",
           table(["output", "unit", *quantiles, "flat median", "raised median"], rows, text=(1,)), ""]
    summary["physical_outputs"] = physics

    # yield
    rows, feasibility = [], {}
    for v in (*variants, "all"):
        sel_c = [c for c in valid_cases if v == "all" or c["variant"] == v]
        sel_g = [g for g in valid_geometries if v == "all" or g["variant"] == v]
        above = sum(1 for c in sel_c if not c["below_yield"])
        all_below = sum(1 for g in sel_g if g["all_cases_below_yield"])
        none_below = sum(1 for g in sel_g if g["best_yield_ratio"] >= 1)
        sf = percentiles([g["min_safety_factor"] for g in sel_g], (50,))[0]
        feasibility[v] = {"load_cases": len(sel_c), "above_yield": above, "geometries": len(sel_g),
                          "all_cases_below_yield": all_below, "all_cases_above_yield": none_below,
                          "median_min_safety_factor": sf}
        rows.append([v, len(sel_c), share(above, len(sel_c)), len(sel_g), share(all_below, len(sel_g)),
                     share(none_below, len(sel_g)), fmt(sf, 3)])
    yield_strength = None
    if example:
        with np.load(example[1]) as z:
            material = json.loads(str(z["metadata"]))["material"]
        yield_strength = material["yield_strength"] / 1e6
    md += ["## Yield", "",
           f"Yield strength {fmt(yield_strength)} MPa. A load case is above yield when its peak von Mises exceeds "
           "it; *all cases below* counts geometries that stay elastic under all 4 of their load cases.", "",
           table(["variant", "load cases", "above yield", "geometries", "all cases below", "all cases above",
                  "median worst-case safety factor"], rows), ""]
    peaks = Counter((c["variant"], c["peak_at"]) for c in valid_cases)
    md += ["Where the peak von Mises sits (surface groups of the cells next to it):", "",
           table(["surface", *variants], [[where, *(peaks[(v, where)] for v in variants)]
                                          for where in sorted({w for _, w in peaks})]), ""]
    summary["yield"] = feasibility
    summary["peak_location"] = {f"{v} {w}": k for (v, w), k in peaks.items()}

    # E. CONTENTS OF ONE SAMPLE
    if example:
        design, path = example
        with np.load(path) as z:
            arrays = {key: (z[key].shape, str(z[key].dtype)) for key in z.files}
        rows = [[key, shape, str(arrays[key][0]) if key != "metadata" else "-",
                 arrays[key][1] if key != "metadata" else "str", meaning]
                for key, (shape, meaning) in CONTENTS.items() if key in arrays]
        md += ["## Contents of one sample file", "",
               f"One compressed .npz per geometry with all {N_CASES} load cases (example: {design}, "
               f"{path.stat().st_size / 1e6:.0f} MB). The displacement is the primary field: strain, stress and "
               "energy follow from it exactly (generate_dataset.py verify recomputes them from the file alone).", "",
               table(["array", "shape", f"shape in {design}", "dtype", "content"], rows, text=(1, 2, 3, 4)), ""]

    # F. MESH CONVERGENCE DESIGNS AGAINST THE DATASET
    pilot = PILOT / "manifest.csv"
    if pilot.exists():
        pilot_rows = {r["id"]: r for r in csv.DictReader(open(pilot))}
        reps = [pilot_rows[d] for d in REPRESENTATIVE_DESIGNS if d in pilot_rows]
        rows = []
        for name, (label, unit) in PARAMETERS.items():
            rv = finite(r.get(name) for r in reps)
            dv = np.array([g[name] for g in accepted], float)
            has = np.isfinite(dv)
            if not rv.size or not has.any():
                continue
            inside = (dv >= rv.min() - 1e-9) & (dv <= rv.max() + 1e-9)
            rows.append([label, unit, f"{rv.min():.4g}-{rv.max():.4g}", f"{dv[has].min():.4g}-{dv[has].max():.4g}",
                         f"{inside[has].mean():.0%}"])
        md += ["## Mesh convergence designs against the dataset", "",
               f"The {len(reps)} designs of the mesh convergence study ({pilot.parent.name}, same parameter ranges) "
               "were chosen by farthest-point sampling to reach the corners of the parameter space. The range they "
               "span in each parameter, and the share of the accepted dataset designs inside it:", "",
               table(["parameter", "unit", "convergence designs", "dataset", "dataset inside"], rows, text=(1,)), "",
               "The convergence designs are not the same designs as the dataset's (the dataset was sampled with "
               "the same ranges but more designs), so the comparison is of ranges, not of designs.", ""]
        summary["convergence_coverage"] = {r[0]: r[4] for r in rows}

    # G. INTEGRITY
    md += ["## Integrity checks", "",
           "Duplicate ids, sample files without a design, unfinished files, meshed designs without a sample file, "
           "array shapes and indices, non-finite values, the number of load cases, the solver checks and the "
           "verification of each file.", ""]
    md += [f"- {p}" for p in problems[:200]] or ["- none"]
    if len(problems) > 200:
        md.append(f"- ... and {len(problems) - 200} more (dataset_summary.json has all)")
    md.append("")
    summary["problems"] = problems

    md += ["## Representative geometries for the field figures", "",
           table(["design", "why"], [[d, why] for d, why in picks.items()], text=(1,)) if picks else "none yet", ""]
    summary["surfaces"] = picks

    (out / "dataset_summary.md").write_text("\n".join(md) + "\n")
    (out / "dataset_summary.json").write_text(json.dumps(summary, indent=2, default=float))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", nargs="?", default="tables", choices=["tables", "surfaces"])
    parser.add_argument("designs", nargs="*", help="surfaces: design ids to export")
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--out", type=Path, help="output folder (default <dataset>/analysis)")
    args = parser.parse_args()
    if args.command == "surfaces":
        out = (args.out or args.dataset / "analysis") / "surfaces"
        for design in args.designs:
            print(f"wrote {export_surface(args.dataset / 'samples' / f'{design}.npz', out)}")
    else:
        analyze(args)
        print((args.out or args.dataset / "analysis") / "dataset_summary.md")


if __name__ == "__main__":
    main()
