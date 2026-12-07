"""Mesh convergence study: how much does the bell crank solution change as the mesh gets finer?

The dataset is for training neural operators that predict the whole solution field, so the study measures the error
of the fields, not only of a few scalars. For every design, load case and mesh level it reports:

    displacement     relative L2 error of the displacement field     ||u_h - u|| / ||u||
    stress           relative L2 error of the full stress tensor     ||sigma_h - sigma|| / ||sigma||  (Frobenius)
    energy norm      relative energy-norm error                       ||u_h - u||_E / ||u||_E,  ||v||_E^2 = a(v, v)
    strain energy    relative error of the strain energy W = a(u, u) / 2
    max von Mises    relative error of the peak von Mises stress

TARGETS at the dataset mesh (res 2, bellcrank_generator.DATASET_RES), in TARGETS: under 1% for the displacement
and the strain energy; under 2% for the stress tensor and the energy norm, which converge one order slower (about
1.5% at res 2; 1% would take about twice the dofs); under 2% for the peak von Mises where it converges
monotonically. A pointwise maximum can jump between nodes on meshes that are not refinements of each other, so it
is noisier than the integrated quantities.

HOW
  1. Designs: REPRESENTATIVE_DESIGNS, 10 flat and 10 raised from the dataset's design family, chosen to spread over
     the parameter space (the `pick` command shows how they were chosen).
  2. Each design is re-meshed from its sampled parameters at the resolution factors in LEVELS (0.71 to 2.83).
     Every element size is divided by res, so res 2 is the dataset mesh, one level from each end; each level has about 2 to 2.8 times the
     dofs of the one before (less than 2.8 because the smallest elements, at the bores and fillets, refine less). The same load cases are solved on every level with solve_elasticity.solve().
  3. Field errors. Every level's displacement and stress are evaluated at the quadrature points of the finest
     mesh (exactly, from its P2 solution in the cell that holds each point), and the relative L2 and energy-norm
     differences are integrated there for every pair of levels. No level is exact, so each level's error e_i is
     fitted to all the pairs at once:
         d_ab^2 = e_a^2 + e_b^2 - 2 rho e_a e_b,    e_i = C h_i^p,    h_i = (1 / dofs_i)^(1/3)
     The correlation rho is fitted too: rho = 1 when the errors of all levels point the same way (then a pair
     differs by |e_a - e_b|; the displacement behaves like this), rho = 0 when they are unrelated (then the
     differences add like sides of a right triangle; the stress is close to this, since the meshes are not
     refinements of each other). With 4 levels there are 6 pairs for the 3 unknowns C, p and rho, and the report
     shows how well the fit reproduces them.
     The energy norm has a second, independent estimate: for this pure traction problem
     ||u - u_h||_E^2 / ||u||_E^2 = (W - W_h) / W, with W the extrapolated strain energy (step 4). The larger of
     the two is reported, and their agreement checks the fit. One consequence: the energy-norm error is the square
     root of the strain energy error, so a 0.1% strain energy error means about a 3% energy-norm error.
  4. Scalars (strain energy, max von Mises): Richardson extrapolation of the three finest levels, with the grid
     convergence index (GCI) as the error band of the finest level. Method: Celik et al. 2008, "Procedure for
     estimation and reporting of uncertainty due to discretization in CFD applications", J. Fluids Eng. 130(7).

SAFETY ON A 16 GB LAPTOP
  Levels run one at a time, each in its own process, under a watchdog that kills a process above --max-rss-gb
  (6 GB). Before a finer level starts, its peak memory is predicted from the finished levels, and it is skipped if
  the prediction is above that limit. The field comparison runs in its own process too. Each level keeps its mesh
  and displacement on disk only until the comparison is done. Nothing starts with less than MIN_FREE_GB of free
  disk space. Finished work is saved, so a rerun only computes what is missing.

RUN (with pixi, from the project folder)
    pixi run python src/mesh_convergence.py                                     # the 20 designs, then the report
    pixi run python src/mesh_convergence.py run raised_000 --res 0.7071 1 1.4142 2    # chosen design and levels
    pixi run python src/mesh_convergence.py report                              # rebuild the tables only
    pixi run python src/mesh_convergence.py pick                                # how the 20 designs were chosen
    pixi run python src/mesh_convergence.py run flat_020 --max-rss-gb 24    # on a cluster: one design per job
  On the laptop the 6 GB watchdog skips res 2.83 of the larger designs; slurm/ has the MSI job scripts.

OUTPUTS (in --out, default data/bellcrank_convergence)
    <id>/res_<res>.json      one mesh level: mesh statistics, timings, peak memory, scalar outputs per load case
    <id>/fields.json         the field differences between every pair of levels, per load case
    <id>/res_<res>.msh, .npz mesh and displacement of a level, deleted once fields.json exists (--keep-fields keeps)
    convergence_table.md     the tables: every design at the dataset res against the targets, the spread over the designs, and
                             per design the mesh levels and the error of every quantity on every level (worst case)
    convergence.csv          one row per design, load case, quantity and level
    summary.json             the same per design, with the worst load case
"""
import argparse
import csv
import json
import math
import shutil
import statistics
import subprocess
import sys
import time
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent.parent
DATASET = ROOT / "data" / "bellcrank_lhs"
OUT = ROOT / "data" / "bellcrank_convergence"

# 10 flat and 10 raised designs of the pilot family (seed 5280/5281, 50 + 50 designs), chosen by pick_designs():
# per variant the design nearest the centre of the parameter ranges first, then farthest-point sampling, so they
# cover the corners of the parameter space where meshing is hardest. The study of 2026-12-05 used three designs
# (archived under data/archive/2026-12-05_bellcrank_convergence_3designs).
REPRESENTATIVE_DESIGNS = ["flat_020", "flat_038", "flat_026", "flat_025", "flat_028", "flat_030", "flat_023",
                          "flat_042", "flat_041", "flat_015",
                          "raised_017", "raised_034", "raised_004", "raised_011", "raised_037", "raised_010",
                          "raised_046", "raised_008", "raised_045", "raised_036"]
N_PER_VARIANT = 10
# resolution factors: each level is sqrt(2) finer than the last, so about 2.8 times the dofs; they bracket the
# dataset mesh (res 2) by two levels below and one above
LEVELS = [2 ** (k / 2) for k in range(-1, 4)]
N_CASES = 4          # load cases per design, the same ones solve_elasticity.py samples by default
MAX_RSS_GB = 6.0     # watchdog limit per process
MIN_FREE_GB = 1.0    # no level starts with less free disk space than this
QUADRATURE_DEGREE = 4   # Xiao-Gimbutas rule (11 interior points per cell) on the finest mesh for the field norms
CHUNK_CELLS = 10000     # finest-mesh cells per batch in the field comparison (bounds the memory)

# GCI settings (Roache): safety factor 1.25 when three meshes converge monotonically; otherwise the finest mesh is
# the reference, with safety factor 3 and the stress order of P2 elements, which is the slowest formal rate of the
# outputs. The observed order is capped at 4, the energy rate of P2, so noise cannot shrink the band.
SAFETY, SAFETY_IRREGULAR, P_IRREGULAR, P_MAX = 1.25, 3.0, 2.0, 4.0
# error targets at the dataset res; the peak von Mises only where it converges monotonically
TARGETS = {"disp_l2": 0.01, "stress_l2": 0.02, "energy_norm": 0.02, "strain_energy": 0.01, "max_vm": 0.02}

# field quantities: name: (label, formal convergence order of P2 elements)
FIELDS = {"disp_l2": ("displacement, rel. L2", 3.0), "stress_l2": ("stress tensor, rel. L2", 2.0),
          "energy_norm": ("energy norm, rel.", 2.0)}
SCALARS = {"strain_energy": "strain energy", "max_vm": "max von Mises"}


def label(name):
    return FIELDS[name][0] if name in FIELDS else SCALARS[name]


def level_stem(out, design, res):
    return out / design / f"res_{res:.3f}"


def level_path(out, design, res):
    return out / design / f"res_{res:.3f}.json"


######################
# 0. CHOOSING THE DESIGNS
######################
def pick_designs(dataset, n_per_variant=N_PER_VARIANT):
    """Representative designs of each variant from the generator's manifest: the valid design nearest the centre of
    the parameter ranges first, then repeatedly the design farthest from every design picked so far (farthest-point
    sampling), with each sampled parameter scaled to its range. Returns [(id, scaled distance to the nearest earlier
    pick, row of the manifest)]."""
    import bellcrank_generator as gen

    rows = [r for r in csv.DictReader(open(dataset / "manifest.csv")) if r["status"] == "ok"]
    picked = []
    for variant in ("flat", "raised"):
        space = gen.COMMON | (gen.RAISED if variant == "raised" else {})
        lo, hi = np.array(list(space.values())).T
        candidates = [r for r in rows if r["variant"] == variant]
        u = (np.array([[float(r[name]) for name in space] for r in candidates]) - lo) / (hi - lo)
        order = [int(np.argmin(np.linalg.norm(u - 0.5, axis=1)))]
        gaps = [math.nan]
        distance = np.linalg.norm(u - u[order[0]], axis=1)
        while len(order) < min(n_per_variant, len(candidates)):
            k = int(np.argmax(distance))
            order.append(k)
            gaps.append(float(distance[k]))
            distance = np.minimum(distance, np.linalg.norm(u - u[k], axis=1))
        picked += [(candidates[k]["id"], gap, candidates[k]) for k, gap in zip(order, gaps)]
    return picked


######################
# 1. ONE LEVEL (runs in its own process)
######################
def peak_groups(max_vm, near):
    """Surface groups whose nearby peak von Mises is the global peak; "-" when the peak lies in a cell with no face
    on a tagged surface (solve() counts only cells that share a face with the group)."""
    return "+".join(name for name, value in near.items() if value >= max_vm * (1 - 1e-12)) or "-"


def run_level(design, res, n_cases, dataset, out):
    import resource

    import gmsh

    import bellcrank_generator as gen
    from solve_elasticity import load_design, sample_load_cases, solve

    _, side = load_design(design, dataset)
    stem = level_stem(out, design, res)
    stem.parent.mkdir(parents=True, exist_ok=True)
    mesh_file = Path(f"{stem}.msh")

    # re-mesh from the sampled parameters, the way the generator does, at this resolution
    s = {"id": side["id"], "variant": side["variant"], **side["sampled"]}
    g = gen.derive(s)
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setNumber("Mesh.ScalingFactor", 1e-3)  # CAD in mm, mesh in m
        gmsh.option.setNumber("Mesh.Binary", 1)            # about half the size of a text .msh
        gmsh.model.add(design)
        crank = gen.build_cad(g)
        groups = gen.tag_surfaces(g, crank)
        mesh_stats = gen.mesh_design(g, groups, res)
        gmsh.write(str(mesh_file))
    finally:
        gmsh.finalize()

    cases = sample_load_cases(n_cases, zlib.crc32(design.encode()))
    result = solve(mesh_file, side, cases)

    # the displacement of every load case and the coordinates of its dofs, for the field comparison
    V = result["cases"][0]["displacement"].function_space
    np.savez(f"{stem}.npz", displacement=np.array([c["displacement"].x.array for c in result["cases"]]),
             dof_coordinates=V.tabulate_dof_coordinates())

    # ru_maxrss is in bytes on macOS and in kilobytes on Linux
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
    record = {"design": design, "variant": side["variant"], "res": res, "n_cases": n_cases, "mesh": mesh_stats,
              "num_dofs": result["num_dofs"], "setup_seconds": result["setup_seconds"], "peak_rss_gb": peak / 1e9,
              "cases": []}
    for c in result["cases"]:
        record["cases"].append({key: c[key] for key in ("F_p", "theta_p", "theta_d", "F_d", "iterations", "ksp_reason",
                                                        "relative_residual", "imbalance_force", "imbalance_moment",
                                                        "solve_seconds", "max_vm_at")}
                               | {"peak_near": peak_groups(c["max_vm"], c["max_vm_near"]),
                                  "values": {"strain_energy": c["strain_energy"], "max_vm": c["max_vm"]}})
    path = level_path(out, design, res)
    path.with_suffix(".tmp").write_text(json.dumps(record, indent=2))
    path.with_suffix(".tmp").rename(path)  # a level file only exists once it is complete

    solve_s = statistics.mean(c["solve_seconds"] for c in record["cases"])
    print(f"{design} res {res:.3f}: {mesh_stats['n_tets']} tets, {record['num_dofs']} dofs, min SICN "
          f"{mesh_stats['min_sicn']:.3f}, mesh {mesh_stats['mesh_seconds']} s, setup {record['setup_seconds']:.1f} s, "
          f"{solve_s:.1f} s per case, {max(c['iterations'] for c in record['cases'])} CG its, "
          f"peak {record['peak_rss_gb']:.2f} GB", flush=True)


######################
# 2. FIELD COMPARISON (runs in its own process)
######################
def read_level(out, design, record):
    """Mesh and displacement Functions (one per load case) of a saved level."""
    from dolfinx import fem
    from dolfinx.io import gmsh as gmshio
    from mpi4py import MPI

    stem = level_stem(out, design, record["res"])
    msh = gmshio.read_from_msh(Path(f"{stem}.msh"), MPI.COMM_WORLD, rank=0, gdim=3).mesh
    V = fem.functionspace(msh, ("Lagrange", 2, (3,)))
    with np.load(f"{stem}.npz") as z:
        U, X = z["displacement"], z["dof_coordinates"]
    # the saved arrays are in the dof order of the solve; reading the same file again gives the same order
    if X.shape != V.tabulate_dof_coordinates().shape or not np.allclose(X, V.tabulate_dof_coordinates(), atol=1e-12):
        raise RuntimeError(f"{stem}: the dof layout differs from the saved one")
    functions = []
    for row in U:
        u = fem.Function(V)
        u.x.array[:] = row
        functions.append(u)
    return msh, functions


def p2_tetrahedron():
    """basix P2 Lagrange tetrahedron. Its nodes (vertices, then edge midpoints) are in the local order of both the
    curved geometry and the displacement space, and all P2 variants place them at the same points."""
    import basix

    return basix.create_element(basix.ElementFamily.P, basix.CellType.tetrahedron, 2, basix.LagrangeVariant.gll_warped)


def prepare_level(msh, functions):
    """What evaluating a level's solution at arbitrary points needs: per cell, its 10 geometry nodes and the 10 nodal
    displacements of every load case, plus a search tree."""
    from dolfinx import geometry

    dofs = functions[0].function_space.dofmap.list
    return {"mesh": msh, "nodes": msh.geometry.x[msh.geometry.dofmaps[0]],
            "values": [u.x.array.reshape(-1, 3)[dofs] for u in functions], "tree": geometry.bb_tree(msh, 3),
            "outside": 0}


NEWTON_STEPS = 8
NEWTON_TOLERANCE = 1e-12   # m: largest mismatch x(xi) - point allowed after the Newton steps


def pull_back(element, nodes, points):
    """Reference coordinates of points in curved P2 cells with the given geometry nodes (m, 10, 3), by Newton's
    method from the cell centre."""
    xi = np.full((len(points), 3), 0.25)
    for _ in range(NEWTON_STEPS):
        tab = element.tabulate(1, xi)[..., 0]                    # (4, m, 10): values, then d/dxi_k
        x = np.einsum("mi,mij->mj", tab[0], nodes)
        jacobian = np.einsum("kmi,mij->mjk", tab[1:], nodes)    # dx_j / dxi_k
        xi = xi + np.linalg.solve(jacobian, (points - x)[..., None])[..., 0]
    return xi


def evaluate(level, element, points):
    """Displacement and stress of every load case of a level at the points, exactly from its P2 solution. The cell
    holding each point is found among the candidates of dolfinx's collision search (which, on curved cells, returns
    neighbours too) as the one whose reference coordinates lie inside the reference tetrahedron. A point outside
    every cell (on curved surfaces, where two meshes' boundaries differ slightly) takes the cell it is least far
    outside, and the solution is extended a little past that cell; those points are counted."""
    import solve_elasticity as se
    from dolfinx import geometry

    msh = level["mesh"]
    candidates = geometry.compute_colliding_cells(msh, geometry.compute_collisions_points(level["tree"], points),
                                                  points)
    counts = np.diff(candidates.offsets)
    pair_point = np.repeat(np.arange(len(points)), counts)
    pair_cell = candidates.array.astype(np.int64)
    if np.any(counts == 0):  # outside every cell's hull: the nearest cell is the only candidate
        if level.get("midpoints") is None:
            n = msh.topology.index_map(3).size_local
            level["midpoints"] = geometry.create_midpoint_tree(msh, 3, np.arange(n, dtype=np.int32))
        missing = np.flatnonzero(counts == 0)
        nearest = geometry.compute_closest_entity(level["tree"], level["midpoints"], msh, points[missing])
        pair_point = np.concatenate([pair_point, missing])
        pair_cell = np.concatenate([pair_cell, nearest.astype(np.int64)])
    xi = pull_back(element, level["nodes"][pair_cell], points[pair_point])
    outside = np.max(np.column_stack([-xi, xi.sum(axis=1) - 1, np.zeros(len(xi))]), axis=1)
    order = np.lexsort((outside, pair_point))
    first = order[np.r_[True, pair_point[order][1:] != pair_point[order][:-1]]]   # least-outside cell per point
    cell = pair_cell[first]
    level["outside"] += int(np.sum(outside[first] > 1e-8))

    # P2 basis and its physical gradient at each point, in its cell
    tab = element.tabulate(1, xi[first])[..., 0]
    mismatch = np.max(np.linalg.norm(np.einsum("mi,mij->mj", tab[0], level["nodes"][cell]) - points, axis=1))
    if mismatch > NEWTON_TOLERANCE:
        raise RuntimeError(f"Newton's method left a point {mismatch:.1e} m from its target")
    inverse = np.linalg.inv(np.einsum("kmi,mij->mjk", tab[1:], level["nodes"][cell]))   # dxi_k / dx_j
    grad_basis = np.einsum("kmi,mkj->mij", tab[1:], inverse)     # d(phi_i)/dx_j
    results = []
    for values in level["values"]:
        U = values[cell]                                           # (N, 10, 3)
        u = np.einsum("mi,mia->ma", tab[0], U)
        grad = np.einsum("mia,mib->mab", U, grad_basis)            # du_a / dx_b
        strain = 0.5 * (grad + grad.transpose(0, 2, 1))
        trace = np.trace(strain, axis1=1, axis2=2)
        stress = 2 * se.mu * strain + se.lam * trace[:, None, None] * np.eye(3)
        results.append((u, stress))
    return results


def compare_fields(design, out):
    """Differences in displacement, stress and energy norm between every pair of levels, integrated on the finest
    mesh, per load case and relative to the finest solution's norms. Writes <design>/fields.json."""
    import basix
    import ufl
    from dolfinx import fem

    import solve_elasticity as se

    start = time.perf_counter()
    records = load_levels(out, design)
    fine_mesh, fine_u = read_level(out, design, records[-1])
    n_cases = len(fine_u)

    # quadrature points and weights on the finest mesh, and the finest solution there
    # Xiao-Gimbutas: all points strictly inside the cells (basix's default rule of degree 4 puts points on the edges,
    # where the stress of neighbouring cells differs)
    X, W = basix.make_quadrature(basix.CellType.tetrahedron, QUADRATURE_DEGREE, rule=basix.QuadratureType.xiao_gimbutas)
    nq = len(W)
    x_expr = fem.Expression(ufl.SpatialCoordinate(fine_mesh), X)
    detj_expr = fem.Expression(abs(ufl.JacobianDeterminant(fine_mesh)), X)
    u_expr = [fem.Expression(u, X) for u in fine_u]
    s_expr = [fem.Expression(se.sigma(u), X) for u in fine_u]

    # the coarser levels, evaluated exactly from their P2 solutions (see evaluate)
    element = p2_tetrahedron()
    coarse = [prepare_level(*read_level(out, design, record)) | {"record": record} for record in records[:-1]]

    def energy_density(t):
        """t : C^-1 : t for isotropic elasticity, for stress tensors t of shape (N, 3, 3)."""
        trace = np.trace(t, axis1=1, axis2=2)
        return ((1 + se.nu) * np.einsum("nij,nij->n", t, t) - se.nu * trace ** 2) / se.E

    n_levels = len(records)
    pairs = [(a, b) for a in range(n_levels) for b in range(a + 1, n_levels)]   # level indices, coarse to fine
    norm2 = {name: np.zeros(n_cases) for name in FIELDS}                   # of the finest solution
    diff2 = {name: np.zeros((len(pairs), n_cases)) for name in FIELDS}     # of each pair's difference
    n_cells = fine_mesh.topology.index_map(3).size_local
    for first in range(0, n_cells, CHUNK_CELLS):
        cells = np.arange(first, min(first + CHUNK_CELLS, n_cells), dtype=np.int32)
        points = np.ascontiguousarray(x_expr.eval(fine_mesh, cells).reshape(-1, 3))
        w = (detj_expr.eval(fine_mesh, cells).reshape(len(cells), nq) * W).ravel()
        uf = [e.eval(fine_mesh, cells).reshape(-1, 3) for e in u_expr]
        sf = [e.eval(fine_mesh, cells).reshape(-1, 3, 3) for e in s_expr]
        for k in range(n_cases):
            norm2["disp_l2"][k] += w @ np.einsum("ni,ni->n", uf[k], uf[k])
            norm2["stress_l2"][k] += w @ np.einsum("nij,nij->n", sf[k], sf[k])
            norm2["energy_norm"][k] += w @ energy_density(sf[k])
        # every level's displacement and stress at these points: the coarser ones evaluated, the finest exact
        values = [evaluate(level, element, points) for level in coarse] + [list(zip(uf, sf))]
        for i, (a, b) in enumerate(pairs):
            for k in range(n_cases):
                du = values[a][k][0] - values[b][k][0]
                ds = values[a][k][1] - values[b][k][1]
                diff2["disp_l2"][i, k] += w @ np.einsum("ni,ni->n", du, du)
                diff2["stress_l2"][i, k] += w @ np.einsum("nij,nij->n", ds, ds)
                diff2["energy_norm"][i, k] += w @ energy_density(ds)

    n_points = n_cells * nq
    result = {
        "design": design, "reference_res": records[-1]["res"], "reference_dofs": records[-1]["num_dofs"],
        "quadrature_degree": QUADRATURE_DEGREE, "quadrature_points": n_points,
        # check of the quadrature: strain energy from these points against the solver's assembled value
        "strain_energy_check": [float(0.5 * norm2["energy_norm"][k] / records[-1]["cases"][k]["values"]["strain_energy"]
                                      - 1) for k in range(n_cases)],
        "levels": [{"res": r["res"], "num_dofs": r["num_dofs"],
                    "points_outside": coarse[i]["outside"] / n_points if i < len(coarse) else 0.0}
                   for i, r in enumerate(records)],
        # relative difference ||f_a - f_b|| / ||f_finest|| of levels a and b (indices into levels, a coarser)
        "pairs": [{"a": a, "b": b,
                   "cases": [{name: float(math.sqrt(diff2[name][i, k] / norm2[name][k])) for name in FIELDS}
                             for k in range(n_cases)]} for i, (a, b) in enumerate(pairs)],
        "seconds": time.perf_counter() - start}
    path = out / design / "fields.json"
    path.with_suffix(".tmp").write_text(json.dumps(result, indent=2))
    path.with_suffix(".tmp").rename(path)
    last = [p for p in result["pairs"] if p["a"] == n_levels - 2 and p["b"] == n_levels - 1][0]
    print(f"{design} fields: {len(pairs)} pairs of {n_levels} levels, {n_points} points, {result['seconds']:.0f} s; "
          f"res {records[-2]['res']:.3f} differs from res {records[-1]['res']:.3f} by at most " + ", ".join(
              f"{max(c[name] for c in last['cases']):.3%} ({label(name)})" for name in FIELDS), flush=True)


######################
# 3. DRIVER: levels in sequence, each under a memory watchdog, then the field comparison
######################
def watched(cmd, max_rss_gb):
    """Run cmd, polling its resident memory and killing it above max_rss_gb. Returns (status, peak GB seen)."""
    proc = subprocess.Popen(cmd)
    peak = 0.0
    while proc.poll() is None:
        rss = subprocess.run(["ps", "-o", "rss=", "-p", str(proc.pid)], capture_output=True, text=True).stdout.strip()
        if rss:
            gb = int(rss) * 1024 / 1e9
            peak = max(peak, gb)
            if gb > max_rss_gb:
                proc.kill()
                proc.wait()
                return f"killed by the watchdog at {gb:.1f} GB", peak
        time.sleep(0.5)
    return ("ok" if proc.returncode == 0 else f"exit code {proc.returncode}"), peak


def predicted_peak(done, res):
    """Peak memory (GB) of a level at res, from the finished levels [(res, dofs, peak GB)]: the dofs grow like
    res cubed, and the peak is a fixed overhead plus a part proportional to the dofs (fitted to the last two
    levels; with one level, all of it is taken as proportional, which overestimates)."""
    r1, n1, m1 = done[-1]
    n = n1 * (res / r1) ** 3
    if len(done) == 1:
        return m1 * n / n1
    _, n0, m0 = done[-2]
    slope = max((m1 - m0) / (n1 - n0), m1 / n1 / 2)
    return m1 + slope * (n - n1)


def fields_current(fields, records):
    """True if fields.json holds the pair differences of exactly the saved levels."""
    return "pairs" in fields and [l["res"] for l in fields["levels"]] == [r["res"] for r in records]


def level_files(out, design):
    return sorted((out / design).glob("res_*.msh")) + sorted((out / design).glob("res_*.npz"))


def run(args):
    script = [sys.executable, __file__]
    common = ["--n-cases", str(args.n_cases), "--dataset", str(args.dataset), "--out", str(args.out)]
    for design in args.designs:
        done = []  # (res, dofs, peak memory) of the finished levels
        for res in sorted(args.res):
            path = level_path(args.out, design, res)
            if path.exists():
                record = json.loads(path.read_text())
                done.append((res, record["num_dofs"], record["peak_rss_gb"]))
                print(f"{design} res {res:.3f}: already done", flush=True)
                continue
            if done and predicted_peak(done, res) > args.max_rss_gb:
                print(f"{design} res {res:.3f} and finer: skipped, predicted peak {predicted_peak(done, res):.1f} GB "
                      f"is above {args.max_rss_gb} GB", flush=True)
                break
            free = shutil.disk_usage(args.out.parent).free / 1e9
            if free < MIN_FREE_GB:
                sys.exit(f"stopped before {design} res {res:.3f}: {free:.1f} GB free on disk, below {MIN_FREE_GB} GB")
            status, _ = watched(script + ["level", design, "--res", repr(res)] + common, args.max_rss_gb)
            if status != "ok":
                print(f"{design} res {res:.3f}: {status}; finer levels not attempted", flush=True)
                break
            record = json.loads(path.read_text())
            done.append((res, record["num_dofs"], record["peak_rss_gb"]))

        fields_path = args.out / design / "fields.json"
        if fields_path.exists() and fields_current(json.loads(fields_path.read_text()), load_levels(args.out, design)):
            print(f"{design} fields: already done", flush=True)
            continue
        saved = {path.name for path in level_files(args.out, design)}
        if any(f"res_{res:.3f}.{ext}" not in saved for res, _, _ in done for ext in ("msh", "npz")):
            print(f"{design} fields: the meshes and displacements of its levels are no longer saved; delete "
                  f"{args.out / design} and rerun it", flush=True)
        elif len(done) < 3:
            print(f"{design} fields: fewer than three levels, too few to fit the errors", flush=True)
        else:
            status, peak = watched(script + ["fields", design] + common, args.max_rss_gb)
            print(f"{design} fields: {status}, peak {peak:.2f} GB", flush=True)
        if (fields_path.exists() and fields_current(json.loads(fields_path.read_text()), load_levels(args.out, design))
                and not args.keep_fields):
            for path in level_files(args.out, design):
                path.unlink()
    report(args)


######################
# 4. ERROR ESTIMATES
######################
def richardson(phi, n):
    """Celik et al. 2008 on three meshes, finest first: values phi and dof counts n. Returns (observed order p,
    reference value, GCI of the finest mesh, status). The representative element size is (1 / n)^(1/3).
    status: "converging" (both changes have the same sign and shrink), "oscillating" (they change sign), "not
    shrinking" (same sign, but the finer change is the larger: not yet in the asymptotic range)."""
    h = (1.0 / np.asarray(n, dtype=float)) ** (1 / 3)
    r21, r32 = h[1] / h[0], h[2] / h[1]
    e21, e32 = phi[1] - phi[0], phi[2] - phi[1]
    if abs(e21) <= 1e-12 * abs(phi[0]):
        return math.nan, phi[0], 0.0, "converging"
    ratio = e32 / e21
    p = math.nan
    if ratio > 0:
        q = 0.0
        for _ in range(100):
            p = (math.log(ratio) + q) / math.log(r21)
            if p <= 0:
                break
            q = math.log((r21 ** p - 1) / (r32 ** p - 1))
    if ratio > 0 and p > 0:
        p_used = min(p, P_MAX)
        reference = phi[0] + (phi[0] - phi[1]) / (r21 ** p_used - 1)
        gci = SAFETY * abs(e21 / phi[0]) / (r21 ** p_used - 1)
        return p, reference, gci, "converging"
    gci = SAFETY_IRREGULAR * abs(e21 / phi[0]) / (r21 ** P_IRREGULAR - 1)
    return p, phi[0], gci, "oscillating" if ratio < 0 else "not shrinking"


def fit_pairs(h, pairs):
    """Fit each level's error e_i = C h_i^p to the differences d between pairs of levels (a, b), with
    d^2 = e_a^2 + e_b^2 - 2 rho e_a e_b: rho = 1 when the errors of all levels point the same way (then the
    difference is |e_a - e_b|), rho = 0 when they are unrelated. Least squares on log(model / d), with p in
    [0.3, 8] and rho in [-1, 1]. Returns (errors per level, p, rho, largest relative misfit of a pair)."""
    from scipy.optimize import least_squares

    a = np.array([pair[0] for pair in pairs])
    b = np.array([pair[1] for pair in pairs])
    d = np.array([pair[2] for pair in pairs])
    scaled = h / h[-1]

    def residual(x):
        C, p, rho = x
        e = C * scaled ** p
        return np.log(np.sqrt(np.maximum(e[a] ** 2 + e[b] ** 2 - 2 * rho * e[a] * e[b], 1e-300)) / d)

    fit = least_squares(residual, x0=[float(np.max(d)), 2.0, 0.0], bounds=([0.0, 0.3, -1.0], [np.inf, 8.0, 1.0]))
    C, p, rho = fit.x
    return (C * scaled ** p).tolist(), float(p), float(rho), float(np.max(np.abs(np.expm1(fit.fun))))


def field_estimates(fields, scalars, n_cases):
    """Per field quantity and load case: the estimated error of every level (see the module docstring, step 3),
    from the fit to all pairs of levels. The energy norm also gets the estimate from the strain energy, since for
    this pure traction problem ||u - u_h||_E^2 / ||u||_E^2 = (W - W_h) / W with W the extrapolated strain energy,
    and takes the larger of the two."""
    h = np.array([l["num_dofs"] for l in fields["levels"]], dtype=float) ** (-1 / 3)
    rows = {}
    for name in FIELDS:
        rows[name] = []
        for k in range(n_cases):
            pairs = [(p["a"], p["b"], p["cases"][k][name]) for p in fields["pairs"]]
            errors, p, rho, misfit = fit_pairs(h, pairs)
            entry = {"order": p, "rho": rho, "misfit": misfit, "from_pairs": errors, "errors": errors,
                     "finest_difference": [d for a, b, d in pairs if a == len(h) - 2 and b == len(h) - 1][0]}
            if name == "energy_norm":
                energy = scalars["strain_energy"][k]
                W = energy["reference"]
                from_energy = [math.sqrt(max(W - value, 0.0) / W) for value in energy["values"]]
                entry |= {"from_strain_energy": from_energy, "strain_energy_status": energy["status"],
                          "errors": np.maximum(errors, from_energy).tolist()}
            rows[name].append(entry)
    return rows


def load_levels(out, design):
    records = [json.loads(path.read_text()) for path in (out / design).glob("res_*.json")]
    return sorted(records, key=lambda r: r["res"])


def scalar_estimates(records):
    """Per scalar output and load case: values on every level, observed order, reference value, GCI, error per
    level (Richardson extrapolation of the three finest levels)."""
    n = [r["num_dofs"] for r in records]
    rows = {}
    for name in SCALARS:
        rows[name] = []
        for k in range(len(records[0]["cases"])):
            phi = [r["cases"][k]["values"][name] for r in records]
            p, reference, gci, status = richardson(phi[::-1][:3], n[::-1][:3])
            rows[name].append({"values": phi, "p": p, "reference": reference, "gci_finest": gci, "status": status,
                               "errors": [abs(v - reference) / abs(reference) for v in phi]})
    return rows


######################
# 5. REPORT
######################
def table(header, rows):
    """Markdown table with padded columns, readable as plain text too: first column left-aligned, the rest right."""
    cells = [[str(c) for c in row] for row in [header] + rows]
    widths = [max(len(row[j]) for row in cells) for j in range(len(header))]

    def line(row):
        return "| " + " | ".join(c.ljust(w) if j == 0 else c.rjust(w) for j, (c, w) in enumerate(zip(row, widths))) + " |"

    rule = "|" + "|".join("-" * (w + 2) if j == 0 else "-" * (w + 1) + ":" for j, w in enumerate(widths)) + "|"
    return "\n".join([line(cells[0]), rule] + [line(row) for row in cells[1:]])


def pct(value):
    return "-" if value is None or (isinstance(value, float) and math.isnan(value)) else f"{value:.2%}"


def report(args):
    """The convergence tables for every design with saved levels; printed, and written to convergence_table.md,
    convergence.csv and summary.json."""
    from bellcrank_generator import DATASET_RES

    sidecars = {}
    designs = args.designs or sorted(p.name for p in args.out.iterdir() if p.is_dir()) if args.out.exists() else []
    summary, csv_rows, overview, details = {}, [], [], []
    for design in designs:
        records = load_levels(args.out, design)
        if len(records) < 3:
            print(f"{design}: {len(records)} levels, fewer than three: left out of the report")
            continue
        side = json.loads((args.dataset / "json" / f"{design}.json").read_text())
        sidecars[design] = side
        n_cases = records[0]["n_cases"]
        levels = [f"res {r['res']:.2f}" for r in records]
        at_dataset = [k for k, r in enumerate(records) if abs(r["res"] - DATASET_RES) < 1e-3]
        k1 = at_dataset[0] if at_dataset else None
        fields_path = args.out / design / "fields.json"
        fields = json.loads(fields_path.read_text()) if fields_path.exists() else None
        if fields and not fields_current(fields, records):
            print(f"{design}: fields.json does not match the saved levels (older version, or levels added since): "
                  f"left out; delete the design's folder and rerun it")
            fields = None
        srows = scalar_estimates(records)
        frows = field_estimates(fields, srows, n_cases) if fields else {}
        summary[design] = {"variant": records[0]["variant"], "res": [r["res"] for r in records],
                           "num_dofs": [r["num_dofs"] for r in records], "fields": frows, "scalars": srows,
                           "checks": {"strain_energy_check": fields["strain_energy_check"] if fields else None,
                                      "points_outside": [l["points_outside"] for l in fields["levels"]] if fields
                                      else None}}

        # error at the dataset res, worst load case, per quantity
        worst = {name: max(e["errors"][k1] for e in rows) for name, rows in frows.items()} if k1 is not None else {}
        worst |= {name: max(e["errors"][k1] for e in rows) for name, rows in srows.items()} if k1 is not None else {}
        vm_converging = all(e["status"] == "converging" for e in srows["max_vm"])
        fields_ok = bool(frows) and all(worst[name] < TARGETS[name] for name in FIELDS)
        energy_ok = worst.get("strain_energy", 1) < TARGETS["strain_energy"]
        vm_ok = worst.get("max_vm", 1) < TARGETS["max_vm"]
        verdict = ("no field data" if not frows else "yes" if fields_ok and energy_ok and vm_ok else
                   "yes, peak not monotone" if fields_ok and energy_ok and not vm_converging else "NO")
        summary[design]["dataset_res"] = DATASET_RES
        summary[design]["dataset_worst"] = worst
        summary[design]["within_targets"] = verdict
        g = side["sampled"]
        overview.append([design, f"{g['web']:.2f}", f"{g['t']:.2f}", f"{g['r_c']:.2f}",
                         f"{g['r_f']:.2f}" if "r_f" in g else "-",
                         records[k1]["num_dofs"] if k1 is not None else "-",
                         *(pct(worst.get(name)) for name in list(FIELDS) + list(SCALARS)),
                         "converging" if vm_converging else "not monotone", verdict])

        # details of this design
        section = [f"### {design} ({records[0]['variant']}): {len(records)} levels, {n_cases} load cases", "",
                   table(["res", "tets", "dofs", "min SICN", "mesh s", "setup s", "s/case", "CG its", "residual",
                          "peak GB", "peak near"],
                         [[f"{r['res']:.3f}", r["mesh"]["n_tets"], r["num_dofs"], f"{r['mesh']['min_sicn']:.3f}",
                           f"{r['mesh']['mesh_seconds']:.1f}", f"{r['setup_seconds']:.1f}",
                           f"{statistics.mean(c['solve_seconds'] for c in r['cases']):.1f}",
                           f"{max(c['iterations'] for c in r['cases'])}"
                           f"{'*' if any(c.get('ksp_reason', 1) < 0 for c in r['cases']) else ''}",
                           f"{max(c['relative_residual'] for c in r['cases']):.1e}", f"{r['peak_rss_gb']:.2f}",
                           ", ".join(sorted({c['peak_near'] for c in r['cases']}))] for r in records])]
        if any(c.get("ksp_reason", 1) < 0 for r in records for c in r["cases"]):
            section += ["", "*: CG stopped with a round-off breakdown after its residual levelled off just above the "
                            "tolerance; accepted because the true relative residual (column *residual*) is below "
                            "solve_elasticity.BREAKDOWN_RESIDUAL."]
        error_rows = []
        for name, rows in frows.items():
            errors = np.max([e["errors"] for e in rows], axis=0)
            orders = [e["order"] for e in rows]
            error_rows.append([label(name), f"{min(orders):.2f}-{max(orders):.2f}", *(pct(e) for e in errors),
                               f"correlation {min(e['rho'] for e in rows):+.2f} to {max(e['rho'] for e in rows):+.2f}"
                               f", fit misfit {max(e['misfit'] for e in rows):.0%}, finest two levels differ by "
                               f"{max(e['finest_difference'] for e in rows):.2%}"])
            if name == "energy_norm":
                for key, text in (("from_pairs", "from the level pairs"), ("from_strain_energy", "from the strain energy")):
                    error_rows.append([f"  {text}", "", *(pct(e) for e in np.max([e[key] for e in rows], axis=0)),
                                       "" if key == "from_pairs" else
                                       f"strain energy {', '.join(sorted({e['strain_energy_status'] for e in rows}))}"])
            for k, e in enumerate(rows):
                for r, err in zip(records, e["errors"]):
                    csv_rows.append({"design": design, "variant": r["variant"], "case": k, "quantity": name,
                                     "res": r["res"], "num_dofs": r["num_dofs"], "value": "", "error": err,
                                     "order": e["order"], "status": f"correlation {e['rho']:+.2f}"})
        for name, rows in srows.items():
            errors = np.max([e["errors"] for e in rows], axis=0)
            orders = [e["p"] for e in rows if e["status"] == "converging" and not math.isnan(e["p"])]
            irregular = {s: sum(e["status"] == s for e in rows) for s in ("oscillating", "not shrinking")}
            note = ", ".join(f"{count} of {len(rows)} cases {s}" for s, count in irregular.items() if count)
            error_rows.append([label(name), f"{min(orders):.2f}-{max(orders):.2f}" if orders else "-",
                               *(pct(e) for e in errors),
                               f"GCI finest {max(e['gci_finest'] for e in rows):.2%}" + (f"; {note}" if note else "")])
            for k, e in enumerate(rows):
                for r, err, value in zip(records, e["errors"], e["values"]):
                    csv_rows.append({"design": design, "variant": r["variant"], "case": k, "quantity": name,
                                     "res": r["res"], "num_dofs": r["num_dofs"], "value": value, "error": err,
                                     "order": e["p"], "status": e["status"]})
        section += ["", "Estimated error of every level, worst load case:", "",
                    table(["quantity", "order", *levels, "note"], error_rows)]
        if fields:
            section += ["", f"Field checks: strain energy from the {fields['quadrature_points']} quadrature points of "
                            f"the finest mesh against the solver's, worst {max(map(abs, fields['strain_energy_check'])):.1e}"
                            f"; points of the finest mesh outside every coarse cell, worst "
                            f"{max(l['points_outside'] for l in fields['levels']):.1e} of all."]
        details += [""] + section
        print("\n".join(section) + "\n")

    if not summary:
        print("nothing to report")
        return
    quantities = list(FIELDS) + list(SCALARS)
    spread = []
    for name in quantities:
        values = [(summary[d]["dataset_worst"][name], d) for d in summary if name in summary[d]["dataset_worst"]]
        if not values:
            continue
        target = TARGETS[name]
        within = sum(v < target for v, _ in values)
        worst_value, worst_design = max(values)
        spread.append([label(name), f"{target:.0%}", pct(statistics.median(v for v, _ in values)), pct(worst_value),
                       worst_design, f"{within} of {len(values)}"])
    md = ["# Bell crank mesh convergence", "",
          f"Generated {time.strftime('%Y-%m-%d %H:%M')} from `{args.out}` by src/mesh_convergence.py, whose docstring "
          "describes the method. Each design is re-meshed at resolution factor res (every element size divided by "
          f"res; res {DATASET_RES:g} is the dataset mesh) and solved for the same load cases on every level. Field errors are "
          "fitted to the differences between every pair of levels; the strain energy and "
          "the peak von Mises are extrapolated from the three finest levels (Richardson, Celik et al. 2008). Every "
          "error below is the worst over the load cases.", "",
          f"Targets at res {DATASET_RES:g}: " + "; ".join(f"{label(n)} under {TARGETS[n]:.0%}" for n in quantities)
          + ", where it converges monotonically.", "",
          f"## Every design at res {DATASET_RES:g} (the dataset mesh)", "",
          table(["design", "web mm", "t mm", "r_c mm", "r_f mm", "dofs", *(label(n) for n in quantities),
                 "max VM status", "within targets"], overview),
          "", f"## Spread over the designs at res {DATASET_RES:g}", "",
          table(["quantity", "target", "median", "worst", "worst design", "within target"], spread),
          "", "## Per design"] + details
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "convergence_table.md").write_text("\n".join(md) + "\n")
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    with open(args.out / "convergence.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows({k: (f"{v:.10g}" if isinstance(v, float) else v) for k, v in row.items()} for row in csv_rows)
    print("\n".join(md[md.index(f"## Every design at res {DATASET_RES:g} (the dataset mesh)"):md.index("## Per design")]))
    print(f"\nwrote {args.out / 'convergence_table.md'}, {args.out / 'convergence.csv'} and {args.out / 'summary.json'}")


def main():
    parser = argparse.ArgumentParser(description="Mesh convergence study for the bell crank solver.")
    parser.add_argument("command", nargs="?", default="run", choices=["run", "level", "fields", "report", "pick"])
    parser.add_argument("designs", nargs="*", help="design ids (default: REPRESENTATIVE_DESIGNS)")
    parser.add_argument("--res", type=float, nargs="+", default=LEVELS, help="resolution factors")
    parser.add_argument("--n-cases", type=int, default=N_CASES)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--max-rss-gb", type=float, default=MAX_RSS_GB)
    parser.add_argument("--keep-fields", action="store_true", help="keep each level's .msh and .npz after comparing")
    args = parser.parse_args()
    if args.command == "level":
        run_level(args.designs[0], args.res[0], args.n_cases, args.dataset, args.out)
    elif args.command == "fields":
        compare_fields(args.designs[0], args.out)
    elif args.command == "run":
        args.designs = args.designs or REPRESENTATIVE_DESIGNS
        run(args)
    elif args.command == "pick":
        for design, gap, row in pick_designs(args.dataset):
            print(f"{design}: web {float(row['web']):.2f}, t {float(row['t']):.2f}, r_c {float(row['r_c']):.2f}, "
                  f"L_p {float(row['L_p']):.1f}, beta {float(row['beta']):.0f}"
                  + (f", r_f {float(row['r_f']):.2f}, eta {float(row['eta']):.2f}" if row["variant"] == "raised" else "")
                  + ("  (nearest the centre)" if math.isnan(gap) else f"  (scaled distance to earlier picks {gap:.2f})"))
    else:
        report(args)


if __name__ == "__main__":
    main()
