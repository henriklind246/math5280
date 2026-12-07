"""Dataset driver: solve every meshed bell crank design under its load cases and store everything a sample needs.

Run with pixi. Each design runs in its own process, one at a time, under the memory watchdog of mesh_convergence.py;
a design whose sample file exists is skipped, so a rerun only does what is missing.
    pixi run python src/generate_dataset.py                        # every design with a mesh in msh/
    pixi run python src/generate_dataset.py run flat_003 raised_004
    pixi run python src/generate_dataset.py verify                 # rebuild stress and energy from the saved files
    pixi run python src/generate_dataset.py report                 # results.csv and results_summary.md only

Inputs, from the generator's output folder (default data/bellcrank_lhs): msh/<id>.msh, json/<id>.json, manifest.csv.
Outputs in the same folder:
    samples/<id>.npz        one geometry with all its load cases (layout below)
    results.csv             one row per geometry and load case: loads, scalar outputs, numerical checks
    results_summary.md      tables: samples and yield exceedance per variant, ranges of the outputs, worst checks
    verification.json, .md  written by verify

SAMPLE FILE <id>.npz (plain numpy arrays, no pickles; SI units: m, N, Pa, J, kg). Indices refer to the arrays of the
same file; nodes and cells are in DOLFINx's order.
  x             (n_nodes, 3) float64        P2 mesh nodes: cell vertices and edge midside nodes
  cells         (n_cells, 10) int32         nodes of each curved tetrahedron in basix order: vertices 0-3, then the
                                            midside nodes of edges (2,3) (1,3) (1,2) (0,3) (0,2) (0,1)
  cell_volume   (n_cells,) float64          integration weight of each cell
  facets        (n_facets, 6) int32         boundary triangles: vertices v0 v1 v2, then the midside nodes of edges
                                            (v1,v2) (v0,v2) (v0,v1); facet_cell and facet_local give the cell and face
  facet_tag     (n_facets,) int32           surface group; names in metadata["surface_tags"]
  facet_area    (n_facets,) float64         integration weight of each boundary triangle
  facet_normal  (n_facets, 6, 3) float32    outward unit normal of the curved triangle at each of its nodes
  traction      (n_cases, n_facets, 6, 3) float32   applied traction at each facet node (zero off the pin bores)
  displacement  (n_cases, n_nodes, 3) float64       the P2 solution at every node, relative to the pivot pin
  stress        (n_cases, n_cells, 4, 6) float32    Cauchy stress at each cell's 4 corners, Voigt xx yy zz yz xz xy
  von_mises     (n_cases, n_cells, 4) float32       von Mises stress at the same points
  metadata      JSON string: material, geometry parameters, load cases (pin forces, bearing pressures), scalar outputs
                and checks per case, mesh and solver statistics, conventions

The displacement is the lossless primary field: strain, stress and energy follow exactly from it, x, cells and the
material (verify does this with numpy and basix only). The stress and von Mises arrays hold the discrete stress at
each cell's corners, discontinuous between cells and never averaged; inside a curved cell the stress is not linear,
so recompute it from the displacement where exact values are needed. Train/test splits should take whole files
(geometries), never single load cases.

LOAD MODEL (solve_elasticity.py): the three pin forces and the bearing pressures are all proportional to F_p, so for
one geometry and pair of angles the solution scales linearly with F_p: the load cases of a geometry differ in shape
only through theta_p and theta_d.
"""
import argparse
import csv
import json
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
N_CASES = 4              # load cases per geometry, from solve_elasticity.sample_load_cases
MAX_RSS_GB = 6.0         # watchdog limit per design process
MIN_FREE_GB = 2.0        # no design starts with less free disk space than this
FIELD_DTYPE = np.float32  # derived arrays (stress, von Mises, traction, normals); geometry and displacement are float64
SCHEMA = 1

# basix P2 tetrahedron: the edges whose midside nodes are local nodes 4-9, and the faces (face i is opposite vertex i)
TET_EDGES = [(2, 3), (1, 3), (1, 2), (0, 3), (0, 2), (0, 1)]
TET_FACES = [(1, 2, 3), (0, 2, 3), (0, 1, 3), (0, 1, 2)]
PINS = ("pivot", "pushrod", "damper")
BORES = ("PivotBore", "PushrodBore", "DamperBore")

# checks that must hold for a sample file to count as verified (relative errors)
VERIFY_LIMITS = {"stress_reconstruction": 1e-5, "von_mises_consistency": 1e-5, "strain_energy": 1e-6,
                 "volume": 1e-8}


######################
# GEOMETRY OF THE P2 MESH (numpy and basix only, so the readers of the dataset can do the same)
######################
def p2(cell):
    import basix
    return basix.create_element(basix.ElementFamily.P, cell, 2, basix.LagrangeVariant.equispaced)


def facet_local_nodes():
    """Local nodes (0-9) of each tetrahedron face, as a P2 triangle in basix order."""
    edge = {frozenset(e): 4 + k for k, e in enumerate(TET_EDGES)}
    return np.array([[v0, v1, v2, edge[frozenset((v1, v2))], edge[frozenset((v0, v2))], edge[frozenset((v0, v1))]]
                     for v0, v1, v2 in TET_FACES])


def triangle_tangents(tabulated, X):
    """Tangent vectors dx/dxi and dx/deta of curved P2 triangles X (n, 6, 3) at tabulated points."""
    return np.einsum("dpi,nic->ndpc", tabulated[1:3, :, :, 0], X)  # (n, 2, n_points, 3)


def facet_geometry(X, opposite):
    """Area (n,) and outward unit normal at the 6 nodes (n, 6, 3) of curved P2 triangles X (n, 6, 3); outward is away
    from the cell vertex opposite each triangle (opposite, (n, 3))."""
    import basix
    tri = p2(basix.CellType.triangle)
    t = triangle_tangents(tri.tabulate(1, tri.points), X)
    normal = np.cross(t[:, 0], t[:, 1])
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    sign = np.sign(np.einsum("nc,nc->n", normal.mean(axis=1), X[:, :3].mean(axis=1) - opposite))
    normal *= sign[:, None, None]
    points, weights = basix.make_quadrature(basix.CellType.triangle, 6)
    t = triangle_tangents(tri.tabulate(1, points), X)
    return np.linalg.norm(np.cross(t[:, 0], t[:, 1]), axis=-1) @ weights, normal


def facet_traction(X, facet_tag, surface_tags, centres, directions, p0):
    """Traction at the nodes of the boundary triangles X (n, 6, 3), as solve_elasticity applies it: on the bore of pin k,
    p0_k max(r.d_k, 0) r, with r the radial unit vector from the bore axis into the part; zero elsewhere."""
    t = np.zeros(X.shape)
    for k, name in enumerate(BORES):
        on = facet_tag == surface_tags[name]
        rel = X[on][..., :2] - centres[k]
        r = rel / np.linalg.norm(rel, axis=-1, keepdims=True)
        t[on, :, :2] = p0[k] * np.maximum(r @ directions[k], 0.0)[..., None] * r
    return t


def von_mises(voigt):
    s = voigt
    return np.sqrt(0.5 * ((s[..., 0] - s[..., 1]) ** 2 + (s[..., 1] - s[..., 2]) ** 2 + (s[..., 2] - s[..., 0]) ** 2)
                   + 3 * (s[..., 3] ** 2 + s[..., 4] ** 2 + s[..., 5] ** 2))


def git_state():
    def git(*cmd):
        return subprocess.run(["git", *cmd], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    try:
        return {"commit": git("rev-parse", "--short", "HEAD"), "uncommitted_changes": bool(git("status", "--porcelain"))}
    except OSError:
        return {}


######################
# 1. ONE DESIGN (runs in its own process)
######################
def run_design(design, n_cases, dataset):
    import resource

    import ufl
    from dolfinx import fem, mesh
    from mpi4py import MPI

    import solve_elasticity as se

    assert MPI.COMM_WORLD.size == 1, "the driver runs each design in serial"
    mesh_file, side = se.load_design(design, dataset)
    cases = se.sample_load_cases(n_cases, zlib.crc32(design.encode()))
    out = se.solve(mesh_file, side, cases)
    msh, ft = out["mesh"], out["facet_tags"]
    surface_tags = side["surface_tags"]

    # MESH: P2 nodes and the nodes of each cell; the displacement space has the geometry's local node layout, so each
    # node maps to one displacement dof, and the stress points are the cell corners
    x = msh.geometry.x.copy()
    cells = np.asarray(msh.geometry.dofmaps[0])
    V = out["cases"][0]["displacement"].function_space
    dof_gap = float(np.abs(V.tabulate_dof_coordinates()[V.dofmap.list] - x[cells]).max())
    assert dof_gap < 1e-12, f"displacement dofs are not at the mesh nodes (gap {dof_gap:.1e} m)"
    node_dof = np.full(len(x), -1)
    node_dof[cells.ravel()] = V.dofmap.list.ravel()
    assert np.all(node_dof >= 0), "a mesh node has no displacement dof"
    S, Q = out["cases"][0]["stress"].function_space, out["cases"][0]["von_mises"].function_space
    for space in (S, Q):
        gap = np.abs(space.tabulate_dof_coordinates()[space.dofmap.list] - x[cells[:, :4]]).max()
        assert gap < 1e-12, f"stress points are not the cell corners (gap {gap:.1e} m)"
    W0 = fem.functionspace(msh, ("DG", 0))
    cell_volume = fem.assemble_vector(fem.form(ufl.TestFunction(W0) * ufl.dx)).array[W0.dofmap.list[:, 0]]

    # BOUNDARY: every exterior facet is tagged; find its cell and local face, then its 6 nodes
    tdim = msh.topology.dim
    msh.topology.create_connectivity(tdim - 1, tdim)
    msh.topology.create_connectivity(tdim, tdim - 1)
    exterior = mesh.exterior_facet_indices(msh.topology)
    assert np.array_equal(np.sort(exterior), np.sort(ft.indices)), "the tagged facets are not the exterior facets"
    f2c, c2f = msh.topology.connectivity(tdim - 1, tdim), msh.topology.connectivity(tdim, tdim - 1)
    facet_cell = f2c.array[f2c.offsets[ft.indices]]
    match = c2f.array.reshape(-1, 4)[facet_cell] == ft.indices[:, None]
    assert np.all(match.any(axis=1))
    facet_local = np.argmax(match, axis=1)
    facets = cells[facet_cell[:, None], facet_local_nodes()[facet_local]]
    facet_tag = ft.values
    Xf = x[facets]
    facet_area, facet_normal = facet_geometry(Xf, x[cells[facet_cell, facet_local]])
    ds = ufl.Measure("ds", domain=msh, subdomain_data=ft)
    area_check = {name: abs(facet_area[facet_tag == tag].sum() / fem.assemble_scalar(fem.form(1.0 * ds(tag))) - 1)
                  for name, tag in surface_tags.items() if np.any(facet_tag == tag)}

    # FIELDS AND LOADS per case
    n = len(out["cases"])
    displacement = np.empty((n, len(x), 3))
    stress = np.empty((n, len(cells), 4, 6), dtype=FIELD_DTYPE)
    vm_all = np.empty((n, len(cells), 4), dtype=FIELD_DTYPE)
    traction = np.empty((n,) + Xf.shape, dtype=FIELD_DTYPE)
    centres = np.array(side["centres"]) * 1e-3
    corner = cells[:, :4].ravel()
    count = np.bincount(corner, minlength=len(x))
    case_meta = []
    for k, c in enumerate(out["cases"]):
        displacement[k] = c["displacement"].x.array.reshape(-1, 3)[node_dof]
        stress[k] = c["stress"].x.array.reshape(-1, 6)[S.dofmap.list]
        vm = c["von_mises"].x.array[Q.dofmap.list]
        vm_all[k] = vm
        forces = {pin: np.array(f) for pin, f in c["pin_forces"].items()}
        directions = np.array([forces[pin] / np.linalg.norm(forces[pin]) for pin in PINS])
        p0 = np.array([c["peak_bearing_pressure"][pin] for pin in PINS])
        traction[k] = facet_traction(Xf, facet_tag, surface_tags, centres, directions, p0)

        # PEAK STRESS INDICATORS (not error estimates): the cells meeting at the peak node each give their own stress
        # there; the spread of those values is the stress jump between cells, which shrinks as the mesh resolves the
        # peak. The node average is a smoothed peak.
        values = vm.ravel()
        lowest = np.full(len(x), np.inf)
        np.minimum.at(lowest, corner, values)
        peak_node = corner[np.argmax(values)]
        node_mean = np.bincount(corner, weights=values, minlength=len(x))[count > 0] / count[count > 0]
        case_meta.append({
            "case": k, "F_p": c["F_p"], "theta_p": c["theta_p"], "theta_d": c["theta_d"], "F_d": float(c["F_d"]),
            "pin_force": {pin: forces[pin].tolist() for pin in PINS},
            "bearing_direction": {pin: d.tolist() for pin, d in zip(PINS, directions)},
            "peak_bearing_pressure": {pin: float(v) for pin, v in zip(PINS, p0)},
            "compliance": c["compliance"], "strain_energy": c["strain_energy"],
            "max_vm": c["max_vm"], "max_vm_at": c["max_vm_at"], "max_vm_node_mean": float(node_mean.max()),
            "vm_peak_spread": float((values.max() - lowest[peak_node]) / values.max()),
            "yield_ratio": c["yield_ratio"], "exceeds_yield": c["yield_ratio"] > 1,
            "max_disp": c["max_disp"], "pin_travel": c["pin_travel"], "max_vm_near": c["max_vm_near"],
            "checks": {key: c[key] for key in ("relative_residual", "iterations", "imbalance_force", "imbalance_moment",
                                                "energy_balance")},
            "solve_seconds": c["solve_seconds"]})

    manifest = {}
    if (dataset / "manifest.csv").exists():
        manifest = next((r for r in csv.DictReader(open(dataset / "manifest.csv")) if r["id"] == design), {})
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
    metadata = {
        "schema": SCHEMA, "id": design, "variant": side["variant"], "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "code": git_state(), "units": "SI: m, N, Pa, J, kg (geometry parameters in metadata['geometry'] are in mm)",
        "material": {"name": "Al 7075-T6, typical handbook values", "E": se.E, "nu": se.nu, "density": se.RHO,
                     "yield_strength": se.SIGMA_Y},
        "geometry": side, "surface_tags": surface_tags, "volume": out["volume"], "mass": out["mass"],
        "mesh": {"n_nodes": len(x), "n_cells": len(cells), "n_facets": len(facets), "num_dofs": out["num_dofs"],
                 "element": "P2 Lagrange on curved (second-order) tetrahedra",
                 **{key: float(manifest[key]) for key in ("min_sicn", "mean_sicn", "min_sj") if manifest.get(key)},
                 **({"h_bulk_mm": float(manifest["h_bulk"])} if manifest.get("h_bulk") else {})},
        "solver": {"method": "CG with GAMG, rtol 1e-10, rigid-body nullspace (solve_elasticity.solve)",
                   "setup_seconds": out["setup_seconds"], "peak_rss_gb": peak / 1e9},
        "checks": {"dof_gap_m": dof_gap, "cell_volume_vs_assembled": abs(cell_volume.sum() / out["volume"] - 1),
                   "facet_area_vs_assembled": area_check},
        "conventions": {
            "displacement": "relative to the pivot pin: the rigid motion that best fits the pivot bore surface "
                            "(least squares) is subtracted",
            "stress": "discrete Cauchy stress at each cell's 4 corners (nodes cells[:, :4]), Voigt order xx yy zz yz "
                      "xz xy; discontinuous between cells",
            "traction": "p0 max(r.d, 0) r on each pin bore, with r the radial unit vector from the bore axis into the "
                        "part and d the pin force direction; zero on every other surface",
            "compliance": "work of the applied tractions on the displacement, C = F.u = 2 * strain_energy",
            "vm_peak_spread": "(max - min) / max of the von Mises values the cells meeting at the peak node give there",
            "load_scaling": "all pin forces are proportional to F_p, so the solution scales linearly with F_p",
            "splits": "split by geometry (whole files), never by load case"},
        "load_cases": case_meta}

    samples = dataset / "samples"
    samples.mkdir(exist_ok=True)
    tmp = samples / f"{design}.tmp.npz"
    np.savez_compressed(tmp, x=x, cells=cells.astype(np.int32), cell_volume=cell_volume,
                        facets=facets.astype(np.int32), facet_cell=facet_cell.astype(np.int32),
                        facet_local=facet_local.astype(np.int8), facet_tag=facet_tag.astype(np.int32),
                        facet_area=facet_area, facet_normal=facet_normal.astype(FIELD_DTYPE), traction=traction,
                        displacement=displacement, stress=stress, von_mises=vm_all,
                        metadata=np.array(json.dumps(metadata)))
    tmp.rename(samples / f"{design}.npz")  # a sample file only exists once it is complete

    size = (samples / f"{design}.npz").stat().st_size / 1e6
    print(f"{design}: {out['num_dofs']} dofs, {len(cells)} cells, {size:.1f} MB, peak {peak / 1e9:.2f} GB", flush=True)
    for m in case_meta:
        print(f"  case {m['case']}: F_p {m['F_p']:.0f} N, max von Mises {m['max_vm'] / 1e6:.0f} MPa "
              f"({m['yield_ratio']:.2f} x yield, jump at peak {m['vm_peak_spread']:.1%}), compliance "
              f"{m['compliance']:.4g} J, C/2W - 1 {m['checks']['energy_balance']:.1e}", flush=True)


######################
# 2. DRIVER
######################
def meshed_designs(dataset):
    return sorted(p.stem for p in (dataset / "msh").glob("*.msh") if (dataset / "json" / f"{p.stem}.json").exists())


def sample_files(dataset, designs=None):
    paths = sorted(p for p in (dataset / "samples").glob("*.npz") if not p.name.endswith(".tmp.npz"))
    return [p for p in paths if not designs or p.stem in designs]


def run(args):
    from mesh_convergence import watched

    samples = args.dataset / "samples"
    samples.mkdir(parents=True, exist_ok=True)
    for design in args.designs or meshed_designs(args.dataset):
        if (samples / f"{design}.npz").exists() and not args.force:
            print(f"{design}: already done", flush=True)
            continue
        free = shutil.disk_usage(samples).free / 1e9
        if free < args.min_free_gb:
            print(f"stopped before {design}: {free:.1f} GB free on disk, below {args.min_free_gb} GB", flush=True)
            break
        cmd = [sys.executable, __file__, "design", design, "--n-cases", str(args.n_cases), "--dataset",
               str(args.dataset)]
        status, _ = watched(cmd, args.max_rss_gb)
        if status != "ok":
            print(f"{design}: {status}", flush=True)
    report(args)


######################
# 3. VERIFY: rebuild from the saved file alone
######################
def verify_sample(path):
    """Recompute stress, von Mises, strain energy, volume and the pin force resultants from a sample file with numpy
    and basix, and compare them with what the file stores."""
    import basix

    with np.load(path) as z:
        meta = json.loads(str(z["metadata"]))
        x, cells, cell_volume = z["x"], z["cells"], z["cell_volume"]
        facets, facet_tag, facet_normal = z["facets"], z["facet_tag"], z["facet_normal"]
        displacement, stress, vm, traction = z["displacement"], z["stress"], z["von_mises"], z["traction"]
    E, nu = meta["material"]["E"], meta["material"]["nu"]
    mu, lam = E / (2 * (1 + nu)), nu * E / ((1 + nu) * (1 - 2 * nu))
    tet = p2(basix.CellType.tetrahedron)
    X = x[cells]

    def reference_terms(points):
        d = tet.tabulate(1, points)[1:, :, :, 0]                       # (3, n_points, 10) d/dxi
        J = np.einsum("dpi,nia->npad", d, X)                           # J[a, d] = dx_a / dxi_d
        return d, np.linalg.inv(J), np.abs(np.linalg.det(J))

    def stress_strain(d, inverse_J, U):
        grad = np.einsum("dpi,nia->npad", d, U) @ inverse_J            # du_a / dx_b
        eps = 0.5 * (grad + grad.swapaxes(-1, -2))
        return 2 * mu * eps + lam * np.trace(eps, axis1=-2, axis2=-1)[..., None, None] * np.eye(3), eps

    d_corner, inv_corner, _ = reference_terms(tet.points[:4])
    q_points, q_weights = basix.make_quadrature(basix.CellType.tetrahedron, 4)
    d_q, inv_q, det_q = reference_terms(q_points)
    volume = det_q @ q_weights
    result = {"volume": max(abs(volume.sum() / meta["volume"] - 1), abs(cell_volume.sum() / meta["volume"] - 1))}

    tri = p2(basix.CellType.triangle)
    t_points, t_weights = basix.make_quadrature(basix.CellType.triangle, 6)
    tab = tri.tabulate(1, t_points)
    Xf = x[facets]
    t = triangle_tangents(tab, Xf)
    jacobian = np.linalg.norm(np.cross(t[:, 0], t[:, 1]), axis=-1) * t_weights  # (n_facets, n_points)

    errors = {"stress_reconstruction": [], "von_mises_consistency": [], "strain_energy": [], "traction_resultant": []}
    for k, case in enumerate(meta["load_cases"]):
        U = displacement[k][cells]
        sigma, _ = stress_strain(d_corner, inv_corner, U)
        voigt = sigma[..., [0, 1, 2, 1, 0, 0], [0, 1, 2, 2, 2, 1]]
        errors["stress_reconstruction"].append(np.abs(voigt - stress[k]).max() / np.abs(stress[k]).max())
        errors["von_mises_consistency"].append(np.abs(von_mises(stress[k].astype(float)) - vm[k]).max() / vm[k].max())
        sigma_q, eps_q = stress_strain(d_q, inv_q, U)
        energy = 0.5 * np.einsum("nqab,nqab,nq,q->", sigma_q, eps_q, det_q, q_weights)
        errors["strain_energy"].append(abs(energy / case["strain_energy"] - 1))
        # resultant of the stored nodal traction on each bore (P2 interpolation, so the kink where the bearing
        # pressure drops to zero is smoothed: expect a small difference, not round-off)
        t_q = np.einsum("pi,nic->npc", tab[0, :, :, 0], traction[k].astype(float))
        for pin, name in zip(PINS, BORES):
            on = facet_tag == meta["surface_tags"][name]
            resultant = np.einsum("npc,np->c", t_q[on], jacobian[on])
            force = np.append(case["pin_force"][pin], 0.0)
            errors["traction_resultant"].append(np.linalg.norm(resultant - force) / np.linalg.norm(force))
    result |= {key: float(max(values)) for key, values in errors.items()}

    # normals against the exact ones: radial on the bores (pointing into the hole), -z on the bottom face
    centres = np.array(meta["geometry"]["centres"]) * 1e-3
    worst = 0.0
    for k, name in enumerate(BORES):
        on = facet_tag == meta["surface_tags"][name]
        rel = Xf[on][..., :2] - centres[k]
        exact = np.concatenate([-rel / np.linalg.norm(rel, axis=-1, keepdims=True), np.zeros(rel.shape[:-1] + (1,))], -1)
        worst = max(worst, np.degrees(np.arccos(np.clip(np.sum(facet_normal[on] * exact, -1), -1, 1))).max())
    bottom = facet_normal[facet_tag == meta["surface_tags"]["Bottom"]]
    result["bore_normal_deg"] = float(worst)
    result["bottom_normal_deg"] = float(np.degrees(np.arccos(np.clip(-bottom[..., 2], -1, 1))).max())
    result["passed"] = all(result[key] < limit for key, limit in VERIFY_LIMITS.items())
    return result


def verify(args):
    from mesh_convergence import table

    results = {}
    for path in sample_files(args.dataset, args.designs):
        results[path.stem] = verify_sample(path)
        print(f"{path.stem}: {'passed' if results[path.stem]['passed'] else 'FAILED'}", flush=True)
    if not results:
        print("no sample files to verify")
        return
    old = args.dataset / "verification.json"
    merged = (json.loads(old.read_text()) if old.exists() else {}) | results
    old.write_text(json.dumps(merged, indent=2))
    keys = list(VERIFY_LIMITS) + ["traction_resultant", "bore_normal_deg", "bottom_normal_deg"]
    md = ["# Bell crank dataset: verification of the sample files", "",
          "Each sample file is read back alone and the stress at the cell corners, the von Mises stress, the strain "
          "energy and the volume are recomputed from the saved displacement, mesh and material with numpy and basix. "
          "Errors are relative (stress relative to the largest stored stress); a file passes when "
          + ", ".join(f"{key} < {limit:g}" for key, limit in VERIFY_LIMITS.items()) + ". *traction_resultant* "
          "compares the resultant of the stored nodal traction on each bore with the pin force (the nodal values "
          "smooth the kink of the bearing pressure, so a small difference is expected); the normal columns give the "
          "largest angle between the stored normals and the exact ones on the bores and the bottom face.", "",
          table(["design", "passed", *keys],
                [[design, "yes" if r["passed"] else "NO", *(f"{r[key]:.2e}" if "deg" not in key else f"{r[key]:.3f}"
                                                             for key in keys)] for design, r in sorted(merged.items())])]
    (args.dataset / "verification.md").write_text("\n".join(md) + "\n")
    print("\n" + md[-1])
    report(args)


######################
# 4. REPORT
######################
def report(args):
    from mesh_convergence import table

    metas = []
    for path in sample_files(args.dataset):
        with np.load(path) as z:
            metas.append(json.loads(str(z["metadata"])))
    if not metas:
        print("no sample files yet")
        return
    groups = sorted({g for m in metas for c in m["load_cases"] for g in c["max_vm_near"]})
    rows = []
    for m in metas:
        for c in m["load_cases"]:
            rows.append({
                "id": m["id"], "variant": m["variant"], "case": c["case"], "F_p": c["F_p"], "theta_p": c["theta_p"],
                "theta_d": c["theta_d"], "F_d": c["F_d"], "compliance": c["compliance"],
                "strain_energy": c["strain_energy"], "max_vm": c["max_vm"], "max_vm_x": c["max_vm_at"][0],
                "max_vm_y": c["max_vm_at"][1], "max_vm_z": c["max_vm_at"][2], "max_vm_node_mean": c["max_vm_node_mean"],
                "vm_peak_spread": c["vm_peak_spread"], "yield_ratio": c["yield_ratio"],
                "exceeds_yield": c["exceeds_yield"], "max_disp": c["max_disp"],
                "pin_travel_pushrod": c["pin_travel"]["pushrod"], "pin_travel_damper": c["pin_travel"]["damper"],
                **{f"max_vm_near_{g}": c["max_vm_near"].get(g, "") for g in groups}, **c["checks"],
                "solve_seconds": c["solve_seconds"], "volume": m["volume"], "mass": m["mass"],
                "num_dofs": m["mesh"]["num_dofs"], "n_cells": m["mesh"]["n_cells"],
                "min_sicn": m["mesh"].get("min_sicn", "")})
    with open(args.dataset / "results.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows({k: (f"{v:.8g}" if isinstance(v, float) else v) for k, v in row.items()} for row in rows)

    variants = [v for v in ("flat", "raised") if any(r["variant"] == v for r in rows)]

    def spread(values):
        return [f"{min(values):.4g}", f"{statistics.median(values):.4g}", f"{max(values):.4g}"]

    overview = []
    for v in variants:
        sel = [r for r in rows if r["variant"] == v]
        above = sum(r["exceeds_yield"] for r in sel)
        overview.append([v, len({r["id"] for r in sel}), len(sel), f"{above} ({above / len(sel):.0%})",
                         *spread([r["yield_ratio"] for r in sel])])
    outputs = [("max von Mises", "MPa", "max_vm", 1e-6), ("max von Mises, node average", "MPa", "max_vm_node_mean", 1e-6),
               ("stress jump at the peak", "%", "vm_peak_spread", 100), ("compliance", "J", "compliance", 1),
               ("strain energy", "J", "strain_energy", 1), ("max displacement", "mm", "max_disp", 1e3),
               ("pushrod pin travel", "mm", "pin_travel_pushrod", 1e3),
               ("damper pin travel", "mm", "pin_travel_damper", 1e3), ("mass", "g", "mass", 1e3),
               ("dofs", "", "num_dofs", 1), ("solve time per case", "s", "solve_seconds", 1)]
    output_rows = []
    for label, unit, key, scale in outputs:
        row = [label, unit]
        for v in variants:
            row += spread([r[key] * scale for r in rows if r["variant"] == v])
        output_rows.append(row)
    checks = [("relative residual", "relative_residual", "solver residual of K u = f"),
              ("force imbalance", "imbalance_force", "net applied force / F_p (quadrature of the bearing pressure)"),
              ("moment imbalance", "imbalance_moment", "net applied moment / (F_p L_p)"),
              ("energy balance", "energy_balance", "|C / 2W - 1|: compliance against strain energy")]
    check_rows = [[label, f"{max(abs(r[key]) for r in rows):.2e}", meaning] for label, key, meaning in checks]
    check_rows += [["cell volumes", f"{max(m['checks']['cell_volume_vs_assembled'] for m in metas):.2e}",
                    "sum of stored cell volumes against the assembled volume"],
                   ["facet areas", f"{max(max(m['checks']['facet_area_vs_assembled'].values()) for m in metas):.2e}",
                    "stored facet areas per surface against the assembled areas"]]
    verification = args.dataset / "verification.json"
    if verification.exists():
        done = json.loads(verification.read_text())
        done = {d: r for d, r in done.items() if d in {m["id"] for m in metas}}
        if done:
            check_rows += [[f"saved file: {key}", f"{max(r[key] for r in done.values()):.2e}",
                            f"recomputed from the saved displacement ({sum(r['passed'] for r in done.values())} of "
                            f"{len(done)} files verified)"] for key in VERIFY_LIMITS]

    md = ["# Bell crank dataset: results summary", "",
          f"Generated {time.strftime('%Y-%m-%d %H:%M')} from {len(metas)} sample files ({len(rows)} geometry-load "
          f"samples) in `{args.dataset / 'samples'}`. Yield strength {metas[0]['material']['yield_strength'] / 1e6:g} "
          f"MPa ({metas[0]['material']['name']}).", "", "## Samples", "",
          table(["variant", "geometries", "samples", "above yield", "max VM / yield: min", "median", "max"], overview),
          "", "## Outputs (min, median, max over the samples)", "",
          table(["output", "unit"] + [f"{v} {s}" for v in variants for s in ("min", "median", "max")], output_rows),
          "", "## Numerical checks (worst sample)", "", table(["check", "worst", "meaning"], check_rows), "",
          "## Notes", "",
          "- The pin forces and bearing pressures are proportional to F_p, so for one geometry and pair of angles the "
          "solution scales linearly with F_p; the load cases of a geometry differ in shape only through theta_p and "
          "theta_d.",
          "- The peak von Mises stress converges less regularly than the fields; the measured errors of "
          "every quantity at the dataset mesh resolution are in data/bellcrank_convergence/convergence_table.md "
          "(mesh_convergence.py). *stress jump at the peak* is a per-sample "
          "indicator of how well the mesh resolves the peak, not a calibrated error.",
          "- Split train/validation/test by geometry (whole sample files), never by load case."]
    (args.dataset / "results_summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md[4:15]))
    print(f"\nwrote {args.dataset / 'results.csv'} and {args.dataset / 'results_summary.md'}")


def main():
    parser = argparse.ArgumentParser(description="Bell crank dataset driver.")
    parser.add_argument("command", nargs="?", default="run", choices=["run", "design", "verify", "report"])
    parser.add_argument("designs", nargs="*", help="design ids (default: every design with a mesh)")
    parser.add_argument("--n-cases", type=int, default=N_CASES)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--max-rss-gb", type=float, default=MAX_RSS_GB)
    parser.add_argument("--min-free-gb", type=float, default=MIN_FREE_GB)
    parser.add_argument("--force", action="store_true", help="redo designs that already have a sample file")
    args = parser.parse_args()
    if args.command == "design":
        run_design(args.designs[0], args.n_cases, args.dataset)
    elif args.command == "run":
        run(args)
    elif args.command == "verify":
        verify(args)
    else:
        report(args)


if __name__ == "__main__":
    main()
