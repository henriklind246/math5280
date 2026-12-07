"""Latin hypercube family of CNC-machined Formula Student suspension bell cranks (rockers).

Run with pixi:
    pixi run python src/bellcrank_generator.py                        # 50 flat + 50 raised, mesh 12 of each
    pixi run python src/bellcrank_generator.py --mesh-per-variant 0   # geometry only
Plot the family (matplotlib is not in the project env):
    pixi exec -s matplotlib -s numpy python src/plot_bellcranks.py data/bellcrank_lhs

Each design is a plate whose outline wraps three bosses (pivot, pushrod, damper), a through pocket
that keeps a constant web width along the arms and wraps around each boss, and three bores. In the
raised variant a boss stands up from the top face at each bore, with a fillet at its base. The flat
and raised variants are two separate Latin hypercube designs.

Outputs in --out (default data/bellcrank_lhs):
    manifest.csv      one row per design: sampled and derived parameters, status, mesh statistics
    summary.json      sampling settings, parameter ranges, acceptance counts
    outlines.npz      top-view outlines for plotting
    step/<id>.step    geometry in millimetres
    json/<id>.json    what the solver needs: bore centers and radii, thicknesses, surface tags
    msh/<id>.msh      curved (second-order) tetrahedral mesh in meters, for the meshed subset
"""
import argparse
import csv
import ctypes
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import gmsh
import numpy as np
from scipy.stats import qmc

# SAMPLED PARAMETERS, name: (low, high), lengths in mm and angles in degrees. These are engineering
# ranges informed by Formula Student rocker papers, not validated admissible limits.
COMMON = {
    "L_p": (50.0, 85.0),       # pivot to pushrod bore centre
    "m": (0.8, 1.3),           # arm length ratio L_d / L_p (not the suspension motion ratio)
    "beta": (70.0, 120.0),     # included angle between the pushrod and damper arms
    "t": (6.0, 14.0),          # base plate thickness
    "d_pivot": (12.0, 20.0),   # bore diameters
    "d_pushrod": (8.0, 12.0),
    "d_damper": (8.0, 12.0),
    "w_pivot": (5.0, 9.0),     # radial wall around each bore
    "w_pushrod": (4.0, 8.0),
    "w_damper": (4.0, 8.0),
    "web": (6.0, 10.0),        # pocket-to-edge ligament: width of the arm webs (was 4-8 until 2026-12-05: webs
                               # under about 5.5 mm yielded through their whole section near static pushrod load)
    "r_c": (2.0, 5.0),         # pocket corner radius (end mill radius)
}
RAISED = {
    "eta": (0.3, 0.7),         # boss height above the plate / plate thickness
    "r_f": (1.5, 3.0),         # fillet radius at the boss base, upper end capped at FILLET_MAX * height
}

# FIXED DESIGN RULES (mm)
LAND = 1.0          # flat strip of top face between a boss fillet's foot and the plate edge or pocket
FILLET_MAX = 0.75   # fillet radius at most this fraction of the boss height, so the boss keeps a straight band
MIN_PIECE = 1.0     # shortest straight edge or boss arc allowed in the pocket outline (avoids sliver edges)

# MESH SIZES at resolution 1 (all sizes are divided by --res)
DATASET_RES = 2.0   # resolution of the dataset meshes; mesh_convergence.py checks its error targets at this one
BULK_PER_T = 3      # elements through the plate thickness in the bulk
N_BORE = 24         # elements around each bore
N_CURVE = 20        # elements per full circle on other curved faces (pocket corners, outline arcs)
FILLET_ELEMS = 2    # element size on boss fillets is r_f / FILLET_ELEMS
GROWTH = 0.3        # element size grows by at most this much per unit distance away from bores and fillets

# physical group tags; the volume is 1
PIVOT, PUSHROD, DAMPER = 11, 12, 13
PLATE_TOP, BOTTOM, OUTER_WALL, POCKET_WALL = 14, 15, 16, 17
BOSS_TOP, BOSS_WALL, FILLET = 18, 19, 20
NAMES = {PIVOT: "PivotBore", PUSHROD: "PushrodBore", DAMPER: "DamperBore", PLATE_TOP: "PlateTop",
         BOTTOM: "Bottom", OUTER_WALL: "OuterWall", POCKET_WALL: "PocketWall", BOSS_TOP: "BossTop",
         BOSS_WALL: "BossWall", FILLET: "Fillet"}
BORES = (PIVOT, PUSHROD, DAMPER)

TOL = 1e-3  # geometric tolerance (mm)


class Infeasible(Exception):
    """The sampled parameters violate a design rule, so no CAD is attempted."""


################
# 1. SAMPLING
################
def sample_designs(variant, n, seed):
    """Latin hypercube design for one variant, scaled to the parameter ranges. The fillet radius
    range depends on the boss height, so its unit sample is mapped onto the range that is valid
    for each design instead of rejecting designs (rejection would break the stratification)."""
    space = COMMON | (RAISED if variant == "raised" else {})
    names = list(space)
    lhs = qmc.LatinHypercube(d=len(names), optimization="random-cd", rng=np.random.default_rng(seed))
    designs = []
    for k, u in enumerate(lhs.random(n)):
        s = {name: lo + ui * (hi - lo) for name, (lo, hi), ui in zip(names, space.values(), u)}
        if variant == "raised":
            s["h"] = s["eta"] * s["t"]
            hi = min(RAISED["r_f"][1], FILLET_MAX * s["h"])
            lo = min(RAISED["r_f"][0], hi)
            s["r_f"] = lo + u[names.index("r_f")] * (hi - lo)
        designs.append({"id": f"{variant}_{k:03d}", "variant": variant, **s})
    return designs


#########################
# 2. TOP-VIEW GEOMETRY
#########################
# An outline is a closed counter-clockwise list of pieces: ("line", start, end) or
# ("arc", start, centre, sweep) with the sweep in radians, positive counter-clockwise.

def perp(v):
    """v rotated 90 degrees counter-clockwise"""
    return np.array([-v[1], v[0]])


def angle(v):
    return math.atan2(v[1], v[0])


def rotate(v, a):
    return np.array([math.cos(a) * v[0] - math.sin(a) * v[1], math.sin(a) * v[0] + math.cos(a) * v[1]])


def cross(a, b):
    return a[0] * b[1] - a[1] * b[0]


def piece_end(piece):
    if piece[0] == "line":
        return piece[2]
    _, p, c, sweep = piece
    return c + rotate(p - c, sweep)


def tangent_line(ci, cj, ri, rj):
    """Outer common tangent of circles (ci, ri) and (cj, rj) on the right of the direction ci -> cj,
    i.e. the outside of a counter-clockwise outline. Returns the unit outward normal n and offset d
    of the line {x : n.x = d}; it touches the circles at ci + ri n and cj + rj n."""
    dist = np.linalg.norm(cj - ci)
    u = (cj - ci) / dist
    a = (ri - rj) / dist
    n = a * u - math.sqrt(1 - a * a) * perp(u)
    return n, float(n @ ci + ri)


def hull_pieces(C, R):
    """Outline of the convex hull of circles given counter-clockwise: tangent segments joined by
    arcs around each circle, so the corners are rounded without a fillet operation."""
    k = len(C)
    normals = [tangent_line(C[i], C[(i + 1) % k], R[i], R[(i + 1) % k])[0] for i in range(k)]
    pieces = []
    for i in range(k):
        j = (i + 1) % k
        pieces.append(("line", C[i] + R[i] * normals[i], C[j] + R[j] * normals[i]))
        sweep = (angle(normals[j]) - angle(normals[i])) % (2 * math.pi)
        pieces.append(("arc", C[j] + R[j] * normals[i], C[j], sweep))
    return pieces


def pocket_pieces(C, R, web, r_c):
    """Through pocket: the outline moved inward by the web width (each edge parallel to an arm edge),
    minus the boss circles R, with every inside corner rounded by the end mill radius r_c. Raises
    Infeasible if the pocket would be pinched, so that a cutter of radius r_c could not machine it."""
    k = len(C)
    if np.any(R - web <= 0):
        raise Infeasible("web wider than a boss radius")
    # the hull of circles R - web is exactly the outline moved inward by web
    lines = [tangent_line(C[i], C[(i + 1) % k], R[i] - web, R[(i + 1) % k] - web) for i in range(k)]

    # corner fillets: circles of radius r_c inside the pocket, tangent to a pocket edge and to the
    # boss circle at that end of the edge; T is the tangent point on the edge, S on the boss circle
    corners = []
    for e, (n, d) in enumerate(lines):
        direction = perp(n)  # along the edge, from boss e to boss e + 1
        ends = []
        for b, side in ((e, 1), ((e + 1) % k, -1)):
            delta = (d - r_c) - n @ C[b]   # signed distance from the boss centre to the edge moved in by r_c
            q = C[b] + delta * n + side * math.sqrt((R[b] + r_c) ** 2 - delta ** 2) * direction
            ends.append({"q": q, "T": q + r_c * n, "S": C[b] + R[b] * (q - C[b]) / (R[b] + r_c)})
        corners.append((ends, direction))

    def fillet(p0, q, p1):
        sweep = (angle(p1 - q) - angle(p0 - q)) % (2 * math.pi)
        if not 0 < sweep < math.pi:
            raise Infeasible("corner fillet turned the wrong way")
        return ("arc", p0, q, sweep)

    pieces, boss_arcs, edges = [], {}, {}
    for e in range(k):
        (start, end), direction = corners[e]
        nxt = corners[(e + 1) % k][0][0]
        j = (e + 1) % k
        if direction @ (end["T"] - start["T"]) < MIN_PIECE:
            raise Infeasible(f"pocket edge {e} squeezed out by its corner fillets")
        edges[e] = ("line", start["T"], end["T"])
        pieces.append(edges[e])
        pieces.append(fillet(end["T"], end["q"], end["S"]))
        # concave arc around boss j, clockwise because the boss lies outside the pocket
        cw = (angle(end["S"] - C[j]) - angle(nxt["S"] - C[j])) % (2 * math.pi)
        if not (MIN_PIECE / R[j] < cw < math.pi):
            raise Infeasible(f"pocket corner fillets overlap at boss {j}")
        boss_arcs[j] = ("arc", end["S"], C[j], -cw)
        pieces.append(boss_arcs[j])
        pieces.append(fillet(nxt["S"], nxt["q"], nxt["T"]))

    # necks: the cutter (diameter 2 r_c) must pass between every pair of bosses, and between each
    # boss and the pocket edge opposite it
    pts = {key: sample(piece, 0.1) for key, piece in boss_arcs.items()}
    for i in range(k):
        for j in range(i + 1, k):
            if min_distance(pts[i], pts[j]) < 2 * r_c - TOL:
                raise Infeasible(f"pocket neck between bosses {i} and {j} narrower than the cutter")
        if min_distance(pts[i], sample(edges[(i + 1) % k], 0.1)) < 2 * r_c - TOL:
            raise Infeasible(f"pocket neck between boss {i} and the opposite edge narrower than the cutter")
    if not is_simple(sample_loop(pieces, 0.5)):
        raise Infeasible("pocket outline intersects itself")
    return pieces


def sample(piece, ds):
    """Points along one piece, about ds apart, including both ends."""
    if piece[0] == "line":
        p, q = piece[1], piece[2]
        n = max(2, math.ceil(np.linalg.norm(q - p) / ds) + 1)
        return np.linspace(p, q, n)
    _, p, c, sweep = piece
    r, a0 = np.linalg.norm(p - c), angle(p - c)
    a = a0 + np.linspace(0, sweep, max(2, math.ceil(r * abs(sweep) / ds) + 1))
    return c + r * np.column_stack([np.cos(a), np.sin(a)])


def sample_loop(pieces, ds):
    """Closed polyline (last point not repeated)."""
    return np.concatenate([sample(piece, ds)[:-1] for piece in pieces])


def min_distance(a, b):
    return float(np.min(np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)))


def is_simple(poly):
    """True if the closed polyline has no two non-adjacent segments that cross."""
    p, q = poly, np.roll(poly, -1, axis=0)

    def orient(a, b, c):
        return (b[..., 0] - a[..., 0]) * (c[..., 1] - a[..., 1]) - (b[..., 1] - a[..., 1]) * (c[..., 0] - a[..., 0])

    # segments i and j cross if each one's end points lie on opposite sides of the other; the small
    # negative threshold ignores round-off between points sampled from the same straight edge
    P, Q = p[:, None], q[:, None]
    crossing = ((orient(P, Q, p[None]) * orient(P, Q, q[None]) < -1e-9)
                & (orient(p[None], q[None], P) * orient(p[None], q[None], Q) < -1e-9))
    n = len(poly)
    gap = np.abs(np.arange(n)[:, None] - np.arange(n)[None])
    adjacent = (gap <= 1) | (gap == n - 1)
    return not np.any(crossing & ~adjacent)


def area(pieces):
    """Exact enclosed area of a counter-clockwise outline (Green's theorem)."""
    total = 0.0
    for piece in pieces:
        if piece[0] == "line":
            total += 0.5 * cross(piece[1], piece[2])
        else:
            _, p, c, sweep = piece
            r, a0 = np.linalg.norm(p - c), angle(p - c)
            e0, e1 = np.array([math.cos(a0), math.sin(a0)]), np.array([math.cos(a0 + sweep), math.sin(a0 + sweep)])
            total += 0.5 * (r * r * sweep + r * cross(c, e1 - e0))
    return total


#####################################
# 3. DERIVED PARAMETERS AND CHECKS
#####################################
def derive(s):
    """Sampled parameters -> full design (mm). Dimensions are built from the sampled ones so the
    basic rules hold by construction: each bore keeps its sampled wall, and the pocket keeps the
    sampled web width from the outline and at least the wall from each bore."""
    g = dict(s)
    raised = s["variant"] == "raised"
    g["L_d"] = s["m"] * s["L_p"]
    half = math.radians(s["beta"]) / 2
    # pivot at the origin, pushrod arm at -beta/2 and damper arm at +beta/2 (counter-clockwise order)
    C = np.array([[0.0, 0.0],
                  [s["L_p"] * math.cos(half), -s["L_p"] * math.sin(half)],
                  [g["L_d"] * math.cos(half), g["L_d"] * math.sin(half)]])
    r = np.array([s["d_pivot"], s["d_pushrod"], s["d_damper"]]) / 2
    w = np.array([s["w_pivot"], s["w_pushrod"], s["w_damper"]])
    # a raised boss keeps the sampled wall around its bore; the plate boss around it is wider by the
    # fillet and a flat land, so the fillet never runs into the plate edge or the pocket
    rho_b = r + w
    R = rho_b + (s["r_f"] + LAND if raised else 0.0)
    g.update(C=C, r=r, R=R, rho_b=rho_b if raised else None, h=s.get("h", 0.0))
    for name, value in zip(("pivot", "pushrod", "damper"), R):
        g[f"R_{name}"] = value
    if raised:
        for name, value in zip(("pivot", "pushrod", "damper"), rho_b):
            g[f"rho_{name}"] = value

    # clearances between the plate bosses (centre distance minus both radii)
    for (i, j), name in zip(((0, 1), (0, 2), (1, 2)), ("gap_pivot_pushrod", "gap_pivot_damper", "gap_pushrod_damper")):
        g[name] = float(np.linalg.norm(C[j] - C[i]) - R[i] - R[j])
    if min(g["gap_pivot_pushrod"], g["gap_pivot_damper"], g["gap_pushrod_damper"]) <= 0:
        raise Infeasible("bosses overlap")
    if raised and not g["r_f"] < g["h"]:
        raise Infeasible("fillet radius not below the boss height")

    g["outer"] = hull_pieces(C, R)
    g["pocket"] = pocket_pieces(C, R, s["web"], s["r_c"])
    g["area_outer"] = area(g["outer"])
    g["area_pocket"] = area(g["pocket"])
    if g["area_pocket"] <= 0:
        raise Infeasible("pocket outline is not counter-clockwise")

    # expected solid volume, compared with the CAD kernel's volume to catch silent boolean failures
    volume = s["t"] * (g["area_outer"] - g["area_pocket"] - np.sum(np.pi * r ** 2))
    if raised:
        # boss above the plate, plus the fillet ring (Pappus: corner area times its centroid's path)
        rf = s["r_f"]
        volume += np.sum(np.pi * (rho_b ** 2 - r ** 2)) * g["h"]
        volume += np.sum(2 * np.pi * (rho_b + rf * (10 - 3 * np.pi) / (12 - 3 * np.pi)) * rf ** 2 * (1 - np.pi / 4))
    g["volume_expected"] = float(volume)
    return g


#########################
# 4. CAD (OpenCASCADE)
#########################
def add_outline_surface(pieces, z):
    """Plane surface at height z bounded by an outline; arcs are split in the middle so every
    gmsh arc stays below 180 degrees."""
    occ = gmsh.model.occ
    starts = [occ.addPoint(*piece[1], z) for piece in pieces]
    curves, centres = [], []
    for k, piece in enumerate(pieces):
        p0, p1 = starts[k], starts[(k + 1) % len(pieces)]
        if piece[0] == "line":
            curves.append(occ.addLine(p0, p1))
        else:
            _, p, c, sweep = piece
            pm = occ.addPoint(*(c + rotate(p - c, sweep / 2)), z)
            centres.append(occ.addPoint(*c, z))
            curves += [occ.addCircleArc(p0, centres[-1], pm), occ.addCircleArc(pm, centres[-1], p1)]
    surface = occ.addPlaneSurface([occ.addCurveLoop(curves)])
    occ.remove([(0, c) for c in centres])
    return surface


def write_quietly(path):
    """gmsh.write with the OpenCASCADE STEP writer's transfer report (printed straight to the
    process's stdout) sent to /dev/null."""
    sys.stdout.flush()
    saved = os.dup(1)
    with open(os.devnull, "w") as devnull:
        os.dup2(devnull.fileno(), 1)
        try:
            gmsh.write(str(path))
        finally:
            ctypes.CDLL(None).fflush(None)  # the report sits in C's stdio buffer until flushed
            os.dup2(saved, 1)
            os.close(saved)


def extrude(surface, height):
    out = gmsh.model.occ.extrude([(2, surface)], 0, 0, height)
    return [tag for dim, tag in out if dim == 3][0]


def one_volume(result, step):
    volumes = [tag for dim, tag in result[0] if dim == 3]
    if len(volumes) != 1:
        raise RuntimeError(f"{step} gave {len(volumes)} volumes")
    return volumes[0]


def build_cad(g):
    """Build the solid in mm and return its volume tag."""
    occ = gmsh.model.occ
    t, C = g["t"], g["C"]

    # 1. PLATE - extrude the outline that wraps the three bosses
    crank = extrude(add_outline_surface(g["outer"], 0.0), t)

    # 2. POCKET - cut through the plate
    pocket = extrude(add_outline_surface(g["pocket"], -1.0), t + 2.0)
    crank = one_volume(occ.cut([(3, crank)], [(3, pocket)]), "pocket cut")

    # 3. RAISED BOSSES - cylinders on the top side only, so the pin loads sit off the plate's
    # mid-plane and the part bends out of plane; the circles where they meet the top face are
    # filleted, since a sharp inside corner has a singular stress
    top = t
    if g["variant"] == "raised":
        top = t + g["h"]
        bosses = [(3, occ.addCylinder(c[0], c[1], t / 2, 0, 0, t / 2 + g["h"], rb)) for c, rb in zip(C, g["rho_b"])]
        crank = one_volume(occ.fuse([(3, crank)], bosses), "boss fuse")
        occ.synchronize()
        rings = []
        for _, e in gmsh.model.getEntities(1):
            lo, hi = gmsh.model.getParametrizationBounds(1, e)
            ends = gmsh.model.getValue(1, e, [lo[0], 0.5 * (lo[0] + hi[0]), hi[0]]).reshape(-1, 3)
            on_top = np.all(np.abs(ends[:, 2] - t) < TOL)
            on_ring = any(np.all(np.abs(np.linalg.norm(ends[:, :2] - c, axis=1) - rb) < TOL)
                          for c, rb in zip(C, g["rho_b"]))
            if on_top and on_ring:
                rings.append(e)
        if len(rings) < 3:
            raise RuntimeError(f"found {len(rings)} boss base edges, expected at least 3")
        crank = one_volume((occ.fillet([crank], rings, [g["r_f"]]), None), "boss fillet")

    # 4. BORES - through the plate and bosses
    for c, rb in zip(C, g["r"]):
        crank = one_volume(occ.cut([(3, crank)], [(3, occ.addCylinder(c[0], c[1], -1.0, 0, 0, top + 2.0, rb))]), "bore cut")
    occ.synchronize()
    return crank


def tag_surfaces(g, crank):
    """Sort every boundary surface into a physical group by where it lies. Returns {tag: [surfaces]}."""
    t, C = g["t"], g["C"]
    outer_pts = sample_loop(g["outer"], 0.1)
    groups = {tag: [] for tag in NAMES}
    other = []
    for _, s in gmsh.model.getBoundary([(3, crank)], oriented=False):
        z0, z1 = gmsh.model.getBoundingBox(2, s)[2::3]
        lo, hi = gmsh.model.getParametrizationBounds(2, s)
        p = gmsh.model.getValue(2, s, [0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1])])
        radial = np.linalg.norm(p[:2] - C, axis=1)
        if z1 - z0 < TOL:  # horizontal faces
            for tag, z in ((BOTTOM, 0.0), (PLATE_TOP, t), (BOSS_TOP, t + g["h"])):
                if abs(p[2] - z) < TOL:
                    groups[tag].append(s)
                    break
            else:
                other.append(s)
        elif np.any(np.abs(radial - g["r"]) < TOL):
            groups[BORES[int(np.argmin(np.abs(radial - g["r"])))]].append(s)
        elif p[2] > t + TOL:  # above the plate: raised boss fillets and sides
            groups[FILLET if p[2] < t + g["r_f"] else BOSS_WALL].append(s)
        elif abs(z0) < TOL and abs(z1 - t) < TOL:  # walls through the plate thickness
            on_outline = np.min(np.linalg.norm(outer_pts - p[:2], axis=1)) < g["web"] / 2
            groups[OUTER_WALL if on_outline else POCKET_WALL].append(s)
        else:
            other.append(s)
    if other:
        raise RuntimeError(f"{len(other)} surfaces could not be classified")
    for tag in BORES + (PLATE_TOP, BOTTOM, OUTER_WALL, POCKET_WALL):
        if not groups[tag]:
            raise RuntimeError(f"no {NAMES[tag]} surfaces found")
    gmsh.model.addPhysicalGroup(3, [crank], 1)
    gmsh.model.setPhysicalName(3, 1, "BellCrank")
    for tag, faces in groups.items():
        if faces:
            gmsh.model.addPhysicalGroup(2, faces, tag)
            gmsh.model.setPhysicalName(2, tag, NAMES[tag])
    return groups


###########
# 5. MESH
###########
def threshold(surfaces, size, h_bulk):
    """Size field: `size` on the surfaces, growing linearly to h_bulk away from them."""
    field = gmsh.model.mesh.field
    dist = field.add("Distance")
    field.setNumbers(dist, "SurfacesList", surfaces)
    thr = field.add("Threshold")
    field.setNumber(thr, "InField", dist)
    field.setNumber(thr, "SizeMin", size)
    field.setNumber(thr, "SizeMax", h_bulk)
    field.setNumber(thr, "DistMin", size)
    field.setNumber(thr, "DistMax", size + (h_bulk - size) / GROWTH)
    return thr


def mesh_design(g, groups, res):
    """Curved second-order tetrahedral mesh. Sizes come from the design's own features so that
    one resolution factor refines every design consistently (for convergence studies)."""
    h_bulk = g["t"] / BULK_PER_T / res
    gmsh.option.setNumber("Mesh.MeshSizeMax", h_bulk)
    gmsh.option.setNumber("Mesh.MeshSizeMin", 0.01)  # no lower cap: small features set their own size
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", round(N_CURVE * res))
    # Netgen's optimizer after gmsh's own: lifts the worst elements from min SICN ~0.13 to >0.3
    # at about twice the meshing time
    gmsh.option.setNumber("Mesh.OptimizeNetgen", 1)
    fields =[threshold(groups[tag], min(h_bulk, 2 * math.pi * rb / N_BORE / res), h_bulk)
              for tag, rb in zip(BORES, g["r"])]
    if groups[FILLET]:
        fields.append(threshold(groups[FILLET], min(h_bulk, g["r_f"] / FILLET_ELEMS / res), h_bulk))
    smallest = gmsh.model.mesh.field.add("Min")
    gmsh.model.mesh.field.setNumbers(smallest, "FieldsList", fields)
    gmsh.model.mesh.field.setAsBackgroundMesh(smallest)

    start = time.perf_counter()
    gmsh.model.mesh.generate(3)
    # second-order nodes are placed on the CAD surfaces, so bores and fillets are curved, not faceted
    gmsh.model.mesh.setOrder(2)
    _, tags, _ = gmsh.model.mesh.getElements(3)
    tags = np.concatenate(tags)
    sj = gmsh.model.mesh.getElementQualities(tags, "minSJ")
    if np.min(sj) < 0.1:
        gmsh.model.mesh.optimize("HighOrder")
        sj = gmsh.model.mesh.getElementQualities(tags, "minSJ")
    sicn = gmsh.model.mesh.getElementQualities(tags, "minSICN")
    nodes = gmsh.model.mesh.getNodes()[0]
    return {"mesh_seconds": round(time.perf_counter() - start, 1), "n_tets": len(tags), "n_nodes": len(nodes),
            "p2_dofs": 3 * len(nodes), "min_sicn": float(np.min(sicn)), "mean_sicn": float(np.mean(sicn)),
            "min_sj": float(np.min(sj)), "h_bulk": h_bulk}


###########
# 6. MAIN
###########
def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n-flat", type=int, default=50)
    parser.add_argument("--n-raised", type=int, default=50)
    parser.add_argument("--seed", type=int, default=5280)
    parser.add_argument("--mesh-per-variant", type=int, default=12, help="mesh the first N valid designs of each variant")
    parser.add_argument("--res", type=float, default=DATASET_RES, help="mesh resolution factor (2 halves every element size)")
    parser.add_argument("--out", type=Path, default=Path(__file__).parent.parent / "data" / "bellcrank_lhs")
    args = parser.parse_args()
    for sub in ("step", "json", "msh"):
        (args.out / sub).mkdir(parents=True, exist_ok=True)

    designs = sample_designs("flat", args.n_flat, args.seed) + sample_designs("raised", args.n_raised, args.seed + 1)

    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.option.setNumber("Mesh.ScalingFactor", 1e-3)  # CAD in mm, saved meshes in m (SI, like the solver)
    rows, outlines, meshed = [], {}, {"flat": 0, "raised": 0}
    for s in designs:
        row = {key: value for key, value in s.items()}
        start = time.perf_counter()
        try:
            g = derive(s)
            gmsh.model.add(s["id"])
            crank = build_cad(g)
            row["volume_cad"] = gmsh.model.occ.getMass(3, crank)
            row["volume_error"] = abs(row["volume_cad"] - g["volume_expected"]) / g["volume_expected"]
            if row["volume_error"] > 1e-3:
                raise RuntimeError(f"CAD volume differs from the expected volume by {row['volume_error']:.2%}")
            write_quietly(args.out / "step" / f"{s['id']}.step")
            groups = tag_surfaces(g, crank)
            row["cad_seconds"] = round(time.perf_counter() - start, 2)
            if meshed[s["variant"]] < args.mesh_per_variant:
                row |= mesh_design(g, groups, args.res)
                gmsh.write(str(args.out / "msh" / f"{s['id']}.msh"))
                meshed[s["variant"]] += 1
            row["status"] = "ok"
        except Infeasible as err:
            row["status"], row["reason"] = "rejected", str(err)
        except Exception as err:  # CAD kernel or meshing failure
            row["status"], row["reason"] = "failed", str(err)
        finally:
            gmsh.clear()

        if row["status"] == "ok":
            for key in ("L_d", "R_pivot", "R_pushrod", "R_damper", "rho_pivot", "rho_pushrod", "rho_damper",
                        "gap_pivot_pushrod", "gap_pivot_damper", "gap_pushrod_damper", "area_outer",
                        "area_pocket", "volume_expected"):
                if key in g:
                    row[key] = g[key]
            outlines[f"{s['id']}__outer"] = sample_loop(g["outer"], 0.25)
            outlines[f"{s['id']}__pocket"] = sample_loop(g["pocket"], 0.25)
            sidecar = {"id": s["id"], "variant": s["variant"], "units": {"step": "mm", "msh": "m", "here": "mm"},
                       "centres": g["C"].tolist(), "bore_radii": g["r"].tolist(), "plate_boss_radii": g["R"].tolist(),
                       "raised_boss_radii": None if g["rho_b"] is None else g["rho_b"].tolist(),
                       "plate_thickness": g["t"], "boss_height": g["h"], "fillet_radius": g.get("r_f"),
                       "volume_tag": 1, "surface_tags": {name: tag for tag, name in NAMES.items()},
                       "sampled": {key: s[key] for key in s if key not in ("id", "variant")},
                       "meshed": "n_tets" in row}
            (args.out / "json" / f"{s['id']}.json").write_text(json.dumps(sidecar, indent=2))
        rows.append(row)
        print(f"{s['id']}: {row['status']}" + (f" ({row['reason']})" if "reason" in row else "")
              + (f", {row['n_tets']} tets, {row['p2_dofs']} P2 dofs, min SICN {row['min_sicn']:.3f}, "
                 f"min SJ {row['min_sj']:.3f}, {row['mesh_seconds']} s" if "n_tets" in row else ""), flush=True)
    gmsh.finalize()

    # MANIFEST AND SUMMARY
    columns = []
    for row in rows:
        columns += [key for key in row if key not in columns]
    with open(args.out / "manifest.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: (f"{value:.6g}" if isinstance(value, float) else value) for key, value in row.items()})
    np.savez_compressed(args.out / "outlines.npz", **outlines)
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                                cwd=Path(__file__).parent).stdout.strip()
    except OSError:
        commit = ""
    counts = {v: {status: sum(r["variant"] == v and r["status"] == status for r in rows)
                  for status in ("ok", "rejected", "failed")} for v in ("flat", "raised")}
    summary = {"seed": args.seed, "n_flat": args.n_flat, "n_raised": args.n_raised, "res": args.res,
               "ranges": {"common": COMMON, "raised": RAISED},
               "rules": {"LAND": LAND, "FILLET_MAX": FILLET_MAX, "MIN_PIECE": MIN_PIECE},
               "mesh": {"BULK_PER_T": BULK_PER_T, "N_BORE": N_BORE, "N_CURVE": N_CURVE,
                        "FILLET_ELEMS": FILLET_ELEMS, "GROWTH": GROWTH},
               "counts": counts, "git_commit": commit, "gmsh": gmsh.__version__,
               "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
