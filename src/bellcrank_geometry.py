from pathlib import Path
import math

import numpy as np
import gmsh

"""Run everything with pixi: pixi run python src/bellcrank_geometry.py"""

"""To inspect a mesh: pixi run gmsh src/bellcrank_raised.msh"""

# A rough suspension bell crank (rocker): a plate whose outline wraps three bosses (pivot, pushrod,
# damper), an optional lightening pocket, optional raised bosses on one side, and three bores.
# Each example below is written next to this script as <name>.step (geometry) and <name>.msh (mesh).

# physical group tags: the volume is 1; the bores are where loads and supports will be applied
PIVOT, PUSHROD, DAMPER, TOP, BOTTOM, WALL, OTHER = 11, 12, 13, 14, 15, 16, 17
NAMES = {PIVOT: "PivotBore", PUSHROD: "PushrodBore", DAMPER: "DamperBore", TOP: "Top",
         BOTTOM: "Bottom", WALL: "Wall", OTHER: "Other"}

# parameters in meters (beta in degrees): r_* bore radius, R_* boss radius, L_* distance from the
# pivot, beta angle between the two arms, t plate thickness, pocket_gap clearance between the pocket
# and each boss, pocket_r pocket corner radius (0 = no pocket), boss_height (0 = flat plate)
EXAMPLES = {
    "bellcrank_flat": dict(r_pivot=0.0128, R_pivot=0.0208, r_pushrod=0.004, R_pushrod=0.0134,
                           r_damper=0.005, R_damper=0.0133, L_pushrod=0.0753, L_damper=0.0826, beta=79,
                           t=0.0186, pocket_gap=0.0145, pocket_r=0.0036, boss_height=0.0, fillet_r=0.0),
    "bellcrank_raised": dict(r_pivot=0.0129, R_pivot=0.0210, r_pushrod=0.004, R_pushrod=0.0106,
                             r_damper=0.005, R_damper=0.0116, L_pushrod=0.0844, L_damper=0.0874, beta=106,
                             t=0.0178, pocket_gap=0.0162, pocket_r=0.0055, boss_height=0.0091, fillet_r=0.0016),
}

# max element size in the bulk, and the size at the bores and on small fillets (meters)
H_MAX, H_MIN = 0.003, 0.001

# geometric tolerance (meters)
eps = 1e-4
out_dir = Path(__file__).parent


def hull_surface(centers, radii, z):
    """Flat surface at height z bounded by the convex hull of circles given counter-clockwise:
    outer tangent lines between neighbouring circles, joined by arcs around each circle.
    Rounded corners come for free, so the outline and the pocket need no fillet operation."""
    occ = gmsh.model.occ
    n = len(centers)
    tangents = []
    for i in range(n):
        j = (i + 1) % n
        dist = np.linalg.norm(centers[j] - centers[i])
        u = (centers[j] - centers[i]) / dist
        a = (radii[i] - radii[j]) / dist
        # outward normal of the tangent line (on the right of the counter-clockwise direction)
        normal = a * u - math.sqrt(1 - a**2) * np.array([-u[1], u[0]])
        tangents.append((centers[i] + radii[i] * normal, centers[j] + radii[j] * normal))

    ends = [(occ.addPoint(p[0], p[1], z), occ.addPoint(q[0], q[1], z)) for p, q in tangents]
    curves, arc_centers = [], []
    for i in range(n):
        j = (i + 1) % n
        curves.append(occ.addLine(*ends[i]))
        # arc around circle j, split in the middle so each piece stays below 180 degrees
        c, r = centers[j], radii[j]
        v0, v1 = tangents[i][1] - c, tangents[j][0] - c
        a0 = math.atan2(v0[1], v0[0])
        mid = a0 + 0.5 * ((math.atan2(v1[1], v1[0]) - a0) % (2 * math.pi))
        pm = occ.addPoint(c[0] + r * math.cos(mid), c[1] + r * math.sin(mid), z)
        arc_centers.append(occ.addPoint(c[0], c[1], z))
        curves += [occ.addCircleArc(ends[i][1], arc_centers[-1], pm), occ.addCircleArc(pm, arc_centers[-1], ends[j][0])]
    surface = occ.addPlaneSurface([occ.addCurveLoop(curves)])
    # the arc centers were only construction points
    occ.remove([(0, pc) for pc in arc_centers])
    return surface


def extrude(surface, height):
    out = gmsh.model.occ.extrude([(2, surface)], 0, 0, height)
    return [tag for dim, tag in out if dim == 3][0]


def make_bellcrank(name, p):
    gmsh.model.add(name)
    occ = gmsh.model.occ
    t = p["t"]

    # pivot at the origin, pushrod arm at -beta/2 and damper arm at +beta/2 (counter-clockwise order)
    half = math.radians(p["beta"]) / 2
    centers = np.array([[0.0, 0.0],
                        [p["L_pushrod"] * math.cos(half), -p["L_pushrod"] * math.sin(half)],
                        [p["L_damper"] * math.cos(half), p["L_damper"] * math.sin(half)]])
    boss = [p["R_pivot"], p["R_pushrod"], p["R_damper"]]
    bore = [p["r_pivot"], p["r_pushrod"], p["r_damper"]]

    # 1. PLATE - extrude the outline that wraps the three bosses
    crank = extrude(hull_surface(centers, boss, 0.0), t)

    # 2. LIGHTENING POCKET - a smaller rounded triangle; each corner is pulled from its boss toward
    # the middle of the part so the pocket clears every boss by pocket_gap
    if p["pocket_r"] > 0:
        middle = centers.mean(axis=0)
        corners = np.array([c + (R + p["pocket_gap"] + p["pocket_r"]) * (middle - c) / np.linalg.norm(middle - c)
                            for c, R in zip(centers, boss)])
        d1, d2 = corners[1] - corners[0], corners[2] - corners[0]
        assert d1[0] * d2[1] - d1[1] * d2[0] > 0, "pocket corners crossed over: reduce pocket_gap"
        pocket = extrude(hull_surface(corners, [p["pocket_r"]] * 3, -0.001), t + 0.002)
        crank = occ.cut([(3, crank)], [(3, pocket)])[0][0][1]

    # 3. RAISED BOSSES - cylinders on the top side only, so the pin loads sit off the plate's
    # mid-plane and the part bends out of plane (a flat plate is nearly 2D plane stress). They are
    # inset from the outline so the fillet at their base has room on the top face
    top = t
    if p["boss_height"] > 0:
        top = t + p["boss_height"]
        rho = [R - p["fillet_r"] - 0.0015 for R in boss]
        bosses = [(3, occ.addCylinder(c[0], c[1], t / 2, 0, 0, t / 2 + p["boss_height"], r))
                  for c, r in zip(centers, rho)]
        crank = occ.fuse([(3, crank)], bosses)[0][0][1]
        occ.synchronize()

        # fillet the circles where the bosses meet the top face: a sharp inner corner has a
        # singular stress, so its peak von Mises would never converge
        rings = []
        for _, e in gmsh.model.getEntities(1):
            z0, z1 = gmsh.model.getBoundingBox(1, e)[2::3]
            lo, hi = gmsh.model.getParametrizationBounds(1, e)
            x, y, _ = gmsh.model.getValue(1, e, [0.5 * (lo[0] + hi[0])])
            on_ring = any(abs(math.hypot(x - c[0], y - c[1]) - r) < eps for c, r in zip(centers, rho))
            if abs(z0 - t) < eps and abs(z1 - t) < eps and on_ring:
                rings.append(e)
        crank = occ.fillet([crank], rings, [p["fillet_r"]])[0][1]

    # 4. BORES - cut the three holes through the plate and bosses
    for c, r in zip(centers, bore):
        crank = occ.cut([(3, crank)], [(3, occ.addCylinder(c[0], c[1], -0.005, 0, 0, top + 0.01, r))])[0][0][1]
    occ.synchronize()

    # geometry only, opens in any CAD tool (the STEP writer prints its own transfer report)
    gmsh.write(str(out_dir / f"{name}.step"))

    # 5. TAG the volume and sort every boundary surface into a group by its bounding box
    gmsh.model.addPhysicalGroup(3, [crank], 1)
    gmsh.model.setPhysicalName(3, 1, "BellCrank")
    groups = {tag: [] for tag in NAMES}
    for _, s in gmsh.model.getBoundary([(3, crank)], oriented=False):
        x0, y0, z0, x1, y1, z1 = gmsh.model.getBoundingBox(2, s)

        # a bore surface fits inside the square around its hole
        bores = [tag for tag, c, r in zip((PIVOT, PUSHROD, DAMPER), centers, bore)
                 if x0 > c[0] - r - eps and x1 < c[0] + r + eps and y0 > c[1] - r - eps and y1 < c[1] + r + eps]
        if bores:
            groups[bores[0]].append(s)
        elif z1 - z0 < eps:
            groups[TOP if z0 > t / 2 else BOTTOM].append(s)
        # outer wall and pocket wall span the plate thickness
        elif abs(z0) < eps and abs(z1 - t) < eps:
            groups[WALL].append(s)
        # fillets and the sides of the raised bosses
        else:
            groups[OTHER].append(s)
    assert all(groups[tag] for tag in (PIVOT, PUSHROD, DAMPER)), "a bore was not found"
    for tag, faces in groups.items():
        if faces:
            gmsh.model.addPhysicalGroup(2, faces, tag)
            gmsh.model.setPhysicalName(2, tag, NAMES[tag])

    # 6. MESH - small elements at the bores where the loads enter, curvature-based sizing so arcs
    # and fillets are resolved, growing to H_MAX in the bulk
    gmsh.option.setNumber("Mesh.MeshSizeMax", H_MAX)
    gmsh.option.setNumber("Mesh.MeshSizeMin", H_MIN)
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 20)  # about 20 elements around a full circle
    dist = gmsh.model.mesh.field.add("Distance")
    gmsh.model.mesh.field.setNumbers(dist, "SurfacesList", groups[PIVOT] + groups[PUSHROD] + groups[DAMPER])
    size = gmsh.model.mesh.field.add("Threshold")
    gmsh.model.mesh.field.setNumber(size, "InField", dist)
    gmsh.model.mesh.field.setNumber(size, "SizeMin", H_MIN)
    gmsh.model.mesh.field.setNumber(size, "SizeMax", H_MAX)
    gmsh.model.mesh.field.setNumber(size, "DistMin", H_MIN)
    gmsh.model.mesh.field.setNumber(size, "DistMax", 3 * H_MAX)
    gmsh.model.mesh.field.setAsBackgroundMesh(size)
    gmsh.model.mesh.generate(3)

    # ELEMENT-QUALITY CHECK - tetrahedra with minSICN near zero hurt the FEM solution
    _, tags, _ = gmsh.model.mesh.getElements(3)
    quality = gmsh.model.mesh.getElementQualities(np.concatenate(tags), "minSICN")
    print(f"{name}: {len(quality)} tets, min quality {np.min(quality):.3f}, mean quality {np.mean(quality):.3f}")
    print("  surface groups:", {NAMES[tag]: len(faces) for tag, faces in groups.items()})
    gmsh.write(str(out_dir / f"{name}.msh"))


gmsh.initialize()
gmsh.option.setNumber("General.Terminal", 0)
for name, params in EXAMPLES.items():
    make_bellcrank(name, params)
gmsh.finalize()
