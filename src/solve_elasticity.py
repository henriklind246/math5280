"""Linear elasticity of one bell crank (rocker) from bellcrank_generator.py under physical rocker loads.

Run with pixi:
    pixi run python src/solve_elasticity.py                      # raised_000, 4 load cases
    pixi run python src/solve_elasticity.py flat_003 --n-cases 6
Or import load_design(), sample_load_cases() and solve() from another script.

Inputs, from the generator's output folder (default data/bellcrank_lhs):
    msh/<id>.msh    curved second-order mesh in metres, tagged with the generator's surface groups
    json/<id>.json  bore centres (mm, pivot at the origin) and the surface tag numbers

LOAD MODEL - one load case is (F_p, theta_p, theta_d):
  * Each pin pushes on its bore with a bearing pressure p0 cos(psi) over the half of the bore that faces the pin
    force (psi is the angle from the force direction) and zero over the other half, uniform along the bore. p0 is
    scaled so that the assembled resultant equals the pin force exactly.
  * Pushrod: force F_p, nominally perpendicular to the pushrod arm and turning the rocker counter-clockwise seen
    from +z; theta_p tilts it. Damper: nominally perpendicular to the damper arm and resisting that turn; theta_d
    tilts it, and its magnitude F_d = F_p L_p cos(theta_p) / (L_d cos(theta_d)) comes from moment equilibrium
    about the pivot. Pivot: the pin carries the reaction -(pushrod force + damper force).
  * The three pin loads act in the plate plane over the same height, so they balance in force and in moment. The
    rocker is held only by its pins: there is no clamped face, so no stress singularity at the edge of a clamp.
    The six rigid-body motions are removed in the solver, and the displacement is reported relative to the pivot
    pin: the rigid motion that best fits the pivot bore surface (least squares) is subtracted.
"""
import argparse
import json
import time
import zlib
from pathlib import Path

import numpy as np
import ufl
from mpi4py import MPI
from petsc4py import PETSc
from scipy.stats import qmc
from dolfinx import fem, io, la, mesh
from dolfinx.fem.petsc import assemble_matrix, assemble_vector
from dolfinx.io import gmsh as gmshio

DATASET = Path(__file__).parent.parent / "data" / "bellcrank_lhs"

#####################
# material properties (Al 7075-T6, typical handbook values)
#####################
# Young's modulus describing a material's stiffness (stress / strain)
E = 71.7e9
# Poisson's ratio describing how a material squeezes or bulges sideways -(lateral strain / axial strain)
nu = 0.33

mu = E / (2 * (1 + nu))
lam = nu * E / ((1 + nu) * (1 - 2 * nu))
# density (kg/m^3) for the mass, and tensile yield strength (Pa) for the yield check, typical handbook values
RHO = 2810.0
SIGMA_Y = 503e6

# LOAD RANGES, name: (low, high), sampled per geometry
LOADS = {
    "F_p": (1000.0, 3600.0),    # pushrod force (N): about static load up to the highest Formula Student design
                                # pushrod load found in the references checked (3.6 kN, simulated peak)
    "theta_p": (-15.0, 15.0),   # pushrod direction relative to nominal (deg)
    "theta_d": (-15.0, 15.0),   # damper direction relative to nominal (deg)
}

# CG stops when the preconditioned residual has fallen by RTOL. On fine meshes (around 0.8M dofs) that residual can
# level off at round-off just above RTOL, and CG then stops with an "indefinite preconditioner" breakdown (r.z of
# order 1e-23 turning negative). Such a solve is accepted only if its true relative residual |K u - f| / |f| is
# already below BREAKDOWN_RESIDUAL; its KSP reason is recorded per case.
RTOL = 1e-10
BREAKDOWN_RESIDUAL = 1e-8

# quadrature degree on the bores: the bearing pressure has a kink where it drops to zero, so use more points
BORE_QUADRATURE = 8

PINS = {"pivot": "PivotBore", "pushrod": "PushrodBore", "damper": "DamperBore"}


def epsilon(w):
    return ufl.sym(ufl.grad(w))


def sigma(w):
    return lam * ufl.tr(epsilon(w)) * ufl.Identity(3) + 2.0 * mu * epsilon(w)


def build_nullspace(V):
    """PETSc nullspace of 3D elasticity: the three translations and three rotations, orthonormalized.
    The rocker has no Dirichlet condition, so these are the exact nullspace of the stiffness matrix (CG works in
    the space orthogonal to them) and also the near-nullspace that algebraic multigrid uses to build its levels."""
    # Create vectors that will span the nullspace
    bs = V.dofmap.index_map_bs
    length0 = V.dofmap.index_map.size_local
    basis = [la.vector(V.dofmap.index_map, bs=bs, dtype=PETSc.ScalarType) for i in range(6)]
    b = [b.array for b in basis]

    # Get dof indices for each subspace (x, y and z dofs)
    dofs = [V.sub(i).dofmap.list.flatten() for i in range(3)]

    # Set the three translational rigid body modes
    for i in range(3):
        b[i][dofs[i]] = 1.0

    # Set the three rotational rigid body modes
    x = V.tabulate_dof_coordinates()
    dofs_block = V.dofmap.list.flatten()
    x0, x1, x2 = x[dofs_block, 0], x[dofs_block, 1], x[dofs_block, 2]
    b[3][dofs[0]] = -x1
    b[3][dofs[1]] = x0
    b[4][dofs[0]] = x2
    b[4][dofs[2]] = -x0
    b[5][dofs[2]] = x1
    b[5][dofs[1]] = -x2

    la.orthonormalize(basis)

    basis_petsc = [
        PETSc.Vec().createWithArray(x[: bs * length0], bsize=3, comm=V.mesh.comm) for x in b
    ]
    return PETSc.NullSpace().create(vectors=basis_petsc)


#####################
# loads
#####################
def load_design(design, dataset=DATASET):
    """Mesh path and sidecar dict of one design from the generator's output folder."""
    return dataset / "msh" / f"{design}.msh", json.loads((dataset / "json" / f"{design}.json").read_text())


def sample_load_cases(n, seed):
    """n load cases from a Latin hypercube over LOADS; give each geometry its own seed."""
    lhs = qmc.LatinHypercube(d=len(LOADS), optimization="random-cd" if n > 1 else None, rng=np.random.default_rng(seed))
    lo, hi = np.array(list(LOADS.values())).T
    return [{name: float(value) for name, value in zip(LOADS, lo + u * (hi - lo))} for u in lhs.random(n)]


def pin_forces(side, F_p, theta_p, theta_d):
    """In-plane forces (N) that the three pins apply to the rocker, {pin: (fx, fy)}, and the damper force F_d."""
    C = np.array(side["centres"])  # mm, pivot at the origin; only directions and the arm ratio are used
    assert np.allclose(C[0], 0.0), "pin_forces assumes the pivot bore is at the origin"
    L_p, L_d = np.linalg.norm(C[1]), np.linalg.norm(C[2])
    tp, td = np.radians(theta_p), np.radians(theta_d)
    a_p = np.arctan2(C[1][1], C[1][0]) + np.pi / 2 + tp   # counter-clockwise turning moment +L_p F_p cos(theta_p)
    a_d = np.arctan2(C[2][1], C[2][0]) - np.pi / 2 + td   # clockwise moment -L_d F_d cos(theta_d)
    F_d = F_p * L_p * np.cos(tp) / (L_d * np.cos(td))
    f_p = F_p * np.array([np.cos(a_p), np.sin(a_p)])
    f_d = F_d * np.array([np.cos(a_d), np.sin(a_d)])
    return {"pivot": -(f_p + f_d), "pushrod": f_p, "damper": f_d}, F_d


#####################
# solver
#####################
def solve(mesh_file, side, cases, degree=2, comm=MPI.COMM_WORLD):
    """Solve every load case in `cases` (dicts with F_p, theta_p, theta_d) on one bell crank mesh. The stiffness
    matrix and the multigrid preconditioner are built once and reused; only the load vector changes per case.
    Returns {"mesh", "facet_tags", "num_dofs", "setup_seconds", "volume", "mass", "cases": [one dict of results and
    fields per load case: displacement (P2), stress (DG1, Voigt order xx yy zz yz xz xy), von_mises (DG1)]}, with
    every quantity in SI units."""
    start = time.perf_counter()
    tags = side["surface_tags"]

    ####################
    # 1. import mesh from gmsh
    ###################
    data = gmshio.read_from_msh(mesh_file, comm, rank=0, gdim=3)
    msh, facet_tags = data.mesh, data.facet_tags
    assert facet_tags is not None
    tdim, fdim = msh.topology.dim, msh.topology.dim - 1
    msh.topology.create_connectivity(fdim, tdim)

    ###############
    # 2. vector-valued function space, second-order elements by default
    ##############
    V = fem.functionspace(msh, ("Lagrange", degree, (3,)))
    u = ufl.TrialFunction(V)
    v = ufl.TestFunction(V)
    x = ufl.SpatialCoordinate(msh)
    ds = ufl.Measure("ds", domain=msh, subdomain_data=facet_tags, metadata={"quadrature_degree": BORE_QUADRATURE})

    ##########################
    # 3. bearing pressure on each pin bore; centre, direction and amplitude are constants, so the forms compile
    #    once and each load case only updates the constants
    ##########################
    pins, load_terms = {}, []
    for k, (pin, tag_name) in enumerate(PINS.items()):
        tag = tags[tag_name]
        assert len(facet_tags.find(tag)) > 0, f"no {tag_name} facets in the mesh"
        c = fem.Constant(msh, np.array(side["centres"][k], dtype=PETSc.ScalarType) * 1e-3)  # mm -> m
        d = fem.Constant(msh, np.array([1.0, 0.0], dtype=PETSc.ScalarType))  # unit direction of the pin force
        p0 = fem.Constant(msh, PETSc.ScalarType(0.0))                          # peak bearing pressure (Pa)
        rel = ufl.as_vector([x[0] - c[0], x[1] - c[1]])
        rhat = rel / ufl.sqrt(ufl.dot(rel, rel))                   # radial direction, from the bore axis into the part
        shape = ufl.max_value(ufl.dot(rhat, d), 0.0)               # cos(psi) on the loaded half, zero on the other
        traction = p0 * shape * ufl.as_vector([rhat[0], rhat[1], 0.0])
        load_terms.append((traction, tag))
        # force along d per unit p0, integrated with the same quadrature as the load vector
        pins[pin] = {"tag": tag, "d": d, "p0": p0, "unit_force": fem.form(shape * ufl.dot(rhat, d) * ds(tag))}

    def total(integrand):
        """Form summing integrand(traction) over all three bores."""
        terms = [integrand(t) * ds(tag) for t, tag in load_terms]
        return fem.form(sum(terms[1:], terms[0]))

    L = total(lambda t: ufl.dot(t, v))
    # resultant force and moment about the origin (pivot centre, bottom face), to check the balance
    net_force = [total(lambda t, i=i: t[i]) for i in range(3)]
    net_moment = [total(lambda t, i=i: ufl.cross(x, t)[i]) for i in range(3)]

    ########################
    # 4. stiffness matrix and solver, built once per geometry
    #######################
    a = fem.form(ufl.inner(sigma(u), epsilon(v)) * ufl.dx)
    A = assemble_matrix(a)
    A.assemble()
    ns = build_nullspace(V)
    A.setNullSpace(ns)        # exact nullspace: no supports, so the rigid motions are free
    A.setNearNullSpace(ns)    # used by GAMG; cuts CG iterations about fourfold

    # ksp stands for krylov subspace solver, cg is conjugate gradient, gamg is algebraic multigrid
    ksp = PETSc.KSP().create(comm)
    ksp.setOperators(A)
    ksp.setOptionsPrefix("bellcrank_")
    opts = PETSc.Options()
    for key, value in {"ksp_type": "cg", "pc_type": "gamg", "ksp_rtol": RTOL, "ksp_max_it": 1000,
                       "ksp_error_if_not_converged": False}.items():
        opts[f"bellcrank_{key}"] = value
    ksp.setFromOptions()

    uh = fem.Function(V, name="displacement")

    ######################
    # 5. rigid motion of the pivot bore (least-squares fit), subtracted so displacements are relative to the pin
    ######################
    def integrate(expr, tag):
        return comm.allreduce(fem.assemble_scalar(fem.form(expr * ds(tag))), op=MPI.SUM)

    piv = tags[PINS["pivot"]]
    piv_area = integrate(1.0, piv)
    xbar = np.array([integrate(x[i], piv) for i in range(3)]) / piv_area
    r = x - fem.Constant(msh, xbar)
    J = np.array([[integrate(ufl.dot(r, r) * float(i == j) - r[i] * r[j], piv) for j in range(3)] for i in range(3)])
    mean_u = {pin: [fem.form(uh[i] * ds(p["tag"])) for i in range(3)] for pin, p in pins.items()}
    areas = {pin: integrate(1.0, p["tag"]) for pin, p in pins.items()}
    r_cross_u = [fem.form(ufl.cross(r, uh)[i] * ds(piv)) for i in range(3)]
    rigid = fem.Function(V)

    def mean_displacement(pin):
        return np.array([comm.allreduce(fem.assemble_scalar(f), op=MPI.SUM) for f in mean_u[pin]]) / areas[pin]

    ######################
    # 6. stress post-processing setup
    ######################
    stress = sigma(uh)
    stress_dev = stress - (1.0 / 3.0) * ufl.tr(stress) * ufl.Identity(3)
    # von Mises equivalent stress (Pa) that converts stresses into a scalar
    von_mises = ufl.sqrt(1.5 * ufl.inner(stress_dev, stress_dev))
    # P2 displacement -> cellwise linear stress
    Q = fem.functionspace(msh, ("DG", 1))
    vm_expr = fem.Expression(von_mises, Q.element.interpolation_points)
    vm_h = fem.Function(Q, name="von_mises_stress")
    q_coords = Q.tabulate_dof_coordinates()
    # full stress tensor at the same points, Voigt order xx, yy, zz, yz, xz, xy
    S = fem.functionspace(msh, ("DG", 1, (6,)))
    s_expr = fem.Expression(ufl.as_vector([stress[0, 0], stress[1, 1], stress[2, 2], stress[1, 2], stress[0, 2],
                                           stress[0, 1]]), S.element.interpolation_points)
    s_h = fem.Function(S, name="stress")
    # compliance C = work of the applied tractions on the displacement, and strain energy W of the field; for the
    # exact discrete solution of a balanced load C = 2 W (Clapeyron), so their mismatch checks the solve
    compliance_form = total(lambda t: ufl.dot(t, uh))
    energy_form = fem.form(0.5 * ufl.inner(sigma(uh), epsilon(uh)) * ufl.dx)
    volume = comm.allreduce(fem.assemble_scalar(fem.form(1.0 * ufl.dx(domain=msh))), op=MPI.SUM)
    # DG1 dofs of the cells touching each surface group, for the peak stress near each kind of surface
    near = {}
    for name, tag in tags.items():
        facets = facet_tags.find(tag)
        if comm.allreduce(len(facets), op=MPI.SUM) > 0:
            cells = mesh.compute_incident_entities(msh.topology, facets, fdim, tdim)
            near[name] = Q.dofmap.list[cells].ravel()

    def global_max(values):
        return comm.allreduce(np.max(values) if values.size else -np.inf, op=MPI.MAX)

    setup_seconds = time.perf_counter() - start

    ######################
    # 7. solve every load case
    ######################
    results = []
    for case in cases:
        start = time.perf_counter()
        forces, F_d = pin_forces(side, **case)
        for pin, f in forces.items():
            magnitude = np.linalg.norm(f)
            pins[pin]["d"].value = f / magnitude
            unit = comm.allreduce(fem.assemble_scalar(pins[pin]["unit_force"]), op=MPI.SUM)
            pins[pin]["p0"].value = magnitude / unit

        b = assemble_vector(L)
        b.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
        F_net = np.array([comm.allreduce(fem.assemble_scalar(f), op=MPI.SUM) for f in net_force])
        M_net = np.array([comm.allreduce(fem.assemble_scalar(f), op=MPI.SUM) for f in net_moment])
        # the loads balance up to quadrature error; project that small remainder out so the system is consistent
        ns.remove(b)

        ksp.solve(b, uh.x.petsc_vec)
        uh.x.scatter_forward()
        reason = ksp.getConvergedReason()
        residual = A.createVecLeft()
        A.mult(uh.x.petsc_vec, residual)
        residual.axpy(-1.0, b)
        relative_residual = residual.norm() / b.norm()
        breakdown = reason == PETSc.KSP.ConvergedReason.DIVERGED_INDEFINITE_PC
        if reason <= 0 and not (breakdown and relative_residual < BREAKDOWN_RESIDUAL):
            raise RuntimeError(f"CG failed: KSP reason {reason}, relative residual {relative_residual:.2e}")
        b.destroy()
        residual.destroy()

        # displacement relative to the pivot pin: subtract the best-fit rigid motion of the pivot bore
        u_bar = mean_displacement("pivot")
        h = np.array([comm.allreduce(fem.assemble_scalar(f), op=MPI.SUM) for f in r_cross_u])
        omega = np.linalg.solve(J, h)
        rigid.interpolate(lambda X: (u_bar[:, None] + np.cross(omega, (X - xbar[:, None]).T).T))
        uh.x.array[:] -= rigid.x.array
        uh.x.scatter_forward()

        strain_energy = comm.allreduce(fem.assemble_scalar(energy_form), op=MPI.SUM)
        compliance = comm.allreduce(fem.assemble_scalar(compliance_form), op=MPI.SUM)
        s_h.interpolate(s_expr)
        vm_h.interpolate(vm_expr)
        local = int(np.argmax(vm_h.x.array))
        candidates = comm.allgather((vm_h.x.array[local], q_coords[local]))
        max_vm, max_vm_at = max(candidates, key=lambda item: item[0])
        max_disp = global_max(np.linalg.norm(uh.x.array.reshape(-1, 3), axis=1))
        pin_disp = {pin: mean_displacement(pin) for pin in ("pushrod", "damper")}

        results.append({
            **case,
            "F_d": F_d,
            "pin_forces": {pin: f.tolist() for pin, f in forces.items()},
            "peak_bearing_pressure": {pin: float(p["p0"].value) for pin, p in pins.items()},
            # checks: force and moment imbalance of the applied loads relative to F_p and F_p L_p
            "imbalance_force": float(np.linalg.norm(F_net) / case["F_p"]),
            "imbalance_moment": float(np.linalg.norm(M_net) / (case["F_p"] * np.linalg.norm(side["centres"][1]) * 1e-3)),
            "iterations": ksp.getIterationNumber(),
            "relative_residual": float(relative_residual),
            "ksp_reason": int(reason),  # > 0 converged; -8 round-off breakdown, accepted (see BREAKDOWN_RESIDUAL)
            # C / (2 W) - 1: zero for the exact discrete solution; also picks up the small load imbalance above
            "energy_balance": float(compliance / (2 * strain_energy) - 1),
            # results
            "compliance": float(compliance),
            "strain_energy": float(strain_energy),
            "max_vm": float(max_vm),
            "max_vm_at": np.asarray(max_vm_at).tolist(),
            "yield_ratio": float(max_vm / SIGMA_Y),
            "max_vm_near": {name: float(global_max(vm_h.x.array[dofs])) for name, dofs in near.items()},
            "max_disp": float(max_disp),
            # mean displacement of the pushrod and damper bores along their pin forces (pin travel)
            "pin_travel": {pin: float(pin_disp[pin] @ np.append(forces[pin], 0.0) / np.linalg.norm(forces[pin]))
                           for pin in pin_disp},
            "solve_seconds": time.perf_counter() - start,
            "displacement": uh.copy(),
            "stress": s_h.copy(),
            "von_mises": vm_h.copy(),
        })
        results[-1]["displacement"].name, results[-1]["von_mises"].name = "displacement", "von_mises_stress"
        results[-1]["stress"].name = "stress"

    ksp.destroy()
    return {"mesh": msh, "facet_tags": facet_tags, "num_dofs": V.dofmap.index_map.size_global * V.dofmap.index_map_bs,
            "setup_seconds": setup_seconds, "volume": volume, "mass": RHO * volume, "cases": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Solve one bell crank design under sampled rocker load cases.")
    parser.add_argument("design", nargs="?", default="raised_000", help="design id, e.g. flat_003 or raised_000")
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--n-cases", type=int, default=4)
    parser.add_argument("--seed", type=int, default=None, help="load-case seed (default: derived from the design id)")
    parser.add_argument("--degree", type=int, default=2)
    args = parser.parse_args()

    seed = args.seed if args.seed is not None else zlib.crc32(args.design.encode())
    mesh_file, side = load_design(args.design, args.dataset)
    out = solve(mesh_file, side, sample_load_cases(args.n_cases, seed), degree=args.degree)
    msh = out["mesh"]

    if msh.comm.rank == 0:
        print(f"{args.design}: {out['num_dofs']} dofs, setup {out['setup_seconds']:.1f} s")
        for k, c in enumerate(out["cases"]):
            near = ", ".join(f"{name} {value / 1e6:.1f}" for name, value in c["max_vm_near"].items())
            print(f"case {k}: F_p {c['F_p']:.0f} N at {c['theta_p']:+.1f} deg, F_d {c['F_d']:.0f} N at {c['theta_d']:+.1f} deg | "
                  f"{c['iterations']} CG its, residual {c['relative_residual']:.1e}, imbalance F {c['imbalance_force']:.1e} "
                  f"M {c['imbalance_moment']:.1e}, {c['solve_seconds']:.1f} s")
            print(f"    max von Mises {c['max_vm'] / 1e6:.1f} MPa at {np.round(np.array(c['max_vm_at']) * 1e3, 1)} mm, "
                  f"max displacement {c['max_disp'] * 1e3:.4f} mm, pin travel pushrod "
                  f"{c['pin_travel']['pushrod'] * 1e3:.4f} mm, damper {c['pin_travel']['damper'] * 1e3:.4f} mm, "
                  f"strain energy {c['strain_energy'] * 1e3:.3f} mJ")
            print(f"    max von Mises near each surface (MPa): {near}")

    #####################
    # 8. Export displacement and von Mises stress for visualization, one time step per load case
    #####################
    # VTX (ADIOS2 .bp) keeps the P2 displacement and DG1 stress exactly; XDMF only handles fields on the mesh's
    # own P1 nodes. Open the .bp folders in ParaView and step through time to see each load case.
    results_dir = args.dataset / "results"
    results_dir.mkdir(exist_ok=True)
    u_out, vm_out = out["cases"][0]["displacement"].copy(), out["cases"][0]["von_mises"].copy()
    u_out.name, vm_out.name = "displacement", "von_mises_stress"
    with io.VTXWriter(msh.comm, results_dir / f"{args.design}_displacement.bp", [u_out]) as fu, \
            io.VTXWriter(msh.comm, results_dir / f"{args.design}_stress.bp", [vm_out]) as fs:
        for k, c in enumerate(out["cases"]):
            u_out.x.array[:] = c["displacement"].x.array
            vm_out.x.array[:] = c["von_mises"].x.array
            fu.write(float(k))
            fs.write(float(k))

    if msh.comm.rank == 0:
        print(f"Wrote {results_dir / (args.design + '_displacement.bp')} and _stress.bp")
