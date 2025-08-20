#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
fem_graymatter_phi.py  —  dolfinx 0.7+ compatible

Finite-conductivity FEM with impressed -dA/dt source from a filament coil.
Domain: 4×4×4 mm homogeneous gray matter (sigma=0.276 S/m).
Outputs:
  - XDMF: mesh, phi (scalar), E (vector)
  - NPZ slice at z=15 µm: Ex, Ey, dEx/dx, dEy/dy
"""

import argparse
import numpy as np
from mpi4py import MPI
import gmsh
from dolfinx import mesh, fem, io
import ufl
from petsc4py import PETSc
from dolfinx import geometry as dgeom

# ----------------- CLI -----------------
ap = argparse.ArgumentParser(description="FEM for gray-matter with filament coil (dolfinx 0.7+)")
ap.add_argument("--mesh", default="graymatter_box.msh", help="Gmsh mesh file of 4x4x4 mm box")
ap.add_argument("--shape", choices=["rect_single","v_single","w_single","v_double","w_double"], default="v_single")
ap.add_argument("--I_mA", type=float, default=1.0, help="Sine current amplitude (mA)")
ap.add_argument("--freq_kHz", type=float, default=5.0, help="Sine frequency (kHz)")
ap.add_argument("--z_eval_um", type=float, default=15.0, help="Slice plane height (µm)")
ap.add_argument("--out_prefix", default="out", help="Prefix for outputs")

# Geometry params (µm)
ap.add_argument("--rect_w_um", type=float, default=90.0)
ap.add_argument("--rect_h_um", type=float, default=820.0)
ap.add_argument("--v_wtop_um", type=float, default=70.0)
ap.add_argument("--v_h_um", type=float, default=140.0)
ap.add_argument("--w_wtop_um", type=float, default=70.0)
ap.add_argument("--w_h_um", type=float, default=140.0)
ap.add_argument("--double_gap_um", type=float, default=40.0, help="Center-to-center offset for double loops along +y/-y")

args = ap.parse_args()

# ----------------- Material & drive -----------------
sigma = 0.276  # S/m  (gray matter conductivity)
I0 = args.I_mA * 1e-3
omega = 2.0 * np.pi * (args.freq_kHz * 1e3)
dIdt = omega * I0  # for sine drive

# ----------------- Load mesh -----------------
gmsh.initialize()
gmsh.option.setNumber("General.Terminal", 0)
gmsh.open(args.mesh)
msh, cell_tags, facet_tags = io.gmshio.model_to_mesh(gmsh.model, MPI.COMM_WORLD, 0, gdim=3)
gmsh.finalize()

# Scalar H1 space for phi
V = fem.functionspace(msh, ("Lagrange", 1))

# ----------------- Coil polylines (z=0 plane) -----------------
def poly_rect_single(w_um=90.0, h_um=820.0):
    w = w_um*1e-6; h = h_um*1e-6
    # rectangle loop starting at bottom-left, CCW (closed loop for reference)
    pts = np.array([[-w/2, 0, 0],
                    [ w/2, 0, 0],
                    [ w/2, h, 0],
                    [-w/2, h, 0],
                    [-w/2, 0, 0]], dtype=float)
    return pts

def poly_v_single(wtop_um=70.0, h_um=140.0):
    w = wtop_um*1e-6; h = h_um*1e-6
    # V apex at y=0 (downward tip), arms up to y=+h
    p0 = np.array([-w/2, h, 0.0])
    p1 = np.array([ 0.0, 0.0, 0.0])
    p2 = np.array([ w/2, h, 0.0])
    return np.stack([p0,p1,p2], axis=0)

def poly_w_single(wtop_um=70.0, h_um=140.0):
    w = wtop_um*1e-6; h = h_um*1e-6
    # Simple zig-zag: down-up-down; adjust as needed to match your exact mask
    p0 = np.array([-w/2, 0.0, 0.0])
    p1 = np.array([ 0.0, h,   0.0])
    p2 = np.array([ w/2, 0.0, 0.0])
    p3 = np.array([ w,   h,   0.0])  # extension leg
    return np.stack([p0,p1,p2,p3], axis=0)

def make_double(poly, gap_um=40.0):
    dy = (gap_um * 1e-6) / 2.0
    upper = poly + np.array([0.0, +dy, 0.0])
    lower = poly + np.array([0.0, -dy, 0.0])
    return [upper, lower]

def discretize_polyline(poly, ds=2e-6):
    """Return (points, dl) arrays for filament discretization."""
    pts = []
    dls = []
    for i in range(len(poly)-1):
        a = poly[i]; b = poly[i+1]
        v = b - a
        L = float(np.linalg.norm(v))
        n = max(1, int(np.ceil(L/ds)))
        for k in range(n):
            t0 = k/n
            p = (1.0 - t0) * a + t0 * b
            dl = v / n
            pts.append(p); dls.append(dl)
    return np.array(pts, dtype=float), np.array(dls, dtype=float)

MU0 = 4e-7*np.pi
def A_at_points(xyz, lists_pts_dls):
    """Vector potential A (per 1 A) at xyz (N,3), sum over all polylines."""
    A = np.zeros_like(xyz, dtype=float)
    for r_wire, dl in lists_pts_dls:
        for i in range(r_wire.shape[0]):
            R = xyz - r_wire[i]
            Rmag = np.linalg.norm(R, axis=1) + 1e-30
            A += MU0/(4*np.pi) * (dl[i] / Rmag[:,None])
    return A

# Build polyline(s)
if args.shape == "rect_single":
    polys = [poly_rect_single(args.rect_w_um, args.rect_h_um)]
elif args.shape == "v_single":
    polys = [poly_v_single(args.v_wtop_um, args.v_h_um)]
elif args.shape == "w_single":
    polys = [poly_w_single(args.w_wtop_um, args.w_h_um)]
elif args.shape == "v_double":
    polys = make_double(poly_v_single(args.v_wtop_um, args.v_h_um), args.double_gap_um)
elif args.shape == "w_double":
    polys = make_double(poly_w_single(args.w_wtop_um, args.w_h_um), args.double_gap_um)
else:
    raise ValueError("Unknown shape")

lists_pts_dls = [discretize_polyline(p, ds=2e-6) for p in polys]

# ----------------- Weak form -----------------
u = ufl.TrialFunction(V)
v = ufl.TestFunction(V)
a_form = fem.form(sigma * ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx)
A_mat = fem.petsc.assemble_matrix(a_form)
A_mat.assemble()

# RHS: -∫ σ (∂A/∂t)·∇v dx  ; midpoint approximation per cell
tdim = msh.topology.dim
num_cells = msh.topology.index_map(tdim).size_local
cells = np.arange(num_cells, dtype=np.int32)

msh.topology.create_connectivity(tdim, 0)   # cells -> vertices
conn = msh.topology.connectivity(tdim, 0)
geom = msh.geometry.x

def tet_volume_and_grads(cell):
    vidx = conn.links(cell)            # 4 vertices
    X = geom[vidx]                     # 4×3 array
    # Reference grads for P1 tetra
    ref_grads = np.array([[-1,-1,-1],[1,0,0],[0,1,0],[0,0,1]], dtype=float)
    J = np.column_stack((X[1]-X[0], X[2]-X[0], X[3]-X[0]))  # 3×3
    detJ = np.linalg.det(J)
    vol = abs(detJ)/6.0
    invJT = np.linalg.inv(J).T
    grads = ref_grads @ invJT  # 4×3  (constant on cell)
    return vol, grads, vidx

# Create RHS vector compatible with a_form
b_vec = fem.petsc.create_vector(a_form)
b_vec.set(0)

# Midpoint for each cell
xmid = []
for c in cells:
    verts = geom[ conn.links(c) ]
    xmid.append(verts.mean(axis=0))
xmid = np.array(xmid)

A_mid = A_at_points(xmid, lists_pts_dls)   # per 1 A
G_mid = sigma * dIdt * A_mid               # sigma * dA/dt

# Add contributions: b_i += - ∫cell G·∇phi_i dx ≈ -vol * G_mid · grad(phi_i)
for c in cells:
    vol, grads, vidx = tet_volume_and_grads(c)
    g = G_mid[c]
    dofs = V.dofmap.cell_dofs(c)
    for a_i, di in enumerate(dofs):
        val = - vol * float(np.dot(g, grads[a_i]))
        b_vec[di] += val

# ----------------- Pin one dof to remove nullspace -----------------
# Pick the local dof whose coordinate has minimal x+y+z (arbitrary, but deterministic)
dof_coords = V.tabulate_dof_coordinates().reshape(-1, 3)
idx0 = int(np.argmin(dof_coords.sum(axis=1)))
zero = fem.Constant(msh, PETSc.ScalarType(0.0))
bc = fem.dirichletbc(zero, np.array([idx0], dtype=np.int32), V)

# Apply lifting and BC to RHS, and reassemble A with BC
A_mat = fem.petsc.assemble_matrix(a_form, bcs=[bc]); A_mat.assemble()
fem.petsc.apply_lifting(b_vec, [a_form], bcs=[[bc]])
b_vec.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
fem.petsc.set_bc(b_vec, [bc])

# ----------------- Solve -----------------
ksp = PETSc.KSP().create(MPI.COMM_WORLD)
ksp.setOperators(A_mat)
ksp.setType(PETSc.KSP.Type.CG)
ksp.getPC().setType(PETSc.PC.Type.HYPRE)
ksp.setTolerances(rtol=1e-8)
phi = fem.Function(V)
ksp.solve(b_vec, phi.vector)
phi.vector.ghostUpdate(addv=PETSc.InsertMode.INSERT, mode=PETSc.ScatterMode.FORWARD)

# ----------------- Build E = -grad(phi) - dA/dt -----------------
W = fem.VectorFunctionSpace(msh, ("Lagrange", 1))
vtrial = ufl.TrialFunction(W)
vtest = ufl.TestFunction(W)
a_proj = fem.form(ufl.inner(vtrial, vtest) * ufl.dx)
L_proj = fem.form(ufl.inner(-ufl.grad(phi), vtest) * ufl.dx)

E = fem.Function(W)
Aproj = fem.petsc.assemble_matrix(a_proj); Aproj.assemble()
bproj = fem.petsc.assemble_vector(L_proj)
ksp2 = PETSc.KSP().create(MPI.COMM_WORLD)
ksp2.setOperators(Aproj)
ksp2.setType(PETSc.KSP.Type.CG)
ksp2.getPC().setType(PETSc.PC.Type.JACOBI)
ksp2.solve(bproj, E.vector)
E.vector.ghostUpdate(addv=PETSc.InsertMode.INSERT, mode=PETSc.ScatterMode.FORWARD)

# Add -dA/dt on E dofs (sample A at W dofs)
xdofs = W.tabulate_dof_coordinates().reshape((-1,3))
A_dofs = A_at_points(xdofs, lists_pts_dls) * dIdt
E.x.array[:] += A_dofs.ravel()

# ----------------- Save XDMF -----------------
with io.XDMFFile(MPI.COMM_WORLD, f"{args.out_prefix}.xdmf", "w") as xdmf:
    xdmf.write_mesh(msh)
    xdmf.write_function(phi, 0.0, "phi")
    xdmf.write_function(E, 0.0, "E")

# ----------------- Slice @ z = z_eval_um and gradients -----------------
z0 = args.z_eval_um * 1e-6
nx, ny = 401, 401
xg = np.linspace(-0.15e-3, 0.15e-3, nx)
yg = np.linspace(-0.15e-3, 0.15e-3, ny)
Xg, Yg = np.meshgrid(xg, yg, indexing="xy")
pts = np.stack([Xg.ravel(), Yg.ravel(), np.full_like(Xg, z0).ravel()], axis=1)

bb = dgeom.BoundingBoxTree(msh, msh.topology.dim)
cell_candidates = []
for p in pts:
    cand = dgeom.compute_collisions_point(bb, p)
    cand = dgeom.compute_colliding_cells(msh, cand, p)
    cell_candidates.append(cand.links(0)[0] if len(cand.links(0)) > 0 else -1)
cells_arr = np.array(cell_candidates, dtype=np.int32)

vals = np.zeros((pts.shape[0], 3), dtype=float)
mask = cells_arr >= 0
if np.any(mask):
    vals[mask] = E.eval(pts[mask], cells_arr[mask])

Ex = vals[:,0].reshape(ny, nx)
Ey = vals[:,1].reshape(ny, nx)
dx = xg[1] - xg[0]
dy = yg[1] - yg[0]
dExdx = np.gradient(Ex, dx, axis=1)
dEydy = np.gradient(Ey, dy, axis=0)

np.savez(f"{args.out_prefix}_slice_z{args.z_eval_um:.0f}um.npz",
         x=xg, y=yg, Ex=Ex, Ey=Ey, dExdx=dExdx, dEydy=dEydy,
         shape=args.shape, I_mA=args.I_mA, freq_kHz=args.freq_kHz)

print("Saved:", f"{args.out_prefix}.xdmf", "and", f"{args.out_prefix}_slice_z{args.z_eval_um:.0f}um.npz")
