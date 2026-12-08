"""jax-sbgeom meshes of HELIAS5 for anim/geometry.py (Part I: "what jax-sbgeom builds").

Run with an env that has jax_sbgeom:
    ~/miniconda3/envs/jaxsbgeom/bin/python anim/make_geometry.py
Writes anim/data/geometry.npz with, per part, the arrays the defense's GPU renderer (~/defense/presentation/anim/reactor.py,
Solids) reads, plus
    <key>_uv    (n_verts, 2)  structured-grid indices of each vertex: the shader draws the mesh edges where they are whole
                              numbers (and the triangles' diagonal where u - v is), so the facets are the real mesh cells.
    <key>_wire  (n_verts,)    1: translucent (the coil winding surface), 0: an opaque shaded solid with its edges
Parts: plasma; the uniform layers (first_wall ... vessel); coils; cws (the coil winding surface); demo_centroid /
demo_frenet / demo_rmf (one coil, centred at the origin, finite-size with each frame; it grows along its length).
Also: rays_start / rays_end (n, 3), the ray tracing from the plasma boundary to the coil winding surface; d_cws (the
thickness matrix over one module, theta x phi); demo_line / demo_tangent / demo_e1 / demo_e2_<frame> (N, 3), the demo
coil's centre line and frames, for the scene's arrows.

The workflow is jax-sbgeom's (paper 2 sec. 2; examples/stellarator_paper_fig_3/4/7.ipynb):
  - every layer boundary is a distance d(theta, phi) along the plasma boundary's normal, turned into its own Fourier
    surface with an equal-arclength poloidal angle (create_extended_flux_surface_d_interp_equal_arclength): balanced cells
  - the coil winding surface is a spline surface through the coils (create_coil_winding_surface); ray tracing along the
    normals gives the space to it, d_cws(theta, phi) (generate_thickness_matrix)
  - finite-size coils: a frame (e1, e2) along the filament; centroid, Frenet-Serret, rotation-minimised (paper 2 fig. 5)
Deliberately coarse, so the mesh reads on a slide. Same visual scale and cutaway as the defense's make_reactor.py.
"""
from pathlib import Path

import h5py
import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)
from jax_sbgeom.flux_surfaces import FluxSurfaceNormalExtendedConstantPhi, FluxSurfaceNormalExtendedNoPhi  # noqa: E402
from jax_sbgeom.flux_surfaces.convert_to_vmec import create_extended_flux_surface_d_interp_equal_arclength  # noqa: E402
from jax_sbgeom.flux_surfaces.flux_surfaces_utilities import generate_thickness_matrix  # noqa: E402
from jax_sbgeom.coils import (CoilSet, DiscreteCoil, FiniteSizeCoil, FiniteSizeCoilSet, RotationMinimizedFrame,  # noqa: E402
                              CentroidFrame, FrenetSerretFrame, convert_to_fourier_coilset)
from jax_sbgeom.coils.coil_winding_surface import create_coil_winding_surface  # noqa: E402

VMEC = Path.home() / "jax-sbgeom/tests/data/flux_surfaces/helias5_input.h5"
COILS = Path.home() / "jax-sbgeom/examples/data/HELIAS5_coils_all.h5"
OUT = Path(__file__).parent / "data" / "geometry.npz"

R_VIS = 3.0                                    # major radius in frame units (as the defense)
DEG = np.pi / 180
CUT_CENTRE, CUT_FIRST, CUT_STEP = 30 * DEG, 32 * DEG, 8 / 3 * DEG     # cutaway staircase facing the camera
KEYS = ("first_wall", "blanket", "support", "shield", "vessel")
UNIFORM = (0.0, 0.10, 0.70, 0.85, 1.10, 1.28)   # layer boundaries (m from the plasma boundary), uniform
CUT_COILS = CUT_FIRST + len(KEYS) * CUT_STEP
N_THETA, DPHI = 32, 3.0 * DEG                  # mesh cells: poloidal count, toroidal step
N_COIL, COIL_HALF = 40, (0.26, 0.30)           # cells along each coil; winding pack half-widths (m)
N_CWS = (32, 120)                             # coil winding surface (display): points along each coil, toroidally
N_TRACE = (64, 64)                             # ray tracing grid over one full module (theta, phi)
N_DEMO, DEMO_HALF = 1000, (0.40, 0.25)        # demo coil: cells along it; cross-section half-widths (m; a bit flat, so the twist shows)
GAP = 0.03                                     # m: each outer wall sits this much inside the next layer, so the
                                               # facets of the two do not poke through each other

fs = FluxSurfaceNormalExtendedConstantPhi.from_hdf5(str(VMEC))
fs_np = FluxSurfaceNormalExtendedNoPhi.from_hdf5(str(VMEC))      # straight normals: what the ray tracing expects
with h5py.File(VMEC) as f:
    scale = R_VIS / f["Rmajor_p"][()]
with h5py.File(COILS) as f:
    XYZ = f["Dataset1"][()]
ALL_COILS = CoilSet.from_list([DiscreteCoil.from_positions(jnp.array(c)) for c in XYZ])

# ---- ray tracing: space from the plasma boundary to the coil winding surface ----
CWS_TRACE = create_coil_winding_surface(ALL_COILS, 100, 400, "spline")
T_TRACE, P_TRACE, D_CWS = (np.asarray(x) for x in generate_thickness_matrix(fs_np, CWS_TRACE, *N_TRACE))
print(f"space to the coil winding surface: {D_CWS.min():.2f} - {D_CWS.max():.2f} m")


class Stack:
    """Layer boundaries d_k(theta, phi) (arrays on the tracing grid, one full module) as equal-arclength Fourier
    surfaces: surface 0 is the plasma boundary (d = 0); layer k runs from surface `inner[k]` to `outer[k]`."""

    def __init__(self, bounds):
        arrs, self.inner, self.outer = [0 * D_CWS], [], []
        for k in range(len(bounds) - 1):
            arrs.append(bounds[k] + 0 * D_CWS)
            self.inner.append(len(arrs) - 1)
            last = k == len(bounds) - 2
            arrs.append(bounds[k + 1] + 0 * D_CWS - (0 if last else GAP))
            self.outer.append(len(arrs) - 1)
        self.ext = create_extended_flux_surface_d_interp_equal_arclength(fs, jnp.array(np.stack(arrs)),
                                                                         fs.settings.mpol * 6, fs.settings.ntor * 6, 100)

    def pos(self, i, t, p):
        """Visual position on surface i at angles t, p."""
        t, p = np.broadcast_arrays(t, p)
        return scale * np.asarray(self.ext.cartesian_position(np.full(t.shape, 2.0 + i), t, p))


def normals(x):
    n = np.cross(np.gradient(x, axis=0), np.gradient(x, axis=1))
    return n / (np.linalg.norm(n, axis=-1, keepdims=True) + 1e-12)


def tris(na, nb, offset):
    i, j = np.meshgrid(np.arange(na - 1), np.arange(nb - 1), indexing="ij")
    a = (i * nb + j).ravel() + offset
    return np.concatenate([np.stack([a, a + nb, a + nb + 1], 1), np.stack([a, a + nb + 1, a + 1], 1)])


class Mesh:
    KEYS = ("start", "end", "normal", "reveal", "lag", "uv", "wire")

    def __init__(self):
        self.parts, self.tri, self.n = {k: [] for k in self.KEYS}, [], 0

    def add(self, end, start=None, reveal=None, lag=0.0, wire=0.0):
        na, nb = end.shape[:2]
        i, j = np.meshgrid(np.arange(na), np.arange(nb), indexing="ij")
        for k, v in (("end", end), ("start", end if start is None else start), ("normal", normals(end)),
                     ("reveal", np.zeros((na, nb)) if reveal is None else reveal), ("lag", np.full((na, nb), lag)),
                     ("uv", np.stack([i, j], -1).astype(float)), ("wire", np.full((na, nb), wire))):
            self.parts[k].append(v.reshape(na * nb, -1))
        self.tri.append(tris(na, nb, self.n))
        self.n += na * nb

    def arrays(self, key):
        out = {f"{key}_{k}": np.concatenate(v).astype(np.float32).squeeze() for k, v in self.parts.items()}
        out[f"{key}_tri"] = np.concatenate(self.tri).astype(np.int32)
        return out


theta = np.linspace(0, 2 * np.pi, N_THETA + 1)


def phis(lo, hi):
    return np.linspace(lo, hi, max(2, int(round((hi - lo) / DPHI)) + 1))


def plasma(stack):
    T, P = np.meshgrid(theta, phis(0, 2 * np.pi), indexing="ij")
    mesh = Mesh()
    mesh.add(stack.pos(0, T, P))
    return mesh.arrays("plasma")


def layers(stack, prefix=""):
    out = {}
    for n, key in enumerate(KEYS):
        cut = CUT_FIRST + n * CUT_STEP
        lo, hi = CUT_CENTRE + cut, CUT_CENTRE + 2 * np.pi - cut
        i, o = stack.inner[n], stack.outer[n]
        mesh = Mesh()
        T, P = np.meshgrid(theta, phis(lo, hi), indexing="ij")
        mesh.add(stack.pos(o, T, P), stack.pos(i, T, P))       # outer wall, grows out from the inner one
        for p in (lo, hi):                                      # cut faces: theta x (inner, outer)
            inner, outer = stack.pos(i, theta, p), stack.pos(o, theta, p)
            mesh.add(np.stack([inner, outer], 1), np.stack([inner, inner], 1))
        out |= mesh.arrays(prefix + key)
    return out


def keep_phi(phi):
    rel = np.mod(phi - CUT_CENTRE, 2 * np.pi)
    return (rel > CUT_COILS) & (rel < 2 * np.pi - CUT_COILS), rel


def coils():
    keep, rel = keep_phi(np.arctan2(XYZ[..., 1].mean(1), XYZ[..., 0].mean(1)))
    coilset = CoilSet.from_list([DiscreteCoil.from_positions(jnp.array(c)) for c in XYZ[keep]])
    fsc = FiniteSizeCoilSet.from_coilset(convert_to_fourier_coilset(coilset), RotationMinimizedFrame, 400)
    s = jnp.linspace(0, 1, N_COIL + 1)
    v = scale * np.asarray(fsc.finite_size(s, COIL_HALF[1], COIL_HALF[0]))      # (n_coils, N_COIL + 1, 4, 3)
    centre = np.asarray(fsc.position(s))
    top = np.argmax(centre[..., 2], axis=1)                 # each coil grows both ways from its top
    k = np.arange(N_COIL + 1)
    reveal = np.abs((k[None] - top[:, None] + N_COIL / 2) % N_COIL - N_COIL / 2) / (N_COIL / 2)
    order = np.argsort(np.argsort(rel[keep])) / (keep.sum() - 1)                # sweep toroidally
    mesh = Mesh()
    for c in range(len(v)):
        for f in range(4):
            mesh.add(np.stack([v[c, :, f], v[c, :, (f + 1) % 4]], 1),
                     reveal=np.repeat(reveal[c][:, None], 2, 1), lag=order[c])
    print(f"coils: kept {keep.sum()} of {len(XYZ)}")
    return mesh.arrays("coils")


def cws():
    """The coil winding surface as a wire mesh, over the coils' toroidal range (it is cut away with them)."""
    v = np.asarray(create_coil_winding_surface(ALL_COILS, *N_CWS, "spline")[0]).reshape(*N_CWS, 3)   # along coil x tor.
    v = np.concatenate([v, v[:1]], 0)                                              # close it poloidally
    keep, rel = keep_phi(np.arctan2(v[..., 1].mean(0), v[..., 0].mean(0)))
    cols = np.flatnonzero(keep)[np.argsort(rel[keep])]
    mesh = Mesh()
    mesh.add(scale * v[:, cols], wire=1.0)
    return mesh.arrays("cws")


def demo():
    """One coil (the most non-planar), centred at the origin, finite-size with each frame; grows from s = 0."""
    centred = XYZ - XYZ.mean(1, keepdims=True)
    flat = np.array([np.linalg.svd(c, compute_uv=False) for c in centred])
    pick = int(np.argmax(flat[:, 2] / flat[:, 0]))
    coil = convert_to_fourier_coilset(CoilSet.from_list([DiscreteCoil.from_positions(jnp.array(XYZ[pick]))])).coils
    coil = jax.tree_util.tree_map(lambda x: x[0] if hasattr(x, "ndim") and x.ndim else x, coil)
    s = jnp.linspace(0, 1, N_DEMO + 1)
    centre = XYZ[pick].mean(0)
    out = {}
    for name, method, args in (("centroid", CentroidFrame, ()), ("frenet", FrenetSerretFrame, ()),
                               ("rmf", RotationMinimizedFrame, (400,))):
        fc = FiniteSizeCoil.from_coil(coil, method, *args)
        v = scale * (np.asarray(fc.finite_size(s, DEMO_HALF[0], DEMO_HALF[1])) - centre)   # (N + 1, 4, 3)
        frame = np.asarray(fc.finite_size_frame(s))                                       # (N + 1, 2, 3)
        mesh = Mesh()
        reveal = np.repeat(np.asarray(s)[:, None], 2, 1)
        for f in range(4):
            mesh.add(np.stack([v[:, f], v[:, (f + 1) % 4]], 1), reveal=reveal)
        out |= mesh.arrays(f"demo_{name}")
        out[f"demo_e1_{name}"], out[f"demo_e2_{name}"] = frame[:, 0].astype(np.float32), frame[:, 1].astype(np.float32)
    out["demo_line"] = (scale * (np.asarray(coil.position(s)) - centre)).astype(np.float32)
    t = np.asarray(coil.tangent(s))
    out["demo_tangent"] = (t / np.linalg.norm(t, axis=-1, keepdims=True)).astype(np.float32)
    print(f"demo coil: {pick} (flatness {flat[pick, 2] / flat[pick, 0]:.3f})")
    return out


RAY_PLANES = (85, 140, 180, 220, 275)          # degrees from CUT_CENTRE: poloidal planes with a fan of rays each


def rays():
    """Rays from the plasma boundary along its normal to the coil winding surface: a fan in each of a few poloidal planes
    (the tracing grid's nearest toroidal column), every second poloidal angle."""
    module = 2 * np.pi / fs.settings.nfp
    T, P, D = [], [], []
    for rel in RAY_PLANES:
        phi = np.mod(CUT_CENTRE + rel * DEG, 2 * np.pi)
        j = np.argmin(np.abs(P_TRACE[0] - np.mod(phi, module)))
        it = np.arange(0, N_TRACE[0] - 1, 2)
        T.append(T_TRACE[it, j]); D.append(D_CWS[it, j])
        P.append(P_TRACE[it, j] + np.floor(phi / module) * module)
    T, P, D = (np.concatenate(x) for x in (T, P, D))
    start = scale * np.asarray(fs_np.cartesian_position(np.ones_like(T), T, P))
    end = scale * np.asarray(fs_np.cartesian_position(1 + D, T, P))
    return dict(rays_start=start.astype(np.float32), rays_end=end.astype(np.float32),
                rays_phi=P.astype(np.float32), rays_theta=T.astype(np.float32))


if __name__ == "__main__":
    uniform = Stack(UNIFORM)
    out = plasma(uniform) | layers(uniform) | coils() | cws() | demo() | rays()
    out |= dict(d_cws=D_CWS.astype(np.float32))
    OUT.parent.mkdir(exist_ok=True)
    np.savez_compressed(OUT, **out)
    print(f"-> {OUT}: " + ", ".join(f"{k[:-4]} {len(out[k])}" for k in out if k.endswith("_end")))
