"""Extract poloidal cross-sections of paper 3's optimised blanket (thesis Ch. 6, fig. 8_poloidal_mesh) and of the best
uniform blanket (0.36 m breeding zone, 0.25 m shield; the thesis's comparison), for figures/make_blanket_zoom.py.

Uses the run's own geometry code (~/blanket_optimization/3d/post_process_functions.py: PostProcess3D, the layered flux
surface, s = 1 the plasma edge, s = 2..9 the layer interfaces: 4-5 breeding zone, 7-8 shield) and the coil-winding
surface (available_space_rz). Needs the old jax-sn of the thesis env; warp (GPU sweeps) is stubbed, not needed here.
    cd ~/blanket_optimization/3d && JAX_PLATFORMS=cpu ~/miniconda3/envs/thesis/bin/python \
        ~/phd_presentation/figures/extract_blanket_sections.py
-> figures/data/blanket_sections.npz: for each phi in PHIS: R, Z of the 9 interfaces (opt_*, uni_*) and of the coil-
   winding surface (cws_*), on N_THETA poloidal angles.
"""
import sys
from pathlib import Path
from unittest.mock import MagicMock
sys.modules["warp"] = MagicMock(); sys.modules["warp.jax_experimental"] = MagicMock()
RUN = Path.home() / "blanket_optimization/3d"
sys.path.insert(0, str(RUN))
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
from post_process_functions import PostProcess3D
from breeding_blanket_3d import BZShieldSettings, base_case_settings

OUT = Path(__file__).parent / "data/blanket_sections.npz"
PHIS = {"phi0": 0.0, "phi36": 2 * np.pi / 10}      # the thesis's two low-space spots (red circles)
N_THETA = 721
UNIFORM = (0.36, 0.25)

bz = BZShieldSettings.from_settings(base_case_settings)
opt = PostProcess3D.from_file(str(RUN / "third_run/iterations/x_193.npy"), 10, 10, bz)
np.save("/tmp/claude-1000/s/517666487158/scratchpad/uniform.npy", np.tile(UNIFORM, 100))
uni = PostProcess3D.from_file("/tmp/claude-1000/s/517666487158/scratchpad/uniform.npy", 10, 10, bz)
th = jnp.linspace(0, 2 * jnp.pi, N_THETA)
out = {"theta": np.asarray(th)}
for key, phi in PHIS.items():
    ph = jnp.full_like(th, phi)
    for name, pp in (("opt", opt), ("uni", uni)):
        rz = np.stack([np.asarray(pp.flux_surface.cylindrical_position(jnp.full_like(th, s), th, ph))[:, :2]
                       for s in range(1, 10)])                     # (9, N_THETA, 2)
        out[f"{name}_{key}"] = rz
        dbz, dsh, dtot = pp.interpolate_distances(jnp.array([np.pi, 0.0]), jnp.array([phi, phi]))
        print(name, key, "theta=pi,0: bz", np.round(np.asarray(dbz), 3), "shield", np.round(np.asarray(dsh), 3),
              "total", np.round(np.asarray(dtot), 3))
    out[f"cws_{key}"] = np.asarray(opt.available_space_rz(phi, N_THETA))[:, :2]
np.savez(OUT, **out)
print("wrote", OUT)
