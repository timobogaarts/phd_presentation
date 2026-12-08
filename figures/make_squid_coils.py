"""SQuID coil fast flux for the slide "Benchmark: SQuID" (thesis Ch. 5, paper2 fig. 14, restyled, fewer lines).

figures/data/squid_coil_flux.npz: the coil fast flux along the five coils of a half module, extracted with the
create_total_figure function of ~/stellarator_paper/figures/fig_16_coil_fluxes/squid_geometry_exp_model.ipynb (env
jaxsbgeom) from OpenMC (statepoint.100.h5) and the deterministic runs tc_36g_p2, tc_4g_p1, tc_4g_p2.
Writes squid_coils_36.svg: OpenMC (dotted) vs 36 groups, p = 2 (solid).
    ~/miniconda3/envs/thesis/bin/python figures/make_squid_coils.py
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D

OUT = Path(__file__).parent
for f in (Path.home() / ".local/share/fonts").glob("FiraSans-*.otf"):
    font_manager.fontManager.addfont(str(f))
TEXT, GRID = "#3d3330", "#d8d0cc"
plt.rcParams.update({"font.family": "Fira Sans", "font.size": 17, "text.color": TEXT, "axes.labelcolor": TEXT,
                     "xtick.color": TEXT, "ytick.color": TEXT, "axes.edgecolor": GRID, "svg.fonttype": "path",
                     "mathtext.fontset": "cm"})
COILS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]
d = np.load(OUT / "data/squid_coil_flux.npz")


def fig(model, label, name):
    f, ax = plt.subplots(figsize=(7.6, 5.0))
    f.subplots_adjust(left=0.11, right=0.98, top=0.93, bottom=0.14)
    for i, c in enumerate(COILS):
        ax.plot(d["openmc_s"][i], d["openmc_f"][i] / 1e12, ":", color=c, lw=1.8)
        ax.plot(d[model + "_s"][i], d[model + "_f"][i] / 1e12, "-", color=c, lw=2.4)
    ax.set_xlim(0, 1); ax.set_ylim(0, 7.2)
    ax.set_xlabel("position along coil"); ax.set_ylabel(r"coil fast flux ($10^{12}$ m$^{-2}$ s$^{-1}$)")
    ax.grid(alpha=0.35, color=GRID)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(handles=[Line2D([0], [0], color=TEXT, ls=":", lw=1.8, label="OpenMC"),
                       Line2D([0], [0], color=TEXT, ls="-", lw=2.4, label=label)],
              loc="upper left", frameon=True, framealpha=1, edgecolor="none")
    f.savefig(OUT / name, transparent=True)
    print("wrote", name)


fig("g36", "jax-sn, 36 groups", "squid_coils_36.svg")
for k in ("g36", "g4p1", "g4p2"):
    print(k, "max ratio to OpenMC per coil:", np.round(d[k + "_f"].max(1) / d["openmc_f"].max(1), 2))
