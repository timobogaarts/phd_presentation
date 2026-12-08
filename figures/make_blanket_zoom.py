"""Zoomed poloidal cross-sections of paper 3's optimised blanket at the two low-space spots of the thesis figure
fig_8_poloidal_mesh_opt (red circles): phi = 0, theta = pi (inboard of the banana) and phi = pi/5, theta = 0.
Both spots lie on the stellarator-symmetry plane Z = 0, so each panel is split there: best uniform blanket (0.36 m +
0.25 m) above, optimised below; layers in the deck colours (anim/style.py), coil-winding surface grey, a small full
cross-section (plasma side) marks the zoom. Changes at the spot (along the normal) under each panel.
Data: figures/data/blanket_sections.npz (figures/extract_blanket_sections.py).
    ~/miniconda3/envs/thesis/bin/python figures/make_blanket_zoom.py  -> figures/blanket_zoom.svg (1728 x 780 px)
"""
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Polygon, Rectangle, Patch
from matplotlib.lines import Line2D

ROOT = Path(__file__).parent.parent
for f in (Path.home() / ".local/share/fonts").glob("FiraSans-*.otf"):
    font_manager.fontManager.addfont(str(f))
TEXT, MUTED, GRID = "#3d3330", "#8a7f7a", "#d8d0cc"
GOOD, BAD = "#4a8f3f", "#b33528"
plt.rcParams.update({"font.family": "Fira Sans", "font.size": 17, "text.color": TEXT, "axes.labelcolor": TEXT,
                     "xtick.color": TEXT, "ytick.color": TEXT, "axes.edgecolor": GRID, "svg.fonttype": "path",
                     "mathtext.fontset": "cm"})
# interfaces s = 1..9: plasma edge | gap | armour | first wall | breeding zone | support | VV front | shield | VV back
FW, BZ, SUP, VV, SH = "#dbc4bd", "#e8763c", "#a39790", "#cfc0c4", "#f2c84b"
BANDS = [(1, FW), (2, FW), (3, BZ), (4, SUP), (5, VV), (6, SH), (7, VV)]      # (index of inner interface, colour)
d = np.load(ROOT / "figures/data/blanket_sections.npz")
th = d["theta"]
N_TH = len(th)
SPOTS = [("phi0", np.pi, r"$\phi = 0,\ \theta = \pi$"), ("phi36", 0.0, r"$\phi = \pi/5,\ \theta = 0$")]
HALF_W = 0.95                                                                   # zoom half-width (m)

fig = plt.figure(figsize=(17.28, 7.8), dpi=100)
gs = fig.add_gridspec(1, 2, left=0.02, right=0.98, top=0.92, bottom=0.17, wspace=0.08)


def stack(ax, r, half):
    """Layers of one half of the cross-section: half 0 = theta in [0, pi], 1 = [pi, 2 pi] (mirror images: both spots
    lie on the stellarator-symmetry plane, so the halves meet exactly at Z = 0)."""
    m = (th <= np.pi + 1e-9) if half == 0 else (th >= np.pi - 1e-9)
    for j, col in BANDS:
        ax.add_patch(Polygon(np.r_[r[j][m], r[j + 1][m][::-1]], closed=True, fc=col, ec="none"))
    for j in range(1, 9):
        ax.plot(*r[j][m].T, color="white", lw=0.8)


for k, (key, th0, title) in enumerate(SPOTS):
    opt, uni, cws = d[f"opt_{key}"], d[f"uni_{key}"], d[f"cws_{key}"]
    ax = fig.add_subplot(gs[k])
    i0 = np.argmin(np.abs(th - th0))
    p0, pc = opt[0, i0], cws[np.argmin(np.abs(th - th0))]          # plasma edge, coil-winding surface at the spot
    c = 0.5 * (p0 + pc)
    half = 0.5 * abs(pc[0] - p0[0]) + 0.35
    h = half * 0.55
    xl, yl = (c[0] - half, c[0] + half), (c[1] - h, c[1] + h)
    ax.set_xlim(*xl); ax.set_ylim(*yl); ax.set_aspect("equal")
    zc = p0[1]                                                       # the symmetry plane (Z = 0)
    upper = 0 if opt[0, N_TH // 4, 1] > zc else 1                   # the half with Z > 0
    stack(ax, uni, upper); stack(ax, opt, 1 - upper)
    ax.add_patch(Polygon(opt[0], closed=True, fc="#f6f1ef", ec=MUTED, lw=1.2))   # plasma (the same in both)
    ax.plot(*cws.T, color=MUTED, lw=2.4)
    ax.axhline(zc, color=TEXT, lw=2.0)
    left = pc[0] < p0[0]                                             # layers grow leftwards (inboard) or rightwards
    tx = 0.97 if left else 0.03
    ha = "right" if left else "left"
    ax.text(tx, 0.96, "best uniform", transform=ax.transAxes, ha=ha, va="top", fontsize=19, fontweight="semibold",
            color=TEXT, bbox=dict(fc="white", ec="none", pad=2, alpha=0.9))
    ax.text(tx, 0.04, "optimised", transform=ax.transAxes, ha=ha, va="bottom", fontsize=19, fontweight="semibold",
            color=TEXT, bbox=dict(fc="white", ec="none", pad=2, alpha=0.9))
    ax.text(pc[0] + (0.05 if left else -0.05), zc - 0.45 * h, "coil-winding\nsurface", ha="left" if left else "right",
            va="top", fontsize=15, color=MUTED)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color(GRID)
    ax.set_title(title, fontsize=21, pad=8)
    # changes at the spot (thicknesses along the normal = interface distances at theta0)
    dist = lambda a, b, r: np.linalg.norm(r[b, i0] - r[a, i0])
    parts = [("breeding zone", dist(3, 4, opt) - dist(3, 4, uni)), ("shield", dist(6, 7, opt) - dist(6, 7, uni)),
             ("total", dist(0, 8, opt) - dist(0, 8, uni))]
    fmt = lambda v: f"{100 * v:+.0f} cm".replace("-", "\u2212")
    x0 = ax.get_position().x0
    txt = "     ".join(f"{n} {fmt(v)}" for n, v in parts)
    fig.text(0.5 * (ax.get_position().x0 + ax.get_position().x1), ax.get_position().y0 - 0.06, txt, ha="center", va="center", fontsize=19)
    # inset (plasma side): the full cross-section with the zoom box
    # inset in the empty gap between the stack and the coil-winding surface (upper half): the full cross-section
    gx = ax.transAxes.inverted().transform(ax.transData.transform([0.5 * (opt[8, i0, 0] + pc[0]), zc]))[0]
    ins = ax.inset_axes([gx - 0.11, 0.53, 0.22, 0.4])
    ins.fill(*opt[8].T, fc=SH, ec="none"); ins.fill(*opt[0].T, fc="white", ec=MUTED, lw=0.6)
    ins.plot(*cws.T, color=MUTED, lw=0.8)
    ins.add_patch(Rectangle((xl[0], yl[0]), 2 * half, 2 * h, fc="none", ec=BAD, lw=1.6))
    ins.set_aspect("equal"); ins.set_xticks([]); ins.set_yticks([]); ins.set_facecolor("white")
    for sp in ins.spines.values():
        sp.set_color(GRID)
handles = [Patch(fc=BZ, label="breeding zone"), Patch(fc=SH, label="shield"), Patch(fc=SUP, label="support"),
           Patch(fc=VV, label="vessel"), Patch(fc=FW, label="first wall"),
           Line2D([], [], color=MUTED, lw=2.0, label="coil-winding surface")]
fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False, fontsize=16, handlelength=1.6,
           bbox_to_anchor=(0.5, ax.get_position().y0 - 0.17))
fig.savefig(ROOT / "figures/blanket_zoom.svg", facecolor="white", bbox_inches="tight", pad_inches=0.05)
fig.savefig("/tmp/claude-1000/s/517666487158/scratchpad/blanket_zoom.png", facecolor="white", bbox_inches="tight", pad_inches=0.05)
print("wrote figures/blanket_zoom.svg")
