"""Animation for "Gradient-based blanket design optimisation": breeding-zone and shield thickness (m) over (phi, theta)
along the real SLSQP path of paper 3 (thesis Ch. 6; ~/blanket_optimization/3d/third_run), with the objective, the
tritium breeding ratio and the maximum edge fast flux traced underneath, limits dashed.

figures/data/blanket_path.npz:
  path (193, 10, 10, 2)  control points (breeding zone, shield) of the accepted iterates x_1..x_193 (from the defense's
                         anim/data/blanket_opt.npz; the last equals third_run/iterations/x_193.npy)
  start (10, 10, 2)      the optimiser's start, theta_0_0 (uniform 0.5 m + 0.2 m; feasible)
  objective, tbr, ffn_ks (194,)  start + each iterate, from the f_values_*.npy of the evaluation whose theta equals x_i:
                         objective, TBR (= constraint + 1.2), KS aggregate of (edge fast flux / 1e14 - 1), alpha = 50
  period                 one field period (2 pi / 5)
The maximum edge fast flux is shown as 1e14 (1 + KS) (KS ~ the max, within log(n)/alpha). SLSQP's first step jumps to an
infeasible design (shield ~0, flux ~100x the limit), then climbs back: objective 7.95 -> 4.93, as in the thesis.
Thickness = periodic cubic B-spline of the control points (as jax-sbgeom's periodic_bspline). Timing: half constant
speed in design space, half constant per iteration. Writes videos/blanket_thickness.mp4 (1728 x 780, the slide's
figure box) and its last frame figures/blanket_thickness_last.png.
    ~/miniconda3/envs/thesis/bin/python figures/make_blanket_anim.py
"""
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path(__file__).parent.parent
for f in (Path.home() / ".local/share/fonts").glob("FiraSans-*.otf"):
    font_manager.fontManager.addfont(str(f))
TEXT, GRID, MUTED = "#3d3330", "#d8d0cc", "#8a7f7a"
OBJ, TBR, FFN, BAD = "#3d3330", "#4a8f3f", "#c8823c", "#b33528"
plt.rcParams.update({"font.family": "Fira Sans", "font.size": 17, "text.color": TEXT, "axes.labelcolor": TEXT,
                     "xtick.color": TEXT, "ytick.color": TEXT, "axes.edgecolor": GRID, "mathtext.fontset": "cm"})
d = np.load(ROOT / "figures/data/blanket_path.npz")
period = float(d["period"])
path = np.concatenate([d["start"][None], d["path"]], 0).astype(float)      # (194, 10, 10, 2)
objective, tbr = d["objective"], d["tbr"]
ffn = 1e14 * (1 + d["ffn_ks"])
N = len(path) - 1                                                           # 193 iterations


def basis(x, n, per):
    u = np.mod(x, per) / (per / n)
    j = np.floor(u).astype(int)
    f = u - j
    w = np.stack([(1 - f) ** 3, 3 * f**3 - 6 * f**2 + 4, -3 * f**3 + 3 * f**2 + 3 * f + 1, f**3], -1) / 6.0
    out = np.zeros((len(x), n))
    np.add.at(out, (np.arange(len(x))[:, None], (j[:, None] + np.arange(4)) % n), w)
    return out


TH = np.linspace(0, 2 * np.pi, 161)
PH = np.linspace(0, period, 161)
BT, BP = basis(TH, 10, 2 * np.pi), basis(PH, 10, period)
thick = lambda c: BT @ c @ BP.T                                             # (theta, phi)

# timing: progress u in [0, N] (iterate index, fractional); half design-space distance, half iteration count
FPS, MOVE = 30, 11.0
seg = np.linalg.norm(np.diff(path.reshape(len(path), -1), axis=0), axis=1)
s = 0.5 * np.r_[0, np.cumsum(seg)] / seg.sum() + 0.5 * np.arange(N + 1) / N
ts = np.r_[np.zeros(FPS), np.linspace(0, 1, int(MOVE * FPS)), np.ones(2 * FPS)]
progress = np.interp(ts, s, np.arange(N + 1))

fig = plt.figure(figsize=(17.28, 7.8), dpi=100)
top = fig.add_gridspec(1, 2, left=0.055, right=0.95, top=0.92, bottom=0.42, wspace=0.32)
bot = fig.add_gridspec(1, 3, left=0.055, right=0.985, top=0.31, bottom=0.075, wspace=0.28)
LIM = {0: (0.0, 0.6), 1: (0.0, 0.3)}
meshes = []
for k, name in enumerate(["Breeding zone", "Shield"]):
    ax = fig.add_subplot(top[k])
    m = ax.pcolormesh(PH, TH, thick(path[0][..., k]), cmap="coolwarm", vmin=LIM[k][0], vmax=LIM[k][1], shading="gouraud")
    meshes.append(m)
    ax.set_title(name, fontsize=20, fontweight="semibold", pad=8)
    ax.set_xlabel(r"$\phi$", fontsize=21, labelpad=-4); ax.set_ylabel(r"$\theta$", fontsize=21)
    ax.set_xticks([0, period / 2, period], ["0", r"$\pi/5$", r"$2\pi/5$"])
    ax.set_yticks([0, np.pi, 2 * np.pi], ["0", r"$\pi$", r"$2\pi$"])
    cb = fig.colorbar(m, ax=ax, pad=0.02, fraction=0.05)
    cb.set_label("thickness (m)", fontsize=16); cb.outline.set_visible(False)
counter = fig.text(0.5, 0.965, "", ha="center", va="center", fontsize=18, color=MUTED)

# traces: (title, values, colour, limit, infeasible side, log, y range)
TRACES = [("objective", objective, OBJ, None, None, False, (0, 8.5)),
          ("tritium breeding ratio", tbr, TBR, 1.2, "below", False, (1.05, 1.32)),
          ("max. edge fast flux (m$^{-2}$s$^{-1}$)", ffn, FFN, 1e14, "above", True, (3e13, 3e16))]
lines, dots = [], []
it = np.arange(N + 1)
for k, (title, y, c, lim, bad, log, yr) in enumerate(TRACES):
    ax = fig.add_subplot(bot[k])
    ax.set_xlim(0, N); ax.set_ylim(*yr)
    if log:
        ax.set_yscale("log")
    if lim is not None:
        ax.axhline(lim, color=BAD, lw=1.6, ls=(0, (5, 4)), zorder=2)
        ax.axhspan(*((yr[0], lim) if bad == "below" else (lim, yr[1])), color=BAD, alpha=0.07, lw=0, zorder=1)
        if bad == "below":
            ax.text(N, lim, "target ", color=BAD, fontsize=14, ha="right", va="bottom")
        else:                                       # left: the curve ends on the limit at the right
            ax.text(4, lim, " limit", color=BAD, fontsize=14, ha="left", va="top")
    ax.plot(it, y, color=GRID, lw=1.2, zorder=2)                   # the whole run, faint
    ln, = ax.plot([], [], color=c, lw=2.4, zorder=3)
    dt, = ax.plot([], [], "o", color=c, ms=7, zorder=4)
    lines.append(ln); dots.append(dt)
    ax.set_title(title, fontsize=17, loc="left", fontweight="semibold", pad=6)
    ax.set_xlabel("iteration", fontsize=15, labelpad=1)
    ax.tick_params(labelsize=14)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def at(y, u, log=False):
    i = min(int(u), N - 1); a = u - i
    if log:
        return np.exp((1 - a) * np.log(y[i]) + a * np.log(y[i + 1]))
    return (1 - a) * y[i] + a * y[i + 1]


with tempfile.TemporaryDirectory() as tmp:
    for n, u in enumerate(progress):
        i = min(int(u), N - 1); a = u - i
        c = (1 - a) * path[i] + a * path[i + 1]
        for k in range(2):
            meshes[k].set_array(thick(c[..., k]).ravel())
        for (title, y, col, lim, bad, log, yr), ln, dt in zip(TRACES, lines, dots):
            yu = at(y, u, log)
            ln.set_data(np.r_[it[:i + 1], u], np.r_[y[:i + 1], yu])
            dt.set_data([u], [yu])
        counter.set_text(f"iteration {round(u)} / {N}")
        fig.savefig(f"{tmp}/f{n:04d}.png", facecolor="white")
    fig.savefig(ROOT / "figures/blanket_thickness_last.png", facecolor="white")
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-framerate", str(FPS), "-i", f"{tmp}/f%04d.png",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", str(ROOT / "videos/blanket_thickness.mp4")],
                   check=True)
print("wrote videos/blanket_thickness.mp4 and figures/blanket_thickness_last.png")
