"""Slide version of the thesis figure gradient_comp (slide "Forward and reverse mode", last click).

Same data and the same per-N summary as ~/phdthesis/figures/introduction/gradient_comp/generate_grad_data.py (median
over converged seeds, hollow marker where every seed hit the cap), restyled for the deck: Fira Sans, the animation's
colours (finite differences in the forward-mode orange, AD in the reverse-mode blue), labels at the line ends instead
of a legend, and the gap between finite differences and AD marked with an arrow: that gap *is* forward vs reverse mode
(no shading: the table on the slide carries the comparison, author 2026-12-07).
Three stages, identical in size and axes (hidden lines are drawn invisibly, so the bounding box is the same), shown one
after the other in the same place on the slide "Forward and reverse mode":
  gradient_comp_slide_1.svg  gradient-free only
  gradient_comp_slide_2.svg  + finite differences
  gradient_comp_slide.svg    + AD and the marked gap
Run in the thesis env:  ~/miniconda3/envs/thesis/bin/python figures/make_gradient_comp.py
"""
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA = Path.home() / "phdthesis/figures/introduction/gradient_comp/data.npz"
from matplotlib import font_manager
for f in (Path.home() / ".local/share/fonts").glob("FiraSans-*.otf"):   # user fonts: not in matplotlib's cache
    font_manager.fontManager.addfont(str(f))
TEXT, AD, FD, DE, GRID = "#3d3330", "#005b96", "#c8823c", "#b33528", "#d8d0cc"
plt.rcParams.update({"font.family": "Fira Sans", "font.size": 15, "text.color": TEXT, "axes.labelcolor": TEXT,
                     "xtick.color": TEXT, "ytick.color": TEXT, "axes.edgecolor": TEXT, "svg.fonttype": "path"})


def summary(costs, ok):
    """Median over converged seeds; all DNF -> median of all run seeds (flagged). As in the thesis script."""
    med, conv, have = [], [], []
    for row, k in zip(costs, ok):
        run = np.isfinite(row)
        if not run.any():
            med.append(np.nan); conv.append(False); have.append(False); continue
        good = k & run
        med.append(np.median(row[good] if good.any() else row[run])); conv.append(bool(good.any())); have.append(True)
    return np.array(med), np.array(conv), np.array(have)


d = np.load(DATA)
N = d["N"]


def plot(stage, name):
    full = stage >= 3
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    curves = {}
    for key, c, m, lab in (("de", DE, "^", "gradient-free"), ("lbfgs_fd", FD, "s", "finite differences"),
                           ("lbfgs_ad", AD, "o", "AD (reverse mode)")):
        med, conv, have = summary(d[key + "_cost"], d[key + "_ok"])
        have &= N <= 200                                   # the slide stops at n = 200
        curves[key] = (med, have)
        a = float(stage >= {"de": 1, "lbfgs_fd": 2, "lbfgs_ad": 3}[key])   # not yet shown: drawn invisibly (same bbox)
        ax.plot(N[have], med[have], "-", color=c, lw=2.4, zorder=2, alpha=a)
        ax.plot(N[conv & have], med[conv & have], m, color=c, ms=8, zorder=3, alpha=a)
        miss = ~conv & have
        ax.plot(N[miss], med[miss], m, mfc="white", mec=c, mew=2, ms=8, zorder=3, alpha=a)
        i = np.where(have)[0][-1]
        ax.annotate(lab, (N[i], med[i]), xytext=(10, -4 if key != "de" else 4), textcoords="offset points",
                    color=c, fontsize=16, fontweight="semibold", va="center", alpha=a)

    # the gap between finite differences and AD: forward vs reverse scaling
    k = int(np.where(N == 200)[0][0])
    lo, hi = curves["lbfgs_ad"][0][k], curves["lbfgs_fd"][0][k]
    ax.annotate("", (N[k], lo * 1.25), (N[k], hi / 1.25),
                arrowprops=dict(arrowstyle="<|-|>", color=TEXT, lw=2, mutation_scale=18, alpha=float(full)), zorder=4)
    ax.text(N[k] / 1.12, lo * 4.2, f"forward vs\nreverse mode\n×{hi / lo:.0f}", ha="right", va="center",
            fontsize=16, fontweight="semibold", color=TEXT, linespacing=1.15, alpha=float(full))

    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(2, 200 * 1.08); ax.set_ylim(1e1, 4e7)
    ax.set_xlabel("number of design variables n"); ax.set_ylabel("function evaluations")
    ax.grid(True, which="major", color=GRID, lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    out = Path(__file__).with_name(name)
    fig.savefig(out, bbox_inches="tight", transparent=True)
    print("wrote", out, f"(ratio at n=200: {hi / lo:.0f})")
    plt.close(fig)


plot(1, "gradient_comp_slide_1.svg")
plot(2, "gradient_comp_slide_2.svg")
plot(3, "gradient_comp_slide.svg")
