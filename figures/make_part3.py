"""Figures for the Part III draft deck (part3.qmd), from the toy reactor of the cottax theory notebook VI.

Run in ~/miniconda3/envs/beerpy (networkx, matplotlib) with the current cottax source (the env's copy is older):
    PYTHONPATH=~/cottax/src JAX_PLATFORMS=cpu ~/miniconda3/envs/beerpy/bin/python figures/make_part3.py

Writes into figures/part3/:
  toy_graph_0..3.svg   the 13 models as a graph (same size, swap in place):
                       0 all models; 1 + the current loop; 2 + the power balance; 3 + the edges joining them into one loop
                       of 8 models, and the shield's root find
  toy_n2_list.svg      cottax's N2 of the toy, alphabetical
  toy_n2_sort.svg      the same in run order, its loops boxed (same size as _list)
  toy_n2_impurity.svg  with the Impurity model added: the loop grows from 8 to 10 (new rows' names in blue)
  recipe_{stated,cut,mdf,sand}.svg  the toy with a design problem (min magnet energy, peak field <= 13 T,
                       P_el >= 1000 MW, over R and B0) under cottax's architecture recipe: stated (one unresolved block),
                       cut (the loops cut, a fixed point inserted), MDF (nested in the optimiser), SAND (combined into it)
  process_tok_a.svg    the paper's tokamak matrix (graph_paper/figures/process_dsm/texture_tokamak.svg), panel (a) only
  process_tok_b.svg    panel (b) only (same size as _a)

The edges come from the models' declared inputs and outputs (toy_reactor.py, a verbatim copy of the notebook's models);
the loops are checked against networkx's strongly connected components. Node positions are hand-placed.
"""
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("svg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
import networkx as nx

HERE = Path(__file__).resolve().parent
OUT = HERE / "part3"
sys.path.insert(0, str(OUT))
import toy_reactor  # noqa: E402

for f in (HERE.parent / "fonts").glob("FiraSans-*.otf"):
    font_manager.fontManager.addfont(str(f))
plt.rcParams.update({"font.family": "Fira Sans", "svg.fonttype": "path"})

# ---- deck palette (custom.scss, anim/style.py) ----
TEXT, HEAD, GREY, LIGHT = "#3d3330", "#8f3e2e", "#b8aca6", "#e6ddd9"
RED, OCHRE, BLUE, ORANGE = "#b33528", "#c9a32f", "#005b96", "#c8823c"
# Discipline colours as in the loop of integrated.py (plasma, neutronics = blanket, magnets = coil, cost = accent)
PLASMA, NEUTRONICS, MAGNETS, COST, GEOM = "#d98c80", "#e8763c", "#a65e40", "#c8823c", "#a39790"

# ---- the graph from the declarations ----
name = lambda v: str(v).split("'")[1]
MODELS = {m.fn.__name__: m for m in toy_reactor.MODELS}   # the notebook's 13 (not Impurity)
reads = {n: [name(v) for v in m.inputs] for n, m in MODELS.items()}
writes = {n: [name(v) for v in m.outputs] for n, m in MODELS.items()}
producer = {v: n for n, vs in writes.items() for v in vs}
G = nx.DiGraph()
G.add_nodes_from(MODELS)
for n, vs in reads.items():
    for v in vs:
        p = producer.get(v)
        if p is not None and p != n:              # Shield reads its own unknown: a root find, not an edge
            G.add_edge(p, n, var=G.get_edge_data(p, n, {"var": []})["var"] + [v])
ROOT_FIND = [n for n, vs in reads.items() if set(vs) & set(writes[n])]
SCC = [c for c in nx.strongly_connected_components(G) if len(c) > 1]
LOOP = {"Current", "MHD", "Bootstrap", "Fusion", "Radiation", "Heating", "Confinement", "Transport"}
assert SCC == [LOOP] and ROOT_FIND == ["Shield"], (SCC, ROOT_FIND)

DISCIPLINE = {**{n: PLASMA for n in LOOP}, "WallLoad": NEUTRONICS, "Shield": NEUTRONICS, "Magnet": MAGNETS,
              "Plant": COST, "Geometry": GEOM}
LABEL = {"WallLoad": "Wall load"}

# The loops, edge by edge, with the quantity on the edge (the physics name of the variable)
CURRENT = [("Current", "MHD", "$I_p$"), ("MHD", "Bootstrap", r"$\beta_p$"), ("Bootstrap", "Current", r"$f_\mathrm{bs}$")]
POWER = [("Transport", "Fusion", "$T$"), ("Fusion", "Heating", r"$P_\alpha$"), ("Heating", "Confinement", r"$P_\mathrm{heat}$"),
         ("Confinement", "Transport", r"$\tau_E$"), ("Transport", "Radiation", "$T$"), ("Radiation", "Heating", r"$P_\mathrm{rad}$"),
         ("Heating", "Transport", r"$P_\mathrm{heat}$")]
JOIN = [("Transport", "MHD", "$T$"), ("Current", "Confinement", "$I_p$")]
for a, b, _ in CURRENT + POWER + JOIN:
    assert G.has_edge(a, b), (a, b)

# ---- graph figure ----
AT = {("Transport", "Radiation"): 0.72, ("Fusion", "Heating"): 0.3}
W, H = 19.2, 7.6                                   # inches: shown 1920 px wide on the slide
POS = {"Geometry": (1.3, 3.9),
       "Current": (4.4, 6.5), "MHD": (9.0, 6.9), "Bootstrap": (6.6, 5.1),
       "Confinement": (4.8, 2.2), "Transport": (9.4, 3.9), "Heating": (7.6, 0.8),
       "Fusion": (12.6, 3.0), "Radiation": (11.0, 1.2),
       "WallLoad": (15.6, 5.2), "Shield": (18.0, 5.2), "Magnet": (18.0, 2.4), "Plant": (15.6, 1.4)}
CURVE = {("Heating", "Transport"): -0.25, ("Transport", "Radiation"): 0.15, ("Fusion", "Heating"): 0.12,
         ("Bootstrap", "Current"): -0.2, ("Current", "MHD"): -0.12, ("Confinement", "Transport"): 0.12}


def graph(stage, path):
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
    boxes = {}
    if stage >= 3:                                 # the one loop: a soft region behind its 8 models
        ax.add_patch(FancyBboxPatch((3.35, 0.15), 10.55, 7.35, boxstyle="round,pad=0,rounding_size=0.6",
                                    fc="#f6efec", ec=HEAD, lw=2, ls=(0, (6, 4)), zorder=0))
        ax.text(13.75, 7.25, "one loop: 8 models", ha="right", va="top", fontsize=20, color=HEAD, weight="semibold")
    for n, (x, y) in POS.items():
        t = ax.text(x, y, LABEL.get(n, n), ha="center", va="center", fontsize=21, color=TEXT, zorder=5,
                    bbox=dict(boxstyle="round,pad=0.45,rounding_size=0.5", fc="white", ec=DISCIPLINE[n], lw=3))
        boxes[n] = t
    fig.canvas.draw()
    hi = {}
    if stage >= 1: hi.update({(a, b): (RED, l) for a, b, l in CURRENT})
    if stage >= 2: hi.update({(a, b): (ORANGE, l) for a, b, l in POWER})
    if stage >= 3: hi.update({(a, b): (BLUE, l) for a, b, l in JOIN})
    for a, b in G.edges:
        col, lab = hi.get((a, b), (None, None))
        faint = col is None
        arr = FancyArrowPatch(POS[a], POS[b], patchA=boxes[a].get_bbox_patch(), patchB=boxes[b].get_bbox_patch(),
                              connectionstyle=f"arc3,rad={CURVE.get((a, b), 0.0)}", arrowstyle="-|>",
                              mutation_scale=22 if not faint else 16, lw=3.2 if not faint else 1.3,
                              color=col or ("#d8cfcb" if a == "Geometry" else GREY), shrinkA=2, shrinkB=2,
                              zorder=3 if not faint else 1)
        ax.add_patch(arr)
        if lab:
            (x0, y0), (x1, y1) = POS[a], POS[b]
            r, f = CURVE.get((a, b), 0.0), AT.get((a, b), 0.5)    # f: where along the edge the label sits
            bend = 4 * f * (1 - f) * 0.5
            mx, my = x0 + f * (x1 - x0) + r * (y1 - y0) * bend, y0 + f * (y1 - y0) - r * (x1 - x0) * bend
            ax.text(mx, my, lab, ha="center", va="center", fontsize=22, color=col, zorder=4,
                    bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none"))
    if stage >= 3:                                 # the shield sizes itself: a root find on its own output
        x, y = POS["Shield"]
        ax.add_patch(FancyArrowPatch((x - 0.35, y + 0.36), (x + 0.35, y + 0.36), connectionstyle="arc3,rad=-1.6",
                                     arrowstyle="-|>", mutation_scale=20, lw=3, color=BLUE, zorder=3))
        ax.text(x - 0.2, y + 1.05, "root find:\ncoil heating = limit", ha="center", va="bottom", fontsize=17,
                color=BLUE, linespacing=1.1)
    fig.savefig(path, transparent=True)
    plt.close(fig)


for s in range(4):
    graph(s, OUT / f"toy_graph_{s}.svg")

# ---- who-feeds-whom matrices: cottax's own N2 (needs the current cottax: PYTHONPATH=~/cottax/src) ----
import cottax.assemblies.jax as cx  # noqa: E402
from cottax.consumers.visualization import render_matrix_svg  # noqa: E402
from cottax.consumers.visualization.xdsm import spell_plain  # noqa: E402

N2 = dict(font="Fira Sans", font_size=16, legend=False, bands=False)
reactor = cx.absolute.declare(*toy_reactor.MODELS).graph
with_impurity = cx.absolute.declare(*toy_reactor.MODELS, toy_reactor.Impurity).graph
alphabetical = sorted(reactor.definitions, key=lambda n: spell_plain(n).replace("solve(", "").lower())
FEEDBACK = '<style>.mark.fb{fill:%s}</style>' % RED     # feedback (below the diagonal, inside a loop) in red


def n2(graph, order, path, highlight=()):
    svg = render_matrix_svg(graph, order=order, **N2)
    svg = svg.replace("</svg>", FEEDBACK + "</svg>")
    for name in highlight:                          # the new rows' names in the deck's blue, bold
        svg = svg.replace(f'fill="#3d3330">{name}</text>', f'fill="{BLUE}" font-weight="700">{name}</text>')
    path.write_text(svg)


n2(reactor, alphabetical, OUT / "toy_n2_list.svg")
n2(reactor, "structure", OUT / "toy_n2_sort.svg")
n2(with_impurity, "structure", OUT / "toy_n2_impurity.svg", highlight=("WallLoad", "Impurity"))

# ---- the architecture recipe on the toy: a design problem, then cottax's MDF and SAND, step by step ----
from cottax.assemblies.jax import N, flat  # noqa: E402
from cottax.consumers.architectures.cut_rules import GaussSeidel  # noqa: E402
from cottax.core import Plan  # noqa: E402


@flat.inequality_constraint("field_margin")
def FieldLimit(peak_field):
    return peak_field - 13.0                        # T, at the coil


@flat.inequality_constraint("power_margin")
def PowerTarget(electric_power):
    return 1000.0 - electric_power                  # MW net


DESIGN = cx.absolute.optimise(minimise=flat.place("magnet_energy"),
                              design=(flat.place("major_radius"), flat.place("field_on_axis")),
                              subject_to=(FieldLimit, PowerTarget))
TOP = cx.absolute.node(N["Opt"])
stated = cx.absolute.declare(*toy_reactor.MODELS, FieldLimit, PowerTarget, {"Opt": DESIGN})


def steps(op, graph, out):
    """`op` expanded into the primitive ops it applies (Replace, Insert, Nest, Combine ...), each with the graph after
    it. Reads cottax's Composite._ops (private): for the figure only, to draw the recipe's intermediate states."""
    subs = op._ops(graph) if hasattr(op, "_ops") else None
    if not subs:
        graph = (Plan(graph) + op).graph
        out.append((op, graph))
        return graph
    for sub in subs:
        graph = steps(sub, graph, out)
    return graph


mdf_steps, sand_steps = [], []
steps(cx.absolute.mdf(TOP, GaussSeidel()), stated.graph, mdf_steps)
steps(cx.absolute.sand(TOP, GaussSeidel()), stated.graph, sand_steps)
kinds = lambda st: [type(o).__name__ for o, _ in st]
assert kinds(mdf_steps) == ["Replace", "Replace", "Insert", "Nest", "Nest"], kinds(mdf_steps)
assert kinds(sand_steps) == ["Replace", "Replace", "Insert", "Combine"], kinds(sand_steps)
RECIPE = {"stated": stated.graph, "cut": mdf_steps[2][1], "mdf": mdf_steps[-1][1], "sand": sand_steps[-1][1]}
docs = {k: render_matrix_svg(g, order="structure", name_column=190, **N2) for k, g in RECIPE.items()}
Wmax = max(d.size[0] for d in docs.values()); Hmax = max(d.size[1] for d in docs.values())
for k, d in docs.items():                           # one canvas for all four (top left), so they swap in place
    svg = re.sub(r'width="\d+" height="\d+" viewBox="0 0 \d+ \d+"',
                 f'width="{Wmax:.0f}" height="{Hmax:.0f}" viewBox="0 0 {Wmax:.0f} {Hmax:.0f}"', str(d), count=1)
    (OUT / f"recipe_{k}.svg").write_text(svg.replace("</svg>", FEEDBACK + "</svg>"))
print("recipe ops, MDF:", [repr(o)[:60] for o, _ in mdf_steps])
print("recipe ops, SAND:", [repr(o)[:60] for o, _ in sand_steps])

# ---- the paper's PROCESS tokamak matrix, one panel per file (same viewBox size, so they swap in place) ----
src = (Path.home() / "graph_paper/figures/process_dsm/texture_tokamak.svg").read_text()
for tag, x0 in (("a", 2.0), ("b", 282.0)):
    svg = re.sub(r'width="[\d.]+" height="[\d.]+" viewBox="[^"]+"', f'width="760" height="760" viewBox="{x0} 2 258 258"',
                 src, count=1)
    (OUT / f"process_tok_{tag}.svg").write_text(svg)
print("written:", sorted(p.name for p in OUT.glob("*.svg")))
