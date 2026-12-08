"""HELIAS 5-B with the stellarator pre-process inside the graph (processax's examples/helias_5b_coupled.py: jax-sbgeom's
coil set and plasma boundary are inputs; the winding-pack width and the coil current are sized inside the one graph),
shown step by step on cottax's interactive page, as figures/make_process_steps.py does for PROCESS:

    0  provenance   the declared machine, models in the order written (costs last)
    1  structure    the same graph sorted to run order, each strongly connected component boxed
    2  MDA          every cycle cut and closed by a fixed point (study.arrange(c, "MDA"))
    3  MDF          the design problem on top: optimiser outside, MDA inside (study.arrange(c, "MDF"))

Groups two keys deep, one colour per subsystem; the pre-process (jax-sbgeom) keeps one colour of its own. Writes
figures/process_steps/process_steps_helias_coupled.html; opens on frame 0, steps like the PROCESS pages (the same KEYS
script: inside the deck, reveal's fragments step it).

processax (last commit 2026-11-26) needs the cottax from before 2026-11-27 (cottax.core.driven), and jax-sbgeom, pint,
pyvmcon: the fullcoupling env has those (processax's own .venv points at the missing process_port env):

    git -C ~/cottax archive 4cf51a9^ src | tar -x -C <dir>
    cd ~/processax && JAX_PLATFORMS=cpu PYTHONPATH=$(ls -d $PWD/packages/*/src | tr '\n' ':')<dir>/src \
        ~/miniconda3/envs/fullcoupling/bin/python ~/phd_presentation/figures/make_coupled_steps.py
"""

from __future__ import annotations

import ast
from pathlib import Path

import cottax.assemblies.jax as cx
from cottax.consumers.visualization import TERRACOTTA, PlainFormat, by_namespace
from cottax.consumers.visualization.interactive import VIEWS
from cottax.consumers.visualization.matrix import NAMES_CSS as N2_NAMES, colour_toggle, n2_view
from cottax.consumers.visualization.page import Pictures, page
from cottax.consumers.visualization.sequencing import graph_drawn
from cottax.consumers.visualization.xdsm_html import NAMES_CSS as XDSM_NAMES, xdsm_view
from processax.process import study

HERE = Path(__file__).resolve().parent
OUT = HERE / "process_steps"
EXAMPLE = Path.home() / "processax" / "examples" / "helias_5b_coupled.py"
_BY_NAME = by_namespace(2)
PRE = "pre-process (jax-sbgeom)"


def GROUPS(path):
    """Two keys deep, except the pre-process (`stellarator.config`: jax-sbgeom's coil and boundary models), lifted to an
    outermost group of its own so that it can keep a colour of its own (cottax pins colours by outermost group)."""
    g = _BY_NAME(path)
    return (PRE,) if g and tuple(g[:2]) == ("stellarator", "config") else g

FORMAT = PlainFormat(getattr(cx, "notation", None))      # older cottax (the one processax needs) has none
STYLE = TERRACOTTA
PREPROCESS = "#a3238e"                                 # the pre-process (Part I's geometry): magenta, no other group uses it


def keys_script() -> str:
    """make_process_steps.py's KEYS (keys forwarded to reveal inside the deck), read without importing it (it needs ~/PROCESS)."""
    tree = ast.parse((HERE / "make_process_steps.py").read_text())
    return next(n.value.value for n in tree.body if isinstance(n, ast.Assign) and n.targets[0].id == "KEYS")


def provenance(graph) -> list:
    last = {n for n in graph.nodes if (GROUPS(n) or ())[:1] == ("costs",)}
    return [n for n in graph.nodes if n not in last] + [n for n in graph.nodes if n in last]


def colours(graphs) -> dict:
    tops = dict.fromkeys(GROUPS(n)[0] for g in graphs for n in g.nodes if GROUPS(n))
    cols = {t: STYLE.groups[i % len(STYLE.groups)] for i, t in enumerate(t for t in tops if t != PRE)}
    cols[PRE] = PREPROCESS
    return cols


def steps(c) -> list:
    g = c.declare(top=False).graph
    mda = study.arrange(c, "MDA").graph
    mdf = study.arrange(c, "MDF").graph
    from cottax.core.maths.dependencies import Dependencies
    cycles = [k for k in Dependencies.of(g).components if len(k) > 1]
    return [
        ("Provenance", f"{len(g.nodes)} nodes in the order written", g, provenance(g)),
        ("Structure: strongly connected components",
         f"{len(cycles)} cycles, sizes {[len(k) for k in cycles]}", g, "structure"),
        ("MDA: cycles cut and closed", f"{len(mda.nodes)} nodes", mda, "structure"),
        ("MDF: optimiser outside, MDA inside", f"{len(mdf.nodes)} nodes", mdf, "structure"),
    ]


def main() -> None:
    c = study.load(EXAMPLE)
    frames_in = steps(c)
    for label, tip, *_ in frames_in:
        print(f"  {label}: {tip}")
    cols = colours([f[2] for f in frames_in])
    print("  groups:", list(cols))
    pictures, frames, before = Pictures(), [], None
    for label, tip, g, order in frames_in:
        node = graph_drawn(g)
        drawn = [n2_view(node, pictures, before, style=STYLE, formatter=FORMAT, order=order, groups=GROUPS, colours=cols),
                 xdsm_view(g, pictures, before, blocks=True, formatter=FORMAT, style=STYLE)]
        frames.append({"label": label, "tip": tip, "views": drawn})
        before = node
    toggles = [("names", "Names", True, XDSM_NAMES + N2_NAMES), colour_toggle(STYLE, True)]
    stem = "process_steps_helias_coupled"
    doc = page(pictures.svgs, frames, style=STYLE, views=[VIEWS[v] for v in ("n2", "xdsm")], toggles=toggles,
               note="← → step · drag to pan · ctrl+scroll to zoom · hover a box", write=True, file_name=stem,
               outdir=str(OUT))
    path = Path(doc.path)
    text = path.read_text()
    first = "let frame = FRAMES.length - 1"
    assert first in text, "cottax's page script changed: cannot open on frame 0"
    path.write_text(text.replace(first, "let frame = 0").replace("</body>", keys_script() + "</body>"))
    print(f"{path}  {path.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
