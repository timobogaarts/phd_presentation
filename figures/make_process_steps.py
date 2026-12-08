"""PROCESS (the cottax port in ~/PROCESS) shown step by step on cottax's interactive page:
one slider, four frames, each with an N2 and an XDSM:

    0  provenance   the declared machine, models in the order written (costs last)
    1  structure    the same graph sorted to run order, each strongly connected component boxed
    2  MDA          every cycle cut and closed by a fixed point (study.mda_plan)
    3  MDF          the design problem on top: optimiser outside, MDA inside (study.block_plan)

Same choices as ~/graph_paper/figures/process_dsm/generate_process_dsm.py (groups two keys
deep, one colour per subsystem, costs last in provenance order). Writes
figures/process_steps/process_steps_<machine>.html. The page opens on frame 0; arrow keys step.

    cd ~/PROCESS && JAX_PLATFORMS=cpu PYTHONPATH=$HOME/PROCESS:$HOME/jaxgraph/src \\
        ~/miniconda3/envs/beerpy/bin/python ~/phd_presentation/figures/make_process_steps.py
"""

from __future__ import annotations

import os
from pathlib import Path

import cottax.assemblies.jax as cx
from cottax.consumers.visualization import TERRACOTTA, PlainFormat, by_namespace
from cottax.consumers.visualization.interactive import VIEWS
from cottax.consumers.visualization.matrix import NAMES_CSS as N2_NAMES, colour_toggle, n2_view
from cottax.consumers.visualization.page import Pictures, page
from cottax.consumers.visualization.sequencing import graph_drawn
from cottax.consumers.visualization.xdsm_html import NAMES_CSS as XDSM_NAMES, xdsm_view
from functional_process import configurations
from functional_process.cottax import study

OUT = Path(__file__).resolve().parent / "process_steps"
MACHINES = {"tokamak": "low_aspect_ratio_DEMO", "stellarator": "stellarator_helias"}
GROUPS = by_namespace(2)
FORMAT = PlainFormat(cx.notation)
STYLE = TERRACOTTA

KEYS = """
<script>
// Standalone: the keys step the frames. Inside the deck (an iframe): the keys stay the deck's (sent on to reveal,
// even after a click in the page); the mouse steps the frames with the page's own buttons.
(function () {
  const step = act => {
    for (const host of document.querySelectorAll('.cx-wrap')) {
      const b = (host.shadowRoot || host).querySelector(`[data-act="${act}"]`);
      if (b && !b.disabled) { b.click(); return true; }
    }
    return false;
  };
  const inDeck = window.parent !== window;
  document.addEventListener('keydown', e => {
    const act = {ArrowRight: 'next', ArrowLeft: 'prev', PageDown: 'next', PageUp: 'prev', ' ': 'next'}[e.key];
    if (!act) return;
    e.preventDefault();
    if (inDeck) window.parent.postMessage(JSON.stringify({method: act}), '*');
    else step(act);
  });
})();
</script>
"""


def provenance(graph) -> list:
    """Binding order with the costs subsystem moved last (as in the paper)."""
    last = {n for n in graph.nodes if (GROUPS(n) or ())[:1] == ("costs",)}
    return [n for n in graph.nodes if n not in last] + [n for n in graph.nodes if n in last]


def colours(graphs) -> dict:
    tops = dict.fromkeys(GROUPS(n)[0] for g in graphs for n in g.nodes if GROUPS(n))
    return {t: STYLE.groups[i % len(STYLE.groups)] for i, t in enumerate(tops)}


def steps(name: str) -> list[tuple[str, str, object, object]]:
    """(label, tooltip, graph, N2 order) per frame."""
    c = configurations.load(name)
    declared = cx.absolute.declare(c.machine)
    g = declared.graph
    mda = study.mda_plan(declared).graph
    mdf = study.block_plan(c, "MDF", {}, []).graph
    cycles = [k for k in g.graph.components if len(k) > 1]
    return [
        ("Provenance", f"{len(g.nodes)} nodes in the order written", g, provenance(g)),
        ("Structure: strongly connected components",
         f"{len(cycles)} cycles, sizes {[len(k) for k in cycles]}", g, "structure"),
        ("MDA: cycles cut and closed", f"{len(mda.nodes)} nodes", mda, "structure"),
        ("MDF: optimiser outside, MDA inside", f"{len(mdf.nodes)} nodes", mdf, "structure"),
    ]


def build(machine: str, name: str, cols: dict) -> Path:
    pictures, frames, before = Pictures(), [], None
    views = ("n2", "xdsm")
    for label, tip, g, order in steps(name):
        node = graph_drawn(g)
        drawn = [n2_view(node, pictures, before, style=STYLE, formatter=FORMAT, order=order,
                         groups=GROUPS, colours=cols),
                 xdsm_view(g, pictures, before, blocks=True, formatter=FORMAT, style=STYLE)]
        frames.append({"label": label, "tip": tip, "views": drawn})
        before = node
    toggles = [("names", "Names", True, XDSM_NAMES + N2_NAMES), colour_toggle(STYLE, True)]
    stem = f"process_steps_{machine}"
    doc = page(pictures.svgs, frames, style=STYLE, views=[VIEWS[v] for v in views],
               toggles=toggles, note="← → step · drag to pan · ctrl+scroll to zoom · hover a box",
               write=True, file_name=stem, outdir=str(OUT))
    path = Path(doc.path)
    text = path.read_text()
    first = "let frame = FRAMES.length - 1"
    assert first in text, "cottax's page script changed: cannot open on frame 0"
    text = text.replace(first, "let frame = 0").replace("</body>", KEYS + "</body>")
    path.write_text(text)
    return path


if __name__ == "__main__":
    os.chdir(Path.home() / "PROCESS")            # the port reads its inputs relative to it
    declared = [cx.absolute.declare(configurations.load(n).machine).graph for n in MACHINES.values()]
    cols = colours(declared)
    for m, n in MACHINES.items():
        p = build(m, n, cols)
        print(f"{p}  {p.stat().st_size / 1e6:.1f} MB")
