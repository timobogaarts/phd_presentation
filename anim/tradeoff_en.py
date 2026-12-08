"""English version of the defense's speed/accuracy chart (~/defense/presentation/anim: formula_sim.py, method.py).

Slide "Part II – models: neutronics" (from the author's PowerPoint mockup, 2026-12-07). The defense's chart pieces
are imported unchanged (nothing copied, defense repo untouched); only their Dutch words are swapped:
  sneller -> faster, nauwkeuriger -> more accurate, formule -> analytical (the mockup's "Analytics"; DRAFT).
The chart is scaled and moved right, so the bullets fit on the left.

TradeOffEN sections (one per click, in step with the bullets):
  tradeoff_mc        the axes, then Monte Carlo (top left) with its icon (accurate)
  tradeoff_analytic  the analytical model (bottom right) with its icons (fast, a direction), the dashed trade-off line
  tradeoff_goal      the green region: fast and accurate enough for design (empty)
Needs the defense's anim/data/ and the `defense` conda env (Manim CE).

    ./render.sh -qh 'tradeoff_en.py:TradeOffEN@*'
"""
import sys
from pathlib import Path

DEFENSE_ANIM = Path.home() / "defense" / "presentation" / "anim"
sys.path.insert(0, str(DEFENSE_ANIM))

import tradeoff  # noqa: E402  (defense module; formula_sim calls tradeoff.label at build time, so patch it first)

EN = {"sneller": "faster", "nauwkeuriger": "more accurate", "formule": "analytical"}
_label = tradeoff.label
tradeoff.label = lambda text, *a, **k: _label(EN.get(text, text), *a, **k)

from manim import *  # noqa: E402
from formula_sim import (F, chart, chart_parts, chart_names, marker, mc_panel, formula_panel, coil_fills,  # noqa: E402
                         MC_UV, FORMULA_UV, THUMB)
from neutron_sim import PANEL_X  # noqa: E402

SCALE, SHIFT = 0.74, np.array([3.55, -0.35, 0])     # the chart, right of the bullets (slide x ~ 700..1880 px)


class TradeOffEN(Scene):
    def construct(self):
        left, right = mc_panel(-PANEL_X), formula_panel()
        ml = marker(left, coil_fills(left, F["coil_mc"])).scale(THUMB).move_to(chart.at(*MC_UV))
        mr = marker(right, coil_fills(right, F["coil_formula"])).scale(THUMB).move_to(chart.at(*FORMULA_UV))
        axes, line, region = chart_parts()
        names, rows = chart_names()
        Group(ml, mr, *names, *rows, axes, line, region).scale(SCALE, about_point=ORIGIN).shift(SHIFT)

        self.next_section("tradeoff_mc")
        self.play(FadeIn(axes), run_time=0.8)
        self.play(FadeIn(ml, scale=0.6), FadeIn(names[0]), FadeIn(rows[0], scale=1.3), run_time=0.8)
        self.wait(0.5)

        self.next_section("tradeoff_analytic")
        self.play(FadeIn(mr, scale=0.6), FadeIn(names[1]), FadeIn(rows[1], scale=1.3), run_time=0.8)
        self.play(Create(line), run_time=1.0)
        self.wait(0.5)

        self.next_section("tradeoff_goal")
        self.play(FadeIn(region), run_time=1.0)
        self.wait(0.5)
