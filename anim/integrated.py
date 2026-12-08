"""Reduced-fidelity integrated design: the idea in one loop (slide "PhD (2022-2026)").

Design choices (three named sliders + many unnamed ones) -> reactor -> a set of reduced-fidelity models
-> one attractiveness bar, made up of one
segment per model -> the direction back to the choices. Then all choices move together and every segment fills.

Built from the defense's animation modules (~/defense/presentation/anim, imported, not copied): the reactor that
follows its design parameters (models.ModelScene), the sliders' value ranges and the made-up score / gradient-ascent
path of the three named choices (design.py), the arrow helper and the loop geometry (conclusion.py).
Everything shown is illustrative: the unnamed sliders and the per-model scores are made up.

Sections (one clip per click of the slide; render.sh copies each to videos/<section>.mp4):
  integrated_design       the loop builds up (choices, reactor, models, bar, direction back), then everything
                          moves together and the bar fills. No icons (author 2026-12-03).
  integrated_schema       requirement 1: choices -> reactor in focus, the rest dimmed
  integrated_models       requirement 2: models -> attractiveness in focus
  integrated_integration  requirement 3: the coupling arrows and the way back in focus
  integrated_all          everything back in full colour
    ./render.sh -qh 'integrated.py:IntegratedDesign@*'
"""
import sys
from pathlib import Path

import numpy as np

DEFENSE_ANIM = Path.home() / "defense" / "presentation" / "anim"
sys.path.insert(0, str(DEFENSE_ANIM))

from manim import *  # noqa: E402,F403

from style import TEXT, FONT, ACCENT, COIL, BLANKET, SUPPORT  # noqa: E402
from design import SLIDERS, OPT, BASE, ascent, fit  # noqa: E402
from models import ModelScene  # noqa: E402
from conclusion import arrow_path, LOOP_Y, LOOP_K, U_C  # noqa: E402

# ---- layout (frame units; visible slide x in +-8.9, y in +-4.33; y > ~2.1 is left free for the slide's bullets) ----
BOX = (-8.85, -4.75, LOOP_Y - 2.4, LOOP_Y + 2.4)            # the design choices: x0, x1, y0, y1
A_IN = ((-4.55, LOOP_Y), (-3.15, LOOP_Y))                   # choices -> reactor
A_OUT = ((3.15, LOOP_Y), (6.75, LOOP_Y))                    # reactor -> attractiveness
BACK_Y = 1.6                                                # the direction back: along the top, down onto the box
BAR_X, BAR_W, BAR_Y0, BAR_H = 7.45, 0.5, -3.65, 4.85        # attractiveness bar: centre x, width, bottom, height

# The three named choices (design.py's knobs) in English, their tracks in the box
NAMED = (("R", "size"), ("coil", "magnetic field"), ("blanket", "blanket"))
NAMED_X, NAMED_W, NAMED_Y = -8.5, 2.2, (0.4, -0.45, -1.3)  # track left end, length, track y (label above)
# Unnamed choices: a grid of small sliders (the rest of the design: shapes, materials, temperatures, ...)
SMALL_COLS, SMALL_ROWS = (-8.5, -7.2, -5.9), (-2.1, -2.5, -2.9, -3.3)
EXTRA_COL_X, EXTRA_ROWS = -5.9, (0.25, -0.15, -0.55, -0.95, -1.35)   # right of the named ones
SMALL_W, SMALL_R, NAMED_R = 0.85, 0.075, 0.13

# The models: name, colour of its dot and bar segment, its share of the bar (bottom to top)
MODELS = (("plasma", ManimColor("#d98c80"), 0.22),
          ("magnets", COIL, 0.2),
          ("neutronics", BLANKET, 0.2),
          ("structure", SUPPORT, 0.18),
          ("cost", ACCENT, 0.2))
GAP = 0.07

# ---- timing (seconds) ----
FADE, OPTIMISE_TIME, HOLD = 0.6, 7.0, 1.5
FOCUS_TIME, DIM = 0.7, 0.15

# The requirements (slide "PhD", clicks 3-6): which parts of the loop stay in full colour; the rest dims to DIM
ALL = ("box", "in", "reactor", "out", "models", "bar", "back")
FOCUS = (("schema", ("box", "in", "reactor")),           # 1 schema & parametrisation: choices -> reactor
         ("models", ("out", "models", "bar")),            # 2 models -> attractiveness
         ("integration", ("in", "out", "back")),          # 3 integration: the coupling arrows and the way back
         ("all", ALL))                                    # across all three

rng = np.random.default_rng(3)
N_SMALL = len(SMALL_COLS) * len(SMALL_ROWS) + len(EXTRA_ROWS)
SMALL_START = rng.uniform(0.1, 0.9, N_SMALL)
SMALL_END = np.clip(SMALL_START + rng.normal(0, 0.35, N_SMALL), 0.08, 0.92)
SMALL_WIGGLE = rng.normal(0, 0.12, N_SMALL)                 # a detour on the way (gradient paths are not straight)
# Per model: starting score, end score and how quickly it improves (exponent of the progress curve)
SUB_START = np.array([0.35, 0.5, 0.3, 0.55, 0.25])
SUB_END = np.array([0.97, 0.95, 0.96, 0.98, 0.93])
SUB_RATE = np.array([1.4, 0.8, 2.2, 1.0, 1.7])

PATH = ascent()                                             # design.py: gradient ascent of the named choices


def ease(t):
    return 1 - (1 - t) ** 2.2                               # fast first, then levelling off (as an optimiser)


class IntegratedDesign(ModelScene):
    ZOOM_SCALE = 0.8 * LOOP_K                               # the defense's loop size for the reactor

    def construct(self):
        self.setup_reactor()
        self.camera.screen_shift = LOOP_Y - U_C * LOOP_K        # reactor centred on the loop
        self.t = ValueTracker(0)                                # optimisation progress 0..1
        on = {k: ValueTracker(0) for k in ALL}
        self.on = on

        # reactor: fades in; its shape follows the named choices along design.py's ascent path
        draws = self.camera.draws
        self.camera.draws = lambda: [(kw, a * on["reactor"].get_value()) for kw, a in draws()]
        quads, lines = [m for m in self.mobjects if m.family_members_with_points()][:2]
        for sub in quads.family_members_with_points():
            sub.add_updater(lambda x: x.set_fill(opacity=x.get_fill_opacity() * on["reactor"].get_value()))
        for sub in lines.family_members_with_points():
            sub.add_updater(lambda x: x.set_stroke(opacity=x.get_stroke_opacity() * on["reactor"].get_value()))

        def follow(_):
            x = ease(self.t.get_value()) * (len(PATH) - 1)
            i = min(int(x), len(PATH) - 2)
            p = PATH[i] + (x - i) * (PATH[i + 1] - PATH[i])
            for k, v in zip(OPT, p):
                self.p[k].set_value(v)
        driver = Mobject()
        driver.add_updater(follow)
        self.add(driver)

        fixed = []
        fixed += self.choices_box()
        fixed += list(arrow_path(list(A_IN), on["in"]))
        fixed += list(arrow_path(list(A_OUT), on["out"]))
        mid = (A_OUT[0][0] + A_OUT[1][0]) / 2
        fixed += self.model_list(mid)
        fixed += self.bar()
        fixed += self.back_arrow()
        self.add_fixed_in_frame_mobjects(*fixed)
        self.wait(0.1, frozen_frame=False)

        # Click 1 (integrated_design): the loop builds up, then everything moves together, uphill
        self.next_section("integrated_design")
        for key in ALL:
            self.play(on[key].animate.set_value(1), run_time=FADE)
        self.wait(0.5)
        self.play(self.t.animate.set_value(1), run_time=OPTIMISE_TIME, rate_func=linear)
        self.wait(HOLD)

        # Clicks 3-6 (after the slide's CSS shrink on click 2): one requirement each, everything else dimmed;
        # then everything back. Each section starts on the previous one's last frame (the clips are stacked).
        for name, keep in FOCUS:
            self.next_section(f"integrated_{name}")
            self.play(*[on[k].animate.set_value(1 if k in keep else DIM) for k in ALL], run_time=FOCUS_TIME)
            self.wait(0.3)

    # ---- pieces (all fixed in frame) ----
    def choices_box(self):
        on = self.on["box"]
        x0, x1, y0, y1 = BOX
        box = RoundedRectangle(width=x1 - x0, height=y1 - y0, corner_radius=0.15, stroke_color=ACCENT, stroke_width=3)
        box.move_to([(x0 + x1) / 2, (y0 + y1) / 2, 0])
        box.add_updater(lambda m: m.set_stroke(opacity=on.get_value()))
        out = [box]
        for (key, name), y in zip(NAMED, NAMED_Y):
            lo, hi = SLIDERS[key][1]
            out += self.slider(NAMED_X, y, NAMED_W, NAMED_R, lambda key=key, lo=lo, hi=hi: (self.p[key].get_value() - lo) / (hi - lo))
            label = Text(name, font=FONT, font_size=24, color=TEXT)
            label.next_to([NAMED_X, y, 0], UP, buff=0.16, aligned_edge=LEFT)
            label.add_updater(lambda m: m.set_opacity(on.get_value()))
            out.append(label)
        spots = [(x, y) for y in SMALL_ROWS for x in SMALL_COLS] + [(EXTRA_COL_X, y) for y in EXTRA_ROWS]
        for i, (x, y) in enumerate(spots):
            def u(i=i):
                t = ease(self.t.get_value())
                return SMALL_START[i] + (SMALL_END[i] - SMALL_START[i]) * t + SMALL_WIGGLE[i] * np.sin(np.pi * t)
            out += self.slider(x, y, SMALL_W, SMALL_R, u, color=ManimColor("#e0a46a"))
        dots = Text("⋮", font=FONT, font_size=30, color=ACCENT).move_to([x1 - 0.35, y0 + 0.3, 0])
        dots.add_updater(lambda m: m.set_opacity(on.get_value()))
        out.append(dots)
        return out

    def slider(self, x, y, w, r, u, color=ACCENT):
        on = self.on["box"]
        track = Line([x, y, 0], [x + w, y, 0], color=GREY_B, stroke_width=4 if r > 0.1 else 3)
        track.add_updater(lambda m: m.set_stroke(opacity=on.get_value()))
        dot = Dot(radius=r, color=color)
        dot.add_updater(lambda m: m.move_to([x + np.clip(u(), 0, 1) * w, y, 0]).set_opacity(on.get_value()))
        return [track, dot]

    def model_list(self, mid):
        on = self.on["models"]
        out = []
        for i, (name, color, _) in enumerate(reversed(MODELS)):    # top to bottom, as the bar's segments
            y = LOOP_Y - 0.5 - 0.42 * i
            d = Dot(radius=0.09, color=color).move_to([mid - 1.0, y, 0])
            t = Text(name, font=FONT, font_size=22, color=TEXT).next_to(d, RIGHT, buff=0.15)
            d.add_updater(lambda m: m.set_opacity(on.get_value()))
            t.add_updater(lambda m: m.set_opacity(on.get_value()))
            out += [d, t]
        return out

    def bar(self):
        on = self.on["bar"]
        track = Rectangle(width=BAR_W, height=BAR_H, stroke_color=GREY_B, stroke_width=2, fill_opacity=0)
        track.move_to([BAR_X, BAR_Y0 + BAR_H / 2, 0])
        track.add_updater(lambda m: m.set_stroke(opacity=on.get_value()))
        label = Text("attractiveness", font=FONT, font_size=24, color=TEXT).next_to(track, DOWN, buff=0.15)
        label.add_updater(lambda m: m.set_opacity(on.get_value()))
        out = [track, label]
        shares = np.array([s for *_, s in MODELS])
        lows = BAR_Y0 + np.r_[0, np.cumsum(shares)[:-1]] * BAR_H
        n = len(MODELS)
        for i, (_, color, share) in enumerate(MODELS):
            def upd(m, i=i, color=color, share=share):
                t = self.t.get_value()
                s = SUB_START[i] + (SUB_END[i] - SUB_START[i]) * (1 - (1 - t) ** (1 + SUB_RATE[i]))
                lo = lows[i] + GAP / 2 * (i > 0)
                full = share * BAR_H - GAP / 2 * ((i > 0) + (i < n - 1))
                h = max(1e-3, full * s)
                m.become(Rectangle(width=BAR_W, height=h, stroke_width=0, fill_color=color, fill_opacity=on.get_value())
                         .move_to([BAR_X, lo + h / 2, 0]))
            seg = Rectangle(width=BAR_W, height=0.01, stroke_width=0)
            seg.add_updater(upd)
            out.append(seg)
        return out

    def back_arrow(self):
        on = self.on["back"]
        top = BAR_Y0 + BAR_H
        x_end, y_end = (BOX[0] + BOX[1]) / 2, BOX[3]
        pts = [(BAR_X, top + 0.1), (BAR_X, BACK_Y), (x_end, BACK_Y), (x_end, y_end)]
        return list(arrow_path(pts, on))
