"""Forward vs reverse mode: why the cost of derivatives grows with n for one and with m for the other
(slide "Forward and reverse mode").

An optimisation needs the gradients of the objective f and of the constraints g with respect to the design theta.
theta in R^n (n = 11 cells) -> three stages (parametrisation, models, attractiveness) -> [f, g, h] (m = 3 cells). The
Jacobian (m x n grid, right; rows grad f, grad g, grad h) is built three ways, with a pass counter:
  grad_free      starts on the design loop exactly as the slide before leaves it (a still of integrated_design's last frame,
                 shrunk; the slide shows this clip 50 px lower, .clip-down, which LOOP_C accounts for), with its labels
                 theta in R^n and [f, g, h] in R^m. The feedback arrow fades, the parts become the chain: the choices box
                 -> the theta column; reactor, models and attractiveness bar -> icons above the three stages; one
                 evaluation runs through it (gradient-free: no Jacobian yet)
  grad_setup     the Jacobian and the pass counter appear; a single evaluation runs through the chain
  grad_fd        finite differences: nudge theta_j, re-run, the change of the outputs -> column j; n passes (base evaluation not counted)
  grad_jvp       forward mode: a tangent e_j rides along with the evaluation -> exact column j; n passes
  grad_vjp       reverse mode: one evaluation (intermediate values kept), then per output one pass back from
                 a 1 there -> all of that row at once; m + 1 passes
(The slide's last click shows the thesis figure gradient_comp instead of a plot of passes vs n.)
Captions are on the slide (over the clip's empty top band), not in the clip.
    ./render.sh -qh 'gradients.py:Gradients@*'
"""
from pathlib import Path

import numpy as np
from PIL import Image
from manim import *  # noqa: F403

from style import TEXT, FONT, ACCENT, ELECTRON, SUPPORT, FIELD

# Workaround (Manim 0.22 + Pillow 13): the camera builds its empty canvas for ImageMobjects with
# Image.fromarray(np.zeros((h, w)), mode="RGBA"), which Pillow 13 rejects. Make that one call an empty RGBA image.
import manim.camera.camera as _cam  # noqa: E402


class _PIL:
    def __getattr__(self, name):
        return getattr(Image, name)

    @staticmethod
    def fromarray(a, mode=None):
        if mode == "RGBA" and a.ndim == 2:
            return Image.new("RGBA", (a.shape[1], a.shape[0]))
        return Image.fromarray(a) if mode is None else Image.fromarray(a, mode)


_cam.Image = _PIL()

N, M = 11, 3                                # design variables, outputs (objective + constraints)
CELL, GAP = 0.38, 0.05
P = CELL + GAP                              # cell pitch
Y0 = -1.7                                   # centre line of the chain
TH_X, TAN_X = -8.1, -7.5                    # theta column, tangent column (JVP)
STAGES = (("u_1", "parametrisation", -5.45), ("u_2", "models", -3.15), ("u_3", "attractiveness", -0.85))
# (stage names echo the loop on the "PhD" slide: design choices -> reactor -> models -> attractiveness)
BOX_W, BOX_H = 1.9, 1.3
F_X = 0.95                                  # the output column [f, g, h]
OUT_NAMES = ("f", "g", "h")                # objective, inequality, equality constraint (as the slide formula)
J_X0 = 2.75                                 # x of the Jacobian's first column
PATH = (TAN_X + 0.45, F_X - 0.45)           # where a pass travels (x)
FD_C, JVP_C, VJP_C = ManimColor("#8a7f7a"), ACCENT, ELECTRON
VAL = np.random.default_rng(3).uniform(0.35, 1.0, (M, N))     # made-up Jacobian entries (fill opacity)


# The loop (slide "Integrated design: an optimisation problem"): integrated.py's last frame, as the slide shows it shrunk
# (CSS .shrink: translate(470px, -245px) scale(0.55)), in this clip's units: 108 px per unit, and this clip 50 px lower.
STILL = Path(__file__).resolve().parents[1] / "figures" / "integrated_design_last.png"
LOOP_S = 0.55
LOOP_C = np.array([470 / 108, (245 + 50) / 108])            # where the loop's centre lands here
# Parts of the loop (integrated.py units, x0, x1, y0, y1) and where each one goes in the chain
CROPS = {"box": (-8.95, -4.65, -3.95, 0.97), "reactor": (-3.0, 3.1, -3.3, 0.45),
         "models": (3.75, 5.95, -3.9, -1.8), "bar": (7.15, 7.75, -3.72, 1.27)}
ICON_H, ICON_Y = 1.05, Y0 + BOX_H / 2 + 0.2 + 1.05 / 2      # icons above the stages
LAB_TH, LAB_OUT = (0.62, 0.36), (8.006, 0.214)                 # the slide's labels (.fig-lab) in this clip's units


def loop_xy(x, y):
    return np.array([*(LOOP_C + LOOP_S * np.array([x, y])), 0])


def loop_part(x0, x1, y0, y1):
    """The part of the still inside a box (integrated.py units), placed where the slide shows it."""
    im = Image.open(STILL).convert("RGBA")
    k = im.width / config.frame_width
    box = (round((x0 + config.frame_width / 2) * k), round((config.frame_height / 2 - y1) * k),
           round((x1 + config.frame_width / 2) * k), round((config.frame_height / 2 - y0) * k))
    m = ImageMobject(np.array(im.crop(box)))
    m.height = LOOP_S * (y1 - y0)
    return m.move_to(loop_xy((x0 + x1) / 2, (y0 + y1) / 2))


def cell(x, y, color=FIELD, fill=0.0):
    return Square(CELL, stroke_color=color, stroke_width=2.5, fill_color=color, fill_opacity=fill).move_to([x, y, 0])


def column(x, k, color=FIELD):
    return VGroup(*[cell(x, Y0 + ((k - 1) / 2 - i) * P, color) for i in range(k)])


def jac_xy(i, j):
    return np.array([J_X0 + j * P, Y0 + ((M - 1) / 2 - i) * P, 0])


class Gradients(Scene):
    def construct(self):
        theta = column(TH_X, N, TEXT)
        th_lab = MathTex(r"\theta \in \mathbb{R}^n", color=TEXT, font_size=42).next_to(theta, UP, buff=0.25)
        th_lab.align_to(theta, LEFT)
        boxes, names = VGroup(), VGroup()
        for tex, name, x in STAGES:
            b = RoundedRectangle(corner_radius=0.15, width=BOX_W, height=BOX_H, stroke_color=TEXT, stroke_width=3,
                                 fill_color=WHITE, fill_opacity=1).move_to([x, Y0, 0])
            boxes.add(b)
            names.add(VGroup(MathTex(tex, color=TEXT, font_size=44).move_to(b.get_center() + 0.15 * UP),
                             Text(name, font=FONT, color=SUPPORT, font_size=16).move_to(b.get_center() + 0.38 * DOWN)))
        xs = [PATH[0]] + [x for _, _, x in STAGES] + [PATH[1]]
        arrows = VGroup(*[Arrow([a + (BOX_W / 2 if i else 0), Y0, 0], [b - (BOX_W / 2 if i < 3 else 0), Y0, 0],
                                buff=0.05, color=FIELD, stroke_width=4, max_tip_length_to_length_ratio=0.25)
                          for i, (a, b) in enumerate(zip(xs[:-1], xs[1:]))])
        out = column(F_X, M, TEXT)
        out_names = VGroup(*[MathTex(s, color=TEXT, font_size=34).next_to(c, RIGHT, buff=0.12)
                             for s, c in zip(OUT_NAMES, out)])
        out_lab = MathTex(r"\in \mathbb{R}^m", color=TEXT, font_size=42).next_to(out, UP, buff=0.25)
        jac = VGroup(*[cell(*jac_xy(i, j)[:2]) for i in range(M) for j in range(N)])
        jac_lab = MathTex(r"m \times n", color=TEXT, font_size=40).next_to(jac, UP, buff=0.3)
        row_names = VGroup(*[MathTex(r"\nabla_\theta " + s, color=TEXT, font_size=34)
                             .next_to(jac[i * N + N - 1], RIGHT, buff=0.2) for i, s in enumerate(OUT_NAMES)])
        cnt_lab = Text("passes", font=FONT, color=SUPPORT, font_size=26).move_to([F_X, -3.85, 0])
        cnt = Integer(0, color=TEXT, font_size=64).next_to(cnt_lab, UP, buff=0.12)
        boxes.set_z_index(1)
        names.set_z_index(2)
        self.boxes, self.out, self.jac = boxes, out, jac

        # ---------------- gradient-free: the loop becomes the chain ----------------
        self.next_section("grad_free")
        still = ImageMobject(np.array(Image.open(STILL).convert("RGBA")))
        still.height = LOOP_S * config.frame_height
        still.move_to(loop_xy(0, 0))
        lab_th = MathTex(r"\boldsymbol\theta \in \mathbb{R}^n", color=TEXT, font_size=34).move_to([*LAB_TH, 0])
        lab_out = MathTex(r"[f, g, h] \in \mathbb{R}^m", color=TEXT, font_size=33).move_to([*LAB_OUT, 0])
        parts = {k: loop_part(*v) for k, v in CROPS.items()}
        self.add(still, lab_th, lab_out)
        self.wait(0.2)
        self.add(*parts.values())                                    # same pixels on top: no visible change
        self.play(FadeOut(still), run_time=0.6)                      # arrows and the feedback go
        moves = [parts[k].animate.scale(ICON_H / parts[k].height).move_to([x, ICON_Y, 0])   # images: move and
                 for k, (_, _, x) in zip(("reactor", "models", "bar"), STAGES)]            # scale only (no morphing)
        box_part = parts["box"]
        self.play(*moves,
                  FadeOut(box_part, target_position=theta.get_center(), scale=0.5),
                  FadeIn(theta, run_time=1.0),
                  FadeTransform(lab_th, th_lab), FadeTransform(lab_out, VGroup(out_lab, out_names)),
                  run_time=1.6)
        self.play(LaggedStart(*[GrowArrow(a) for a in arrows], lag_ratio=0.25),
                  LaggedStart(*[FadeIn(VGroup(b, n)) for b, n in zip(boxes, names)], lag_ratio=0.3),
                  FadeIn(out), run_time=1.2)
        self.play(self.run_pass(FD_C), run_time=1.4)                 # one evaluation: all a gradient-free method uses
        self.play(out.animate.set_fill(TEXT, 0.25), run_time=0.3)
        self.wait(0.5)

        # ---------------- gradient-based: the Jacobian ----------------
        self.next_section("grad_setup")
        self.play(FadeIn(jac), FadeIn(jac_lab), FadeIn(row_names), FadeIn(cnt_lab), FadeIn(cnt),
                  out.animate.set_fill(opacity=0), run_time=0.6)
        self.play(self.run_pass(FD_C), run_time=1.4)
        self.play(out.animate.set_fill(TEXT, 0.25), ChangeDecimalToValue(cnt, 1), run_time=0.3)
        self.wait(0.5)

        # ---------------- finite differences ----------------
        self.next_section("grad_fd")
        h = MathTex(r"+h", color=FD_C, font_size=34).next_to(theta[0], LEFT, buff=0.1)
        self.play(ChangeDecimalToValue(cnt, 0), run_time=0.3)   # counted as n (the base evaluation left out, author)
        for j in range(N):
            rt = self.speed(j)
            hi = theta[j].copy().set_fill(FD_C, 0.8).set_stroke(FD_C)
            self.play(FadeIn(hi), FadeIn(h) if j == 0 else h.animate.next_to(theta[j], LEFT, buff=0.1),
                      run_time=0.25 * rt)
            self.play(self.run_pass(FD_C), run_time=rt)
            self.fill_column(j, FD_C, rt, FadeOut(hi), ChangeDecimalToValue(cnt, j + 1))
        self.play(FadeOut(h), run_time=0.3)
        self.wait(0.6)

        # ---------------- forward mode (JVP) ----------------
        self.next_section("grad_jvp")
        tangent = column(TAN_X, N, FIELD)
        tan_lab = MathTex(r"e_j", color=JVP_C, font_size=36).next_to(tangent[0], RIGHT, buff=0.1)
        self.play(jac.animate.set_fill(opacity=0).set_stroke(FIELD), ChangeDecimalToValue(cnt, 0),
                  FadeIn(tangent), run_time=0.6)
        for j in range(N):
            rt = self.speed(j, ramp=(0.5,))
            one = tangent[j].copy().set_fill(JVP_C, 1).set_stroke(JVP_C)
            self.play(FadeIn(one), FadeIn(tan_lab) if j == 0 else tan_lab.animate.next_to(tangent[j], RIGHT, buff=0.1),
                      run_time=0.25 * rt)
            self.play(self.run_pass(FD_C, tangent=JVP_C), run_time=rt)
            self.fill_column(j, JVP_C, rt, FadeOut(one), ChangeDecimalToValue(cnt, j + 1))
        self.wait(0.6)

        # ---------------- reverse mode (VJP) ----------------
        self.next_section("grad_vjp")
        self.play(jac.animate.set_fill(opacity=0).set_stroke(FIELD), ChangeDecimalToValue(cnt, 0),
                  FadeOut(tangent), FadeOut(tan_lab), out.animate.set_fill(opacity=0), run_time=0.6)
        # one evaluation; the intermediate values are kept (dots on the arrows between the stages)
        kept = VGroup(*[Dot(a.get_center() + 0.32 * UP, radius=0.09, color=FD_C) for a in arrows[1:3]])
        self.play(self.run_pass(FD_C), run_time=1.4)
        self.play(FadeIn(kept, scale=0.5), out.animate.set_fill(TEXT, 0.25), ChangeDecimalToValue(cnt, 1),
                  run_time=0.5)
        for i in range(M):
            rt = 1.5 if i == 0 else 1.1
            seed = VGroup(out[i].copy().set_fill(VJP_C, 1).set_stroke(VJP_C),
                          MathTex("1", color=WHITE, font_size=30).move_to(out[i]))
            seed.set_z_index(3)
            self.play(FadeIn(seed), run_time=0.3 * rt)
            self.play(self.run_pass(VJP_C, back=True), run_time=1.2 * rt)
            row = theta.copy()
            for j, c in enumerate(row):
                c.set_fill(VJP_C, VAL[i, j]).set_stroke(VJP_C)
            self.play(FadeIn(row), run_time=0.3 * rt)
            self.play(row.animate.rotate(PI / 2).move_to((jac_xy(i, 0) + jac_xy(i, N - 1)) / 2),
                      FadeOut(seed), ChangeDecimalToValue(cnt, i + 2), run_time=0.8 * rt)
            for j in range(N):
                jac[i * N + j].set_fill(VJP_C, VAL[i, j]).set_stroke(VJP_C)
            self.remove(row)
        self.wait(0.8)

    @staticmethod
    def speed(j, ramp=(1.3, 0.45)):
        """Run time of pass j: the first ones from `ramp`, then the rest rattles through (~0.3 s per column).
        Finite differences: one column at reading pace, the second already speeding up; forward mode (same idea, a
        tangent instead of a nudge): fast from the start (author 2026-12-07)."""
        return ramp[j] if j < len(ramp) else 0.18

    def fill_column(self, j, color, rt, *extra):
        """The output column (the change of [f, g]) moves into column j of the Jacobian."""
        col = self.out.copy()
        for i, c in enumerate(col):
            c.set_fill(color, VAL[i, j]).set_stroke(color)
        self.play(col.animate.move_to((jac_xy(0, j) + jac_xy(M - 1, j)) / 2), *extra, run_time=0.45 * rt)
        for i in range(M):
            self.jac[i * N + j].set_fill(color, VAL[i, j]).set_stroke(color)
        self.remove(col)

    def run_pass(self, color, tangent=None, back=False):
        """One pass along the chain: a dot travels (backwards for a VJP) and each stage lights up as it passes."""
        a, b = (PATH[1], PATH[0]) if back else PATH
        line = Line([a, Y0, 0], [b, Y0, 0])
        dots = [Dot(radius=0.13, color=color).move_to(line.get_start())]
        if tangent is not None:
            dots.append(Dot(radius=0.13, color=tangent).move_to(line.get_start() + 0.32 * DOWN))
        for d in dots:
            d.z_index = 5
        order = self.boxes[::-1] if back else self.boxes
        flashes = [b.animate(rate_func=there_and_back).set_fill(tangent or color, 0.35) for b in order]
        moves = [MoveAlongPath(d, line.copy().shift(d.get_center() - line.get_start()), rate_func=linear)
                 for d in dots]
        return AnimationGroup(*[Succession(m, FadeOut(d, run_time=0.01)) for m, d in zip(moves, dots)],
                              LaggedStart(*flashes, lag_ratio=0.6))
