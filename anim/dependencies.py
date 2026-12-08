"""Part III opening and recipe, in one picture language: models as boxes (name on top, what they read listed left,
what they write right; physics symbols, the toy reactor's models, figures/part3/toy_reactor.py, a few inputs left out).

Story: context first (the design loop's reactor is many models; the conventional way runs them in a hand-chosen order
inside one loop around everything), then what the declarations give (arrows from reads/writes, the one real loop), then
the architecture recipe on the same boxes.

Sections (one clip per click; render.sh copies each to videos/<section>.mp4). Numbers: the 13-model toy, plain fixed
point (scratchpad giant.py / rev.py at the notebook's design point): sorted order converges, f_bs -> 0.239 (88 sweeps,
1144 model runs; the graph's schedule: 693); reversed order: f_bs 0.40, 0.34, 0.13, 0.30, 0.25, 0.57, 0.09, 0.75,
0.04, 5.18, then the confinement model fails (log of a negative number).
  Slide "Running the models" (opens on figures/integrated_design_last.png, dep_open's first frame to the pixel)
    (on this slide the models are name-only tiles: what they read and write is the next slide's reveal)
    dep_open     a box around the models step (arrow reactor -> attractiveness, legend); the picture fades, the box
                 becomes the function the optimiser needs: theta -> [ ? ] -> f, g, the legend dots inside
    need_models  the ? goes, the legend dots grow into the models (one discipline's
                 colour each; plasma -> four models, neutronics -> two; cost has no model here, its dot fades)
    conv_loop    the usual way: an order by hand (numbered 1..8, no arrows: nobody draws them); the function's box
                 becomes one loop around everything: run 1..8, again, until nothing changes; f_bs settles (converged)
    conv_reverse the same models in the reverse order: f_bs swings, reaches 5.18, and a model fails
  Slide "What they read and write" (opens on the numbered sorted-by-hand state, the loop gone)
    ans_edges    every write joins a read of the same name; reads before their write (in this order) show red
    ans_hidden   a write hidden inside a body (s.a = ...): no arrow; nothing can order by it
    ans_sort     (the hidden write gone) the boxes sort: a chain, and three that cannot be ordered: one arrow points back
    ans_block    those three become one block: run, solve, run
  Slide "The recipe" (opens on ans_block's end)
    rec_opt      the optimiser closes one more loop, around everything (the design loop of Part II)
    rec_cut      cut the loop: bootstrap reads an assumed beta_p^, and beta_p^ = beta_p must hold (residual r)
    rec_mdf      solve inside: the block solves r = 0 for every optimiser step
    rec_sand     constrain outside: the block dissolves; the optimiser sets beta_p^ and holds r = 0 as a constraint

    ./render.sh -qh 'dependencies.py:Dependencies@*'
"""
from pathlib import Path

import numpy as np
from PIL import Image
from manim import *  # noqa: F403

from style import TEXT, HEADING, ACCENT, FONT, ION, ELECTRON  # noqa: E402

# Workaround (Manim 0.22 + Pillow 13), as in gradients.py: the camera's empty RGBA canvas for ImageMobjects.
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

STILL = Path(__file__).resolve().parents[1] / "figures" / "integrated_design_last.png"   # 1024 x 416, the clip's aspect
STILL_PX = (1024, 416)
MODELS_BOX_PX = ((664, 254), (846, 392))              # the still's models step: arrow reactor -> attractiveness + legend
# the still's legend dots (pixel centre, measured; radius 4 px), top to bottom: cost, structure, neutronics, magnets, plasma
LEGEND_PX = {"cost": (701.1, 301.1), "structure": (701.1, 321.3), "neutronics": (701.0, 341.4),
             "magnets": (701.1, 361.7), "plasma": (701.1, 381.6)}
LEGEND_C = {"cost": "#cc8237", "structure": "#a1978b", "neutronics": "#e57638", "magnets": "#a95a43", "plasma": "#dc887e"}


def px(p):
    """A pixel of the still -> frame coordinates (the still fills the frame)."""
    return np.array([(p[0] / STILL_PX[0] - 0.5) * config.frame_width, (0.5 - p[1] / STILL_PX[1]) * config.frame_height, 0])


GREY = ManimColor("#b8aca6")
PLASMA, NEUTRONICS, MAGNETS, GEOM = (ManimColor(c) for c in ("#d98c80", "#e8763c", "#a65e40", "#a39790"))
LOOPC = ManimColor("#8a7f7a")                         # the design loop's arrow (as in the integrated-design figure)
FILL = ManimColor("#fbf8f6")

# name -> (colour, reads, writes); symbols in LaTeX. A read nobody among the models writes is an input (grey).
MODELS = {"Geometry": (GEOM, (r"R", r"a", r"\kappa"), (r"V", r"A_\mathrm{w}", r"\varepsilon")),
          "Current": (PLASMA, (r"I_\mathrm{cd}", r"f_\mathrm{bs}"), (r"I_p",)),
          "MHD": (PLASMA, (r"T", r"B_0", r"I_p"), (r"\beta_p",)),
          "Bootstrap": (PLASMA, (r"\varepsilon", r"\beta_p"), (r"f_\mathrm{bs}",)),
          "Fusion": (PLASMA, (r"T", r"V"), (r"P_\mathrm{fus}", r"P_\mathrm{n}")),
          "Wall load": (NEUTRONICS, (r"P_\mathrm{n}", r"A_\mathrm{w}"), (r"\Gamma_\mathrm{n}",)),
          "Shield": (NEUTRONICS, (r"\Gamma_\mathrm{n}",), (r"\Delta",)),
          "Magnet": (MAGNETS, (r"R", r"\Delta", r"B_0", r"j"), (r"B_\mathrm{max}",)),
          "Power balance": (PLASMA, (r"P_\mathrm{fus}", r"I_p"), (r"T",)),       # the new model (click 5)
          "Cost": (ManimColor("#cc8237"), (r"\Delta", r"B_\mathrm{max}"), (r"C",))}  # the legend's cost
SOURCE = {"Geometry": "structure", "Current": "plasma", "MHD": "plasma", "Bootstrap": "plasma", "Fusion": "plasma",
          "Wall load": "neutronics", "Shield": "neutronics", "Magnet": "magnets", "Cost": "cost"}
# (from, to, quantity, level): level = how far below a row a same-row arrow is routed (0 forward skips, 1-2 back)
EDGES = (("Geometry", "Fusion", r"V", 0), ("Geometry", "Wall load", r"A_\mathrm{w}", 0),
         ("Geometry", "Bootstrap", r"\varepsilon", 0), ("Current", "MHD", r"I_p", 0), ("MHD", "Bootstrap", r"\beta_p", 0),
         ("Bootstrap", "Current", r"f_\mathrm{bs}", 1), ("Fusion", "Wall load", r"P_\mathrm{n}", 0),
         ("Wall load", "Shield", r"\Gamma_\mathrm{n}", 0), ("Shield", "Magnet", r"\Delta", 0),
         ("Fusion", "Power balance", r"P_\mathrm{fus}", 0), ("Current", "Power balance", r"I_p", 0),
         ("Power balance", "Fusion", r"T", 1), ("Power balance", "MHD", r"T", 2),
         ("Shield", "Cost", r"\Delta", 0), ("Magnet", "Cost", r"B_\mathrm{max}", 0))
PRODUCED = {e[2] for e in EDGES}

W, LINE, HEAD = 2.5, 0.37, 0.56                      # box width, a symbol's line, the name's band (frame units)
# The slide shows only the clip's middle 1920 of 2304 px (full-bleed crop on a 16:9 window): keep content in |x| < 8.1.
FN_X, FN_TOP, FN_BOT = 5.85, 1.3, -2.9                # the function box theta -> F -> f, g (half width, top, bottom)
SCATTER = {"Bootstrap": (-3.3, 0.55), "Magnet": (0.1, 0.45), "Current": (3.4, 0.6),           # tile centres: a loose
           "Cost": (-4.4, -0.95), "Geometry": (-1.5, -0.9), "MHD": (1.3, -0.75),            # cluster of three rows
           "Power balance": (4.3, -1.05),
           "Wall load": (-3.6, -2.3), "Fusion": (-0.3, -2.2), "Shield": (2.8, -2.35)}
XS5 = (-6.4, -3.2, 0.0, 3.2, 6.4)
TOP1, TOP2 = 1.8, -0.75                               # the two rows' top edges
HAND = ("Geometry", "Current", "MHD", "Bootstrap", "Fusion", "Power balance", "Wall load", "Shield", "Magnet")
HAND_XY = [(x, TOP1) for x in XS5] + [(x, TOP2) for x in (-4.8, -1.6, 1.6, 4.8)]
SORTED_XY = {"Geometry": (XS5[1], TOP1), "Wall load": (XS5[2], TOP1), "Shield": (XS5[3], TOP1), "Magnet": (XS5[4], TOP1),
             "Current": (XS5[0], TOP2), "MHD": (XS5[1], TOP2), "Bootstrap": (XS5[2], TOP2), "Fusion": (XS5[3], TOP2),
             "Power balance": (XS5[4], TOP2)}
SORTED = ("Geometry", "Current", "MHD", "Bootstrap", "Fusion", "Power balance", "Wall load", "Shield", "Magnet", "Cost")
LOOP5 = ("Current", "MHD", "Bootstrap", "Fusion", "Power balance")
OPT_XY = (XS5[0], TOP1)                               # the optimiser takes the free first place of the top row
FB_X, FB_Y, FB_XL = 7.95, -3.72, -7.95                # the design loop's return path (right, bottom, left)
# slide "What they read and write"
BOX_S = 0.95
ARR_S = 0.88                                          # the full boxes at the graph's places (GRAPH_XY)                                          # declared boxes, 3 x 3 in the tiles' rows and columns
GRID_XY = {"Bootstrap": (-4.6, 1.95), "Magnet": (0.0, 1.95), "Current": (4.6, 1.95),
           "Cost": (-5.7, -0.3), "Geometry": (-1.9, -0.3), "MHD": (1.9, -0.3), "Power balance": (5.7, -0.3),
           "Wall load": (-4.6, -2.3), "Fusion": (0.0, -2.3), "Shield": (4.6, -2.3)}
PILL_W, PILL_H = 2.3, 0.62                            # the graph's nodes: name only
GRAPH_XY = {"Geometry": (-6.3, -2.7), "Bootstrap": (-5.9, -0.45), "Current": (-3.8, 1.2), "MHD": (-0.6, 0.05),
            "Power balance": (3.1, 1.1), "Fusion": (0.0, -1.75), "Wall load": (3.0, -3.05), "Shield": (5.6, -2.5),
            "Magnet": (4.4, -0.65), "Cost": (6.6, 1.15)}
LAB_FLIP = {("Fusion", "Wall load"), ("Wall load", "Shield"), ("Fusion", "Power balance"), ("Power balance", "Fusion")}                                    # arrows whose label goes on the other side
LAB_NUDGE = {("Fusion", "Power balance"): (-0.62, -0.72)}                                      # (writer, reader) -> (dx, dy), a label's last nudge
BEND = {("Geometry", "Wall load"): 0.5, ("Fusion", "Power balance"): 0.5, ("Power balance", "Fusion"): 0.5,
        ("Current", "Power balance"): -0.4, ("Bootstrap", "Current"): 0.3, ("Geometry", "Bootstrap"): 0.2,
        ("Power balance", "MHD"): 0.55, ("Current", "MHD"): 0.3, ("Shield", "Cost"): 0.5, ("Magnet", "Cost"): -0.3}       # arc angle (rad); + bends right of travel
CW, CH, N2_TOP = 1.7, 0.64, 1.9 
# XDSM view: slots reserved for the optimiser (0) and the fixed point (2), so nothing moves when they arrive
NS, XW, XH = 13, 1.24, 0.44
XLINE = ManimColor("#ded5cf")
SLOT_OPT, SLOT_FP, SLOT_COST = 0, 2, 11
FPC = (ManimColor("#c4dcb2"), ManimColor("#4f7a37"))  # cottax's fixed-point hexagon (fill, stroke)
OPTC = (ManimColor("#dbcfec"), ManimColor("#77609a"))  # cottax's optimise hexagon
COSTC = ManimColor("#cc8237")                         # the legend's cost colour
INTC = (ManimColor("#b9dbe0"), ManimColor("#2f7682"))  # cottax's integrate hexagon (teal)
# verified with cottax on the same reads/writes (scratchpad verify/toy10b.py, rate_run.py): design j -> Geometry, the
# fixed-point block, Wall load, Shield once, then {optimiser, Magnet, Cost}; rate -> Geometry, {integrator, nested fixed
# point over Current/MHD/Bootstrap, Fusion, Power balance}, then the rest once
SLOT_J = {"Geometry": 0, "Fixed point": 1, "Current": 2, "MHD": 3, "Bootstrap": 4, "Fusion": 5, "Power balance": 6,
          "Wall load": 7, "Shield": 8, "Optimiser": 9, "Magnet": 10, "Cost": 11}
SLOT_NOPB = {"Geometry": 0, "Fixed point": 1, "Current": 2, "MHD": 3, "Bootstrap": 4, "Fusion": 5, "Wall load": 6,
             "Shield": 7, "Optimiser": 8, "Magnet": 9, "Cost": 10}
SLOT_RATE = {"Geometry": 0, "Integrate": 1, "Fixed point": 2, "Current": 3, "MHD": 4, "Bootstrap": 5, "Fusion": 6,
             "Power balance": 7, "Wall load": 8, "Shield": 9, "Optimiser": 10, "Magnet": 11, "Cost": 12}
SLOT_SORTED = {"Geometry": 1, "Current": 3, "MHD": 4, "Bootstrap": 5, "Fusion": 6, "Power balance": 7, "Wall load": 8,
               "Shield": 9, "Magnet": 10, "Cost": 11}
LISTED = ("Bootstrap", "Magnet", "Current", "Cost", "Geometry", "MHD", "Power balance", "Wall load", "Fusion",
          "Shield")  # as tiled
SLOT_LISTED = dict(zip(LISTED, (1, 3, 4, 5, 6, 7, 8, 9, 10, 11)))                     # N2 cell width, height, top edge



class Box(VGroup):
    """A model: rounded box, name on top, reads left, writes right; ports where arrows attach."""

    def __init__(self, name, color, reads, writes):
        super().__init__()
        rows = max(len(reads), len(writes))
        h = HEAD + rows * LINE + 0.18 if rows else 0.85      # no reads/writes: a name-only tile
        self.rect = RoundedRectangle(width=W, height=h, corner_radius=0.16, stroke_color=color, stroke_width=4,
                                     fill_color=FILL, fill_opacity=1)
        self.title = Text(name, font=FONT, font_size=26, color=TEXT).move_to(self.rect.get_top() + DOWN * HEAD / 2)
        if self.title.width > W - 0.3:                      # long names ("Power balance") fit the box
            self.title.scale_to_fit_width(W - 0.3)
        if not rows:
            self.title.move_to(self.rect)
        self.rule = Line(self.rect.get_left() + RIGHT * 0.15, self.rect.get_right() + LEFT * 0.15, color=color,
                         stroke_width=1.5).shift(self.rect.get_top()[1] * UP * 0 + (self.rect.get_top()[1] - HEAD) * UP
                                                 - self.rect.get_center()[1] * UP)
        self.reads, self.writes = {}, {}
        top = self.rect.get_top()[1] - HEAD - 0.08 - LINE / 2
        for i, s in enumerate(reads):
            m = MathTex(s, font_size=30, color=TEXT).move_to([0, top - i * LINE, 0])
            m.align_to(self.rect.get_left() + RIGHT * 0.2, LEFT)
            self.reads[s] = m
        for i, s in enumerate(writes):
            m = MathTex(s, font_size=30, color=TEXT).move_to([0, top - i * LINE, 0])
            m.align_to(self.rect.get_right() + LEFT * 0.2, RIGHT)
            self.writes[s] = m
        if not rows:
            self.rule = VMobject()
        self.add(self.rect, self.rule, self.title, *self.reads.values(), *self.writes.values())

    def port_in(self, s):
        return self.rect.get_left()[0] * RIGHT + self.reads[s].get_center()[1] * UP

    def port_out(self, s):
        return self.rect.get_right()[0] * RIGHT + self.writes[s].get_center()[1] * UP




def place(b, xy):
    """Move box `b` so its top edge's centre is at xy = (x, top)."""
    return b.move_to([xy[0], 0, 0]).align_to([0, xy[1], 0], UP)


def route(a, b, y, col, width, v):
    """An arrow from a to b in right angles along height y (stroke only), its tip pointing right into b."""
    pts = [a, a + RIGHT * 0.25, [a[0] + 0.25, y, 0], [b[0] - 0.3, y, 0], b + LEFT * 0.3, b + LEFT * 0.06]
    body = VMobject(stroke_width=width, stroke_color=col).set_points_as_corners([np.array(p, float) for p in pts])
    tip = Triangle(fill_color=col, fill_opacity=v, stroke_width=0).scale(0.11).rotate(-PI / 2).move_to(b + LEFT * 0.12)
    return VGroup(body.set_stroke(opacity=v), tip)


def rehat(box, old, new, color=ION):
    """Replace the read `old` of box by `new` (an assumed value), in place; returns (old mobject, new mobject)."""
    m = box.reads.pop(old)
    h = MathTex(new, font_size=30, color=color).move_to(m).align_to(m, LEFT)
    box.reads[new] = h
    return m, h


def pill(name):
    """A graph node: the model's name in a rounded box, its discipline's colour."""
    g = VGroup()
    g.rect = RoundedRectangle(width=PILL_W, height=PILL_H, corner_radius=0.16, stroke_color=MODELS[name][0],
                              stroke_width=4, fill_color=FILL, fill_opacity=1)
    g.title = Text(name, font=FONT, font_size=24, color=TEXT)
    if g.title.width > PILL_W - 0.25:
        g.title.scale_to_fit_width(PILL_W - 0.25)
    g.add(g.rect, g.title)
    return g


def wire(a, b, col=ACCENT, width=3, opacity=0.75):
    """A port-to-port wire on the full boxes: leaves a write to the right, enters a read from the left."""
    k = float(np.clip(abs(b[0] - a[0]) * 0.4, 0.7, 1.6))
    body = CubicBezier(a, a + RIGHT * k, b + LEFT * k, b + LEFT * 0.12, stroke_color=col, stroke_width=width,
                       stroke_opacity=opacity)
    tip = Triangle(fill_color=col, fill_opacity=1, stroke_width=0).scale(0.1).rotate(-PI / 2).move_to(b + LEFT * 0.1)
    return VGroup(body, tip).set_z_index(1)              # always in front of the boxes (io_connect, io_arrange, io_graph)


def curved(ra, rb, angle):
    """A curved arrow between two rectangles (centre to centre, cut at their edges); returns (arrow, midpoint, outward
    normal at the midpoint)."""
    pa, pb = ra.get_center(), rb.get_center()
    arc = ArcBetweenPoints(pa, pb, angle=-angle)
    ts = np.linspace(0, 1, 401)
    pts = [arc.point_from_proportion(t) for t in ts]
    def inside(p, r, m=0.08):
        c = r.get_center()
        return abs(p[0] - c[0]) < r.width / 2 + m and abs(p[1] - c[1]) < r.height / 2 + m
    i0 = next(i for i, p in enumerate(pts) if not inside(p, ra))
    i1 = max(i for i, p in enumerate(pts) if not inside(p, rb))
    p0, p1 = pts[i0], pts[i1]
    a = CurvedArrow(p0, p1, angle=-angle * (ts[i1] - ts[i0]), color=ACCENT, stroke_width=4, tip_length=0.2)
    mid = a.point_from_proportion(0.5)
    chord = p1 - p0
    nrm = np.array([chord[1], -chord[0], 0]) / (np.linalg.norm(chord) + 1e-9)
    if angle < 0:
        nrm = -nrm
    return a, mid, nrm


class Dependencies(Scene):
    def link(self, src, dst, s, on, bad=None, level=0, lane=0.0, color=None, s_in=None):
        """The arrow for write `s` of box src -> read `s_in` (default `s`) of dst, redrawn as boxes move, opacity from
        tracker `on`. Red when bad(src, dst). Same row: straight to a neighbour, else routed under the row (`level`);
        across rows: routed through the gap between the rows (`lane` shifts it a little, so lines do not merge)."""
        s_in = s_in or s

        def make():
            a, b = src.port_out(s), dst.port_in(s_in)
            v = on.get_value()
            col = color or (ION if bad and bad(src, dst) else ACCENT)
            width = 5 if col == ION else 4
            same_row = abs(src.rect.get_top()[1] - dst.rect.get_top()[1]) < 0.3
            gap = dst.rect.get_left()[0] - src.rect.get_right()[0]
            if same_row and (gap > 1.5 or gap < 0):
                lo = min(src.rect.get_left()[0], dst.rect.get_left()[0]) - 0.1
                hi = max(src.rect.get_right()[0], dst.rect.get_right()[0]) + 0.1
                row = [m for m in self.boxes.values() if abs(m.rect.get_top()[1] - src.rect.get_top()[1]) < 0.3
                       and lo < m.rect.get_center()[0] < hi]
                y = min(m.rect.get_bottom()[1] for m in row + [src, dst]) - 0.25 - 0.3 * level
                return route(a, b, y, col, width, v)
            if not same_row:
                down = src.rect.get_center()[1] > dst.rect.get_center()[1]
                y = ((src.rect.get_bottom()[1] + dst.rect.get_top()[1]) if down
                     else (src.rect.get_top()[1] + dst.rect.get_bottom()[1])) / 2 + lane
                return route(a, b, y, col, width, v)
            arrow = Arrow(a, b, buff=0.04, stroke_width=width, color=col, tip_length=0.2,
                          max_tip_length_to_length_ratio=0.3, max_stroke_width_to_length_ratio=20)
            arrow.set_stroke(opacity=v)
            arrow.tip.set_fill(opacity=v).set_stroke(opacity=v)
            return arrow
        return always_redraw(make)

    def construct(self):
        self.camera.background_color = WHITE
        boxes = self.boxes = {n: Box(n, *MODELS[n]) for n in MODELS}
        for n, b in boxes.items():
            b.move_to([*SCATTER[n], 0])
            b.name = n
        # slide "Integrated analysis" shows the models as name-only tiles: what they read and write is the next slide
        tiles = {n: Box(n, MODELS[n][0], (), ()).move_to([*SCATTER[n], 0]) for n in MODELS}
        for n, b in tiles.items():
            b.name = n
        first8 = [tiles[n] for n in SOURCE]
        PB = tiles["Power balance"]

        # ---- the slide's first frame: the design loop as Part II left it ----
        still = ImageMobject(np.array(Image.open(STILL).convert("RGBA")))
        still.height = config.frame_height
        r = 4.2 / STILL_PX[0] * config.frame_width
        dots = {k: Dot(px(p), radius=r, color=ManimColor(LEGEND_C[k])) for k, p in LEGEND_PX.items()}
        self.add(still, *dots.values())
        self.wait(0.1)

        # ---- click 1: box the models step; it is the function the optimiser needs: theta in, f, g out ----
        self.next_section("dep_open")
        c0, c1 = px(MODELS_BOX_PX[0]), px(MODELS_BOX_PX[1])
        hl = RoundedRectangle(width=c1[0] - c0[0], height=c0[1] - c1[1], corner_radius=0.2, stroke_color=HEADING,
                              stroke_width=5).move_to((c0 + c1) / 2)
        self.play(Create(hl), run_time=0.9)
        self.wait(0.3)
        self.play(still.animate.set_opacity(0), run_time=0.9)
        self.remove(still)
        fn = RoundedRectangle(width=2 * FN_X, height=FN_TOP - FN_BOT, corner_radius=0.35, stroke_color=HEADING,
                              stroke_width=5).move_to([0, (FN_TOP + FN_BOT) / 2, 0])
        mid = (FN_TOP + FN_BOT) / 2
        th = MathTex(r"\boldsymbol\theta", font_size=44, color=TEXT).move_to([-FN_X - 1.35, mid, 0])
        fg = MathTex(r"f,\,g", font_size=40, color=TEXT).move_to([FN_X + 1.5, mid, 0])
        a_in = Arrow([-FN_X - 1.05, mid, 0], [-FN_X, mid, 0], buff=0.02, color=LOOPC, stroke_width=5, tip_length=0.22)
        a_out = Arrow([FN_X, mid, 0], [FN_X + 1.05, mid, 0], buff=0.02, color=LOOPC, stroke_width=5, tip_length=0.22)
        q = Text("?", font=FONT, font_size=96, color=HEADING).move_to([0, mid + 0.35, 0])
        row = [dots[k] for k in LEGEND_PX]
        self.play(ReplacementTransform(hl, fn), FadeIn(q, scale=0.6),
                  *[d.animate.move_to([(i - 2) * 0.45, mid - 0.75, 0]).scale(1.6) for i, d in enumerate(row)],
                  run_time=1.3)
        F = MathTex(r"F(\boldsymbol\theta)", font_size=46, color=HEADING)
        fl = VGroup(BackgroundRectangle(F, color=WHITE, fill_opacity=1, buff=0.15), F).move_to([0, FN_TOP, 0])
        self.add_foreground_mobject(fl)                     # the function's name, on its box
        self.play(FadeIn(th, shift=RIGHT * 0.2), GrowArrow(a_in), GrowArrow(a_out), FadeIn(fg, shift=RIGHT * 0.2),
                  FadeIn(fl), run_time=0.8)
        self.wait(0.4)

        # ---- click 2: what there is: separate models (the legend's disciplines) ----
        self.next_section("need_models")
        grow = [ReplacementTransform(dots[SOURCE[b.name]].copy(), b.rect.copy()) for b in first8]
        self.remove(*dots.values())
        self.play(FadeOut(q), *grow, run_time=0.9)
        keep = (fn, th, fg, a_in, a_out)
        self.clear()
        self.add(*keep, *[b.rect for b in first8])
        self.add_foreground_mobject(fl)
        self.play(*[FadeIn(VGroup(*[m for m in b.submobjects if m is not b.rect])) for b in first8], run_time=0.4)
        self.clear()
        self.add(*keep, *first8)
        self.add_foreground_mobject(fl)
        self.wait(0.2)

        # ---- click 5 of the slide (3, 4 are code on the slide): a new model, the power balance ----
        self.next_section("need_pb")
        self.play(FadeIn(PB, shift=LEFT * 0.4), run_time=0.7)
        self.play(Indicate(PB, color=ION, scale_factor=1.1), run_time=0.9)
        self.wait(0.4)

        # ---- slide "What they read and write", click 1: the models declare what they read and write ----
        self.next_section("io_declare")
        self.remove_foreground_mobject(fl)
        for n, b in boxes.items():                            # 3 x 3, the tiles' own rows and columns
            b.scale(BOX_S).move_to([*GRID_XY[n], 0], aligned_edge=UP)
        allb = list(boxes.values())
        self.play(FadeOut(VGroup(fn, th, fg, a_in, a_out, fl)),
                  *[ReplacementTransform(tiles[n].rect, boxes[n].rect) for n in MODELS],
                  *[ReplacementTransform(tiles[n].title, boxes[n].title) for n in MODELS], run_time=1.1)
        self.play(*[FadeIn(VGroup(b.rule, *b.reads.values(), *b.writes.values()), shift=DOWN * 0.1) for b in allb],
                  run_time=0.7)
        self.play(*[m.animate.set_color(GREY) for b in allb for s_, m in b.reads.items() if s_ not in PRODUCED],
                  run_time=0.5)
        self.wait(0.4)

        # ---- click 2: a write joins the read of the same name, on the full boxes (a tangle) ----
        self.next_section("io_connect")
        wires = {e: wire(boxes[e[0]].port_out(e[2]), boxes[e[1]].port_in(e[2])) for e in EDGES}   # on top of the boxes
        self.play(*[m.animate.set_color(ACCENT) for e in EDGES for m in (boxes[e[0]].writes[e[2]], boxes[e[1]].reads[e[2]])],
                  run_time=0.4)
        self.play(LaggedStart(*[Create(wires[e]) for e in EDGES], lag_ratio=0.12), run_time=2.2)
        self.wait(0.4)

        # ---- click 3: untangled: the boxes (I/O still in them) take the graph's places, curved arrows between them ----
        self.next_section("io_arrange")
        live = {e: always_redraw(lambda e=e: wire(boxes[e[0]].port_out(e[2]), boxes[e[1]].port_in(e[2])))
                for e in EDGES}                               # the wires stay on their ports while the boxes move
        self.remove(*wires.values())
        self.add(*live.values())
        self.play(*[boxes[n].animate.scale(ARR_S / BOX_S).move_to([*GRAPH_XY[n], 0]) for n in MODELS], run_time=2.0)
        wires = {e: live[e].copy().clear_updaters() for e in EDGES}
        self.remove(*live.values())
        self.add(*wires.values())
        self.wait(0.5)

        # ---- click 4: the same graph, drawn as a graph: models as nodes, quantities on the arrows ----
        self.next_section("io_graph")
        pills = {n: pill(n).move_to([*GRAPH_XY[n], 0]) for n in MODELS}
        arcs, labels = {}, {}
        for e in EDGES:
            a, b, q = e[0], e[1], e[2]
            arc, mid, nrm = curved(pills[a].rect, pills[b].rect, BEND.get((a, b), 0.45))
            arcs[e] = VGroup(arc, arc.pop_tips()[0])          # body + tip, as the wires: they morph into these
            lab = MathTex(q, font_size=30, color=TEXT)
            nrm = -nrm if (a, b) in LAB_FLIP else nrm
            reach = 0.5 * (abs(nrm[0]) * lab.width + abs(nrm[1]) * lab.height)   # half its extent along the normal
            lab.move_to(mid + nrm * (0.14 + reach) + np.array([*LAB_NUDGE.get((a, b), (0, 0)), 0]))
            labels[e] = VGroup(BackgroundRectangle(lab, fill_opacity=0, stroke_width=0, buff=0.02), lab).set_z_index(2)   # no backing: placed clear of the arrows, nothing appears after the move
        moves = [ReplacementTransform(boxes[n].rect, pills[n].rect) for n in MODELS]
        moves += [ReplacementTransform(boxes[n].title, pills[n].title) for n in MODELS]
        moves += [FadeOut(boxes[n].rule) for n in MODELS]
        flown = set()
        for e in EDGES:                                       # the write and the read it meets become the arrow's label
            w, r_ = boxes[e[0]].writes[e[2]], boxes[e[1]].reads[e[2]]
            tgt = labels[e][1].copy()
            moves.append(Transform(r_, tgt))
            moves.append(Transform(w.copy() if w in flown else w, tgt.copy()))
            flown.add(w)
        inputs = [m for b in allb for s_, m in b.reads.items() if s_ not in PRODUCED]
        inputs += [m for b in allb for s_, m in b.writes.items() if s_ not in PRODUCED]    # B_max: read by nobody here
        moves += [ReplacementTransform(wires[e], arcs[e]) for e in EDGES]     # port wires -> centre-to-centre arcs
        self.play(*moves, FadeOut(VGroup(*inputs)), run_time=1.6)
        self.clear()
        self.add(*[pills[n] for n in MODELS], *[arcs[e] for e in EDGES], *[labels[e][1] for e in EDGES])
        self.add(*[labels[e] for e in EDGES])
        self.wait(0.5)

        # ---- click 5: as a matrix (XDSM-style N2), in the order the models were listed: variables on the off-diagonal,
        #      lines from each model along its row (what it writes) and down its column (what it reads) ----
        self.next_section("io_n2")
        cw, ch = XW, XH
        x0, y0 = -(NS * cw) / 2 + cw / 2, N2_TOP - ch / 2
        at = lambda i, j: np.array([x0 + j * cw, y0 - i * ch, 0])

        class View:
            """One drawing of the matrix: where cell (i, j) is (atf), at what scale (k), and its pieces (dicts)."""
            def __init__(self, atf, k, nodes_, vb_, lines_):
                self.atf, self.k, self.nodes, self.vb, self.lines = atf, k, nodes_, vb_, lines_

        def dnode(label, slot_, color, tcol=TEXT, hexa=None, atf=at, k=1.0):
            w_, h_ = cw - 0.12, ch - 0.1
            if hexa:                                          # a condition (cottax: a hexagon, its kind's colours)
                c_ = 0.12 * w_
                r_ = Polygon(*[np.array([x_, y_, 0]) for x_, y_ in
                               ((-w_ / 2 + c_, h_ / 2), (w_ / 2 - c_, h_ / 2), (w_ / 2, 0), (w_ / 2 - c_, -h_ / 2),
                                (-w_ / 2 + c_, -h_ / 2), (-w_ / 2, 0))],
                             stroke_color=hexa[1], stroke_width=4, fill_color=hexa[0], fill_opacity=1)
                tcol = hexa[1]
            else:
                r_ = RoundedRectangle(width=w_, height=h_, corner_radius=0.08, stroke_color=color, stroke_width=4,
                                      fill_color=FILL, fill_opacity=1)
            t_ = Text(label, font=FONT, font_size=18, color=tcol, weight=BOLD if hexa else NORMAL)
            room = r_.width - (0.32 * w_ if hexa else 0.12)    # a hexagon's text stays clear of its chevrons
            if t_.width > room:
                t_.scale_to_fit_width(room)
            g_ = VGroup(r_, t_)
            if k != 1.0:
                g_.scale(k, scale_stroke=True)
            return g_.move_to(atf(slot_, slot_))

        def dbox(tex, i, j, atf=at, k=1.0):
            col = ION if j < i else ACCENT
            r_ = Rectangle(width=cw - 0.4, height=ch - 0.17, stroke_color=col, stroke_width=2.5, fill_color=WHITE,
                           fill_opacity=1)
            t_ = MathTex(tex, font_size=26, color=ION if j < i else TEXT)
            if t_.height > r_.height - 0.06:
                t_.scale_to_fit_height(r_.height - 0.06)
            g_ = VGroup(r_, t_)
            if k != 1.0:
                g_.scale(k, scale_stroke=True)
            return g_.move_to(atf(i, j))

        def xlines(slot_, data, atf=at, k=1.0):
            """XDSM data lines, keyed (model, "row" | "col"): a model's row from it to its outputs, its column from its
            inputs to it. Keyed, so a change animates only the lines that change (each along itself)."""
            g = {}
            for n_, p_ in slot_.items():
                cols = [slot_[b_] for (a_, b_) in data if a_ == n_] + [p_]
                rows = [slot_[a_] for (a_, b_) in data if b_ == n_] + [p_]
                if len(cols) > 1:
                    g[(n_, "row")] = Line(atf(p_, min(cols)), atf(p_, max(cols)), stroke_color=XLINE,
                                          stroke_width=9 * k).set_z_index(-2)
                if len(rows) > 1:
                    g[(n_, "col")] = Line(atf(min(rows), p_), atf(max(rows), p_), stroke_color=XLINE,
                                          stroke_width=9 * k).set_z_index(-2)
            return g

        slot = {n: SLOT_LISTED[n] for n in MODELS}
        nodes = {n: dnode(n, slot[n], MODELS[n][0]) for n in MODELS}
        data = {(e[0], e[1]): e[2] for e in EDGES}           # (writer, reader) -> variable
        vb = {k_: dbox(q, slot[k_[0]], slot[k_[1]]) for k_, q in data.items()}
        lines = xlines(slot, data)
        an = [ReplacementTransform(VGroup(pills[n].rect, pills[n].title), nodes[n]) for n in MODELS]
        for e in EDGES:                                       # arrow -> the variable's box, its label -> the box's text
            k_ = (e[0], e[1])
            an += [ReplacementTransform(arcs[e], vb[k_][0]), ReplacementTransform(labels[e][1], vb[k_][1]),
                   FadeOut(labels[e][0])]
        self.play(*an, run_time=1.8)
        self.remove(*[m for k_ in vb for m in vb[k_]])
        self.add(*vb.values())
        self.play(*[FadeIn(l_) for l_ in lines.values()], run_time=0.6)
        self.wait(0.5)

        def move(v, new_slot, new_data):
            """Animations for view v: nodes to their slots, each variable box to (writer, reader), recoloured; only the
            lines that change move (along themselves), new ones draw in, gone ones fade."""
            an_ = [v.nodes[n_].animate.move_to(v.atf(p_, p_)) for n_, p_ in new_slot.items() if n_ in v.nodes]
            for k_, q_ in new_data.items():
                if k_ in v.vb:
                    an_.append(Transform(v.vb[k_], dbox(q_, new_slot[k_[0]], new_slot[k_[1]], v.atf, v.k)))
            new_lines = xlines(new_slot, new_data, v.atf, v.k)
            for key in set(v.lines) | set(new_lines):
                old_l, new_l = v.lines.get(key), new_lines.get(key)
                if old_l is not None and new_l is not None:
                    if not (np.allclose(old_l.get_start(), new_l.get_start()) and
                            np.allclose(old_l.get_end(), new_l.get_end())):
                        an_.append(old_l.animate.put_start_and_end_on(new_l.get_start(), new_l.get_end()))
                elif new_l is not None:
                    v.lines[key] = new_l
                    an_.append(Create(new_l))
                else:
                    an_.append(FadeOut(v.lines.pop(key)))
            return an_

        main = View(at, 1.0, nodes, vb, lines)
        move_to_slots = lambda new_slot, new_data: move(main, new_slot, new_data)

        # ---- click 6: sorted by the arrows: everything that points back is one block (the loop) ----
        self.next_section("io_scc")
        slot = {n: SLOT_SORTED[n] for n in MODELS}
        self.play(*move_to_slots(slot, data), run_time=1.8)

        def outline(a_, b_, fill=0.07, width=3.5, atf=at, k=1.0):
            c0, c1 = atf(a_, a_), atf(b_, b_)
            return Rectangle(width=c1[0] - c0[0] + cw * k, height=c0[1] - c1[1] + ch * k, stroke_color=HEADING,
                             stroke_width=width * k, fill_color=HEADING, fill_opacity=fill).move_to((c0 + c1) / 2).set_z_index(-3)
        block = outline(slot["Current"], slot["Power balance"])
        self.bring_to_back(block)
        self.play(Create(block), run_time=0.9)
        self.wait(0.6)

        # ================= slide "The recipe": cottax's graph operations on the same matrix =================
        # ---- click 1: cut: Current, MHD, Fusion read assumed copies, set by a fixed point that wants them = what comes out ----
        self.next_section("rec_cut")
        FPs = SLOT_FP
        slot["Fixed point"] = FPs
        nodes["Fixed point"] = dnode("Fixed point", FPs, None, hexa=FPC)
        cut = {("Bootstrap", "Current"): ("Bootstrap", "Fixed point"),
               ("Power balance", "MHD"): ("Power balance", "Fixed point"),
               ("Power balance", "Fusion"): None}               # the second T joins the first in the solver's column
        hats = {("Fixed point", "Current"): r"\hat f_\mathrm{bs}", ("Fixed point", "MHD"): r"\hat T",
                ("Fixed point", "Fusion"): r"\hat T"}
        an = [FadeIn(nodes["Fixed point"], scale=0.8)]
        gone = []
        for old, new in cut.items():
            q = data.pop(old)
            b_ = vb.pop(old)
            if new is None:
                an.append(b_.animate.move_to(at(slot["Power balance"], FPs)))
                gone.append(b_)
            else:
                data[new] = q
                vb[new] = b_
        for k_, q in hats.items():
            data[k_] = q
            vb[k_] = dbox(q, slot[k_[0]], slot[k_[1]])
            an.append(FadeIn(vb[k_], shift=DOWN * 0.15))
        an += move_to_slots(slot, data)
        an.append(Transform(block, outline(FPs, slot["Power balance"])))
        self.play(*an, run_time=1.8)
        self.remove(*gone)
        self.wait(0.5)

        def add_data(new_, v=None, d_=None, sl=None):
            v, d_, sl = v or main, d_ if d_ is not None else data, sl or slot
            out = []
            for k_, q in new_.items():
                d_[k_] = q
                v.vb[k_] = dbox(q, sl[k_[0]], sl[k_[1]], v.atf, v.k)
                out.append(FadeIn(v.vb[k_], shift=DOWN * 0.15 * v.k))
            return out

        def drop_data(keys, v=None, d_=None):
            v, d_ = v or main, d_ if d_ is not None else data
            return [FadeOut(v.vb.pop(k_)) for k_ in keys if d_.pop(k_, None) is not None]

        # ---- click 2: the design problem: an optimiser sets R, minimises the cost; straight to MDF: the fixed point
        #      solved inside every optimiser step (a loop in the loop) ----
        self.next_section("rec_mdf")
        slot["Optimiser"] = SLOT_OPT
        nodes["Optimiser"] = dnode("Optimiser", SLOT_OPT, None, hexa=OPTC)
        an = [FadeIn(nodes["Optimiser"], scale=0.8)]
        an += add_data({("Optimiser", "Geometry"): r"R", ("Optimiser", "Magnet"): r"R", ("Cost", "Optimiser"): r"C"})
        an += move_to_slots(slot, data)
        outer = outline(SLOT_OPT, SLOT_COST, fill=0.04)
        inner = block                                         # the fixed point's block, from the cut
        an += [Create(outer)]
        self.play(*an, run_time=1.6)
        self.wait(0.6)

        # ---- click 3: the same graph twice: MDF (left) and SAND (right, the optimiser takes over the copies) ----
        self.next_section("rec_dup")
        KD = 0.47                                             # each half's scale
        mid = (at(0, 0) + at(NS - 1, NS - 1)) / 2
        LC, RC = np.array([-4.02, mid[1] - 0.25, 0]), np.array([4.02, mid[1] - 0.25, 0])
        atL = lambda i, j: LC + KD * (at(i, j) - mid)
        atR = lambda i, j: RC + KD * (at(i, j) - mid)
        whole = VGroup(*nodes.values(), *vb.values(), *lines.values(), outer, inner)
        self.play(whole.animate.scale(KD, scale_stroke=True, about_point=mid).shift(LC - mid), run_time=1.2)
        main.atf, main.k = atL, KD
        cn = {n_: m.copy() for n_, m in nodes.items()}
        cvb = {k_: m.copy() for k_, m in vb.items()}
        cl = {k_: m.copy() for k_, m in lines.items()}
        couter, cinner = outer.copy(), inner.copy()
        cdata, cslot = dict(data), dict(slot)
        right = View(atR, KD, cn, cvb, cl)
        copyg = VGroup(*cn.values(), *cvb.values(), *cl.values(), couter, cinner)
        top_y = atL(0, 0)[1] + 0.55
        lab_mdf = Text("MDF", font=FONT, font_size=34, color=HEADING, weight=BOLD).move_to([LC[0], top_y, 0])
        lab_sand = Text("SAND", font=FONT, font_size=34, color=HEADING, weight=BOLD).move_to([RC[0], top_y, 0])
        self.play(copyg.animate.shift(RC - LC), FadeIn(lab_mdf), FadeIn(lab_sand), run_time=1.0)
        for (a_, b_) in list(cdata):                          # SAND: the fixed point's copies become the optimiser's
            if "Fixed point" in (a_, b_):
                q = cdata.pop((a_, b_))
                nk = ("Optimiser" if a_ == "Fixed point" else a_, "Optimiser" if b_ == "Fixed point" else b_)
                cdata[nk] = q
                cvb[nk] = cvb.pop((a_, b_))
        del cslot["Fixed point"]
        fp_c = cn.pop("Fixed point")
        self.play(FadeOut(cinner), FadeOut(fp_c), *move(right, cslot, cdata), run_time=1.8)
        self.wait(0.6)

        # ---- click 4: back to MDF, full size; then another question, same models: the optimiser sets j, which only
        #      the magnet reads: geometry, the plasma's fixed point, wall load and shield run once, before it ----
        self.next_section("rec_j")
        rest = VGroup(*cn.values(), *cvb.values(), *cl.values(), couter)
        self.play(FadeOut(rest), FadeOut(lab_mdf), FadeOut(lab_sand), run_time=0.6)
        whole = VGroup(*nodes.values(), *vb.values(), *lines.values(), outer, inner)
        self.play(whole.animate.shift(mid - LC).scale(1 / KD, scale_stroke=True, about_point=mid), run_time=1.0)
        main.atf, main.k = at, 1.0
        an = drop_data([("Optimiser", "Geometry"), ("Optimiser", "Magnet")])
        slot.update(SLOT_J)
        an += add_data({("Optimiser", "Magnet"): r"j"})
        an += move_to_slots(slot, data)
        an += [Transform(outer, outline(SLOT_J["Optimiser"], SLOT_COST, fill=0.04)),
               Transform(inner, outline(SLOT_J["Fixed point"], SLOT_J["Power balance"]))]
        self.play(*an, run_time=2.0)
        self.wait(0.6)

        # ---- click 5: the other side: a model goes (the power balance; T an input again). The fixed point shrinks to
        #      current, MHD, bootstrap; fusion runs once after it (cottax's MDF, verified) ----
        self.next_section("rec_remove")
        pb_keys = [k_ for k_ in data if "Power balance" in k_] + [("Fixed point", "MHD"), ("Fixed point", "Fusion")]
        an = drop_data(pb_keys) + [FadeOut(nodes.pop("Power balance"))]
        del slot["Power balance"]
        slot.update(SLOT_NOPB)
        an += move_to_slots(slot, data)
        an += [Transform(inner, outline(SLOT_NOPB["Fixed point"], SLOT_NOPB["Bootstrap"])),
               Transform(outer, outline(SLOT_NOPB["Optimiser"], SLOT_NOPB["Cost"], fill=0.04))]
        self.play(*an, run_time=2.0)
        self.wait(0.6)

        # ---- click 6: it comes back as a rate: dT/dt. An integrator (cottax's teal hexagon) sets T; the fixed point
        #      stays nested in every integrator step; the optimiser (j) unchanged ----
        self.next_section("rec_rate")
        slot.update(SLOT_RATE)
        nodes["Power balance"] = dnode("Power balance", SLOT_RATE["Power balance"], MODELS["Power balance"][0])
        nodes["Integrate"] = dnode("Integrate", SLOT_RATE["Integrate"], None, hexa=INTC)
        an = [FadeIn(nodes["Power balance"], scale=0.8), FadeIn(nodes["Integrate"], scale=0.8)]
        an += add_data({("Fusion", "Power balance"): r"P_\mathrm{fus}", ("Current", "Power balance"): r"I_p",
                        ("Power balance", "Integrate"): r"\dot T", ("Integrate", "MHD"): r"T",
                        ("Integrate", "Fusion"): r"T"})
        an += move_to_slots(slot, data)
        integ = outline(SLOT_RATE["Integrate"], SLOT_RATE["Power balance"], fill=0.04)
        an += [Transform(inner, outline(SLOT_RATE["Fixed point"], SLOT_RATE["Bootstrap"])),
               Transform(outer, outline(SLOT_RATE["Optimiser"], SLOT_RATE["Cost"], fill=0.04)), FadeIn(integ)]
        self.play(*an, run_time=2.2)
        self.wait(0.6)
