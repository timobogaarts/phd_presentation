"""Discretising the transport equation, one dimension per click (thesis Ch. 3, ~/phdthesis/chapters/modeldevelopment.tex;
the multigroup derivation from neutrontransport.tex sec. 2.4).

The equation (top) is rewritten in place (morph(): slowly, a few parts per step, each part paired with its nearest
counterpart). The continuous variables (r, E, Omega) are black; the indices that replace them are coloured by dimension
(energy g orange; angle k, kappa, l blue; space e, i red), so colour marks what has been discretised. Under it, one picture per dimension appears with its step (left to right: energy, angle, space), titled
with the method (these replace the slide's earlier table, author 2026-12-07: show what the discretisation does).

Discretise sections (each step changes only a few parts, slowly; author 2026-12-07):
  disc_cont        the fixed-source transport equation in (r, E, Omega)
  disc_energy      energy panel (a spectrum cut into groups, one shaded = psi_g); the equation integrated over group g,
                   psi_g and sigma_g defined, then the multigroup equation (scattering kernel sigma^s_gg' as is)
  disc_harmonics   the kernel expanded in spherical harmonics (an angular step: Y_l appear)
  disc_colloc      angle panel (sphere, directions, Omega_k); collocation: the equation holds at Omega_k only
  disc_quad        the integral over Omega' becomes the quadrature over the same directions (weights w)
  disc_ops         the four pieces braced and named (tau, D, s, M), then collapsed into the operator form
  disc_space       space panel (a triangle mesh, each element its own nodes: discontinuous); the DG expansion, then
                   (T - D S M H) psi = H q
  A grey line above the equation says what it is (1 integro-differential equation in 6D -> G coupled in 5D ->
  G x K coupled PDEs in 3D -> 1 linear system, G x K x N x B ~ 1e9 unknowns).

    ./render.sh -qh 'discretise.py:Discretise@*'
"""
import re

import numpy as np
from scipy.spatial import Delaunay
from manim import *

from style import TEXT, ACCENT, ELECTRON, ION, FIELD, FONT

COL = {"E": ACCENT, "A": ELECTRON, "S": ION}     # energy, angle, space
# The continuous variables stay black; only the indices that replace them are coloured (author 2026-12-07: colour
# marks what has been discretised). They are still tagged, so they stay separate parts for the morphs.
NEUTRAL = {"E", "E'", r"\boldsymbol\Omega", r"\boldsymbol\Omega'", r"\mathbf r"}
FS = 42
EQ_Y = 1.95                                       # slide y ~ 400 px
MAX_W = 16.4                                      # widest equation (slide ~ 96..1824 px)
PANEL_Y = -2.1                                    # centre of the pictures (slide y ~ 840 px)
PANEL_X = (-5.5, 0.0, 5.5)
GREY = ManimColor("#8a7f7a")


def eq(*chunks, fs=FS, base=TEXT):
    """MathTex from chunks of '|'-separated parts; [[E:g]] is a part coloured by its dimension.
    Returns the MathTex and, per chunk, the slice of its parts (for braces)."""
    parts, colours, spans = [], [], []
    for chunk in chunks:
        start = len(parts)
        for tok in re.split(r"(\[\[[ESA]:.*?\]\])|\|", chunk):
            if not tok or not tok.strip():
                continue
            m = re.fullmatch(r"\[\[([ESA]):(.*?)\]\]", tok)
            parts.append(m.group(2) if m else tok)
            colours.append(COL[m.group(1)] if m and m.group(2) not in NEUTRAL else base)
        spans.append(slice(start, len(parts)))
    tex = MathTex(*parts, font_size=fs, color=TEXT)
    for p, c in zip(tex, colours):
        p.set_color(c)
    return tex, spans


R = "[[S:\\mathbf r]]"
OM = "[[A:\\boldsymbol\\Omega]]"
OMP = "[[A:\\boldsymbol\\Omega']]"
# Parts split so that the same symbol is the same part from one form to the next (TransformMatchingTex moves it).
CONT_CHUNKS = (r"\big[|" + OM + r"|\cdot\nabla + \sigma|\big]",
               r"\psi|(|" + R + "|,|[[E:E]]|,|" + OM + "|)",
               "=",
               r"\int|\!\!\int|\sigma^s|(|[[E:E']]|\to|[[E:E]]|,|" + OMP + r"|\cdot|" + OM + "|)",
               r"\psi|(|" + R + "|,|[[E:E']]|,|" + OMP + "|)|\\,d|[[E:E']]|\\,d|" + OMP,
               r"+\,q|(|" + R + "|,|[[E:E]]|,|" + OM + "|)")
CONT = eq(*CONT_CHUNKS)[0]
GI = r"\int_{|[[E:g]]|}|\Big("                                  # integrated over group g: both sides
DE = r"\Big)|\,d|[[E:E]]"
CONT_INT = eq(GI, *CONT_CHUNKS[:2], DE, "=", GI, *CONT_CHUNKS[3:], DE)[0]

LHS_G = (r"\big[|" + OM + r"|\cdot\nabla + \sigma|_{|[[E:g]]|}|\big]", r"\psi|_{|[[E:g]]|}|(|" + R + "|,|" + OM + "|)", "=")
RHS_G = (r"\psi|_{|[[E:g']]|}|(|" + R + "|,|" + OMP + "|)|\\,d|" + OMP, r"+\,q|_{|[[E:g]]|}|(|" + R + "|,|" + OM + "|)")
GROUP_E = eq(*LHS_G,                                                       # multigroup, scattering kernel as is
             r"\sum_{|[[E:g']]|}|\int|\sigma^s_{|[[E:gg']]|}|(|" + OMP + r"|\cdot|" + OM + "|)", *RHS_G)[0]
GROUP = eq(*LHS_G,                                                         # kernel in spherical harmonics
           r"\sum_{|[[A:\ell]]|}|Y|_{|[[A:\ell]]|}|(|" + OM + "|)",
           r"\sum_{|[[E:g']]|}|\sigma^s_{|[[A:\ell]]|[[E:gg']]|}",
           r"\int|Y|_{|[[A:\ell]]|}|(|" + OMP + "|)", *RHS_G)[0]
COLLOC = eq(r"\big[|" + OM + r"|_{|[[A:k]]|}|\cdot\nabla + \sigma|_{|[[E:g]]|}|\big]",   # holds at Omega_k only
            r"\psi|_{|[[E:g]]|[[A:k]]|}|(|" + R + "|)",
            "=",
            r"\sum_{|[[A:\ell]]|}|Y|_{|[[A:\ell]]|[[A:k]]|}",
            r"\sum_{|[[E:g']]|}|\sigma^s_{|[[A:\ell]]|[[E:gg']]|}",
            r"\int|Y|_{|[[A:\ell]]|}|(|" + OMP + "|)",
            r"\psi|_{|[[E:g']]|}|(|" + R + "|,|" + OMP + "|)|\\,d|" + OMP,
            r"+\,q|_{|[[E:g]]|[[A:k]]|}|(|" + R + "|)")[0]
ANGLE, SPANS = eq(r"\big[|" + OM + r"|_{|[[A:k]]|}|\cdot\nabla + \sigma|_{|[[E:g]]|}|\big]",  # the integral a quadrature
                  r"\psi|_{|[[E:g]]|[[A:k]]|}|(|" + R + "|)",
                  "=",
                  r"\sum_{|[[A:\ell]]|}|Y|_{|[[A:\ell]]|[[A:k]]|}",
                  r"\sum_{|[[E:g']]|}|\sigma^s_{|[[A:\ell]]|[[E:gg']]|}",
                  r"\sum_{|[[A:\kappa]]|}|w|_{|[[A:\kappa]]|}|Y|_{|[[A:\ell]]|[[A:\kappa]]|}",
                  r"\psi|_{|[[E:g']]|[[A:\kappa]]|}|(|" + R + "|)",
                  r"+\,q|_{|[[E:g]]|[[A:k]]|}|(|" + R + "|)")
STREAM, D, SC, M = SPANS[0], SPANS[3], SPANS[4], SPANS[5]

OPS = eq(r"\big(|\boldsymbol\tau| - |\mathbf D|\,|\mathfrak s|\,|\mathbf M|\big)",
         r"\psi|_{|[[E:g]]|[[A:k]]|}|(|" + R + "|)",
         "=",
         r"q|_{|[[E:g]]|[[A:k]]|}|(|" + R + "|)")[0]

DG = eq(r"\big(|\mathbf T| - |\mathbf D|\,|\mathbf S|\,|\mathbf M|\,|\mathbf H|\big)",
        r"\psi|_{|[[E:g]]|[[A:k]]|[[S:e]]|[[S:i]]|}",
        "=",
        r"\mathbf H|\,|q|_{|[[E:g]]|[[A:k]]|[[S:e]]|[[S:i]]|}")[0]


# What the equation is at each step (a line above it, rewritten with it; author 2026-12-07)
def status(*chunks):
    return eq(*chunks, fs=34, base=GREY)[0]


ST_CONT = status(r"1| \text{ integro-differential equation}| \text{ in }|6\text{D}|\;(|[[S:\mathbf r]]|,|[[E:E]]|,|"
                 r"[[A:\boldsymbol\Omega]]|)")
ST_GROUP = status(r"[[E:G]]| \text{ coupled}| \text{ integro-differential equations}| \text{ in }|5\text{D}|\;(|"
                  r"[[S:\mathbf r]]|,|[[A:\boldsymbol\Omega]]|)")
ST_ANGLE = status(r"[[E:G]]|\times|[[A:K]]| \text{ coupled}| \text{ partial differential equations}| \text{ in }|3\text{D}|"
                  r"\;(|[[S:\mathbf r]]|)")
ST_DG = status(r"1| \text{ linear system,}\;|[[E:G]]|\times|[[A:K]]|\times|[[S:N]]|\times|[[S:B]]|\approx 10^9|"
               r" \text{ unknowns}")


def morph(scene, a, b, run_time=2.4, pause=0.5, alias=None):
    """a -> b slowly, in one movement: parts with the same TeX are paired to their NEAREST counterpart (not as one group,
    as TransformMatchingTex does: a new 'd' would pull the old ones along) and move there; unpaired parts fade out or
    in where they are (author 2026-12-07: slow, a few parts per step, new things appear rather than slide in).
    alias: {TeX in b: TeX in a} to pair differently written parts (e.g. M^T with M)."""
    from scipy.optimize import linear_sum_assignment
    src, dst = {}, {}
    for p in a:
        src.setdefault(p.get_tex_string(), []).append(p)
    for q in b:
        dst.setdefault(q.get_tex_string(), []).append(q)
    anims, moved, new = [], [], []
    alias = alias or {}
    for key, qs in dst.items():
        ps = src.pop(alias.get(key, key), [])
        if ps:
            cost = np.array([[np.linalg.norm(p.get_center() - q.get_center()) for q in qs] for p in ps])
            rows, cols = linear_sum_assignment(cost)
            anims += [Transform(ps[r], qs[c]) for r, c in zip(rows, cols)]
            moved += [(ps[r], qs[c]) for r, c in zip(rows, cols)]
            anims += [FadeOut(ps[r]) for r in set(range(len(ps))) - set(rows)]
            new += [qs[c] for c in set(range(len(qs))) - set(cols)]
        else:
            new += qs
    anims += [FadeOut(p) for ps in src.values() for p in ps]
    anims += [FadeIn(q) for q in new]
    scene.play(*anims, run_time=run_time)
    scene.remove(a, *[p for p, _ in moved], *new)
    scene.add(b)
    scene.wait(pause)


def name_of(tex, sl, label, colour=TEXT):
    """A brace under parts sl of tex with a label (MathTex) and a short description."""
    grp = VGroup(*tex[sl])
    brace = Brace(grp, DOWN, buff=0.12, color=FIELD)
    lab = MathTex(label, font_size=FS, color=colour).next_to(brace, DOWN, buff=0.12)
    return brace, lab


# ---- the pictures ----------------------------------------------------------------------------------------------------
W, H = 4.4, 2.1                                   # drawing area of one picture (units)


def title(text, colour):
    return Text(text, font=FONT, font_size=24, color=colour, weight=SEMIBOLD)


def energy_panel():
    """A neutron spectrum (lethargy plot: 14 MeV peak, slowing-down plateau, thermal bump) cut into groups; one group
    shaded. Returns (axes, axis labels, curve, cuts, shade, its label)."""
    x0, y0 = -W / 2, -H / 2
    axes = VGroup(Arrow([x0, y0, 0], [x0 + W + 0.15, y0, 0], buff=0, stroke_width=2.5, color=TEXT,
                        max_tip_length_to_length_ratio=0.05),
                  Arrow([x0, y0, 0], [x0, y0 + H, 0], buff=0, stroke_width=2.5, color=TEXT,
                        max_tip_length_to_length_ratio=0.08))
    alab = VGroup(MathTex("E", font_size=32, color=TEXT).next_to(axes[0].get_end(), DOWN, buff=0.08),
                  MathTex(r"\psi", font_size=32, color=TEXT).next_to(axes[1].get_end(), LEFT, buff=0.1))

    def f(u):                                       # u in [0, 1]: log energy, thermal -> 14 MeV
        return (0.32 + 0.12 * u + 0.30 * np.exp(-((u - 0.07) / 0.05) ** 2)
                + 1.05 * np.exp(-((u - 0.9) / 0.03) ** 2))

    def pt(u):
        return np.array([x0 + 0.04 + u * (W - 0.1), y0 + 0.02 + f(u) * (H - 0.35) / 1.4, 0])

    curve = VMobject(stroke_color=TEXT, stroke_width=3).set_points_smoothly([pt(u) for u in np.linspace(0, 1, 160)])
    G = 12
    edges = np.linspace(0, 1, G + 1)
    cuts = VGroup(*[DashedLine([pt(u)[0], y0, 0], [pt(u)[0], pt(u)[1], 0], color=ACCENT, stroke_width=2,
                               dash_length=0.06) for u in edges[1:-1]])
    g = 10                                          # the shaded group: the one under the 14 MeV peak
    us = np.linspace(edges[g], edges[g + 1], 40)
    shade = Polygon(np.array([pt(us[0])[0], y0, 0]), *[pt(u) for u in us], np.array([pt(us[-1])[0], y0, 0]),
                    stroke_width=0, fill_color=ACCENT, fill_opacity=0.45)
    glab = MathTex(r"\psi_g = \int_g \psi\, dE", font_size=30, color=ACCENT).next_to(shade, LEFT, buff=0.15).shift(0.55 * UP)
    return axes, alab, curve, cuts, shade, glab


def angle_panel():
    """The unit sphere (orthographic, tilted) with a product quadrature (Gauss-Legendre in mu x equal azimuths), drawn
    to read as 3D: a shaded disc, latitude and meridian circles solid in front and faint behind, the directions larger
    and darker in front. One direction Omega_k drawn. Returns (sphere, dots, arrow + label)."""
    Rs = 1.2
    tilt = -0.42
    rot = np.array([[1, 0, 0], [0, np.cos(tilt), -np.sin(tilt)], [0, np.sin(tilt), np.cos(tilt)]])

    def proj(v):
        w = rot @ v
        return np.array([Rs * w[0], Rs * w[2], 0]), w[1]          # screen (x, z up), depth (y: away from the viewer)

    # shading: concentric discs, lighter towards the upper left (light from there)
    shade = VGroup(*[Circle(radius=Rs * r, stroke_width=0, fill_color=interpolate_color(ManimColor("#dfe8f1"), WHITE, 1 - r),
                            fill_opacity=1).shift(0.25 * Rs * (1 - r) * (UP + LEFT))
                     for r in np.linspace(1, 0.15, 14)])
    outline = Circle(radius=Rs, color=FIELD, stroke_width=2.5)

    def ring(points):
        """A closed curve on the sphere: front segments solid, back ones faint."""
        out = VGroup()
        P = [proj(v) for v in points]
        for (p, d), (q, e) in zip(P, P[1:] + P[:1]):
            front = d + e < 0
            out.add(Line(p, q, stroke_color=FIELD, stroke_width=1.6 if front else 1.0, stroke_opacity=1 if front else 0.35))
        return out

    th = np.linspace(0, TAU, 72, endpoint=False)
    rings = VGroup(*[ring([np.array([np.sqrt(1 - z * z) * np.cos(a), np.sqrt(1 - z * z) * np.sin(a), z]) for a in th])
                     for z in (-0.6, 0.0, 0.6)],
                   *[ring([np.array([np.sin(a) * np.cos(ph), np.sin(a) * np.sin(ph), np.cos(a)]) for a in th])
                     for ph in (0.3, 0.3 + PI / 3, 0.3 + 2 * PI / 3)])
    mus, _ = np.polynomial.legendre.leggauss(6)
    pts = []
    for mu in mus:
        for a in (np.arange(12) + 0.5) * TAU / 12:
            sn = np.sqrt(1 - mu * mu)
            pts.append(proj(np.array([sn * np.cos(a), sn * np.sin(a), mu])))
    pts.sort(key=lambda pd: -pd[1])                                   # back to front
    dots = VGroup(*[Dot(p, radius=0.03 + 0.025 * (-d + 1) / 2, color=ELECTRON, fill_opacity=0.25 + 0.75 * (-d + 1) / 2)
                    for p, d in pts])
    front = [p for p, d in pts if d < -0.3]
    tip = max(front, key=lambda p: p[0] + 0.6 * p[1])               # a front direction, up and to the right
    arrow = Arrow(ORIGIN, tip, buff=0, color=ELECTRON, stroke_width=4, max_tip_length_to_length_ratio=0.2)
    alab = MathTex(r"\boldsymbol\Omega_k", font_size=32, color=ELECTRON).next_to(arrow.get_end(), UR, buff=0.05)
    return VGroup(shade, rings, outline), dots, VGroup(arrow, alab)


def space_panel():
    """A patch of a triangle mesh; each triangle its own three nodes (pulled towards its centroid: discontinuous
    between elements); one element shaded. Returns (mesh, nodes, element + label)."""
    rng = np.random.default_rng(4)
    nx, ny = 8, 4
    xs, ys = np.meshgrid(np.linspace(-W / 2, W / 2, nx), np.linspace(-H / 2, H / 2, ny))
    P = np.stack([xs.ravel(), ys.ravel()], 1)
    inner = (np.abs(P[:, 0]) < W / 2 - 1e-6) & (np.abs(P[:, 1]) < H / 2 - 1e-6)
    P[inner] += rng.uniform(-0.18, 0.18, (inner.sum(), 2))
    tri = Delaunay(P).simplices
    P3 = np.c_[P, np.zeros(len(P))]
    mesh = VGroup(*[Polygon(*P3[t], stroke_color=FIELD, stroke_width=2, fill_opacity=0) for t in tri])
    nodes = VGroup()
    cent = P3[tri].mean(1)
    for t, c in zip(tri, cent):
        for v in P3[t]:
            nodes.add(Dot(v + 0.22 * (c - v), radius=0.035, color=ION))
    pick = int(np.argmin(np.linalg.norm(cent - np.array([0.3, 0.1, 0]), axis=1)))
    elem = Polygon(*P3[tri[pick]], stroke_color=ION, stroke_width=3, fill_color=ION, fill_opacity=0.15)
    elab = MathTex("e", font_size=32, color=ION).move_to(cent[pick])
    return mesh, nodes, VGroup(elem, elab)


def place(group, k):
    """Put picture k (0 energy, 1 angle, 2 space), with its title and note, in the bottom row."""
    return group.move_to([PANEL_X[k], PANEL_Y, 0])


class Discretise(Scene):
    def construct(self):
        for t in (CONT, CONT_INT, GROUP_E, GROUP, COLLOC, ANGLE, OPS, DG):
            if t.width > MAX_W:
                t.scale_to_fit_width(MAX_W)
            t.move_to([0, EQ_Y, 0])
        for st in (ST_CONT, ST_GROUP, ST_ANGLE, ST_DG):
            st.move_to([0, EQ_Y + 1.2, 0])
        below = lambda m: m.next_to(CONT_INT, DOWN, buff=0.55)        # definitions, under the equation

        # 0: the continuous equation
        self.next_section("disc_cont")
        self.play(FadeIn(CONT, shift=0.2 * UP), run_time=1.0)
        self.play(FadeIn(ST_CONT), run_time=0.6)
        self.wait(0.5)

        # 1: energy: the spectrum cut into groups; integrate over group g; the multigroup equation (kernel as is)
        self.next_section("disc_energy")
        axes, alab, curve, cuts, shade, glab = energy_panel()
        epic = VGroup(axes, alab, curve, cuts, shade, glab)
        etitle = title("Energy · multigroup", ACCENT)
        enote = MathTex(r"G \text{ groups}", font_size=30, color=GREY)
        place(VGroup(etitle, epic, enote).arrange(DOWN, buff=0.2), 0)
        self.play(FadeIn(etitle), Create(axes), FadeIn(alab), run_time=0.7)
        self.play(Create(curve), run_time=1.0)
        self.play(LaggedStart(*[Create(c) for c in cuts], lag_ratio=0.08), FadeIn(enote), run_time=0.9)
        self.play(FadeIn(shade), FadeIn(glab), run_time=0.8)
        morph(self, CONT, CONT_INT, run_time=1.6)
        defs = below(VGroup(eq(r"\psi|_{|[[E:g]]|}| = \int_{|[[E:g]]|}|\psi\,d|[[E:E]]", fs=32)[0],
                            eq(r"\sigma|_{|[[E:g]]|}| = \frac{\int_{|[[E:g]]|}|\sigma\psi\,d|[[E:E]]|}{\int_{|[[E:g]]|}|\psi\,d|[[E:E]]|}",
                               fs=32)[0]).arrange(RIGHT, buff=0.9))
        self.play(FadeIn(defs, shift=0.1 * UP), run_time=0.8)
        self.wait(0.6)
        morph(self, CONT_INT, GROUP_E)
        self.play(FadeOut(defs), TransformMatchingTex(ST_CONT, ST_GROUP), run_time=1.2)
        self.wait(0.5)

        # 2: the scattering kernel in spherical harmonics (an angular step, not an energy one)
        self.next_section("disc_harmonics")
        kernel = below(eq(r"\sigma^s_{|[[E:gg']]|}|(|" + OMP + r"|\cdot|" + OM + r"|) = \sum_{|[[A:\ell]]|}|Y|_{|[[A:\ell]]|}|(|"
                          + OMP + r"|)\,|Y|_{|[[A:\ell]]|}|(|" + OM + r"|)\,|\sigma^s_{|[[A:\ell]]|[[E:gg']]|}", fs=32)[0])
        self.play(FadeIn(kernel, shift=0.1 * UP), run_time=0.8)
        self.wait(0.6)
        morph(self, GROUP_E, GROUP)
        self.play(FadeOut(kernel), run_time=0.6)
        self.wait(0.3)

        # 3: collocation: the equation only has to hold at K directions Omega_k (the integral still over all Omega')
        self.next_section("disc_colloc")
        sphere, dots, omega = angle_panel()
        apic = VGroup(sphere, dots, omega)
        atitle = title("Angle · discrete ordinates", ELECTRON)
        anote = VGroup(MathTex(r"\text{collocation at } K \text{ directions } \boldsymbol\Omega_k", font_size=30, color=GREY),
                       MathTex(r"\text{quadrature weights } w_k", font_size=30, color=GREY)).arrange(DOWN, buff=0.08)
        place(VGroup(atitle, apic, anote).arrange(DOWN, buff=0.2), 1)
        self.play(FadeIn(atitle), FadeIn(sphere[0]), Create(sphere[1:]), run_time=0.9)
        self.play(LaggedStart(*[FadeIn(d, scale=0.3) for d in dots], lag_ratio=0.01), FadeIn(anote[0]), run_time=1.0)
        self.play(GrowArrow(omega[0]), FadeIn(omega[1]), run_time=0.7)
        morph(self, GROUP, COLLOC)

        # 4: quadrature: the integral over Omega' becomes the weighted sum over the same directions
        self.next_section("disc_quad")
        quad = below(eq(r"\int|f|(|" + OMP + r"|)\,d|" + OMP + r"| \approx \sum_{|[[A:\kappa]]|}|w|_{|[[A:\kappa]]|}|f|_{|[[A:\kappa]]|}",
                        fs=32)[0])
        self.play(FadeIn(anote[1]), FadeIn(quad, shift=0.1 * UP), run_time=0.8)
        self.wait(0.6)
        morph(self, COLLOC, ANGLE)
        self.play(FadeOut(quad), TransformMatchingTex(ST_GROUP, ST_ANGLE), run_time=1.2)
        self.wait(0.5)

        # 5: name the pieces, then collapse into the operator form
        self.next_section("disc_ops")
        pictures = [m for m in self.mobjects if m is not ANGLE]          # the pictures stay through the collapse
        named = [name_of(ANGLE, STREAM, r"\boldsymbol\tau"), name_of(ANGLE, D, r"\mathbf D"),
                 name_of(ANGLE, SC, r"\mathfrak s"), name_of(ANGLE, M, r"\mathbf M")]
        descr = [r"\text{streaming + collision}", r"\text{moments}\to\text{angles}", r"\text{scatter}",
                 r"\text{angles}\to\text{moments}"]
        notes = VGroup(*[MathTex(d, font_size=28, color=GREY).next_to(l, DOWN, buff=0.1 + 0.32 * (k % 2))   # staggered: D's and s's notes collide
                       for k, ((b, l), d) in enumerate(zip(named, descr))])
        self.play(LaggedStart(*[AnimationGroup(GrowFromCenter(b), FadeIn(l, shift=0.1 * UP)) for b, l in named],
                              lag_ratio=0.35), FadeIn(notes, lag_ratio=0.3), run_time=2.0)
        self.wait(0.8)
        targets = {0: OPS[1], 1: OPS[3], 2: OPS[5], 3: OPS[7]}       # tau, D, s, M in OPS
        rest = [p for i, p in enumerate(ANGLE) if not any(s.start <= i < s.stop for s in (STREAM, D, SC, M))]
        self.play(*[FadeOut(VGroup(*ANGLE[s])) for s in (STREAM, D, SC, M)],
                  *[FadeOut(b) for b, _ in named], FadeOut(notes),
                  *[ReplacementTransform(l, targets[i]) for i, (_, l) in enumerate(named)],
                  ReplacementTransform(VGroup(*rest), VGroup(*[p for i, p in enumerate(OPS) if i not in (1, 3, 5, 7)])),
                  run_time=2.4)
        self.remove(*[m for m in self.mobjects if m not in pictures])
        self.add(OPS)
        self.wait(0.5)

        # 6: space: a mesh, each element its own nodes; the DG expansion, then the discrete system and its size
        self.next_section("disc_space")
        mesh, nodes, elem = space_panel()
        spic = VGroup(mesh, nodes, elem)
        stitle = title("Space · discontinuous Galerkin", ION)
        snote = MathTex(r"N \text{ elements } e \text{, } B \text{ basis functions } i", font_size=30, color=GREY)
        place(VGroup(stitle, spic, snote).arrange(DOWN, buff=0.2), 2)
        self.play(FadeIn(stitle), LaggedStart(*[Create(t) for t in mesh], lag_ratio=0.03), run_time=1.0)
        self.play(LaggedStart(*[FadeIn(n, scale=0.3) for n in nodes], lag_ratio=0.004), FadeIn(elem), FadeIn(snote),
                  run_time=1.0)
        expand = eq(r"\psi|_{|[[E:g]]|[[A:k]]|}|(|" + R + r"|) = \sum_{|[[S:e]]|,|[[S:i]]|}|\psi|_{|[[E:g]]|[[A:k]]|[[S:e]]|[[S:i]]|}"
                    r"|\, H|_{|[[S:e]]|[[S:i]]|}|(|" + R + "|)", fs=36)[0].next_to(OPS, DOWN, buff=0.6)
        self.play(FadeIn(expand, shift=0.1 * UP), run_time=0.8)
        self.wait(0.6)
        DG.move_to(OPS)
        morph(self, OPS, DG)
        self.play(FadeOut(expand), TransformMatchingTex(ST_ANGLE, ST_DG), run_time=1.2)
        self.wait(0.8)
