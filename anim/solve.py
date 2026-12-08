"""Solving the discretised system, and its adjoint (thesis Ch. 3: modeldevelopment.tex secs. 3.2-3.4). One slide.

Continues discretise.py: the equation and its status line open where that clip ended; under them, notes (left, two at a
time) and a large DG mesh (right) that carries the two key pictures.

Solve sections:
  solve_load    (autoplay) the discrete system and its status line as discretise.py left them; the mesh fades in
  solve_free    note: 1e9 unknowns, the matrix cannot be assembled -> matrix-free (Krylov: operator applications only)
  solve_slow    note: T couples only neighbours (upwind flux): one element per iteration; on the mesh a front spreads
                from one element, ring by ring, with an iteration counter (~N^(1/d) iterations to cross)
  solve_pre     the equation: precondition with T^-1 (stated, not derived; the moments form of the thesis is left
                out, author 2026-12-07); braces name A and b
  solve_sweep   T^-1 = one sweep: a direction Omega_k; the elements light up in upwind order, level by level, the
                whole mesh in one pass; one level outlined: its elements are independent (in parallel, GPU)
  solve_vjp     gradients via the VJP (known from the gradient slide; no 'adjoint', author 2026-12-07): reverse mode
                through psi = A^-1 b is b_bar = A^-T psi_bar, a solve with the transpose; A^T = I - H^T M^T S^T D^T T^-T
                (each operator transposed, the order reversed)
  solve_grad    T^-T = the same sweep with the direction reversed; the gradient costs one extra solve, independent
                of n -> the solver defines its VJP
Wording of the notes: DRAFT (Claude, 2026-12-07), from the thesis and the author's outline in chat.

    ./render.sh -qh 'solve.py:Solve@*'
"""
from collections import deque

import numpy as np
from scipy.spatial import Delaunay
from manim import *

from style import TEXT, ACCENT, ELECTRON, ION, FIELD, HEADING
from discretise import eq, morph, DG, ST_DG, EQ_Y, GREY

GOOD = ManimColor("#4a8f3f")
MESH_C = np.array([4.85, -1.9, 0])                 # mesh centre (slide ~ x 1484, y 785 px); left edge ~ slide x 1130
MW, MH = 6.6, 3.7
NOTE_W = 8.6
NOTE_X, NOTE_Y = -8.0, 0.15                         # top left of the notes (slide ~ x 96, y 600 px)

PRE1, PRE_SP = eq(r"\big(|\mathbf I| - |\mathbf T^{-1}|\,|\mathbf D|\,|\mathbf S|\,|\mathbf M|\,|\mathbf H|\big)",
          r"\psi|_{|[[E:g]]|[[A:k]]|[[S:e]]|[[S:i]]|}", "=",
          r"\mathbf T^{-1}|\,|\mathbf H|\,|q|_{|[[E:g]]|[[A:k]]|[[S:e]]|[[S:i]]|}")
TR1 = eq(r"\mathbf A^T| = |\big(|\mathbf I| - |\mathbf T^{-1}|\,|\mathbf D|\,|\mathbf S|\,|\mathbf M|\,|\mathbf H|\big)^T", fs=38)[0]
TR2 = eq(r"\mathbf A^T| = |\mathbf I| - |\mathbf H^T|\,|\mathbf M^T|\,|\mathbf S^T|\,|\mathbf D^T|\,|\mathbf T^{-T}", fs=38)[0]
TR_ALIAS = {r"\mathbf S^T": r"\mathbf S", r"\mathbf D^T": r"\mathbf D", r"\mathbf H^T": r"\mathbf H",
            r"\mathbf T^{-T}": r"\mathbf T^{-1}", r"\mathbf M^T": r"\mathbf M"}


def note(main, sub=None):
    """A note: one line of text (MathTex, \\text for words), optionally a smaller grey line under it."""
    g = VGroup(MathTex(main, font_size=40, color=TEXT))
    if sub:
        g.add(MathTex(sub, font_size=32, color=GREY))
    return g.arrange(DOWN, aligned_edge=LEFT, buff=0.12)


def stack(*notes):
    """Notes under each other at the top left of the note area."""
    for n in notes:                                 # never into the mesh (left edge ~ x = 0.7)
        for line in n:
            if line.width > NOTE_W:
                line.scale_to_fit_width(NOTE_W)
        n.arrange(DOWN, aligned_edge=LEFT, buff=0.12)
    g = VGroup(*notes).arrange(DOWN, aligned_edge=LEFT, buff=0.5)
    return g.move_to([NOTE_X, NOTE_Y, 0], aligned_edge=UL)


# ---- the mesh and its graphs ------------------------------------------------------------------------------------------
def build_mesh():
    rng = np.random.default_rng(7)
    nx, ny = 16, 9
    xs, ys = np.meshgrid(np.linspace(-MW / 2, MW / 2, nx), np.linspace(-MH / 2, MH / 2, ny))
    P = np.stack([xs.ravel(), ys.ravel()], 1)
    inner = (np.abs(P[:, 0]) < MW / 2 - 1e-6) & (np.abs(P[:, 1]) < MH / 2 - 1e-6)
    P[inner] += rng.uniform(-0.13, 0.13, (inner.sum(), 2))
    tri = Delaunay(P).simplices
    edges = {}                                      # edge -> elements sharing it
    for e, t in enumerate(tri):
        for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
            edges.setdefault(tuple(sorted((a, b))), []).append(e)
    nbr = [[] for _ in tri]                         # (neighbour, outward normal of the shared edge)
    for (a, b), es in edges.items():
        if len(es) == 2:
            for e, f in (es, es[::-1]):
                c = P[[v for v in tri[e] if v not in (a, b)][0]]
                d = P[b] - P[a]
                n = np.array([d[1], -d[0]])
                if np.dot(n, (P[a] + P[b]) / 2 - c) < 0:
                    n = -n
                nbr[e].append((f, n / np.linalg.norm(n)))
    P3 = np.c_[P, np.zeros(len(P))] + MESH_C
    polys = VGroup(*[Polygon(*P3[t], stroke_color=FIELD, stroke_width=1.6, fill_color=WHITE, fill_opacity=0) for t in tri])
    cent = P3[tri].mean(1)
    return polys, nbr, cent


def rings(nbr, seed):
    """Graph distance (in elements) from the seed element."""
    dist = [-1] * len(nbr)
    dist[seed] = 0
    q = deque([seed])
    while q:
        e = q.popleft()
        for f, _ in nbr[e]:
            if dist[f] < 0:
                dist[f] = dist[e] + 1
                q.append(f)
    return dist


def levels(nbr, w):
    """Sweep levels for direction w: an element depends on the neighbours across its inflow faces (w . n < 0);
    level = 1 + the highest level upwind (Kahn's algorithm; straight-sided triangles: no cycles)."""
    up = [[f for f, n in nbr[e] if np.dot(w, n) < 0] for e in range(len(nbr))]
    down = [[] for _ in nbr]
    for e, us in enumerate(up):
        for f in us:
            down[f].append(e)
    deg = [len(u) for u in up]
    lev = [0] * len(nbr)
    q = deque([e for e in range(len(nbr)) if deg[e] == 0])
    while q:
        e = q.popleft()
        for f in down[e]:
            lev[f] = max(lev[f], lev[e] + 1)
            deg[f] -= 1
            if deg[f] == 0:
                q.append(f)
    return lev


def sweep(scene, polys, lev, c0, c1, run_time=2.6):
    """Light the elements level by level, colour from c0 (first) to c1 (last)."""
    L = max(lev)
    by = [[e for e in range(len(lev)) if lev[e] == l] for l in range(L + 1)]
    scene.play(LaggedStart(*[AnimationGroup(*[polys[e].animate.set_fill(interpolate_color(c0, c1, l / L), 0.75)
                                              for e in es]) for l, es in enumerate(by)], lag_ratio=0.6),
               run_time=run_time)
    return by


class Solve(Scene):
    def construct(self):
        for t in (DG, PRE1):
            t.move_to([0, EQ_Y, 0])
        ST_DG.move_to([0, EQ_Y + 1.2, 0])
        for t in (TR1, TR2):
            t.move_to([0, EQ_Y - 1.05, 0])
        polys, nbr, cent = build_mesh()

        # load: where discretise.py ended (equation + status line); the mesh, large
        self.next_section("solve_load")
        self.add(DG, ST_DG)
        self.play(LaggedStart(*[Create(p) for p in polys], lag_ratio=0.004), run_time=1.2)
        self.wait(0.3)

        # 1: matrix-free
        self.next_section("solve_free")
        n1 = note(r"\text{no matrix} \;\to\; \text{matrix-free (Krylov)}")
        n2 = note(r"\mathbf T\text{: neighbours only}",
                  r"\to \sim N^{1/d} \text{ iterations}")
        stack(n1, n2)
        self.play(FadeIn(n1, shift=0.1 * UP), run_time=0.8)
        self.wait(0.5)

        # 2: why that is slow: information moves one element per iteration
        self.next_section("solve_slow")
        self.play(FadeIn(n2[0], shift=0.1 * UP), run_time=0.8)
        seed = int(np.argmin(np.linalg.norm(cent - (MESH_C + np.array([-MW / 2 + 0.3, 0.2, 0])), axis=1)))
        dist = rings(nbr, seed)
        counter = MathTex(r"\text{iteration } 0", font_size=30, color=ION).next_to(polys, UP, buff=0.15, aligned_edge=LEFT)
        self.play(FadeIn(counter), polys[seed].animate.set_fill(ION, 0.8), run_time=0.5)
        for r in range(1, max(dist) + 1):
            new = MathTex(rf"\text{{iteration }} {r}", font_size=30, color=ION).move_to(counter, aligned_edge=LEFT)
            ring = [e for e in range(len(dist)) if dist[e] == r]
            self.play(*[polys[e].animate.set_fill(ION, 0.55) for e in ring], Transform(counter, new),
                      run_time=0.45 if r <= 4 else 0.13, rate_func=linear)
        self.play(FadeIn(n2[1], shift=0.1 * UP), run_time=0.7)
        self.wait(0.5)

        # 3: precondition with T^-1, unknowns the moments (stated, not derived)
        self.next_section("solve_pre")
        n3 = note(r"\text{precondition with } \mathbf T^{-1}",
                  r"\to \text{ iterations independent of the mesh}")
        n4 = note(r"\mathbf T^{-1} = \text{one sweep}",
                  r"\text{each level in parallel (GPU)}")
        stack(n3, n4)
        self.play(FadeOut(n1), FadeOut(n2), FadeOut(counter), *[p.animate.set_fill(opacity=0) for p in polys], run_time=0.8)
        morph(self, DG, PRE1, run_time=2.0, pause=0.3)
        bA = Brace(VGroup(*PRE1[PRE_SP[0]]), DOWN, buff=0.1, color=FIELD)          # (I - T^-1 D S M H)
        bb = Brace(VGroup(*PRE1[PRE_SP[3]]), DOWN, buff=0.1, color=FIELD)          # T^-1 H q
        lA = MathTex(r"\mathbf A", font_size=36, color=TEXT).next_to(bA, DOWN, buff=0.08)
        lb = MathTex(r"\mathbf b", font_size=36, color=TEXT).next_to(bb, DOWN, buff=0.08)
        names = VGroup(bA, bb, lA, lb)
        self.play(FadeIn(n3[0], shift=0.1 * UP), GrowFromCenter(bA), GrowFromCenter(bb), FadeIn(lA), FadeIn(lb), run_time=0.8)
        self.play(FadeIn(n3[1], shift=0.1 * UP), run_time=0.6)
        self.wait(0.5)

        # 4: the sweep: the whole mesh in one pass, level by level
        self.next_section("solve_sweep")
        ang = 0.45
        w = np.array([np.cos(ang), np.sin(ang)])
        lev = levels(nbr, w)
        start = polys.get_corner(UL) + np.array([0.15, 0.12, 0])          # above the mesh, top left
        omega = Arrow(start, start + 0.9 * np.r_[w, 0], buff=0, color=ELECTRON, stroke_width=5,
                      max_tip_length_to_length_ratio=0.3)
        olab = MathTex(r"\boldsymbol\Omega_k", font_size=34, color=ELECTRON).next_to(omega, RIGHT, buff=0.1)
        self.play(FadeIn(n4[0], shift=0.1 * UP), GrowArrow(omega), FadeIn(olab), run_time=0.8)
        by = sweep(self, polys, lev, ManimColor("#cfe0ee"), ELECTRON)
        self.wait(0.4)
        mid = by[len(by) // 2]
        outline = VGroup(*[polys[e].copy().set_fill(opacity=0).set_stroke(ACCENT, 5) for e in mid])
        self.play(FadeIn(n4[1], shift=0.1 * UP), Create(outline), run_time=0.9)
        self.wait(0.6)
        self.play(FadeOut(outline), run_time=0.4)

        # 5: gradients: reverse mode (VJP) through the solve is a solve with the transpose; transpose A
        self.next_section("solve_vjp")
        n5 = note(r"\text{VJP: } \bar{\mathbf b} = \mathbf A^{-T}\bar{\boldsymbol\psi}",
                  r"\text{transpose, reverse the order}")
        n6 = VGroup(note(r"\mathbf T^{-T} = \text{reversed sweep}",
                         r"\to \text{ gradient: one extra solve}"),
                    VGroup(MathTex(r"\checkmark", font_size=46, color=GOOD),
                           MathTex(r"\text{the solver defines its VJP}", font_size=40, color=GOOD)).arrange(RIGHT, buff=0.2)
                    ).arrange(DOWN, aligned_edge=LEFT, buff=0.3)
        stack(n5, n6)
        self.play(FadeOut(n3), FadeOut(n4), FadeOut(names), *[p.animate.set_fill(opacity=0) for p in polys], run_time=0.7)
        self.play(FadeIn(n5[0], shift=0.1 * UP), run_time=0.8)
        self.wait(0.6)
        self.play(FadeIn(TR1, shift=0.1 * DOWN), FadeIn(n5[1], shift=0.1 * UP), run_time=0.8)
        self.wait(0.4)
        morph(self, TR1, TR2, alias=TR_ALIAS, run_time=2.4, pause=0.4)

        # 6: T^-T = the reversed sweep; the payoff
        self.next_section("solve_grad")
        back = Arrow(omega.get_end(), omega.get_start(), buff=0, color=HEADING, stroke_width=5,
                     max_tip_length_to_length_ratio=0.3)
        blab = MathTex(r"-\boldsymbol\Omega_k", font_size=34, color=HEADING).move_to(olab)
        self.play(ReplacementTransform(omega, back), ReplacementTransform(olab, blab), FadeIn(n6[0][0], shift=0.1 * UP),
                  run_time=0.8)
        L = max(lev)
        sweep(self, polys, [L - l for l in lev], ManimColor("#ecd3cb"), HEADING)
        self.wait(0.3)
        self.play(FadeIn(n6[0][1], shift=0.1 * UP), run_time=0.7)
        self.wait(0.3)
        self.play(FadeIn(n6[1], scale=1.1), run_time=0.7)
        self.wait(0.8)
