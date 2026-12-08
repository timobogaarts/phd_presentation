"""What jax-sbgeom builds (Part I, PROTOTYPE): plasma -> blanket layers -> coils -> coil frames -> coil winding surface.

Sections (one clip per click; render.sh copies each to videos/<section>.mp4):
  geometry_plasma   the plasma boundary (LCFS, VMEC Fourier surface) as a mesh
  geometry_layers   the layers grow out of it one by one (first wall, breeding blanket, support, shield, vessel):
                    offsets d along the LCFS normal, cut away in a staircase so the inner ones stay visible
  geometry_coils    the finite-size coils sweep in around them
  geometry_frames   the stellarator moves to the top right and shrinks; below it one coil three times, made finite-size
                    along a centroid, a Frenet-Serret and a rotation-minimised frame, growing along its length (plain
                    solids, no mesh lines; small frame arrows ride at the tip; the Frenet-Serret one flips where the
                    curvature turns)
  geometry_cws      the three coils go; the coil winding surface (a spline surface through the coils) appears,
                    translucent, on the stellarator; then the plasma-to-surface distance d_cws(theta, phi) (ray-traced
                    along the plasma normal) appears below as a heat map (coolwarm)
Data: ~/miniconda3/envs/jaxsbgeom/bin/python anim/make_geometry.py (jax-sbgeom meshes, anim/data/geometry.npz).
Rendering: the defense's GPU renderer (~/defense/presentation/anim/reactor.py, Solids: moderngl/EGL with a depth buffer,
imported, not copied), with the mesh edges drawn in its fragment shader from each vertex's grid indices (uv), in
several passes (the stellarator; the translucent winding surface over it; each demo coil with its own placement).
Labels and the thickness matrix are Cairo, on top (rays(): unused, kept).
    ./render.sh -qh 'geometry.py:Geometry@*'
"""
import sys
from pathlib import Path

import moderngl
import numpy as np

DEFENSE_ANIM = Path.home() / "defense" / "presentation" / "anim"
sys.path.insert(0, str(DEFENSE_ANIM))

from manim import *  # noqa: E402,F403

import reactor  # noqa: E402
from reactor import Solids, over, SUPERSAMPLE, FADE, LAG  # noqa: E402
from style import COIL, FIRST_WALL, BLANKET, SUPPORT, SHIELD, VESSEL, TEXT, FONT, ACCENT  # noqa: E402
from tube import CAMERA, ZOOM_RING, RING_SHIFT  # noqa: E402

DATA = dict(np.load(Path(__file__).parent / "data" / "geometry.npz"))
PLASMA = ManimColor("#d98c80")         # as the plasma model in integrated.py
CWS = ManimColor("#7fa6c9")            # the coil winding surface: light cottax blue, translucent
RAY = ManimColor("#005b96")            # the rays: cottax blue
E1, E2 = ManimColor("#005b96"), ACCENT  # frame arrows e1, e2 (the tangent in TEXT)
LAYER_COLORS = [("first_wall", FIRST_WALL), ("blanket", BLANKET), ("support", SUPPORT), ("shield", SHIELD),
                ("vessel", VESSEL)]
LAYERS = [k for k, _ in LAYER_COLORS]
DEMOS = [("centroid", "centroid"), ("frenet", "Frenet–Serret"), ("rmf", "rotation-minimised")]
SYSTEMS = ([("plasma", PLASMA)] + LAYER_COLORS + [("coils", COIL), ("cws", CWS)]
           + [(f"demo_{k}", COIL) for k, _ in DEMOS])
# make_geometry.py's cutaway: the coils (and so the coil winding surface) are cut away over CUT_COILS around CUT_CENTRE
CUT_CENTRE, CUT_COILS = 30 * DEGREES, (32 + 5 * 8 / 3) * DEGREES

ZOOM = 1.3 * ZOOM_RING * reactor.ZOOM_OUT   # a bit closer than the defense reactor clips (the mesh has to read)
THETA = reactor.END_THETA               # facing the cutaway head-on
# Placements (world scale about the origin, then a screen offset in frame units; visible x in about +-8.2, y +-4.7).
# The left column of the slide is text, so everything sits right of x ~ -0.5.
BIG = (0.72, (3.7, -0.15))              # the stellarator, clicks 1-3
SMALL = (0.42, (5.2, 2.35))             # ... from click 4: top right
DEMO_SCALE, DEMO_Y, DEMO_X = 1.3, -1.72, (1.2, 4.0, 6.8)   # the three demo coils, below it
LABEL_Y = -3.8
HEAT = dict(x=3.4, y=-1.9, w=5.2, h=2.6)   # the thickness matrix (centre, size in frame units)
BAR_W = 0.18                               # its colour bar: width, centre x (0.2 right of the matrix)
BAR_X = HEAT["x"] + HEAT["w"] / 2 + 0.2 + BAR_W / 2
LINE_PX = 1.4                           # mesh line width in output pixels at 2304 px wide (scales with resolution)
EDGE = 0.55                             # how dark the mesh lines are (0 = invisible, 1 = black)
GLASS = 0.22                            # opacity of the winding surface (its mesh lines a bit more)
WASH = 0.8                              # how far the coils wash out behind the rays

# ---- timing (seconds; multiples of 0.2 s) ----
PLASMA_IN, LAYER_GROW, LAYER_GAP, COIL_GROW, HOLD = 1.2, 0.8, 0.2, 2.4, 1.0
MOVE, DEMO_GROW, CWS_IN, RAY_GROW, FADE_T = 1.2, 4.0, 1.2, 1.6, 0.6

VERTEX = reactor.VERTEX.replace(
    "in float reveal, lag;", "in float reveal, lag;\nin vec2 uv;\nin float wire;\nout vec2 v_uv;\nout float v_wire;"
).replace("v_reveal = reveal;", "v_uv = uv; v_wire = wire; v_reveal = reveal;")
EDGES = """    // mesh edges: grid lines where u or v is a whole number, the triangles' diagonal where u - v is
    vec2 g = abs(fract(v_uv - 0.5) - 0.5) / max(fwidth(v_uv), 1e-6);
    float dg = v_uv.x - v_uv.y;
    float dd = abs(fract(dg - 0.5) - 0.5) / max(fwidth(dg), 1e-6);
    float line = 1.0 - smoothstep(lw - 1.0, lw, min(min(g.x, g.y), dd));
    c = mix(c, c * 0.25, edge * line);
    float a = v_wire > 0.5 ? glass + 0.35 * line : 1.0;   // the winding surface: translucent, its edges a bit more
    bool in_front"""
SOLID = reactor.SOLID.replace(
    "in float v_reveal, v_lag, v_z;",
    "in float v_reveal, v_lag, v_z;\nin vec2 v_uv;\nin float v_wire;\nuniform float lw, edge, glass;"
).replace("    bool in_front", EDGES).replace("front = in_front ? vec4(c, 1.0) : vec4(0.0);",
                                              "front = in_front ? vec4(c * a, a) : vec4(0.0);")
assert "vec4(c * a, a)" in SOLID


def growing(key):
    """Parts that grow along their length (reveal), not outward: the coils and the demo coils."""
    return key == "coils" or key.startswith("demo_")


class MeshSolids(Solids):
    VERTEX, SOLID = VERTEX, SOLID
    ATTRS = reactor.ATTRS | {"uv": 2, "wire": 1}

    def set_view(self, camera, *args, **kwargs):
        super().set_view(camera, *args, **kwargs)
        self.solid["lw"].value = LINE_PX * SUPERSAMPLE * camera.pixel_width / 2304
        self.solid["edge"].value = EDGE
        self.solid["glass"].value = GLASS

    def render(self, camera, progress, model):
        """reactor.Solids.render without the plasma split, the demo coils growing like the coils."""
        self.set_view(camera, None, model)
        self.ctx.enable(moderngl.DEPTH_TEST)
        self.ctx.disable(moderngl.CULL_FACE)
        self.plasma_fbo.use()
        self.plasma_fbo.clear(-1e9, 0, 0, 0, depth=1.0)
        fading = [k for k, t in progress.items() if not growing(k) and 0 < t < FADE]
        alpha = progress[fading[0]] / FADE if fading else 1.0
        with_ = self.pass_(progress)
        if not fading:
            return with_
        without = self.pass_({k: t for k, t in progress.items() if k not in fading})
        return [alpha * w + (1 - alpha) * o for w, o in zip(with_, without)]

    def pass_(self, progress, glass=None):
        self.fbo.use()
        self.fbo.clear(0, 0, 0, 0, depth=1.0)
        self.plasma_z.use(0)
        self.solid["plasma_z"].value = 0
        for key, t in progress.items():
            if t <= 0:
                continue
            s = float(np.clip(t, 0, 1))
            self.solid["color"].value = tuple(self.colors[key])
            self.solid["edge"].value = 0.0 if key.startswith("demo_") else EDGE     # the demo coils: plain solids
            self.solid["progress"].value = s if growing(key) else 1.0
            self.solid["lag_frac"].value = LAG if key == "coils" else 0.0
            self.solid["grow"].value = 1.0 if growing(key) else s * s * (3 - 2 * s)
            self.vaos[key].render()
        level = int(np.log2(SUPERSAMPLE))
        out = []
        for tex in self.layers:
            tex.build_mipmaps(0, level)
            w, h = self.size[0] >> level, self.size[1] >> level
            img = np.frombuffer(tex.read(level=level), np.uint8).reshape(h, w, 4)[::-1]
            out.append(img.astype(np.float32) / 255)
        front, back = out
        return back, front


class MeshCamera(ThreeDCamera):
    draws = None                # callable -> [(progress dict, model)], drawn in order
    images = None               # callable -> [(rgba uint8 image, (x, y, w, h) box in frame units, opacity)]

    def capture_mobjects(self, mobjects, **kwargs):
        if self.draws is not None:
            if not hasattr(self, "solids"):
                self.solids = MeshSolids(self, parts=PARTS, systems=SYSTEMS)
            self.reset_rotation_matrix()
            for progress, model in self.draws():
                if any(t > 0 for t in progress.values()):
                    for layer in self.solids.render(self, progress, model):
                        over(self.pixel_array, layer)
        for img, box, opacity in (self.images() if self.images else []):
            if opacity > 0:
                over(self.pixel_array, self.image_layer(img, box, opacity))
        super().capture_mobjects(mobjects, **kwargs)     # rays, labels on top

    def image_layer(self, img, box, opacity):
        """A full-frame premultiplied RGBA layer (0..1) with img stretched (nearest) over box = (x, y, w, h).
        (Manim's ImageMobject fails with this Pillow version.)"""
        H, W = self.pixel_height, self.pixel_width
        x, y, w, h = box
        x0 = int((x - w / 2 + self.frame_width / 2) / self.frame_width * W)
        x1 = int((x + w / 2 + self.frame_width / 2) / self.frame_width * W)
        y0 = int((self.frame_height / 2 - y - h / 2) / self.frame_height * H)
        y1 = int((self.frame_height / 2 - y + h / 2) / self.frame_height * H)
        rows = np.linspace(0, img.shape[0] - 1e-6, y1 - y0).astype(int)
        cols = np.linspace(0, img.shape[1] - 1e-6, x1 - x0).astype(int)
        layer = np.zeros((H, W, 4), np.float32)
        layer[y0:y1, x0:x1] = img[rows][:, cols].astype(np.float32) / 255 * opacity
        return layer

    def project(self, x, model):
        """Frame coordinates of world points x (..., 3) as the GPU draws them (reactor.VERTEX with this model)."""
        self.reset_rotation_matrix()
        rot, focal = self.get_rotation_matrix(), self.get_focal_distance()
        p = (model[0] * x) @ rot.T
        f = focal / (focal - p[..., 2:3])
        s = p[..., :2] * f * self.get_zoom() + [model[1][0], self.screen_shift + model[1][1]]
        return np.concatenate([s, np.zeros_like(s[..., :1])], -1)

    def facing(self, x, n, model):
        """True where direction n at world point x faces the camera."""
        self.reset_rotation_matrix()
        rot, focal = self.get_rotation_matrix(), self.get_focal_distance()
        eye = rot.T @ np.array([0, 0, focal]) / model[0]
        return ((eye - x) * n).sum(-1) > 0


TILT = 25 * DEGREES                     # the demo coils turn this much about the vertical from facing the camera


def face_camera(rot):
    """Turn the demo coil (meshes and frames in DATA, in place) so it stands: its long axis up the screen, its plane
    facing the camera, turned by TILT about the vertical. rot: the camera's rotation (screen = rot @ world)."""
    line = DATA["demo_line"]
    axes = np.linalg.svd(line - line.mean(0))[2]          # long axis, short axis, normal
    if axes[2] @ np.cross(axes[0], axes[1]) < 0:
        axes[2] *= -1
    c, s_ = np.cos(TILT), np.sin(TILT)
    lean = np.array([[c, 0, s_], [0, 1, 0], [-s_, 0, c]])
    stand = np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]])  # screen x <- short axis, y <- long axis (right-handed)
    R = (rot.T @ lean @ stand @ axes).astype(np.float32)   # world <- screen <- coil axes
    for k in list(DATA):
        if k.startswith("demo_") and not k.endswith("_tri") and DATA[k].ndim == 2 and DATA[k].shape[1] == 3:
            DATA[k] = DATA[k] @ R.T


PARTS = DATA


HEAT_STOPS = ["#3b4cc0", "#6788ee", "#9abbff", "#c9d7f0", "#edd1c2", "#f7a889", "#e26952", "#b40426"]  # coolwarm: little space -> much


def heat_image(d, up=8):
    """The thickness matrix as an image (phi across, theta up), bilinearly upsampled by up, on HEAT_STOPS."""
    stops = [ManimColor(c) for c in HEAT_STOPS]
    nt, np_ = d.shape
    ti, pj = np.linspace(0, nt - 1, nt * up), np.linspace(0, np_ - 1, np_ * up)
    d = np.array([np.interp(pj, np.arange(np_), row) for row in d])                   # along phi
    d = np.array([np.interp(ti, np.arange(nt), col) for col in d.T]).T                # along theta
    u = (d - d.min()) / (d.max() - d.min()) * (len(stops) - 1)
    j = np.minimum(u.astype(int), len(stops) - 2)
    w = (u - j)[..., None]
    rgb_stops = np.array([c.to_rgb() for c in stops])
    rgb = (1 - w) * rgb_stops[j] + w * rgb_stops[j + 1]
    img = (np.concatenate([rgb[::-1], np.ones(d.shape + (1,))], -1) * 255).astype(np.uint8)   # RGBA, theta up
    return img, stops


def fader(group, on=0.0):
    """A tracker (0..1) that sets the opacity of a screen-pinned group in place. (FadeIn / FadeOut animate a copy that
    is not pinned, which the 3D camera draws mirrored for a frame.) Keeps each part's own stroke and fill opacity."""
    parts = [m for m in group.get_family() if isinstance(m, VMobject)]
    base = [(m.get_stroke_opacity(), m.get_fill_opacity()) for m in parts]
    t = ValueTracker(on)

    def apply(_):
        a = t.get_value()
        for m, (so, fo) in zip(parts, base):
            m.set_stroke(opacity=so * a, family=False)
            m.set_fill(opacity=fo * a, family=False)
    apply(None)
    group.add_updater(apply)
    return t


class Geometry(ThreeDScene):
    def __init__(self, **kwargs):
        super().__init__(camera_class=MeshCamera, **kwargs)

    def get_moving_and_static_mobjects(self, animations):
        moving, static = super().get_moving_and_static_mobjects(animations)
        return moving + static, []

    def construct(self):
        self.set_camera_orientation(phi=CAMERA["phi"], theta=THETA, zoom=ZOOM)
        cam = self.camera
        cam.screen_shift = RING_SHIFT
        cam.reset_rotation_matrix()
        face_camera(cam.get_rotation_matrix())
        p = {k: ValueTracker(0) for k, _ in SYSTEMS}
        place = ValueTracker(0)                 # 0 = BIG, 1 = SMALL
        wash = ValueTracker(0)                  # the coils: 0 = own colour, 1 = washed out (behind the rays)
        base = {}

        def model():
            u = smooth(place.get_value())
            return (BIG[0] + u * (SMALL[0] - BIG[0]),
                    tuple(b + u * (s - b) for b, s in zip(BIG[1], SMALL[1])))
        self.model = model

        def draws():
            solids = cam.solids
            if not base:
                base.update({k: v.copy() for k, v in solids.colors.items()})
            solids.colors["coils"] = (base["coils"] + WASH * wash.get_value() * (1 - base["coils"])).astype("f4")
            main = {k: p[k].get_value() for k in ["plasma", *LAYERS, "coils"]}
            out = [(main, model()), ({"cws": p["cws"].get_value()}, model())]
            for (k, _), x in zip(DEMOS, DEMO_X):
                out.append(({f"demo_{k}": p[f"demo_{k}"].get_value()}, (DEMO_SCALE, (x, DEMO_Y))))
            return out
        cam.draws = draws
        clock = ValueTracker(0)          # keeps frames coming during waits (the solids are drawn by the camera)
        clock.add_updater(lambda m, dt: m.increment_value(dt))
        self.add(clock)

        self.next_section("geometry_plasma")
        self.play(p["plasma"].animate.set_value(1), run_time=PLASMA_IN, rate_func=linear)
        self.wait(HOLD)

        self.next_section("geometry_layers")
        for k in LAYERS:
            self.play(p[k].animate.set_value(1), run_time=LAYER_GROW, rate_func=linear)
            self.wait(LAYER_GAP)
        self.wait(HOLD)

        self.next_section("geometry_coils")
        self.play(p["coils"].animate.set_value(1), run_time=COIL_GROW, rate_func=linear)
        self.wait(HOLD)

        self.next_section("geometry_frames")
        self.play(place.animate.set_value(1), run_time=MOVE, rate_func=linear)
        demo = ValueTracker(0)
        arrows = self.frames(demo)
        self.add_fixed_in_frame_mobjects(arrows)
        labels = self.labels()
        self.add_fixed_in_frame_mobjects(labels)           # pinned to the screen first, then faded in place
        labels_on = fader(labels)
        self.play(labels_on.animate.set_value(1), run_time=FADE_T)
        self.play(demo.animate.set_value(1), *(p[f"demo_{k}"].animate.set_value(1) for k, _ in DEMOS),
                  run_time=DEMO_GROW, rate_func=linear)
        self.wait(HOLD)

        self.next_section("geometry_cws")
        self.play(labels_on.animate.set_value(0), self.arrows_on.animate.set_value(0), *(p[f"demo_{k}"].animate.set_value(0) for k, _ in DEMOS),
                  run_time=FADE_T)
        self.remove(labels, arrows)
        self.play(p["cws"].animate.set_value(1), run_time=CWS_IN, rate_func=linear)
        heat, img = self.heat()
        heat_on = ValueTracker(0)
        bar_img = heat_image(np.linspace(0, 1, 512)[:, None] * np.ones((1, 2)), up=1)[0]       # low at the bottom
        cam.images = lambda: [(img, (HEAT["x"], HEAT["y"], HEAT["w"], HEAT["h"]), heat_on.get_value()),
                              (bar_img, (BAR_X, HEAT["y"], BAR_W, HEAT["h"]), heat_on.get_value())]
        self.add_fixed_in_frame_mobjects(heat)
        heat_fade = fader(heat)
        self.play(heat_fade.animate.set_value(1), heat_on.animate.set_value(1), run_time=FADE_T)
        self.wait(2 * HOLD)

    def frames(self, demo):
        """Small frame arrows (tangent, e1, e2) at the growing tip of each demo coil."""
        line, tan = DATA["demo_line"].astype(float), DATA["demo_tangent"].astype(float)
        L = 0.24                                                    # arrow length (world units, before DEMO_SCALE)
        project = self.camera.project
        self.arrows_on = ValueTracker(1)                            # for fading them out
        groups = VGroup()
        for (k, _), x in zip(DEMOS, DEMO_X):
            e1, e2 = DATA[f"demo_e1_{k}"].astype(float), DATA[f"demo_e2_{k}"].astype(float)
            g = VGroup(*[Arrow(ORIGIN, RIGHT, buff=0, stroke_width=3, color=c, tip_length=0.1,
                               max_tip_length_to_length_ratio=0.35, max_stroke_width_to_length_ratio=10)
                         for c in (TEXT, E1, E2)])

            def upd(g, e1=e1, e2=e2, x=x):
                u = demo.get_value()
                u = u * u * (3 - 2 * u)                             # the shader's reveal front: smoothstep(progress)
                i = int(round(u * (len(line) - 1)))
                pts = project(np.array([line[i], line[i] + L * tan[i], line[i] + L * e1[i], line[i] + L * e2[i]]),
                              (DEMO_SCALE, (x, DEMO_Y)))
                for arrow, tip in zip(g, pts[1:]):
                    arrow.put_start_and_end_on(pts[0], tip)
                g.set_opacity(float(np.clip(20 * demo.get_value(), 0, 1)) * self.arrows_on.get_value())  # in with the coil
            upd(g)
            g.add_updater(upd)
            groups.add(g)
        return groups

    def labels(self):
        """The frame names under the demo coils."""
        return VGroup(*[Text(name, font=FONT, color=TEXT).scale(0.36).move_to([x, LABEL_Y, 0])
                        for (_, name), x in zip(DEMOS, DEMO_X)])

    def rays(self):
        """Rays where the coil winding surface is (outside the cutaway) and facing the camera: lines with end dots,
        growing from the plasma boundary with the returned tracker."""
        st, en, ph = DATA["rays_start"].astype(float), DATA["rays_end"].astype(float), DATA["rays_phi"]
        rel = np.mod(ph - CUT_CENTRE, 2 * PI)
        ok = (rel > CUT_COILS + 3 * DEGREES) & (rel < 2 * PI - CUT_COILS - 3 * DEGREES)
        ok &= self.camera.facing(st, en - st, self.model())
        st, en = st[ok], en[ok]
        grow = ValueTracker(0)
        group = VGroup(*[VGroup(Line(ORIGIN, RIGHT, stroke_color=RAY, stroke_width=3.0),
                                Dot(radius=0.04, color=RAY)) for _ in range(ok.sum())])

        def update(group):
            g = grow.get_value()
            s0 = self.camera.project(st, self.model())
            s1 = self.camera.project(st + max(g, 1e-3) * (en - st), self.model())
            for (line, dot), a0, a1 in zip(group, s0, s1):
                line.set_points_as_corners([a0, a1]).set_stroke(opacity=0.9)
                dot.move_to(a1).set_opacity(1 if g > 0.98 else 0)
        update(group)
        group.add_updater(update)
        return group, grow

    def heat(self):
        """The thickness matrix d_cws(theta, phi) over one module, with axes and a colour bar."""
        d = DATA["d_cws"]
        img, stops = heat_image(d)
        frame = Rectangle(width=HEAT["w"], height=HEAT["h"], stroke_color=TEXT, stroke_width=1.5)
        frame.move_to([HEAT["x"], HEAT["y"], 0])
        lab = lambda t: MathTex(t, color=TEXT).scale(0.55)
        x_lab = lab(r"\varphi").next_to(frame, DOWN, buff=0.12)
        y_lab = lab(r"\theta").next_to(frame, LEFT, buff=0.15)
        title = lab(r"d_{\text{cws}}(\theta, \varphi)").next_to(frame, UP, buff=0.12)
        # the colour bar: an outline here; its gradient is an image drawn by the camera (smooth, no bands)
        bar = Rectangle(width=BAR_W, height=HEAT["h"], stroke_color=TEXT, stroke_width=0.8)
        bar.move_to([BAR_X, HEAT["y"], 0])
        tick = lambda v: Text(f"{v:.1f} m", font=FONT, color=TEXT).scale(0.28)
        ticks = VGroup(tick(d.min()).next_to(bar, RIGHT, buff=0.1).align_to(bar, DOWN),
                       tick(d.max()).next_to(bar, RIGHT, buff=0.1).align_to(bar, UP))
        return VGroup(frame, x_lab, y_lab, title, bar, ticks), img
