"""
The scene's shade and air, as every renderer draws them (docs/viewer/lighting.glsl):

* shadow_tone   the colour a surface keeps in full shade, per channel: the share of its light
                that comes from the sky rather than the sun, from a clear-sky model at the
                fitted sun's elevation and the sun's and the sky's colours.
* fit_haze      the air's colour and depth, fitted to the photograph: the darkest surfaces at
                each distance (their own colour near black) show how much of the air's colour
                the distance has laid over them.
* TerrainLight  the sun's and the sky's visibility over the terrain, baked per vertex: a depth
                map rendered from the sun (the terrain and the static objects cast; sun_vis) and
                a height map rendered from above (the terrain's horizon and every object's
                footprint occlude the sky; sky_vis).

scripts/render-scene.py computes these when it builds a scene and draws with them;
scripts/export-web-scene.py writes the same numbers into the web bundle (manifest.light, the
terrain layers' _LIGHT attribute), which the viewer and Unity draw with the same GLSL.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "cache" / "terrain-light"

LUM = np.array([0.2126, 0.7152, 0.0722])


def _srgb_to_linear(a):
    a = np.asarray(a, dtype=np.float64)
    return np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)


# ── shadow tone ──────────────────────────────────────────────────────────────────

def clear_sky_split(elevation_deg: float) -> tuple[float, float]:
    """(direct sun on a level surface, diffuse sky) irradiance, W/m^2, of a clear sky at the
    sun's elevation: Meinel's direct normal irradiance through the Kasten-Young air mass and a
    diffuse share that grows as the sun sinks (about 0.12 of the global at noon, 0.5 at 5 deg)."""
    el = max(float(elevation_deg), 0.5)
    am = 1.0 / (math.sin(math.radians(el)) + 0.50572 * (el + 6.07995) ** -1.6364)
    dni = 1361.0 * 0.7 ** (am ** 0.678)
    direct = dni * math.sin(math.radians(el))
    diffuse = 25.0 + 0.11 * 1361.0 * math.sin(math.radians(el)) ** 0.6 * (0.55 + 0.45 * math.exp(-el / 12.0))
    return direct, diffuse


def shadow_tone(scene: dict, ambient_rgb=None, cloudiness: float = 0.0) -> np.ndarray:
    """The factor (linear RGB) on a surface's colour in full shade.

    tone = sky / (sky + sun) per channel, the sky's and the sun's light each with its own
    colour (the scene's sun colour, the fitted ambient's tint) scaled to unit luminance and to
    the clear-sky model's irradiances at the sun's elevation. A cloudy sky (0..1, the plan's
    sky) washes the shade out toward no shade at all."""
    sun = ((scene.get("lighting") or {}).get("sun") or {})
    el = sun.get("elevation_deg")
    if el is None:
        d = np.asarray(sun.get("direction") or [0.3, 0.8, -0.5], dtype=np.float64)
        el = math.degrees(math.asin(float(np.clip(d[1] / max(np.linalg.norm(d), 1e-9), -1, 1))))
    direct, diffuse = clear_sky_split(float(el))
    k = diffuse / (diffuse + direct)
    colour = str(sun.get("color") or "#ffffff")
    s = np.array([int(colour[i:i + 2], 16) / 255.0 for i in (1, 3, 5)]) if colour.startswith("#") else np.ones(3)
    a = np.asarray(ambient_rgb if ambient_rgb is not None else (1.0, 1.0, 1.0), dtype=np.float64)
    s = np.maximum(s, 1e-3) / max(float(s @ LUM), 1e-3)
    a = np.maximum(a, 1e-3) / max(float(a @ LUM), 1e-3)
    tone = k * a / (k * a + (1.0 - k) * s)
    # A quarter of the colour shift (in log): light bounced off the sunlit ground and cliffs fills
    # the shade with the sun's own colour too, and a low sun's scene colour (a sunset's deep red)
    # left the shaded sand a grey-blue stain against a warm photograph. Held under 0.92.
    lum = float(tone @ LUM)
    tone = np.minimum(lum * (np.maximum(tone, 1e-4) / max(lum, 1e-4)) ** 0.25, 0.92)
    c = float(np.clip(cloudiness, 0.0, 1.0))
    return (tone * (1.0 - c) + c).astype(np.float64)


def photo_shade_ratio(context, log=print):
    """How dark the photograph's own shade is beside its sunlit surfaces: the ratio (linear
    luminance) of the shaded to the lit level of the photographed land, or None.

    Per region class of the photograph's land (so a dark tree is not read as a pale wall's
    shadow), the 12th over the 85th percentile of linear luminance; the median over classes
    with enough pixels, weighted by size. Crude -- albedo varies inside a class -- so it is
    only used as a floor on the modelled tone (lift_tone), held to 0.25..0.6."""
    try:
        img = context.input_image("input")
        a = np.asarray(img.image.convert("RGB"), dtype=np.float64) / 255.0
    except Exception:  # noqa: BLE001
        return None
    lum = _srgb_to_linear(a) @ LUM
    h = lum.shape[0]
    hsv_max, hsv_min = a.max(axis=2), a.min(axis=2)
    sat = (hsv_max - hsv_min) / np.maximum(hsv_max, 1e-6)
    blue = (a[..., 2] > a[..., 0] * 1.08) & (a[..., 2] >= a[..., 1])
    green = (a[..., 1] > a[..., 0] * 1.04) & (a[..., 1] > a[..., 2] * 1.04)
    land = np.ones_like(blue)
    land[: h // 3] &= ~blue[: h // 3]                       # the sky
    classes = {"green": land & green, "blue": land & blue & (np.arange(h)[:, None] > h // 3), "neutral": land & ~green & ~blue & (sat < 0.35)}
    vals, wts = [], []
    for name, m in classes.items():
        if name == "blue" or int(m.sum()) < 0.03 * lum.size:   # water mirrors the sky: not a shade measure
            continue
        lo, hi = np.percentile(lum[m], [12, 85])
        if hi > 1e-3:
            vals.append(lo / hi); wts.append(float(m.sum()))
    if not vals:
        return None
    r = float(np.average(vals, weights=wts))
    log(f"  light: the photograph's shade is {r:.2f} of its lit level ({len(vals)} class(es))")
    return r


def lift_tone(tone, photo_ratio, lo: float = 0.25, hi: float = 0.6) -> np.ndarray:
    """The modelled shade tone, never darker than the photograph's own shade (held to lo..hi;
    lo without a measurement): a clear-sky model alone leaves shade near black on screen, and
    built places are full of light bounced off pale stone."""
    tone = np.asarray(tone, dtype=np.float64)
    floor = float(np.clip(photo_ratio if photo_ratio is not None else lo, lo, hi))
    lum = float(tone @ LUM)
    if lum >= floor:
        return tone
    return np.minimum(tone * (floor / max(lum, 1e-4)), 0.92)


def plan_cloudiness(context) -> float:
    """The scene plan's sky as a cloud cover 0..1 (clear 0, overcast 1)."""
    try:
        plan = context.input_object("scene_plan") or {}
    except Exception:  # noqa: BLE001
        plan = {}
    sky = str(((plan.get("plan") or plan).get("sun") or {}).get("sky") or "clear").lower()
    return {"clear": 0.0, "mostly clear": 0.1, "partly cloudy": 0.3, "mostly cloudy": 0.6,
            "overcast": 0.9, "hazy": 0.4, "foggy": 0.9}.get(sky, 0.0)


def sky_colours(img) -> tuple[tuple, tuple]:
    """The sky's colour overhead (50-80 deg up) and at the horizon (0.5-6 deg up), linear RGB,
    from the skybox equirect: the gradient water.glsl reflects."""
    a = _srgb_to_linear(np.asarray(img.convert("RGB"), dtype=np.float64) / 255.0)
    H = a.shape[0]
    row = lambda lat: int(round((0.5 - lat / 180.0) * H))  # noqa: E731
    zen = a[row(80.0):row(50.0)].reshape(-1, 3).mean(axis=0)
    hor = a[row(6.0):row(0.5)].reshape(-1, 3).mean(axis=0)
    return tuple(float(v) for v in zen), tuple(float(v) for v in hor)


# ── haze ─────────────────────────────────────────────────────────────────────────

def fit_haze(context, scene: dict, log=print) -> dict:
    """The air fitted to the photograph: {"color": linear RGB, "scaleM": metres for 1/e,
    "evidence": "fit" | "plan", "err": rms of the fit}. Inside the photographed cone, each
    distance band's darkest surfaces (the 10th percentile of their dark channel over the air's
    colour) rise with distance as 1 - exp(-d / scale); the air's colour is the photographed sky
    just over the horizon. Falls back on the scene plan's haze distances where the photograph
    does not reach far enough to show it."""
    from pipeline.pipeline_context import ContextKey
    from util.captured_cone import captured_cone_from_context
    atm = scene.get("atmosphere") or {}
    plan_scale = float(atm.get("haze_far_m") or 4000.0) / 3.0
    plan_col = str(atm.get("haze_color") or "#c8d2e0")
    plan_rgb = _srgb_to_linear([int(plan_col[i:i + 2], 16) / 255.0 for i in (1, 3, 5)])
    out = {"color": [float(v) for v in plan_rgb], "scaleM": plan_scale, "evidence": "plan", "err": None}
    try:
        pano = context.input_panorama(ContextKey.PANORAMA)
        dep = context.input_depth(ContextKey.PANORAMA_DEPTH_METRIC)
        sky = context.input_sky_mask()
        img = np.asarray(pano.image.convert("RGB"), dtype=np.float64) / 255.0
        depth = np.asarray(dep.depth, dtype=np.float64)
    except Exception as e:  # noqa: BLE001
        log(f"  haze: plan values ({e})")
        return out
    H, W = depth.shape
    if img.shape[:2] != (H, W):
        from PIL import Image
        img = np.asarray(pano.image.convert("RGB").resize((W, H), Image.BILINEAR), dtype=np.float64) / 255.0
    skym = None
    if sky is not None:
        from PIL import Image
        skym = np.asarray(Image.fromarray((np.asarray(sky) > 0).astype(np.uint8) * 255).resize((W, H), Image.NEAREST)) > 127
    cone = captured_cone_from_context(context, W, H)
    if cone is None:
        return out
    u0, u1 = (int(round(v)) for v in cone.u_range)
    v0, v1 = (int(round(v)) for v in cone.v_range)
    u0, v0 = max(u0, 0), max(v0, 0)
    lin = _srgb_to_linear(img[v0:v1, u0:u1])
    d = depth[v0:v1, u0:u1]
    s = skym[v0:v1, u0:u1] if skym is not None else np.zeros(d.shape, bool)
    # The air's colour: the photographed sky's lowest rows in the cone.
    rows = np.flatnonzero(s.any(axis=1))
    if rows.size:
        low = rows[-max(3, rows.size // 8):]
        band = s[low]
        hcol = np.median(lin[low][band], axis=0)
    else:
        hcol = plan_rgb
    ok = (~s) & np.isfinite(d) & (d > 3.0)
    if ok.sum() < 500:
        out["color"] = [float(v) for v in hcol]
        return out
    dark = (lin / np.maximum(hcol, 1e-3)).min(axis=-1)
    dd, dk = d[ok], dark[ok]
    edges = np.geomspace(max(5.0, np.percentile(dd, 1)), max(np.percentile(dd, 99.5), 10.0), 14)
    xs, ys, ws = [], [], []
    for a, b in zip(edges[:-1], edges[1:]):
        sel = (dd >= a) & (dd < b)
        if sel.sum() < 80:
            continue
        xs.append(math.sqrt(a * b)); ys.append(float(np.percentile(dk[sel], 10))); ws.append(math.sqrt(sel.sum()))
    xs, ys, ws = np.array(xs), np.clip(np.array(ys), 0.0, 1.0), np.array(ws)
    out["color"] = [float(v) for v in hcol]
    if len(xs) < 4 or xs.max() < 150.0:
        log(f"  haze: the photograph reaches {xs.max() if len(xs) else 0:.0f} m; plan scale {plan_scale:.0f} m")
        return out
    # y = j + (1 - j) (1 - exp(-d / L)): j the darkest surfaces' own level, L the scale.
    best = None
    for L in np.geomspace(150.0, 60000.0, 160):
        t = np.exp(-xs / L)
        A = np.stack([t, 1.0 - t], axis=1)
        # y = j t + 1 (1 - t)  ->  y - (1 - t) = j t
        jt = np.clip(np.sum(ws * t * (ys - (1 - t))) / max(np.sum(ws * t * t), 1e-9), 0.0, 0.6)
        r = ys - (jt * t + (1.0 - t))
        e = float(np.sqrt(np.sum(ws * r * r) / np.sum(ws)))
        if best is None or e < best[0]:
            best = (e, float(L), float(jt))
    e, L, j = best
    # Trust the fit as far as the photograph's depth reaches; past it lean on the plan.
    reach = float(xs.max())
    w = float(np.clip(reach / L, 0.0, 1.0))
    scale = math.exp(w * math.log(L) + (1.0 - w) * math.log(plan_scale))
    # Whatever the plan says, the air cannot be thicker than the photograph shows: within its
    # reach the darkest surfaces rose by no more than about twice the fit's own scatter.
    floor = reach / max(-math.log(max(1.0 - 2.0 * e, 0.5)), 1e-3)
    scale = max(scale, floor)
    out.update(scaleM=float(scale), evidence="fit", err=round(e, 4), fitScaleM=round(L, 1), reachM=round(reach, 1),
               bins=[[round(float(x), 1), round(float(y), 3)] for x, y in zip(xs, ys)])
    log(f"  haze: fitted scale {L:.0f} m (rms {e:.3f}, the photograph reaches {reach:.0f} m) -> {scale:.0f} m, "
        f"colour {np.round(hcol, 3)}")
    return out


# ── baked sun and sky visibility on the terrain ──────────────────────────────────

def _orthocam(np_pose, half: float, depth: float):
    import pyrender
    return pyrender.OrthographicCamera(xmag=half, ymag=half, znear=0.05, zfar=depth)


def _look_pose(eye: np.ndarray, forward: np.ndarray, up_hint=(0.0, 1.0, 0.0)) -> np.ndarray:
    """A camera pose at eye looking along forward (pyrender cameras look down their -Z)."""
    z = -np.asarray(forward, dtype=np.float64)
    z /= np.linalg.norm(z)
    up = np.asarray(up_hint, dtype=np.float64)
    if abs(float(np.dot(up, z))) > 0.98:
        up = np.array([0.0, 0.0, 1.0])
    x = np.cross(up, z); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    p = np.eye(4)
    p[:3, 0], p[:3, 1], p[:3, 2], p[:3, 3] = x, y, z, eye
    return p


_BAKE_RENDERER = None


def _depth_scene(*groups):
    """One scene for every map (a primitive belongs to one renderer's context at a time): each
    group of primitives a mesh of its own, shown or hidden per map."""
    import pyrender
    sc = pyrender.Scene(bg_color=[0, 0, 0, 0])
    meshes = []
    for g in groups:
        m = pyrender.Mesh(primitives=list(g)) if g else None
        if m is not None:
            sc.add(m)
        meshes.append(m)
    return sc, meshes


def _show(meshes, *on):
    for m, v in zip(meshes, on):
        if m is not None:
            m.is_visible = bool(v)


def _render_depth(sc, pose: np.ndarray, half: float, depth: float, size: int) -> np.ndarray:
    """Orthographic depth (m along the view, 0 where nothing) of the scene from pose."""
    import pyrender
    zn, zf = 0.05, depth
    cam = sc.add(pyrender.OrthographicCamera(xmag=half, ymag=half, znear=zn, zfar=zf), pose=pose)
    sc.main_camera_node = cam
    # One renderer for every bake, kept: deleting an offscreen renderer terminates the process's
    # EGL display, which the caller's own renderer shares.
    global _BAKE_RENDERER
    if _BAKE_RENDERER is None:
        _BAKE_RENDERER = pyrender.OffscreenRenderer(size, size)
    r = _BAKE_RENDERER
    r.viewport_width, r.viewport_height = size, size
    try:
        d = r.render(sc, flags=pyrender.RenderFlags.DEPTH_ONLY)
    finally:
        sc.remove_node(cam)
    d = np.asarray(d, dtype=np.float64)
    hit = d > 0
    # pyrender linearises every depth buffer as a perspective one; undo it for the ortho camera.
    ndc = np.zeros_like(d)
    ndc[hit] = (zf + zn - 2.0 * zn * zf / d[hit]) / (zf - zn)
    out = np.zeros_like(d)
    out[hit] = zn + (ndc[hit] + 1.0) * 0.5 * (zf - zn)
    return out


def _release(sc) -> None:
    """Take the bake's meshes out of the renderer's context (an empty scene rendered once)."""
    import pyrender
    if _BAKE_RENDERER is None:
        return
    empty = pyrender.Scene()
    cam = empty.add(pyrender.OrthographicCamera(xmag=1.0, ymag=1.0, znear=0.05, zfar=2.0))
    _BAKE_RENDERER.viewport_width = _BAKE_RENDERER.viewport_height = 16
    _BAKE_RENDERER.render(empty, flags=pyrender.RenderFlags.DEPTH_ONLY)


def _bilinear(img: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    from scipy.ndimage import map_coordinates
    return map_coordinates(img, [y, x], order=1, mode="nearest")


class TerrainLight:
    """The sun's and the sky's visibility over the terrain, baked from the scene's casters.

    terrain: pyrender primitives of the ground (the terrain, its walls and formations); objects:
    the static objects that cast sun shadows; extra_sky: what else occludes the sky (the small
    plants). All in the renderer's GL frame. centre: the capture point; radius: how far out to
    bake (m). terrain_shade (0..1): how much the ground's own shadows count -- under a sun a few
    degrees up, every bump of a reconstructed height field throws a long stripe that the
    photograph's soft evening light does not have (scene_light.terrain_shade)."""

    SUN_PX = 8192
    TOP_NEAR_PX, TOP_NEAR_HALF = 1600, 40.0
    TOP_FAR_PX = 3072

    def __init__(self, terrain, objects, extra_sky, sun_dir: np.ndarray, centre: np.ndarray, radius: float,
                 key: str | None = None, log=print, terrain_shade: float = 1.0):
        self.terrain_shade = float(terrain_shade)
        self.sun = np.asarray(sun_dir, dtype=np.float64) / np.linalg.norm(sun_dir)
        self.centre = np.asarray(centre, dtype=np.float64)
        self.radius = float(radius)
        self.log = log
        cached = None
        if key:
            CACHE.mkdir(parents=True, exist_ok=True)
            path = CACHE / f"{key}.npz"
            if path.exists():
                try:
                    cached = np.load(path)
                except Exception:  # noqa: BLE001
                    cached = None
        span = 2.0 * self.radius + 400.0
        self.sun_pose = _look_pose(self.centre + self.sun * span * 0.5, -self.sun)
        self.sun_half, self.sun_depth = self.radius, span
        up = np.array([0.0, 1.0, 0.0])
        self.top_y = self.centre[1] + 600.0
        self.top_pose = _look_pose(np.array([self.centre[0], self.top_y, self.centre[2]]), -up, up_hint=(0.0, 0.0, -1.0))
        if cached is not None:
            self.sun_terr, self.sun_obj = cached["sun_terr"], cached["sun_obj"]
            self.top_near, self.top_far, self.ground = cached["near"], cached["far"], cached["ground"]
            log(f"  terrain light: from the cache ({key})")
            return
        sc, (mt, mo, mx) = _depth_scene(terrain, objects, extra_sky)
        _show((mt, mo, mx), 1, 0, 0)
        self.sun_terr = _render_depth(sc, self.sun_pose, self.sun_half, self.sun_depth, self.SUN_PX).astype(np.float32)
        _show((mt, mo, mx), 0, 1, 0)
        self.sun_obj = _render_depth(sc, self.sun_pose, self.sun_half, self.sun_depth, self.SUN_PX).astype(np.float32)
        _show((mt, mo, mx), 1, 1, 1)
        self.top_near = _render_depth(sc, self.top_pose, self.TOP_NEAR_HALF, 1400.0, self.TOP_NEAR_PX).astype(np.float32)
        self.top_far = _render_depth(sc, self.top_pose, self.radius, 1400.0, self.TOP_FAR_PX).astype(np.float32)
        _show((mt, mo, mx), 1, 0, 0)
        self.ground = _render_depth(sc, self.top_pose, self.radius, 1400.0, self.TOP_FAR_PX).astype(np.float32)
        _release(sc)
        if key:
            np.savez_compressed(CACHE / f"{key}.npz", sun_terr=self.sun_terr, sun_obj=self.sun_obj,
                                near=self.top_near, far=self.top_far, ground=self.ground)

    # The orthographic maps' pixel coordinates of world points.
    def _px(self, pose, half, size, pts):
        inv = np.linalg.inv(pose)
        q = pts @ inv[:3, :3].T + inv[:3, 3]
        x = (q[:, 0] / half * 0.5 + 0.5) * size - 0.5
        y = (0.5 - q[:, 1] / half * 0.5) * size - 0.5
        return x, y, -q[:, 2]

    def height(self, x: np.ndarray, z: np.ndarray) -> np.ndarray:
        """The top surface's height (terrain or object) at world (x, z); NaN past the bake."""
        pts = np.stack([x, np.zeros_like(x), z], axis=-1)
        out = np.full(len(x), np.nan)
        for img, half, size in ((self.top_far, self.radius, self.TOP_FAR_PX), (self.top_near, self.TOP_NEAR_HALF, self.TOP_NEAR_PX)):
            px, py, _ = self._px(self.top_pose, half, size, pts)
            inside = (px >= 0) & (px <= size - 1) & (py >= 0) & (py <= size - 1)
            if not inside.any():
                continue
            d = _bilinear(img, px[inside], py[inside])
            # Bilinear across an edge of nothing (0) would drag a height down: take the max of the
            # 2x2 neighbours where any is empty.
            h = np.where(d > 0, self.top_y - d, np.nan)
            out[inside] = np.where(np.isfinite(h), h, out[inside])
        return out

    def sun_vis(self, pts: np.ndarray, normals: Optional[np.ndarray] = None) -> np.ndarray:
        """Fraction of the sun seen from each point: percentage-closer filtering over a disc that
        grows with the distance to the blocker (the sun is half a degree across: a shadow's edge
        blurs by about 1 cm a metre from what casts it), at least ~0.15 m."""
        out = np.ones(len(pts))
        texel = 2.0 * self.sun_half / self.SUN_PX
        for m, w in ((self.sun_obj, 1.0), (self.sun_terr, self.terrain_shade)):
            if w <= 0.0:
                continue
            lit = self._sun_vis(pts, normals, 1.0, m)
            far = self._sun_vis(pts, normals, 6.0, m)
            wide = self._sun_vis(pts, normals, 18.0, m)
            d = self._blocker(pts, normals, m)
            pen = np.clip(0.0093 * d / texel, 1.0, 18.0)          # penumbra in texels
            a = np.clip((pen - 1.0) / 5.0, 0.0, 1.0)
            b = np.clip((pen - 6.0) / 12.0, 0.0, 1.0)
            v = (lit * (1 - a) + far * a) * (1 - b) + wide * b
            out *= 1.0 - w * (1.0 - v)
        return out

    def _blocker(self, pts, normals, sun_map) -> np.ndarray:
        """Metres from each point to what stands between it and the sun (0 where nothing)."""
        pts = np.asarray(pts, dtype=np.float64)
        texel = 2.0 * self.sun_half / self.SUN_PX
        p = pts + self.sun * texel
        px, py, dz = self._px(self.sun_pose, self.sun_half, self.SUN_PX, p)
        best = np.zeros(len(p))
        for o in (-4, 0, 4):
            for q in (-4, 0, 4):
                cx = np.clip(np.rint(px + o).astype(np.int64), 0, self.SUN_PX - 1)
                cy = np.clip(np.rint(py + q).astype(np.int64), 0, self.SUN_PX - 1)
                m = sun_map[cy, cx]
                occ = (m > 0) & (m < dz - 1.5 * texel)
                best = np.maximum(best, np.where(occ, dz - m, 0.0))
        return best

    def _sun_vis(self, pts: np.ndarray, normals: Optional[np.ndarray], step: float, sun_map) -> np.ndarray:
        """5x5 percentage-closer filtering, the taps `step` texels apart."""
        pts = np.asarray(pts, dtype=np.float64)
        texel = 2.0 * self.sun_half / self.SUN_PX
        p = pts.copy()
        if normals is not None:
            n = np.asarray(normals, dtype=np.float64)
            n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
            p += n * (2.0 * texel)                         # normal offset: no acne on the receiver
        p += self.sun * (1.0 * texel)
        px, py, dz = self._px(self.sun_pose, self.sun_half, self.SUN_PX, p)
        size = self.SUN_PX
        lit = np.zeros(len(p))
        cnt = 0
        for oy in (-2, -1, 0, 1, 2):
            for ox in (-2, -1, 0, 1, 2):
                if ox * ox + oy * oy > 5:
                    continue
                cx, cy = np.rint(px + ox * step).astype(np.int64), np.rint(py + oy * step).astype(np.int64)
                inside = (cx >= 0) & (cx < size) & (cy >= 0) & (cy < size)
                occ = np.zeros(len(p))
                cx_, cy_ = cx.clip(0, size - 1), cy.clip(0, size - 1)
                m = sun_map[cy_, cx_]
                # depth along the sun's view: an occluder nearer the sun than the point by more
                # than a texel's slope.
                occ = inside & (m > 0) & (m < dz - 1.5 * texel)
                lit += (~occ).astype(np.float64)
                cnt += 1
        return lit / cnt

    def sky_vis(self, pts: np.ndarray, normals: Optional[np.ndarray] = None) -> np.ndarray:
        """Fraction of the sky (cosine-weighted) seen from each point: 12 directions' horizons
        over the top-surface height map, 0.25 to 96 m out; a point under something (a canopy)
        sees it at its own spot. Steep faces look only outward."""
        pts = np.asarray(pts, dtype=np.float64)
        n = None
        if normals is not None:
            n = np.asarray(normals, dtype=np.float64)
            n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
        dists = np.array([0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 96.0])
        angs = np.arange(12) * (2.0 * math.pi / 12.0)
        vis = np.zeros(len(pts))
        wsum = np.zeros(len(pts))
        y0 = pts[:, 1] + 0.05
        for a in angs:
            dx, dz = math.cos(a), math.sin(a)
            w = np.ones(len(pts))
            if n is not None:
                facing = n[:, 0] * dx + n[:, 2] * dz
                steep = np.abs(n[:, 1]) < 0.5
                w = np.where(steep, np.clip(facing, 0.0, 1.0), 1.0)
            best = np.zeros(len(pts))
            for d in dists:
                h = self.height(pts[:, 0] + dx * d, pts[:, 2] + dz * d)
                tan = np.where(np.isfinite(h), (h - y0) / d, 0.0)
                best = np.maximum(best, tan)
            sinh2 = best * best / (1.0 + best * best)            # sin^2 of the horizon's elevation
            vis += w * (1.0 - sinh2)
            wsum += w
        v = np.where(wsum > 0, vis / np.maximum(wsum, 1e-9), 1.0)
        # Under a canopy: the surface above the point at its own spot hides most of the sky
        # (a tree's crown lets about a quarter through).
        h0 = self.height(pts[:, 0], pts[:, 2])
        over = np.isfinite(h0) & (h0 - y0 > 0.3)
        if n is not None:
            over &= np.abs(n[:, 1]) >= 0.5
        v = np.where(over, np.minimum(v, 0.25 + 0.5 * v * 0.5), v)
        return np.clip(v, 0.0, 1.0)


    def ground_height(self, x: np.ndarray, z: np.ndarray) -> np.ndarray:
        """The terrain's own height (no objects) at world (x, z); NaN past the bake."""
        pts = np.stack([x, np.zeros_like(x), z], axis=-1)
        px, py, _ = self._px(self.top_pose, self.radius, self.TOP_FAR_PX, pts)
        d = _bilinear(self.ground, px, py)
        return np.where(d > 0, self.top_y - d, np.nan)

    def light_map(self, size: int = 1024) -> tuple[np.ndarray, list]:
        """The sun and the sky seen at the ground, on a top-down grid round the centre (what the
        plants and the grass, which carry no baked light of their own, look up by where they stand):
        (size x size x 2 float in 0..1, rect [x0, z0, 1 / width, 1 / depth] in the GL frame, row
        0 at z0, column 0 at x0)."""
        x0, z0 = self.centre[0] - self.radius, self.centre[2] - self.radius
        step = 2.0 * self.radius / size
        xs = x0 + (np.arange(size) + 0.5) * step
        zs = z0 + (np.arange(size) + 0.5) * step
        X, Z = np.meshgrid(xs, zs)
        Y = self.ground_height(X.ravel(), Z.ravel())
        ok = np.isfinite(Y)
        P = np.stack([X.ravel(), np.where(ok, Y, 0.0) + 0.05, Z.ravel()], axis=-1)
        N = np.tile([0.0, 1.0, 0.0], (len(P), 1))
        sun = np.ones(len(P)); sky = np.ones(len(P))
        sun[ok] = self.sun_vis(P[ok], N[ok])
        sky[ok] = self.sky_vis(P[ok], N[ok])
        out = np.stack([sun, sky], axis=-1).reshape(size, size, 2).astype(np.float32)
        return out, [float(x0), float(z0), float(1.0 / (2.0 * self.radius)), float(1.0 / (2.0 * self.radius))]


def terrain_shade(sun_elevation_deg: float) -> float:
    """How much the ground's own (baked) shadows count at this sun elevation: fully from 20
    degrees up, fading out below 6. A reconstructed height field is smooth only to a few tens of
    centimetres; at a grazing sun its bumps throw long hard stripes that read as stains."""
    t = np.clip((float(sun_elevation_deg) - 6.0) / 14.0, 0.0, 1.0)
    return float(t * t * (3.0 - 2.0 * t))


def bake_key(*arrays, extra: str = "") -> str:
    h = hashlib.sha1(extra.encode())
    for a in arrays:
        a = np.ascontiguousarray(np.asarray(a, dtype=np.float32))
        h.update(str(a.shape).encode())
        h.update(a[:: max(1, len(a) // 4096)].tobytes() if a.ndim else a.tobytes())
    return h.hexdigest()[:20]
