"""Procedural plant meshes, built inside headless Blender 5.2 and exported as GLB.

    blender-5.2 --background --factory-startup --python blender_species.py -- <spec.json> <out_dir>

Spec: {"species": [{"id", "form", "height_m", "width_m", "bloom_rgb", "foliage_rgb",
"stem_rgb", "density", "variants", "seed"}, ...]}. Forms: spike, raceme, seedhead,
conifer, tuft, shrub. Every colour on the mesh comes from the spec's palettes (bloom /
foliage / stem), sampled per face with small variation inside each palette's spread;
nothing here has a default colour.

One mesh object, one material, one 64x64 palette texture per plant (eight 8 px
swatches a row); each face's UVs sit inside its swatch. Loaders that merge materials
therefore have nothing to merge, and the colour survives any UV-preserving pass.

Built Z-up at the origin with the base on the ground; the glTF exporter writes Y-up.
Output: <out_dir>/<id>_v<k>.glb and <out_dir>/manifest.json.
"""
import json
import math
import os
import random
import struct
import sys
import zlib

import bpy
import numpy as np

SWATCH = 8          # swatches per row and column
TEX = 64            # texture size (SWATCH * 8 px)
# With an atlas (pipeline/species/atlas.py) the palette lives in a 64x64 corner
# of it, and the blooms, leaves and sprays are textured cards cut from its parts.
ATLAS = {"active": False, "size": 1024, "origin": (512, 960), "px": 64}
ROWS = {"bloom": (0, 3), "foliage": (3, 6), "stem": (6, 8)}   # swatch rows per part


# ── small vector helpers (no numpy inside Blender's python by guarantee) ─────────
def v_add(a, b): return (a[0] + b[0], a[1] + b[1], a[2] + b[2])
def v_sub(a, b): return (a[0] - b[0], a[1] - b[1], a[2] - b[2])
def v_mul(a, s): return (a[0] * s, a[1] * s, a[2] * s)
def v_len(a): return math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])
def v_norm(a):
    n = v_len(a)
    return (a[0] / n, a[1] / n, a[2] / n) if n > 1e-9 else (0.0, 0.0, 1.0)
def v_cross(a, b): return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def frame(d):
    """Two unit vectors perpendicular to d."""
    d = v_norm(d)
    helper = (1.0, 0.0, 0.0) if abs(d[0]) < 0.9 else (0.0, 1.0, 0.0)
    s = v_norm(v_cross(d, helper))
    t = v_cross(d, s)
    return s, t


# ── palette ──────────────────────────────────────────────────────────────────────
def _jitter(rgb, rng, amount):
    """A nearby shade: lightness and a touch of hue drift, clamped."""
    k = 1.0 + rng.uniform(-amount, amount)
    out = []
    for i, c in enumerate(rgb):
        c = c * k + rng.uniform(-amount * 40, amount * 40) * (0.5 if i == 1 else 1.0)
        out.append(max(0, min(255, int(round(c)))))
    return tuple(out)


def build_palette(spec, rng):
    """Fill each part's swatch rows from the spec's colours and their jittered shades.
    Returns (pixels rgb list of TEX*TEX, {part: [swatch indices]})."""
    pixels = [(0, 0, 0)] * (TEX * TEX)
    swatches = {}
    for part, (r0, r1) in ROWS.items():
        base = [tuple(int(v) for v in c) for c in (spec.get(f"{part}_rgb") or [])]
        if not base:
            # No colour for this part: borrow the nearest part rather than invent one.
            base = [tuple(int(v) for v in c) for c in (spec.get("foliage_rgb") or spec.get("stem_rgb") or spec.get("bloom_rgb") or [])]
        if not base:
            raise ValueError(f"{spec.get('id')}: no colours at all in the spec")
        slots = (r1 - r0) * SWATCH
        colours = []
        for i in range(slots):
            c = base[i % len(base)]
            colours.append(c if i < len(base) else _jitter(c, rng, 0.10))
        idx = []
        for i, c in enumerate(colours):
            row, col = r0 + i // SWATCH, i % SWATCH
            k = row * SWATCH + col
            idx.append(k)
            for y in range(row * 8, row * 8 + 8):
                for x in range(col * 8, col * 8 + 8):
                    pixels[y * TEX + x] = c
        swatches[part] = idx
    return pixels, swatches


def write_png(path, pixels, size):
    raw = b""
    for y in range(size):
        row = bytearray([0])
        for x in range(size):
            row += bytes(pixels[y * size + x])
        raw += bytes(row)
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b"")
    with open(path, "wb") as f:
        f.write(png)


def swatch_uv(k, corner):
    """UV inside swatch k; corner 0..3 spreads the face's loops over the inner half."""
    row, col = k // SWATCH, k % SWATCH
    cu, cv = (col + 0.5) / SWATCH, (row + 0.5) / SWATCH
    d = 0.2 / SWATCH
    du, dv = ((-d, -d), (d, -d), (d, d), (-d, d))[corner % 4]
    u, v = cu + du, cv + dv
    if ATLAS["active"]:
        ox, oy = ATLAS["origin"]
        u = (ox + u * ATLAS["px"]) / ATLAS["size"]
        v = (oy + v * ATLAS["px"]) / ATLAS["size"]
    # Blender's image origin is bottom-left; the PNG rows are top-down, so flip v.
    return (u, 1.0 - v)


def rect_uv(rect, corner):
    """UV of a card's corner inside an atlas part rect [u0, v0, u1, v1] (pixel rows
    top-down): corners 0, 1 at the card's base (the picture's bottom), 2, 3 at its tip."""
    u0, v0, u1, v1 = rect
    u, v = ((u0, v1), (u1, v1), (u1, v0), (u0, v0))[corner % 4]
    return (u, 1.0 - v)


# ── geometry accumulator ─────────────────────────────────────────────────────────
class Builder:
    def __init__(self, rng, swatches):
        self.rng = rng
        self.swatches = swatches
        self.verts = []
        self.faces = []
        self.face_swatch = []
        self.face_rect = []       # None, or the atlas rect the face's corners map to
        self.face_uv = []         # None, or the face's own corner UVs (pixel rows top-down, 0-1)
        self.face_smooth = []     # the face is part of a rounded surface
        self.parts = {}           # atlas parts: name -> {"uv": [...], "aspect": w/h}
        self.soft = set()         # vertices (leaf tips) free to overshoot the drawn width
        self.vnormal = {}         # vertex -> shading normal (a crown's leaf cards are lit as the crown)

    def pick(self, part):
        return self.rng.choice(self.swatches[part])

    def add_face(self, idx, part=None, swatch=None, rect=None, uv=None, smooth=False):
        self.faces.append(tuple(idx))
        self.face_swatch.append(swatch if swatch is not None else (0 if (rect is not None or uv is not None) else self.pick(part)))
        self.face_rect.append(rect)
        self.face_uv.append(uv)
        self.face_smooth.append(bool(smooth))

    def has_part(self, name):
        return bool(ATLAS["active"] and name in self.parts)

    def card_part(self, base, up, side, length, name, width=None, mirror=False):
        """A textured quad: the atlas part `name` standing from `base` along `up`
        (its picture's bottom at the base), `width` across `side` (default the
        picture's own aspect). Returns the quad's four vertex indices."""
        info = self.parts[name]
        w = width if width is not None else length * float(info.get("aspect") or 0.5)
        u = v_norm(up); sd = v_norm(side)
        if mirror:
            sd = v_mul(sd, -1.0)
        tip = v_add(base, v_mul(u, length))
        c = [v_add(base, v_mul(sd, -0.5 * w)), v_add(base, v_mul(sd, 0.5 * w)),
             v_add(tip, v_mul(sd, 0.5 * w)), v_add(tip, v_mul(sd, -0.5 * w))]
        b = self.add_verts(c)
        self.add_face((b, b + 1, b + 2, b + 3), rect=info["uv"])
        return b

    def facing_card(self, centre, normal, up, length, width, name, bent=None):
        """A card of the atlas part `name` centred at `centre`, its face toward `normal`
        (front face out of the crown), its picture's top along `up` projected onto that
        face. `bent`: the shading normal its corners carry (the crown's, so the leaves
        are lit as one rounded mass, not as a pile of flat cards)."""
        n = v_norm(normal)
        u = v_sub(up, v_mul(n, up[0] * n[0] + up[1] * n[1] + up[2] * n[2]))
        u = v_norm(u) if v_len(u) > 1e-6 else frame(n)[0]
        side = v_norm(v_cross(u, n))
        base = v_add(centre, v_mul(u, -0.5 * length))
        v0 = self.card_part(base, u, side, length, name, width=width)
        if bent is not None:
            for i in range(v0, v0 + 4):
                self.vnormal[i] = v_norm(bent)
        return v0

    def leaf_part(self, base, direction, length, name, min_aspect=0.3):
        """A leaf card lying across its direction (the plane of the leaf holds
        the direction and the horizontal perpendicular), so from a standing
        camera it is seen across its face, not on edge: upright leaf planes at
        random bearings read as black hairlines (Rainier band20)."""
        d = v_norm(direction)
        horiz = v_norm(v_cross(d, (0.0, 0.0, 1.0))) if abs(d[2]) < 0.98 else (1.0, 0.0, 0.0)
        info = self.parts[name]
        width = length * max(float(info.get("aspect") or 0.3), min_aspect)
        v0 = self.card_part(base, d, horiz, length, name, width=width)
        self.soft.update(range(v0, v0 + 4))

    def head_part(self, base, up, length, name, planes=3, roll=0.0, min_aspect=0.5, aspect=None, style="bract"):
        """A flower head as geometry, no narrower than min_aspect of its length; `aspect`
        (the Species Director's measurement) sets the width outright. The painted head
        is the head's colour and grain, not its shape: every bract, floret or hair is
        its own small surface wearing a patch of the picture (head_patch).

        The head used to be the whole picture on three crossed cards round a thin body.
        From a standing camera that was a flower; from above it was a paper star with
        the ground showing through its middle, and from any bearing between the cards
        a picture seen at a slant (Rainier's meadow, looked down on from eye height at
        2 m, is all heads seen from above). `style`: "bract" (a spike: bracts spiralled
        up a solid body), "pea" (a raceme: keeled florets round the stem), "plume" (a
        seed head: a body under drooping hairs)."""
        info = self.parts[name]
        width = length * (float(aspect) if aspect else max(float(info.get("aspect") or 0.5), min_aspect))
        # The cards showed the picture at min_aspect or wider; a picture wider than it
        # is tall (two heads painted side by side) is not a head twice as wide as long.
        width = min(width, 0.9 * length) if not aspect else width
        profile = [max(0.15, min(1.0, float(v))) for v in (info.get("profile") or [])]
        if len(profile) < 3:
            profile = [0.55, 0.85, 1.0, 0.95, 0.85, 0.7, 0.5, 0.3]
        if style == "pea":
            self.head_florets(base, up, length, name, width, profile, roll)
        elif style == "plume":
            self.head_core(base, up, length, name, width, roll=roll, segs=8, fill=0.38, profile=profile)
            self.head_hairs(base, up, length, name, width, profile, roll, fill=0.38)
        else:
            self.head_core(base, up, length, name, width, roll=roll, segs=8, fill=0.62, profile=profile)
            self.head_bracts(base, up, length, name, width, profile, roll)

    def head_patch(self, name, f, profile, size=0.07):
        """A small rectangle of the head's picture near height fraction f, wholly inside
        the painting's cutout: (u centre, v centre, half width, half height), pixel
        rows top-down. A floret wearing it has the head's colour at that height and
        the painting's grain, and nothing of its cutout edge. The cutout is read from
        the atlas's alpha (a painted raceme has gaps between its flowers, and a head
        painted twice side by side has one down its middle); a patch that cannot be
        placed whole shrinks onto one opaque texel."""
        u0, v0, u1, v1 = self.parts[name]["uv"]
        alpha = ATLAS.get("alpha")
        hu, hv = size * (u1 - u0), size * (v1 - v0)
        n = len(profile)
        p = profile[min(n - 1, max(0, int(f * n)))]
        uc, du = 0.5 * (u0 + u1), 0.5 * (u1 - u0)
        if alpha is None:
            hu = min(hu, 0.3 * du * p)
            pu = uc + self.rng.uniform(-1.0, 1.0) * max(0.0, du * p * 0.7 - hu)
            return pu, min(v1 - hv * 1.5, max(v0 + hv * 1.5, v1 - f * (v1 - v0))), hu, hv
        H, W = alpha.shape

        def solid(pu, pv, ku, kv):
            for du_, dv_ in ((0, 0), (-1, -1), (1, -1), (1, 1), (-1, 1), (0, -1), (0, 1), (-1, 0), (1, 0)):
                x = min(W - 1, max(0, int((pu + du_ * ku) * W))); y = min(H - 1, max(0, int((pv + dv_ * kv) * H)))
                if alpha[y, x] < 0.6:
                    return False
            return True

        for attempt in range(24):
            k = 0.5 if attempt >= 16 else 1.0                      # a smaller patch fits a narrower painting
            spread = 0.08 + 0.04 * attempt                         # and may come from further up or down the head
            pv = v1 - (f + self.rng.uniform(-spread, spread)) * (v1 - v0)
            pv = min(v1 - hv * k, max(v0 + hv * k, pv))
            pu = self.rng.uniform(u0 + hu * k, u1 - hu * k)
            if solid(pu, pv, hu * k, hv * k):
                return pu, pv, hu * k, hv * k
        if "opaque_px" not in self.parts[name]:
            r0, r1, c0, c1 = int(v0 * H), int(v1 * H), int(u0 * W), int(u1 * W)
            ys, xs = np.nonzero(alpha[r0:r1, c0:c1] >= 0.9)
            self.parts[name]["opaque_px"] = [(int(c0 + x), int(r0 + y)) for x, y in zip(xs[::37], ys[::37])]
        px = self.parts[name]["opaque_px"]
        if px:
            x, y = self.rng.choice(px)
            return (x + 0.5) / W, (y + 0.5) / H, 0.25 / W, 0.25 / H
        return uc, 0.5 * (v0 + v1), 0.0, 0.0

    def _head_radius(self, f, profile, width):
        """Half the head's width at height fraction f (the painted outline, closed at the tip)."""
        n = len(profile)
        x = max(0.0, min(1.0, f)) * n - 0.5
        i = int(math.floor(x))
        a, c = profile[max(0, min(n - 1, i))], profile[max(0, min(n - 1, i + 1))]
        p = a + (c - a) * (x - i)
        return 0.5 * width * p * (1.0 - 0.6 * max(0.0, (f - 0.88) / 0.12))

    def head_bracts(self, base, up, length, name, width, profile, roll, fill=0.62):
        """Bracts spiralled up the head by the golden angle: each a pointed, bowed blade
        rooted on the body, flared at the bottom of the head and nearly upright at its
        tip, reaching the head's painted half-width. Seen from above they are a rosette
        round the tip; from the side, the ragged outline of the head."""
        u = v_norm(up)
        s0, t0 = frame(u)
        count = max(22, min(56, int(14 + 16 * length / max(width, 1e-6))))
        for i in range(count):
            f = 0.03 + 0.95 * (i + self.rng.uniform(0.0, 0.8)) / count
            ang = roll + i * 2.39996 + self.rng.uniform(-0.25, 0.25)
            o = v_add(v_mul(s0, math.cos(ang)), v_mul(t0, math.sin(ang)))
            side = v_norm(v_cross(u, o))
            reach = self._head_radius(f, profile, width)
            rb = fill * reach * 0.85
            root = v_add(v_add(base, v_mul(u, length * f)), v_mul(o, rb))
            theta = math.radians(58.0 - 44.0 * f + self.rng.uniform(-8.0, 8.0))
            d = v_add(v_mul(u, math.cos(theta)), v_mul(o, math.sin(theta)))
            blade = max(0.16 * width, min(0.5 * width, (reach - rb) / max(math.sin(theta), 0.2))) * self.rng.uniform(0.85, 1.15)
            hw = 0.11 * width * (1.0 - 0.45 * f) * self.rng.uniform(0.85, 1.15)
            mid = v_add(v_add(root, v_mul(d, 0.5 * blade)), v_mul(o, 0.07 * blade))
            tip = v_add(v_add(root, v_mul(d, blade)), v_mul(u, 0.12 * blade))
            pu, pv, hu, hv = self.head_patch(name, f, profile)
            b = self.add_verts([v_add(root, v_mul(side, -0.7 * hw)), v_add(root, v_mul(side, 0.7 * hw)),
                                v_add(mid, v_mul(side, hw)), v_add(mid, v_mul(side, -hw)), tip])
            self.add_face((b, b + 1, b + 2, b + 3), uv=[(pu - hu, pv + hv), (pu + hu, pv + hv), (pu + hu, pv), (pu - hu, pv)])
            self.add_face((b + 3, b + 2, b + 4), uv=[(pu - hu, pv), (pu + hu, pv), (pu, pv - hv)])

    def head_florets(self, base, up, length, name, width, profile, roll):
        """Pea flowers round the stem: each a keel (two faces folded along a ridge that
        points out and up) under a standing banner petal, large and open at the bottom
        of the raceme, small buds at its tip."""
        u = v_norm(up)
        s0, t0 = frame(u)
        count = max(26, min(54, int(14 + 16 * length / max(width, 1e-6))))
        for i in range(count):
            f = 0.02 + 0.96 * (i + self.rng.uniform(0.0, 0.6)) / count
            ang = roll + i * 2.39996 + self.rng.uniform(-0.3, 0.3)
            o = v_add(v_mul(s0, math.cos(ang)), v_mul(t0, math.sin(ang)))
            side = v_norm(v_cross(u, o))
            reach = self._head_radius(f, profile, width)
            s = reach * 0.8 * self.rng.uniform(0.85, 1.15)
            a = v_add(v_add(base, v_mul(u, length * f)), v_mul(o, reach * 0.22))
            g = v_norm(v_add(v_mul(o, 0.85), v_mul(u, 0.5)))
            tip = v_add(a, v_mul(g, s))
            wing = lambda p, k, lift: v_add(v_add(p, v_mul(side, k * s)), v_mul(u, lift * s))
            pu, pv, hu, hv = self.head_patch(name, f, profile)
            q = [(pu - hu, pv + hv), (pu + hu, pv + hv), (pu + hu, pv - hv), (pu - hu, pv - hv)]
            b = self.add_verts([a, tip, wing(tip, 0.3, 0.3), wing(a, 0.45, 0.25), wing(tip, -0.3, 0.3), wing(a, -0.45, 0.25)])
            self.add_face((b, b + 1, b + 2, b + 3), uv=q)
            self.add_face((b + 1, b, b + 5, b + 4), uv=q)
            back = v_add(a, v_mul(g, -0.08 * s))
            top = v_add(v_add(back, v_mul(u, 0.75 * s)), v_mul(o, -0.1 * s))
            pu, pv, hu, hv = self.head_patch(name, f, profile)
            q = [(pu - hu, pv + hv), (pu + hu, pv + hv), (pu + hu, pv - hv), (pu - hu, pv - hv)]
            b = self.add_verts([v_add(back, v_mul(side, -0.42 * s)), v_add(back, v_mul(side, 0.42 * s)),
                                v_add(top, v_mul(side, 0.36 * s)), v_add(top, v_mul(side, -0.36 * s))])
            self.add_face((b, b + 1, b + 2, b + 3), uv=q)

    def head_hairs(self, base, up, length, name, width, profile, roll, fill=0.5):
        """A seed head's plumes: narrow blades leaving the body in every direction and
        drooping, so the head is a shaggy mop from the side and from above."""
        u = v_norm(up)
        s0, t0 = frame(u)
        count = 110
        for i in range(count):
            f = 0.08 + 0.9 * (i + self.rng.uniform(0.0, 0.9)) / count
            ang = roll + i * 2.39996 + self.rng.uniform(-0.3, 0.3)
            o = v_add(v_mul(s0, math.cos(ang)), v_mul(t0, math.sin(ang)))
            reach = self._head_radius(f, profile, width)
            rb = fill * reach * 0.8
            root = v_add(v_add(base, v_mul(u, length * f)), v_mul(o, rb))
            rise = -0.2 + 1.3 * f + self.rng.uniform(-0.2, 0.2)          # low hairs hang, the crown's stand
            d = v_norm(v_add(o, v_mul(u, rise)))
            side = v_norm(v_cross(d, v_add(u, v_mul(o, 0.3))))
            blade = max(1.3 * (reach - rb), 0.4 * width) * self.rng.uniform(0.8, 1.25)
            hw = 0.022 * width
            mid = v_add(root, v_mul(d, 0.55 * blade))
            tip = v_add(v_add(root, v_mul(d, blade)), v_mul(u, -0.3 * blade))
            pu, pv, hu, hv = self.head_patch(name, f, profile, size=0.04)
            b = self.add_verts([v_add(root, v_mul(side, -hw)), v_add(root, v_mul(side, hw)),
                                v_add(mid, v_mul(side, 0.8 * hw)), v_add(mid, v_mul(side, -0.8 * hw)), tip])
            self.add_face((b, b + 1, b + 2, b + 3), uv=[(pu - hu, pv + hv), (pu + hu, pv + hv), (pu + hu, pv), (pu - hu, pv)])
            self.add_face((b + 3, b + 2, b + 4), uv=[(pu - hu, pv), (pu + hu, pv), (pu, pv - hv)])

    def head_core(self, base, up, length, name, width, roll=0.0, segs=6, fill=0.66, profile=None):
        """The head's body: the painted outline turned about the stem at `fill` of its
        half-width, wearing the picture's middle wrapped round it (mirrored front to
        back, so it has no seam). Three crossed cards alone are paper from above and
        show the next plant through the gaps between them; with the body inside,
        the cards are the ragged tips of something solid."""
        info = self.parts[name]
        profile = profile or [max(0.0, min(1.0, float(v))) for v in info["profile"]]
        u0, v0, u1, v1 = info["uv"]
        uc, du = 0.5 * (u0 + u1), 0.5 * (u1 - u0)
        u = v_norm(up)
        s0, t0 = frame(u)
        n = len(profile)
        rings = []
        for i in range(n + 1):
            f = i / n
            # The outline at the ring: the bands either side of it, a closed tip and base.
            a, c = profile[max(i - 1, 0)], profile[min(i, n - 1)]
            p = 0.5 * (a + c) if 0 < i < n else 0.35 * (a if i else c)
            r = fill * 0.5 * width * p
            centre = v_add(base, v_mul(u, length * f))
            ring, uvs = [], []
            for j in range(segs):
                ang = roll + 2.0 * math.pi * j / segs
                side = v_add(v_mul(s0, math.cos(ang)), v_mul(t0, math.sin(ang)))
                ring.append(v_add(centre, v_mul(side, r)))
                # A triangle wave round the stem: the picture's middle runs left to
                # right over the front half and back again over the rear.
                k = 2.0 * j / segs
                tri = (2.0 * k - 1.0) if k <= 1.0 else (3.0 - 2.0 * k)
                uvs.append((uc + du * 0.8 * p * tri, v1 - f * (v1 - v0)))
            rings.append((self.add_verts(ring), uvs))
        for i in range(n):
            (a, uva), (c, uvc) = rings[i], rings[i + 1]
            for j in range(segs):
                jj = (j + 1) % segs
                # The wave's far end closes on its start: the last quad runs to u(0).
                if ATLAS.get("alpha") is not None:
                    # Each face its own patch of the painting: wrapped round whole, the
                    # picture's cutout (and any gap in it) was a hole in the body.
                    pu, pv, hu, hv = self.head_patch(name, (i + 0.5) / n, profile, size=0.09)
                    quv = [(pu - hu, pv + hv), (pu + hu, pv + hv), (pu + hu, pv - hv), (pu - hu, pv - hv)]
                else:
                    quv = [uva[j], uva[jj], uvc[jj], uvc[j]]
                self.add_face((a + j, a + jj, c + jj, c + j), uv=quv, smooth=True)
        # Closed at the tip and under the base: looked down on, the open tube was a
        # dark hole in the middle of the flower.
        for (ring, uvs), f, flip in ((rings[-1], 1.0, False), (rings[0], 0.0, True)):
            apex = self.add_verts([v_add(base, v_mul(u, length * (f + (0.03 if f else -0.02))))])
            auv = (uc, v1 - min(max(f, 0.06), 0.94) * (v1 - v0))
            for j in range(segs):
                jj = (j + 1) % segs
                ja, jb = (uvs[j], uvs[jj])
                if ATLAS.get("alpha") is not None:
                    pu, pv, hu, hv = self.head_patch(name, min(max(f, 0.06), 0.94), profile, size=0.05)
                    ja, jb, auv = (pu - hu, pv + hv), (pu + hu, pv + hv), (pu, pv - hv)
                idx, fuv = ((ring + jj, ring + j, apex), [jb, ja, auv]) if flip else ((ring + j, ring + jj, apex), [ja, jb, auv])
                self.add_face(idx, uv=fuv, smooth=True)

    def crossed_part(self, base, up, length, name, width=None, planes=2, roll=0.0):
        """`planes` cards of the part fanned about `up` (2: a cross)."""
        u = v_norm(up)
        s0, t0 = frame(u)
        for k in range(planes):
            a = roll + math.pi * k / planes
            side = v_add(v_mul(s0, math.cos(a)), v_mul(t0, math.sin(a)))
            self.card_part(base, u, side, length, name, width=width)

    def add_verts(self, pts):
        base = len(self.verts)
        self.verts.extend(pts)
        return base

    def tube(self, p0, p1, r0, r1, part, segs=6, swatch=None):
        d = v_sub(p1, p0)
        s, t = frame(d)
        ring0, ring1 = [], []
        for i in range(segs):
            a = 2 * math.pi * i / segs
            o = v_add(v_mul(s, math.cos(a)), v_mul(t, math.sin(a)))
            ring0.append(v_add(p0, v_mul(o, r0)))
            ring1.append(v_add(p1, v_mul(o, r1)))
        b = self.add_verts(ring0 + ring1)
        sw = swatch if swatch is not None else self.pick(part)
        for i in range(segs):
            j = (i + 1) % segs
            self.add_face((b + i, b + j, b + segs + j, b + segs + i), swatch=sw)

    def polyline_tube(self, pts, r0, r1, part, segs=6):
        sw = self.pick(part)
        n = len(pts) - 1
        for i in range(n):
            ra = r0 + (r1 - r0) * i / n
            rb = r0 + (r1 - r0) * (i + 1) / n
            self.tube(pts[i], pts[i + 1], ra, rb, part, segs, swatch=sw)

    def strip(self, pts, widths, side, part, swatch=None):
        """A bent card along pts with the given half-widths across `side`."""
        sw = swatch if swatch is not None else self.pick(part)
        left = [v_add(p, v_mul(side, -w)) for p, w in zip(pts, widths)]
        right = [v_add(p, v_mul(side, w)) for p, w in zip(pts, widths)]
        b = self.add_verts(left + right)
        n = len(pts)
        for i in range(n - 1):
            self.add_face((b + i, b + i + 1, b + n + i + 1, b + n + i), swatch=sw)

    def leaf(self, base, direction, length, width, part, bend=0.35, droop=0.25, sections=3, swatch=None):
        """A lance leaf: narrow at the base, widest a third along, pointed tip, drooping."""
        d = v_norm(direction)
        s, _ = frame(d)
        pts, widths = [], []
        for i in range(sections + 1):
            f = i / sections
            p = v_add(base, v_mul(d, length * f))
            p = (p[0], p[1], p[2] - droop * length * f * f)
            pts.append(p)
            widths.append(width * 0.5 * math.sin(math.pi * min(1.0, 0.15 + f * 0.85)) + 0.002 * (i == 0))
        widths[-1] = 0.0005
        self.strip(pts, widths, s, part, swatch)

    def card(self, center, up, side, length, width, part, swatch=None):
        """A flat rectangle (two triangles) centred at `center`."""
        u, s = v_norm(up), v_norm(side)
        hl, hw = length / 2.0, width / 2.0
        pts = [v_add(v_add(center, v_mul(u, -hl)), v_mul(s, -hw)), v_add(v_add(center, v_mul(u, -hl)), v_mul(s, hw)),
               v_add(v_add(center, v_mul(u, hl)), v_mul(s, hw)), v_add(v_add(center, v_mul(u, hl)), v_mul(s, -hw))]
        b = self.add_verts(pts)
        self.add_face((b, b + 1, b + 2, b + 3), part, swatch)

    def blob(self, center, radii, part, segs=6, rings=4, swatch=None):
        """A low-poly ellipsoid (segs x rings) for pea flowers and seed heads."""
        rx, ry, rz = radii
        sw = swatch if swatch is not None else self.pick(part)
        top = self.add_verts([(center[0], center[1], center[2] + rz)])
        ring_base = []
        for r in range(1, rings):
            phi = math.pi * r / rings
            ring_base.append(self.add_verts([
                (center[0] + rx * math.sin(phi) * math.cos(2 * math.pi * i / segs),
                 center[1] + ry * math.sin(phi) * math.sin(2 * math.pi * i / segs),
                 center[2] + rz * math.cos(phi)) for i in range(segs)]))
        bottom = self.add_verts([(center[0], center[1], center[2] - rz)])
        for i in range(segs):
            j = (i + 1) % segs
            self.add_face((top, ring_base[0] + i, ring_base[0] + j), swatch=sw)
            self.add_face((bottom, ring_base[-1] + j, ring_base[-1] + i), swatch=sw)
        for r in range(len(ring_base) - 1):
            a, b = ring_base[r], ring_base[r + 1]
            for i in range(segs):
                j = (i + 1) % segs
                self.add_face((a + i, b + i, b + j, a + j), swatch=sw)

    @property
    def triangles(self):
        return sum(len(f) - 2 for f in self.faces)


# ── forms ────────────────────────────────────────────────────────────────────────
def _density_count(spec, dense, patchy, sparse):
    return {"dense": dense, "patchy": patchy, "sparse": sparse}.get(str(spec.get("density", "patchy")), patchy)


def _stem_path(rng, height, lean=0.08, steps=5):
    """A slightly leaning, slightly curved stem from the ground to `height`."""
    lx, ly = rng.uniform(-lean, lean), rng.uniform(-lean, lean)
    pts = []
    for i in range(steps + 1):
        f = i / steps
        pts.append((lx * height * f * f, ly * height * f * f, height * f))
    return pts


def form_spike(b, spec, rng, h, w):
    stem = _stem_path(rng, h)
    r = max(0.0025, w * 0.02)
    b.polyline_tube(stem, r * 1.3, r * 0.6, "stem")
    # Leaves on the lower two thirds.
    for i in range(rng.randint(16, 24) if b.has_part("leaf") else rng.randint(6, 11)):
        f = rng.uniform(0.08, min(0.62, 0.97 - float(spec.get("head_fraction") or 0.35)))
        base = _along(stem, f)
        a = rng.uniform(0, 2 * math.pi)
        up = rng.uniform(0.35, 0.8)
        d = (math.cos(a), math.sin(a), up)
        if b.has_part("leaf"):
            length = rng.uniform(0.3, 0.5) * h
            if spec.get("head_aspect"):
                # A measured plant: its leaves stay near the width it was seen at (the
                # 0.7 m lousewort's 0.3 m leaves made a 0.5 m bush of a 0.14 m plant).
                length = min(length, 1.2 * w)
            b.leaf_part(base, d, length, "leaf")
        else:
            b.leaf(base, d, rng.uniform(0.25, 0.4) * h, rng.uniform(0.03, 0.06) * w / 0.2, "foliage", droop=0.3)
    if b.has_part("head"):
        # The photographed head as a body of bracts on the top third of the stem,
        # as wide as the head was painted and never a sliver.
        base = _along(stem, 1.0 - float(spec.get("head_fraction") or 0.38))
        up = v_sub(stem[-1], base)
        b.head_part(base, up, v_len(up) * rng.uniform(1.05, 1.2), "head", roll=rng.uniform(0, math.pi), min_aspect=0.5,
                    aspect=spec.get("head_aspect"))
        return
    # Bloom: a cylindrical head of small bracts on the top third.
    count = _density_count(spec, 150, 110, 75)
    head_r = w * 0.5 * rng.uniform(0.75, 1.0)
    for i in range(count):
        f = 0.64 + 0.36 * (i / count) ** 0.9
        c = _along(stem, f)
        a = rng.uniform(0, 2 * math.pi)
        taper = 1.0 - 0.55 * max(0.0, (f - 0.9) / 0.1)
        out = (math.cos(a), math.sin(a), rng.uniform(0.5, 1.2))
        length = head_r * rng.uniform(0.7, 1.1) * taper
        base = v_add(c, v_mul((math.cos(a), math.sin(a), 0.0), r * 0.8))
        tip = v_add(base, v_mul(v_norm(out), length))
        side, _ = frame(out)
        mid = v_mul(v_add(base, tip), 0.5)
        b.strip([base, mid, tip], [0.004, 0.012 * w / 0.2, 0.002], side, "bloom")
    # A few green bract tips at the very top mix foliage into the bloom.
    for i in range(rng.randint(4, 9)):
        c = _along(stem, rng.uniform(0.9, 1.0))
        a = rng.uniform(0, 2 * math.pi)
        b.leaf(c, (math.cos(a), math.sin(a), 1.5), head_r * 0.9, 0.012 * w / 0.2, "foliage", droop=0.0)


def form_raceme(b, spec, rng, h, w):
    stem = _stem_path(rng, h, lean=0.06)
    r = max(0.003, w * 0.025)
    b.polyline_tube(stem, r * 1.4, r * 0.5, "stem")
    # Palmate leaf whorls on the lower half: leaflets radiating from a petiole tip.
    for wh in range(rng.randint(3, 5)):
        f = rng.uniform(0.05, 0.5)
        base = _along(stem, f)
        a0 = rng.uniform(0, 2 * math.pi)
        pet_len = rng.uniform(0.35, 0.6) * w
        pet_dir = v_norm((math.cos(a0), math.sin(a0), 0.25))
        tip = v_add(base, v_mul(pet_dir, pet_len))
        b.tube(base, tip, r * 0.5, r * 0.35, "stem", segs=4)
        if b.has_part("leaf"):
            # The palmate leaf as one card lying almost flat from the petiole's tip.
            flat = v_norm((pet_dir[0], pet_dir[1], 0.15))
            b.leaf_part(v_add(tip, v_mul(flat, -0.15 * w)), flat, rng.uniform(0.6, 0.8) * w, "leaf", min_aspect=0.7)
            continue
        n_leaf = rng.randint(6, 8)
        for i in range(n_leaf):
            a = a0 + 2 * math.pi * i / n_leaf
            d = (math.cos(a), math.sin(a), rng.uniform(0.0, 0.3))
            b.leaf(tip, d, rng.uniform(0.3, 0.45) * w, rng.uniform(0.04, 0.07) * w / 0.3, "foliage", droop=0.15)
    if b.has_part("head"):
        base = _along(stem, 1.0 - float(spec.get("head_fraction") or 0.52))
        up = v_sub(stem[-1], base)
        b.head_part(base, up, v_len(up) * rng.uniform(1.02, 1.1), "head", roll=rng.uniform(0, math.pi), min_aspect=0.4,
                    aspect=spec.get("head_aspect"), style="pea")
        return
    # Pea flowers: a tapered spiral column on the top half.
    count = _density_count(spec, 70, 55, 40)
    col_r = w * 0.5 * rng.uniform(0.6, 0.85)
    for i in range(count):
        f = 0.5 + 0.5 * i / count
        c = _along(stem, f)
        a = i * 2.39996 + rng.uniform(-0.3, 0.3)   # golden angle
        taper = 1.0 - 0.7 * max(0.0, (f - 0.85) / 0.15)
        rad = col_r * taper
        pos = v_add(c, (math.cos(a) * rad, math.sin(a) * rad, 0.0))
        size = 0.011 * w / 0.3 * rng.uniform(0.8, 1.2) * (0.6 + 0.4 * taper)
        b.blob(pos, (size, size * 0.8, size * 1.2), "bloom")
        if rng.random() < 0.35:   # the banner petal's pale standard
            b.blob(v_add(pos, (0, 0, size * 0.9)), (size * 0.6, size * 0.5, size * 0.6), "bloom")


def form_seedhead(b, spec, rng, h, w):
    stem = _stem_path(rng, h, lean=0.1)
    r = max(0.0025, w * 0.02)
    b.polyline_tube(stem, r * 1.2, r * 0.7, "stem")
    top = stem[-1]
    head_r = w * 0.5 * rng.uniform(0.5, 0.7)
    if b.has_part("head"):
        base = _along(stem, 0.78)
        up = v_sub(top, base)
        b.head_part(base, up, v_len(up) + head_r * 2.2, "head", roll=rng.uniform(0, math.pi), min_aspect=0.6, style="plume")
        for i in range(rng.randint(3, 6)):
            lb = _along(stem, rng.uniform(0.0, 0.35))
            a = rng.uniform(0, 2 * math.pi)
            d = (math.cos(a), math.sin(a), 0.5)
            if b.has_part("leaf"):
                b.leaf_part(lb, d, rng.uniform(0.2, 0.35) * h, "leaf")
            else:
                b.leaf(lb, d, rng.uniform(0.2, 0.35) * h, 0.02 * w / 0.2, "foliage", droop=0.3)
        return
    b.blob(v_add(top, (0, 0, head_r * 0.9)), (head_r * 0.8, head_r * 0.8, head_r * 1.1), "bloom", segs=8, rings=5)
    # Fuzzy hairs: thin radial cards.
    count = _density_count(spec, 160, 120, 90)
    centre = v_add(top, (0, 0, head_r * 0.9))
    for i in range(count):
        d = v_norm((rng.gauss(0, 1), rng.gauss(0, 1), rng.gauss(0.3, 1)))
        base = v_add(centre, v_mul(d, head_r * 0.6))
        length = head_r * rng.uniform(0.6, 1.2)
        tip = v_add(base, v_mul(d, length))
        tip = (tip[0], tip[1], tip[2] - 0.3 * length)
        side, _ = frame(d)
        b.strip([base, tip], [0.0015, 0.0008], side, "bloom")
    # A few basal / stem leaves, finely divided: narrow leaflets.
    for i in range(rng.randint(5, 9)):
        base = _along(stem, rng.uniform(0.0, 0.35))
        a = rng.uniform(0, 2 * math.pi)
        b.leaf(base, (math.cos(a), math.sin(a), 0.5), rng.uniform(0.2, 0.35) * h, 0.02 * w / 0.2, "foliage", droop=0.3)


def form_conifer(b, spec, rng, h, w):
    trunk_r = max(0.04, h * 0.012)
    segs = 8
    # Each variant its own habit: a little narrower or fuller, some with the lower
    # whorls shed, the leader not quite plumb (the ring judge, r5: "cloned firs").
    w = w * rng.uniform(0.82, 1.2)
    bend = (rng.uniform(-0.015, 0.015) * h, rng.uniform(-0.015, 0.015) * h)
    pts = [(bend[0] * (i / 10) ** 2, bend[1] * (i / 10) ** 2, h * i / 10) for i in range(11)]
    b.polyline_tube(pts, trunk_r, trunk_r * 0.12, "stem", segs=segs)
    base_h = h * (rng.uniform(0.16, 0.3) if rng.random() < 0.3 else rng.uniform(0.05, 0.12))
    spacing = max(0.25, h / rng.uniform(24, 32))
    z = base_h
    whorl = 0
    while z < h * 0.985:
        f = (z - base_h) / (h - base_h)
        reach = w * 0.5 * (1.0 - f) ** 0.85 * rng.uniform(0.85, 1.1) + 0.05
        n_br = rng.randint(4, 7) if f < 0.9 else rng.randint(3, 4)
        if b.has_part("spray"):
            # A spray card is one twig; a whorl of a subalpine fir is several.
            n_br = rng.randint(7, 10) if f < 0.9 else rng.randint(4, 5)
        a0 = rng.uniform(0, 2 * math.pi) + whorl * 0.7
        for i in range(n_br):
            a = a0 + 2 * math.pi * i / n_br + rng.uniform(-0.2, 0.2)
            droop = rng.uniform(-0.12, 0.08) - 0.1 * (1 - f)
            zb = z
            if b.has_part("spray"):
                # Each branch leaves the trunk at its own height within the whorl's
                # share of it and hangs at its own angle, steeper low on the tree:
                # every branch of a whorl at one height and one angle stacked the
                # crown as a pile of plates with air between them.
                zb = min(h * 0.985, z + rng.uniform(-0.5, 0.5) * spacing)
                droop = -rng.uniform(0.18, 0.5) * (1.0 - 0.6 * f)
            d = v_norm((math.cos(a), math.sin(a), droop))
            root = (bend[0] * (zb / h) ** 2, bend[1] * (zb / h) ** 2, zb)
            tip = v_add(root, v_mul(d, reach))
            tip = (tip[0], tip[1], tip[2] - 0.15 * reach * (1 - f))
            mid = v_mul(v_add(root, tip), 0.5)
            mid = (mid[0], mid[1], mid[2] + 0.02 * reach)
            side, _ = frame(d)
            if b.has_part("spray"):
                # The photographed spray twice: lying flat along the branch (a fir's
                # sprays are flat) and standing on edge, so it reads from every side.
                flat_side = v_norm(v_cross(d, (0.0, 0.0, 1.0)))
                # No shorter than a whorl and a half of trunk at the base, two thirds of
                # a whorl at the tip: near the top the reach is a hand's width, and the
                # leader stood bare between its whorls. The one floor all the way up made
                # the upper half of a narrow fir as wide as its middle: a column with a
                # flat top where the photograph has a spire (Rainier, m3d3).
                floor = spacing * (0.65 + 0.85 * (1.0 - f))
                length = max(reach * rng.uniform(0.95, 1.1), floor * rng.uniform(0.9, 1.1))
                # No narrower than half its length: a painted twig is slimmer than
                # the spray it stands for, and the tree read as a bottle brush.
                width = max(length * float(b.parts["spray"].get("aspect") or 0.5), 0.5 * length)
                b.card_part(root, v_norm(v_sub(tip, root)), flat_side, length, "spray", width=width, mirror=rng.random() < 0.5)
                b.card_part(root, v_norm(v_sub(tip, root)), v_norm(v_cross(v_sub(tip, root), flat_side)), length, "spray", width=width)
                continue
            # Needle strips: a flat drooping strip plus a vertical one, both foliage.
            halfw = reach * rng.uniform(0.12, 0.18)
            b.strip([root, mid, tip], [halfw * 0.5, halfw, halfw * 0.25], side, "foliage")
            b.strip([root, mid, tip], [halfw * 0.35, halfw * 0.7, halfw * 0.2], (0.0, 0.0, 1.0), "foliage")
            # Side sprigs along the branch for the lower, longer branches.
            if reach > 0.8:
                for k in range(2):
                    fr = rng.uniform(0.3, 0.8)
                    sp = _lerp(root, tip, fr)
                    sd = v_norm(v_add(d, v_mul(side, rng.choice((-1.0, 1.0)) * 0.9)))
                    st = v_add(sp, v_mul(sd, reach * 0.3))
                    b.strip([sp, st], [halfw * 0.5, halfw * 0.15], v_norm(v_cross(sd, (0, 0, 1))), "foliage")
        z += spacing * rng.uniform(0.85, 1.15)
        whorl += 1
    # Leader.
    if b.has_part("spray"):
        b.crossed_part((bend[0] * 0.81, bend[1] * 0.81, h * 0.9), (0, 0, 1), h * 0.1, "spray", planes=2, roll=rng.uniform(0, math.pi))
        return
    b.strip([(0, 0, h * 0.93), (0, 0, h)], [0.04 * w / 3.0, 0.005], (1.0, 0.0, 0.0), "foliage")
    b.strip([(0, 0, h * 0.93), (0, 0, h)], [0.04 * w / 3.0, 0.005], (0.0, 1.0, 0.0), "foliage")


def form_tuft(b, spec, rng, h, w):
    if b.has_part("blade"):
        for i in range(rng.randint(2, 4)):
            a = rng.uniform(0, 2 * math.pi)
            base = (math.cos(a) * w * 0.15, math.sin(a) * w * 0.15, 0.0)
            b.crossed_part(base, (rng.uniform(-0.15, 0.15), rng.uniform(-0.15, 0.15), 1.0),
                           h * rng.uniform(0.8, 1.05), "blade", planes=3, roll=rng.uniform(0, math.pi))
        return
    count = _density_count(spec, 90, 60, 40)
    for i in range(count):
        a = rng.uniform(0, 2 * math.pi)
        rad = rng.uniform(0, w * 0.35)
        base = (math.cos(a) * rad, math.sin(a) * rad, 0.0)
        lean = rng.uniform(0.15, 0.6)
        d = v_norm((math.cos(a) * lean, math.sin(a) * lean, 1.0))
        length = h * rng.uniform(0.6, 1.05)
        pts, widths = [], []
        for k in range(4):
            f = k / 3
            p = v_add(base, v_mul(d, length * f))
            pts.append((p[0], p[1], p[2] - 0.45 * length * f * f))
            widths.append(0.0035 * w / 0.3 * (1.0 - 0.9 * f) + 0.0004)
        side, _ = frame(d)
        b.strip(pts, widths, side, "foliage")


def form_shrub(b, spec, rng, h, w):
    # A few woody twigs then a cloud of leaf cards on an ellipsoid shell.
    for i in range(rng.randint(4, 7)):
        a = rng.uniform(0, 2 * math.pi)
        tip = (math.cos(a) * w * 0.3, math.sin(a) * w * 0.3, h * rng.uniform(0.5, 0.9))
        b.tube((0, 0, 0), tip, 0.01 * h / 0.5, 0.004, "stem", segs=5)
    count = _density_count(spec, 320, 240, 160)
    for i in range(count):
        u, v = rng.uniform(0, 2 * math.pi), math.acos(rng.uniform(-0.6, 1.0))
        rr = rng.uniform(0.75, 1.0)
        c = (w * 0.5 * rr * math.sin(v) * math.cos(u), w * 0.5 * rr * math.sin(v) * math.sin(u),
             h * 0.15 + h * 0.45 * (1 + rr * math.cos(v)))
        n = v_norm((rng.gauss(0, 1), rng.gauss(0, 1), rng.gauss(0.6, 1)))
        s, t = frame(n)
        if b.has_part("leaf"):
            if i % 6 == 0:
                b.card_part(v_add(c, v_mul(n, -0.1 * h)), n, s, 0.3 * h, "leaf")
            continue
        part = "bloom" if (spec.get("bloom_rgb") and rng.random() < 0.18) else "foliage"
        b.card(c, s, t, 0.05 * h / 0.5, 0.035 * h / 0.5, part)


def _crown_point(rng, cz, rx, rz, lo=-0.5, hi=1.0, r_lo=0.6, r_hi=1.0, bearing=None):
    """A point in the shell of the crown (an ellipsoid about (0, 0, cz)) and the way
    out of the crown there. lo..hi is the cosine of the angle from the crown's top."""
    u = rng.uniform(0, 2 * math.pi) if bearing is None else bearing
    cv = rng.uniform(lo, hi)
    sv = math.sqrt(max(0.0, 1.0 - cv * cv))
    rr = rng.uniform(r_lo, r_hi)
    p = (rx * rr * sv * math.cos(u), rx * rr * sv * math.sin(u), cz + rz * rr * cv)
    n = v_norm((sv * math.cos(u) / rx, sv * math.sin(u) / rx, cv / rz))
    return p, n


def _tree_frame(b, rng, h, bole, cz, rx, rz, arch):
    """The wood of a broadleaf tree: a trunk that runs on into the crown and scaffold
    limbs from it to the crown's shell, each with two side branches. `arch` lifts a
    limb's middle (a weeping tree's limbs rise before its branchlets hang)."""
    trunk_r = max(0.05, h * 0.024)
    top_z = bole + (h - bole) * 0.5
    lean = (rng.uniform(-0.02, 0.02) * h, rng.uniform(-0.02, 0.02) * h)
    pts = []
    for i in range(6):
        f = i / 5
        wob = 0.012 * h * math.sin(f * math.pi)
        pts.append((lean[0] * f + rng.uniform(-wob, wob), lean[1] * f + rng.uniform(-wob, wob), top_z * f))
    b.polyline_tube(pts, trunk_r, trunk_r * 0.3, "stem", segs=8)
    n = rng.randint(5, 7)
    a0 = rng.uniform(0, 2 * math.pi)
    for i in range(n):
        a = a0 + 2 * math.pi * i / n + rng.uniform(-0.3, 0.3)
        f = i / (n - 1)
        # The low limbs leave low and reach out; the high ones leave high and go up.
        root = _along(pts, (bole * 0.9 + (top_z - bole * 0.9) * (0.1 + 0.9 * f)) / top_z)
        cv = max(-0.2, min(0.95, 0.05 + 0.8 * f + rng.uniform(-0.1, 0.1)))
        tip, _ = _crown_point(rng, cz, rx, rz, lo=cv, hi=cv, r_lo=0.8, r_hi=0.8, bearing=a)
        reach = v_len(v_sub(tip, root))
        mid = _lerp(root, tip, 0.5)
        mid = (mid[0], mid[1], mid[2] + arch * reach)
        r0 = trunk_r * rng.uniform(0.3, 0.42)
        b.polyline_tube([root, mid, tip], r0, r0 * 0.3, "stem", segs=5)
        for k in range(2):
            sp = _along([root, mid, tip], rng.uniform(0.35, 0.75))
            cv2 = max(-0.3, min(0.95, cv + rng.uniform(-0.35, 0.35)))
            st, _ = _crown_point(rng, cz, rx, rz, lo=cv2, hi=cv2, r_lo=0.85, r_hi=0.85,
                                 bearing=a + rng.choice((-1.0, 1.0)) * rng.uniform(0.4, 0.9))
            b.tube(sp, st, r0 * 0.45, r0 * 0.12, "stem", segs=4)


def _spray_pair(b, rng, base, d, length, name, min_aspect, max_aspect=2.0):
    """The painted spray twice about its own axis, so it has a face from every side."""
    width = min(max(length * float(b.parts[name].get("aspect") or 0.5), min_aspect * length), max_aspect * length)
    side = v_norm(v_cross(d, (0.0, 0.0, 1.0))) if abs(d[2]) < 0.95 else (1.0, 0.0, 0.0)
    b.card_part(base, d, side, length, name, width=width, mirror=rng.random() < 0.5)
    b.card_part(base, d, v_norm(v_cross(d, side)), length, name, width=width)


def form_broadleaf(b, spec, rng, h, w):
    """A broadleaf tree (a plane, an oak, a lime): a clear bole, scaffold limbs, and a
    crown of several leaf masses at the limbs' ends with sky between them, each mass a
    shell of leaf sprays facing out of it. One ellipsoid shell of sprays standing along
    its normals was a lollipop, and from the front its sprays were edge-on dark spikes
    (the ring judge, r5: "lollipop spheres", "wireframe cards"). Without an atlas, facets."""
    bole = h * rng.uniform(0.22, 0.3)
    RX = 0.5 * w
    RZ = 0.5 * (h - bole)
    cz = bole + RZ
    if not b.has_part("spray"):
        _tree_frame(b, rng, h, bole, cz, 0.8 * RX, 0.8 * RZ, arch=0.1)
        for i in range(70):
            p, _ = _crown_point(rng, cz, 0.8 * RX, 0.8 * RZ, lo=-0.9, hi=1.0, r_lo=0.45, r_hi=1.0)
            r = 0.2 * h * rng.uniform(0.55, 0.9)
            b.blob(p, (r, r, 0.75 * r), "foliage", segs=5, rings=3)
        return
    # The leaf masses: one leads the top, the rest round the crown, more of them high
    # and outside than low and in; each reaches the crown's outline.
    # Many masses of unequal reach: a street tree's crown is a broad, lumpy canopy with
    # bays of sky in it, not a ball (seven to ten equal masses on the ellipsoid drew one
    # round cauliflower on a stick: "lollipop trees", again).
    k = rng.randint(12, 16)
    lobes = []
    top_r = RX * rng.uniform(0.36, 0.46)
    lobes.append(((rng.uniform(-0.12, 0.12) * RX, rng.uniform(-0.12, 0.12) * RX, cz + RZ - top_r * 0.8), top_r))
    a0 = rng.uniform(0, 2 * math.pi)
    for i in range(k - 1):
        a = a0 + 2 * math.pi * i / (k - 1) + rng.uniform(-0.35, 0.35)
        # Low masses reach out (the canopy is widest low), few hang under it.
        cv = rng.uniform(-0.35, 0.8)
        rl = RX * rng.uniform(0.3, 0.46)
        sv = math.sqrt(max(0.0, 1.0 - cv * cv))
        # The mass's outer edge near the crown's outline: some stop well short of it,
        # some pass it, so the outline is lumpy.
        reach = rng.uniform(0.74, 1.16)
        c = ((RX * reach - rl * 0.8) * sv * math.cos(a), (RX * reach - rl * 0.8) * sv * math.sin(a),
             cz + (RZ * reach - rl * 0.8) * cv)
        lobes.append((c, rl))
    # The wood: a trunk that forks into the crown, a limb to every mass.
    trunk_r = max(0.06, h * 0.026)
    top_z = bole + (h - bole) * 0.38
    lean = (rng.uniform(-0.025, 0.025) * h, rng.uniform(-0.025, 0.025) * h)
    pts = []
    for i in range(6):
        f = i / 5
        wob = 0.012 * h * math.sin(f * math.pi)
        pts.append((lean[0] * f + rng.uniform(-wob, wob), lean[1] * f + rng.uniform(-wob, wob), top_z * f))
    b.polyline_tube(pts, trunk_r, trunk_r * 0.45, "stem", segs=8)
    for j, (c, rl) in enumerate(lobes):
        root = _along(pts, rng.uniform(0.78, 1.0) if j == 0 else rng.uniform(0.7, 1.0))
        tip = _lerp(root, c, 0.85)
        mid = _lerp(root, tip, 0.5)
        mid = (mid[0], mid[1], mid[2] + 0.12 * v_len(v_sub(tip, root)))
        r0 = trunk_r * rng.uniform(0.38, 0.5)
        b.polyline_tube([root, mid, tip], r0, r0 * 0.25, "stem", segs=5)
        for s_ in range(2):
            sp = _along([root, mid, tip], rng.uniform(0.45, 0.85))
            d = v_norm((rng.gauss(0, 1), rng.gauss(0, 1), rng.uniform(0.1, 0.8)))
            b.tube(sp, v_add(sp, v_mul(d, rl * rng.uniform(0.5, 0.9))), r0 * 0.35, r0 * 0.08, "stem", segs=4)
    # The leaves: sprays on each mass's shell facing out of it, as many as its share of
    # the crown's surface; a spray buried inside a neighbouring mass is never seen.
    # Small sprays, many: at 0.18 h a spray was a three-metre cabbage head.
    total = _density_count(spec, 1000, 820, 600)
    area = sum(rl * rl for _, rl in lobes)
    spray_len = 0.115 * h
    crown_c = (0.0, 0.0, cz)
    for c, rl in lobes:
        n_l = max(12, int(round(total * rl * rl / area)))
        out_dir = v_norm(v_sub(c, crown_c)) if v_len(v_sub(c, crown_c)) > 1e-6 else (0.0, 0.0, 1.0)
        placed = 0
        tries = 0
        while placed < n_l and tries < n_l * 6:
            tries += 1
            u = v_norm((rng.gauss(0, 1), rng.gauss(0, 1), rng.gauss(0.25, 1)))
            # Fewer on the side facing into the crown: hidden there.
            if u[0] * out_dir[0] + u[1] * out_dir[1] + u[2] * out_dir[2] < -0.25 and rng.random() < 0.7:
                continue
            p = v_add(c, v_mul(u, rl * rng.uniform(0.72, 1.0)))
            if any(v_len(v_sub(p, c2)) < 0.78 * r2 for c2, r2 in lobes if c2 is not c):
                continue
            radial = v_norm(v_sub(p, crown_c))
            bent = v_norm(v_add(v_mul(u, 0.55), v_mul(radial, 0.45)))
            nrm = v_norm(v_add(u, (rng.gauss(0, 0.25), rng.gauss(0, 0.25), rng.gauss(0, 0.25))))
            # No card lies flat: the crown is seen from the ground, nearly level, and a
            # card facing the sky is a dark edge-on spike along the crown's top.
            hz = math.hypot(nrm[0], nrm[1])
            if abs(nrm[2]) > 0.5 or hz < 1e-3:
                bearing = math.atan2(nrm[1], nrm[0]) if hz > 1e-3 else rng.uniform(0, 2 * math.pi)
                nrm = (0.866 * math.cos(bearing), 0.866 * math.sin(bearing), math.copysign(0.5, nrm[2]))
            up = v_norm((rng.gauss(0, 0.5), rng.gauss(0, 0.5), 1.0))
            length = spray_len * rng.uniform(0.75, 1.2)
            width = max(length * float(b.parts["spray"].get("aspect") or 0.6), 0.75 * length)
            b.facing_card(p, nrm, up, length, width, "spray", bent=bent)
            placed += 1
        # A few inside the mass close the holes the shell leaves against the sky.
        for i in range(max(3, n_l // 8)):
            u = v_norm((rng.gauss(0, 1), rng.gauss(0, 1), rng.gauss(0, 1)))
            p = v_add(c, v_mul(u, rl * rng.uniform(0.3, 0.6)))
            length = spray_len * rng.uniform(0.9, 1.3)
            width = max(length * float(b.parts["spray"].get("aspect") or 0.6), 0.75 * length)
            hz = math.hypot(u[0], u[1]) or 1.0
            b.facing_card(p, (u[0] / hz, u[1] / hz, 0.3 * u[2]), (0.0, 0.0, 1.0), length, width, "spray",
                          bent=v_norm(v_sub(p, crown_c)))


def form_weeping(b, spec, rng, h, w):
    """A weeping tree (a weeping willow): a short bole, limbs that arch up into a low
    dome, a cap of sprays over the dome and curtains of branchlets hanging from it
    most of the way to the ground."""
    bole = h * rng.uniform(0.2, 0.28)
    rx = 0.4 * w
    rz = 0.3 * h
    cz = 0.64 * h
    _tree_frame(b, rng, h, bole, cz, rx, rz, arch=0.22)
    cap = "spray" if b.has_part("spray") else None
    strand = "strand" if b.has_part("strand") else cap
    for i in range(55):
        p, n = _crown_point(rng, cz, rx, rz, lo=0.1, hi=1.0, r_lo=0.7, r_hi=1.0)
        d = v_norm(v_add(n, (rng.gauss(0, 0.3), rng.gauss(0, 0.3), 0.1)))
        length = h * rng.uniform(0.12, 0.18)
        if cap:
            _spray_pair(b, rng, v_add(p, v_mul(d, -0.5 * length)), d, length, cap, 0.75)
        else:
            b.blob(p, (0.6 * length, 0.6 * length, 0.4 * length), "foliage", segs=5, rings=3)
    for i in range(85):
        p, n = _crown_point(rng, cz, rx, rz, lo=-0.15, hi=0.8, r_lo=0.8, r_hi=1.05)
        out = v_norm((n[0], n[1], 0.0)) if abs(n[2]) < 0.99 else (1.0, 0.0, 0.0)
        d = v_norm((out[0] * 0.16 + rng.gauss(0, 0.05), out[1] * 0.16 + rng.gauss(0, 0.05), -1.0))
        # Each curtain stops its own way short of the ground.
        length = max(0.15 * h, min(h * rng.uniform(0.32, 0.55), p[2] - h * rng.uniform(0.04, 0.16)))
        if strand:
            _spray_pair(b, rng, p, d, length, strand, 0.2, 0.55)
            continue
        mid = v_add(p, v_mul(d, 0.5 * length))
        tip = v_add(p, v_mul(d, length))
        half = 0.035 * length
        for side in frame(d):
            b.strip([p, mid, tip], [half, half * 0.8, half * 0.2], side, "foliage")


FORMS = {"spike": form_spike, "raceme": form_raceme, "seedhead": form_seedhead,
         "conifer": form_conifer, "tuft": form_tuft, "shrub": form_shrub,
         "broadleaf": form_broadleaf, "weeping": form_weeping}
CLUMPING = (form_spike, form_raceme, form_seedhead)


def _rotate(v, axis, angle):
    """v turned about the unit axis by angle (Rodrigues)."""
    c, s = math.cos(angle), math.sin(angle)
    d = axis[0] * v[0] + axis[1] * v[1] + axis[2] * v[2]
    cr = v_cross(axis, v)
    return (v[0] * c + cr[0] * s + axis[0] * d * (1 - c),
            v[1] * c + cr[1] * s + axis[1] * d * (1 - c),
            v[2] * c + cr[2] * s + axis[2] * d * (1 - c))


def build_plant(form, b, spec, rng, h, w):
    """One plant: the form once, or `stems` of it leaning apart from one root (the
    Species Director's count: a paintbrush is a bunch of stems, each with its head,
    and stood in the meadow as single stems). The first stem is the tallest and
    the straightest; the others are shorter and lean outward, far enough that the
    heads stand beside each other. Returns the width the whole plant may take."""
    stems = max(1, min(8, int(spec.get("stems") or 1)))
    if stems == 1 or form not in CLUMPING:
        form(b, spec, rng, h, w)
        return w
    phi0 = rng.uniform(0, 2 * math.pi)
    for k in range(stems):
        v0 = len(b.verts)
        hk = h * (1.0 if k == 0 else rng.uniform(0.6, 0.93))
        form(b, spec, rng, hk, w)
        phi = phi0 + 2 * math.pi * k / stems + rng.uniform(-0.35, 0.35)
        out = (math.cos(phi), math.sin(phi), 0.0)
        axis = (-math.sin(phi), math.cos(phi), 0.0)
        # The lean that puts this head half a plant's width from the middle.
        lean = math.atan2(0.5 * w * rng.uniform(0.8, 1.3), hk) * (0.6 if k == 0 else 1.0) + rng.uniform(0.0, 0.08)
        root = v_mul(out, 0.08 * w)
        for i in range(v0, len(b.verts)):
            b.verts[i] = v_add(_rotate(b.verts[i], axis, lean), root)
    return w * (1.0 + 0.55 * (stems - 1) ** 0.7)


def _lerp(a, b, f):
    return v_add(a, v_mul(v_sub(b, a), f))


def _along(path, f):
    """Point a fraction f along a polyline (by segment index, fine for stems)."""
    f = max(0.0, min(1.0, f))
    n = len(path) - 1
    i = min(n - 1, int(f * n))
    return _lerp(path[i], path[i + 1], f * n - i)


# ── Blender assembly ─────────────────────────────────────────────────────────────
def clear_scene():
    for ob in list(bpy.data.objects):
        bpy.data.objects.remove(ob, do_unlink=True)
    for coll in (bpy.data.meshes, bpy.data.materials, bpy.data.images):
        for item in list(coll):
            if item.users == 0 or True:
                try:
                    coll.remove(item)
                except Exception:
                    pass


def make_object(name, b, png_path):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([tuple(v) for v in b.verts], [], b.faces)
    mesh.update()
    uv_layer = mesh.uv_layers.new(name="UVMap")
    uv = uv_layer.data
    for poly, k, rect, own, smooth in zip(mesh.polygons, b.face_swatch, b.face_rect, b.face_uv, b.face_smooth):
        poly.use_smooth = smooth
        for corner, li in enumerate(poly.loop_indices):
            if own is not None:
                uv[li].uv = (own[corner][0], 1.0 - own[corner][1])
            else:
                uv[li].uv = rect_uv(rect, corner) if rect is not None else swatch_uv(k, corner)
    if b.vnormal:
        # The crown's shading normals on its leaf cards; every other vertex keeps its
        # own (its faces' average, smooth or flat as the face says).
        mesh.update()
        normals = []
        for poly in mesh.polygons:
            for li in poly.loop_indices:
                vi = mesh.loops[li].vertex_index
                normals.append(tuple(b.vnormal[vi]) if vi in b.vnormal else tuple(mesh.corner_normals[li].vector))
        for poly in mesh.polygons:
            if any(mesh.loops[li].vertex_index in b.vnormal for li in poly.loop_indices):
                poly.use_smooth = True
        mesh.normals_split_custom_set(normals)
    img = bpy.data.images.load(png_path)
    mat = bpy.data.materials.new(name + "_mat")
    mat.use_nodes = True
    mat.use_backface_culling = False
    nodes = mat.node_tree.nodes
    bsdf = nodes.get("Principled BSDF")
    tex = nodes.new("ShaderNodeTexImage")
    tex.image = img
    tex.interpolation = "Closest" if not ATLAS["active"] else "Linear"
    mat.node_tree.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    if ATLAS["active"]:
        # The cards' cutouts: alpha from the atlas, clipped (the exporter writes
        # alphaMode MASK for a clipped material; the stage sets it again on load).
        mat.node_tree.links.new(tex.outputs["Alpha"], bsdf.inputs["Alpha"])
        try:
            mat.blend_method = "CLIP"
            mat.alpha_threshold = 0.5
        except Exception:
            pass
        try:
            mat.surface_render_method = "DITHERED"
        except Exception:
            pass
    if "Roughness" in bsdf.inputs:
        bsdf.inputs["Roughness"].default_value = 0.8
    mesh.materials.append(mat)
    ob = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(ob)
    return ob


def export(ob, path):
    for o in bpy.data.objects:
        o.select_set(o == ob)
    bpy.context.view_layer.objects.active = ob
    bpy.ops.export_scene.gltf(
        filepath=path, export_format="GLB", use_selection=True, export_apply=True,
        export_materials="EXPORT", export_image_format="AUTO", export_yup=True,
        export_normals=True, export_texcoords=True,
    )


def normalise_size(b, h, w):
    """Scale the built plant to exactly the drawn height, and no wider than the
    drawn width (bracts and leaves overshoot their nominal reach)."""
    zmax = max(v[2] for v in b.verts) or 1.0
    s = h / zmax
    b.verts = [(v[0] * s, v[1] * s, v[2] * s) for v in b.verts]
    # Leaf cards may reach past the drawn width without squeezing the whole
    # plant: measured on them, the paintbrush's head came out 4.5 cm across.
    firm = [v for i, v in enumerate(b.verts) if i not in b.soft] or b.verts
    xs = [v[0] for v in firm]; ys = [v[1] for v in firm]
    extent = max(max(xs) - min(xs), max(ys) - min(ys)) or 1.0
    if extent > w * 1.1:
        k = w * 1.05 / extent
        b.verts = [(v[0] * k, v[1] * k, v[2]) for v in b.verts]


def atlas_with_palette(atlas_path, pixels, sp, out_path, tint=None):
    """The species' atlas with this variant's 64x64 palette written into its
    reserved corner, saved beside the GLB and used as the material's image.
    `tint` (r, g, b multipliers) varies the painting per variant: every copy
    of a plant in one colour read as a stamped sprite (band24)."""
    try:
        img = bpy.data.images.load(atlas_path)
        w, h = img.size
        ATLAS["size"] = w
        ATLAS["origin"] = tuple(sp.get("palette_origin") or (w // 2, h - TEX))
        ATLAS["px"] = int(sp.get("palette_px") or TEX)
        arr = np.empty(w * h * 4, dtype=np.float32)
        img.pixels.foreach_get(arr)
        ATLAS["alpha"] = arr.reshape(h, w, 4)[::-1, :, 3].copy()     # top-down rows, for Builder.head_patch
        if tint is not None:
            px = arr.reshape(-1, 4)
            px[:, :3] = np.clip(px[:, :3] * np.asarray(tint, dtype=np.float32), 0.0, 1.0)
        for part, gain in (sp.get("part_gain") or {}).items():
            # A part painted paler than the photograph's own (the meadow's leaves came
            # back at L 55-68 against the photo's 33): darkened inside its rect only, so
            # the bloom keeps its colour.
            rect = (sp.get("parts") or {}).get(part, {}).get("uv")
            if not rect:
                continue
            u0, v0, u1, v1 = rect
            img4 = arr.reshape(h, w, 4)
            r0, r1 = h - int(round(v1 * h)), h - int(round(v0 * h))     # Blender rows run bottom-up
            c0, c1 = int(round(u0 * w)), int(round(u1 * w))
            img4[r0:r1, c0:c1, :3] *= float(gain)
        buf = arr.tolist()
        ox, oy = ATLAS["origin"]
        scale = ATLAS["px"] / TEX
        for y in range(ATLAS["px"]):
            for x in range(ATLAS["px"]):
                c = pixels[int(y / scale) * TEX + int(x / scale)]
                # Blender's rows run bottom-up; the origin is in top-down pixel rows.
                row = h - 1 - (oy + y)
                i = (row * w + ox + x) * 4
                buf[i:i + 4] = [c[0] / 255.0, c[1] / 255.0, c[2] / 255.0, 1.0]
        img.pixels.foreach_set(buf)
        img.filepath_raw = out_path
        img.file_format = "PNG"
        img.save()
        return out_path
    except Exception as exc:
        print(f"atlas palette failed ({exc}); flat palette used")
        return None


def bounds_yup(verts):
    xs = [v[0] for v in verts]; ys = [v[1] for v in verts]; zs = [v[2] for v in verts]
    # Blender Z-up -> glTF Y-up: (x, z, -y)
    return {"min": [min(xs), min(zs), -max(ys)], "max": [max(xs), max(zs), -min(ys)]}


def main():
    argv = sys.argv[sys.argv.index("--") + 1:]
    spec_path, out_dir = argv[0], argv[1]
    os.makedirs(out_dir, exist_ok=True)
    spec = json.load(open(spec_path))
    manifest = []
    for sp in spec["species"]:
        try:
            form = FORMS.get(str(sp.get("form", "tuft")).lower(), form_tuft)
            n_var = int(sp.get("variants", 1))
            for k in range(n_var):
                rng = random.Random(int(sp.get("seed", 0)) * 1000 + k)
                clear_scene()
                pixels, swatches = build_palette(sp, rng)
                png_path = os.path.join(out_dir, f"{sp['id']}_v{k}_palette.png")
                write_png(png_path, pixels, TEX)
                ATLAS["active"] = False
                ATLAS["alpha"] = None
                atlas_path = sp.get("atlas")
                if atlas_path and os.path.exists(atlas_path) and sp.get("parts"):
                    # Variant 0 is the painting as made; the others a touch lighter or
                    # darker and warmer or cooler.
                    lit = rng.uniform(0.88, 1.12) if k else 1.0
                    warm = rng.uniform(-0.05, 0.05) if k else 0.0
                    tint = (lit * (1.0 + warm), lit, lit * (1.0 - warm))
                    png_path = atlas_with_palette(atlas_path, pixels, sp, os.path.join(out_dir, f"{sp['id']}_v{k}_atlas.png"), tint=tint)
                    ATLAS["active"] = png_path is not None
                b = Builder(rng, swatches)
                if ATLAS["active"]:
                    b.parts = dict(sp["parts"])
                h = float(sp["height_m"]) * rng.uniform(0.88, 1.12)
                w = float(sp["width_m"]) * rng.uniform(0.88, 1.12)
                w = build_plant(form, b, sp, rng, h, w)
                normalise_size(b, h, w)
                ob = make_object(f"{sp['id']}_v{k}", b, png_path)
                path = os.path.join(out_dir, f"{sp['id']}_v{k}.glb")
                export(ob, path)
                entry = {"id": sp["id"], "variant": k, "file": os.path.basename(path), "form": sp.get("form"),
                         "triangles": b.triangles, "vertices": len(b.verts), "bounds": bounds_yup(b.verts),
                         "height_m": round(h, 4), "width_m": round(w, 4), "palette": os.path.basename(png_path)}
                manifest.append(entry)
                print(f"BUILT {entry['file']}: {entry['triangles']} tris, {h:.2f} m tall, {w:.2f} m wide")
        except Exception as exc:
            # One species that cannot be built (no colours, a bad atlas) is left
            # out; the others are still built.
            import traceback
            traceback.print_exc()
            print(f"FAILED {sp.get('id')}: {exc}")
    with open(os.path.join(out_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)


if __name__ == "__main__":
    main()
