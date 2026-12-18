"""The banks of a photographed river as one built thing, from behind the viewer through the photograph.

whole_bank()   one line per bank: the terrain's tracked edge outside the picture, the photographed water's edge
               inside it; with the heights of the low quay, of the street above it and of its tree tops, each
               running from what was built outside to what the photograph shows
dress()        what stands along it: paving swept in strips; the quay wall, the retaining wall and the house
               fronts as copies of modules a few metres long; trees, lamps, benches, bollards
trim(), add_water(), outside_faces()   the terrain, the water and the photographed backdrop made to fit

Terrain frame: x right, y up, z ahead, the camera over the origin; a heading h points along (sin h, cos h).
A module faces the river with its local +z; x runs along the bank.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from pipeline.urban import riverbank as rb

QUAY, WALL, HOUSE = "module_quay_wall", "module_retaining_wall", "module_house_front"


@dataclass
class Sizes:
    quay_len: float = 5.0
    wall_len: float = 6.0
    house_len: float = 9.6
    house_depth: float = 12.0
    house_h: float = 24.0
    house_variants: int = 6           # house fronts of one program, its seeds; no two neighbours alike
    quay_t: float = 0.9
    wall_t: float = 0.8
    parapet: float = 1.0
    low_w: float = 14.0               # the low quay outside the photograph, and inside it
    low_w_photo: float = 8.0
    min_rise: float = 3.2
    blend: float = 70.0               # metres of bank over which the built heights become the photographed ones
    reach: float = 250.0
    tree_h: tuple = (14.0, 18.0)
    tree_gap: float = 0.62            # of the trees' height, from one to the next
    sidewalk: float = 5.0
    road: float = 14.0
    far_walk: float = 4.5


@dataclass
class BankLine:
    side: str
    P: np.ndarray                     # (n, 2) the wall's edge, one point a metre, from behind the viewer into the picture
    N: np.ndarray                     # (n, 2) inland
    s: np.ndarray
    low: np.ndarray                   # heights: the low quay, the street, the tree tops, the low quay's width
    up: np.ndarray
    tops: np.ndarray
    width: np.ndarray
    photo: np.ndarray                 # True where the photograph shows it
    share: np.ndarray                 # 0 as built outside .. 1 as photographed


@dataclass
class Dressed:
    surfaces: dict = field(default_factory=dict)      # name -> MeshBuilder
    modules: list = field(default_factory=list)       # (key, x, y, z, heading, roll about +z, (sx, sy, sz))
    trees: list = field(default_factory=list)         # (x, y, z, height, width)
    shrubs: list = field(default_factory=list)        # (x, y, z, height, width): crowns only, the stem under the ground
    moorings: list = field(default_factory=list)      # (x, z, heading along the bank, station): where a boat may lie moored
    props: list = field(default_factory=list)         # (kind, x, y, z, heading, scale)


def _smooth(a, sigma):
    from scipy.ndimage import gaussian_filter1d
    return gaussian_filter1d(np.asarray(a, float), sigma, axis=0, mode="nearest") if sigma > 0 and len(a) > 3 else np.asarray(a, float)


def _ease(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def _open_start(P, y, limit: float):
    """A tracked edge (and its heights) without the hook where the terrain ends behind the viewer, run on straight to
    the terrain's end (`limit`, the largest coordinate it has)."""
    P, s = rb._resample(P, 2.0)
    y = np.interp(np.linspace(0, 1, len(P)), np.linspace(0, 1, len(y)), y)
    if len(P) < 40:
        return P, y
    d = P[30] - P[15]
    d = d / max(float(np.linalg.norm(d)), 1e-9)
    step = P[3:33] - P[:30]
    turned = np.flatnonzero(step @ d < 0.9 * np.linalg.norm(step, axis=1))
    n = int(turned[-1]) + 4 if len(turned) else 0
    P, y = P[n:], y[n:]
    t = np.arange(2.0, 80.0, 2.0)
    more = P[0] - t[::-1, None] * d
    more = more[np.abs(more).max(axis=1) <= limit]
    return np.concatenate([more, P]), np.concatenate([np.full(len(more), y[0]), y])


def bend_behind(left, right, inner: float = 70.0, turn: float = 85.0, on: float = 40.0):
    """The two tracked edges (points, heights), led round one wide bend together behind the viewer: the river turns out
    of sight there instead of running into the edge of the world. It turns the way it already curves."""
    limit = max(float(np.abs(left[0]).max()), float(np.abs(right[0]).max()))
    banks = [list(_open_start(np.asarray(P, float), np.asarray(y, float), limit)) for P, y in (left, right)]
    back = [P[0] - P[min(15, len(P) - 1)] for P, _ in banks]
    u = sum(b / max(float(np.linalg.norm(b)), 1e-9) for b in back)
    u = u / max(float(np.linalg.norm(u)), 1e-9)                         # the way the river runs, away from the viewer
    across = banks[1][0][0] - banks[0][0][0]
    r = across - u * float(across @ u)
    r = r / max(float(np.linalg.norm(r)), 1e-9)                         # from the left bank to the right one
    ahead = [P[min(60, len(P) - 1)] - P[min(45, len(P) - 1)] for P, _ in banks]
    curve = sum(float((-a / max(float(np.linalg.norm(a)), 1e-9)) @ r) for a in ahead)
    r = r if curve <= 0 else -r                                        # farther off it already leans toward r
    end = max(float(P[0] @ u) for P, _ in banks)
    near = max((P[0] for P, _ in banks), key=lambda q: float(q @ r))   # on the inside of the bend
    C = near + r * inner + u * (end - float(near @ u))
    out = []
    for P, y in banks:
        gap = np.arange(2.0, max(end - float(P[0] @ u), 0.0), 2.0)
        R = float((C - P[0]) @ r)
        a = np.radians(np.linspace(0, turn, max(int(math.radians(turn) * R / 2.0), 8)))[:, None]
        arc = C - r * R * np.cos(a) + u * R * np.sin(a)
        t = arc[-1] - arc[-2]
        line = arc[-1] + t / np.linalg.norm(t) * np.arange(2.0, on, 2.0)[:, None]
        more = np.concatenate([P[0] + u * gap[:, None], arc, line])[::-1]
        out.append((np.concatenate([more, P]), np.concatenate([np.full(len(more), y[0]), y])))
    return out


def whole_bank(side: str, pts, top_y, lines: dict, rays, water_y: float, street_y: float, sz: Sizes) -> Optional[BankLine]:
    """pts, top_y: the tracked edge, ordered from behind the viewer toward the picture. lines: the anchor's bank."""
    pts, top_y = np.asarray(pts, float), np.asarray(top_y, float)
    half = rays.h / 2
    lon = np.degrees(np.arctan2(pts[:, 0], pts[:, 1]))
    enter = np.flatnonzero(np.abs(lon) < half + 1.5)
    out = pts[:enter[0]] if len(enter) else pts
    low_out = top_y[:len(out)]
    seen = []
    for p in sorted(lines["water_edge"], key=lambda p: -abs(p[0] - 0.5)):
        q = rays.on_level(p, water_y, sz.reach)
        if q is not None and (not seen or np.linalg.norm(q) > np.linalg.norm(seen[-1]) - 2.0):
            seen.append(q)
    if len(seen) < 2 or len(out) < 10:
        return None
    seen = np.array(seen)
    # the outside line lets go a little before the picture, so that the two meet without a step
    d = np.linalg.norm(out - seen[0], axis=1)
    keep = d > 12.0
    beyond = pts[enter[-1] + 1:] if len(enter) else pts[:0]
    out, low_out = out[keep], low_out[keep]
    # ... nor a corner: its last stretch leans over to where the photograph has the edge
    t = out[-1] - out[max(len(out) - 25, 0)]
    t = t / max(float(np.linalg.norm(t)), 1e-9)
    side_step = (seen[0] - out[-1]) - t * float((seen[0] - out[-1]) @ t)
    back = np.r_[np.cumsum(np.linalg.norm(np.diff(out, axis=0), axis=1)[::-1])[::-1], 0.0]
    out = out + side_step * _ease(1 - back / (0.8 * sz.blend))[:, None]
    # Where the tracked edge goes on from the last photographed point, so does the bank.
    on = pts[enter] if len(enter) else pts[:0]
    tail = np.concatenate([on, beyond])
    k = int(np.argmin(np.linalg.norm(tail - seen[-1], axis=1))) if len(tail) else 0
    if len(tail) and np.linalg.norm(tail[k] - seen[-1]) < 15.0:
        more = tail[k + 4:] + (seen[-1] - tail[k])
        more = more[np.linalg.norm(more, axis=1) < sz.reach]
        # as far as it keeps its course: the tracked edge turns where the terrain ends
        if len(more) > 8:
            d0 = more[min(6, len(more) - 1)] - more[0]
            d0 = d0 / max(float(np.linalg.norm(d0)), 1e-9)
            step = more[6:] - more[:-6]
            turned = np.flatnonzero(step @ d0 < 0.85 * np.linalg.norm(step, axis=1))
            n = max(int(turned[0]) - 4, 0) if len(turned) else len(more)
            seen = np.concatenate([seen, more[:n:3]])
    P, s = rb._resample(np.concatenate([out, seen]), 1.0)
    P = _smooth(P, 5.0)
    P, s = rb._resample(P, 1.0)
    T = np.gradient(P, axis=0)
    T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-9)
    T = _smooth(T, 3.0)
    T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-9)
    N = np.stack([-T[:, 1], T[:, 0]], 1) if side == "left" else np.stack([T[:, 1], -T[:, 0]], 1)
    lon = np.degrees(np.arctan2(P[:, 0], P[:, 1]))
    i0 = int(np.argmin(np.linalg.norm(P - seen[0], axis=1)))           # where the photograph begins
    photo = (np.arange(len(P)) >= i0) & (np.abs(lon) < half + 2.0)
    share = _ease((s - (s[i0] - sz.blend)) / sz.blend)
    j = np.array([np.argmin(np.linalg.norm(out - p, axis=1)) for p in P])
    low = _smooth(low_out[j], 8.0)
    width = sz.low_w + (sz.low_w_photo - sz.low_w) * share
    Q = P + N * (width + 1.0)[:, None]

    def from_photo(line, at, default, sigma=4.0):
        """The picture line's height along the bank; held past its ends and outside the picture."""
        h = rays.height(line, at[:, 0], at[:, 1]) if len(line) >= 2 else np.full(len(P), np.nan)
        h = np.where(np.arange(len(P)) >= i0 - 2, h, np.nan)
        ok = np.flatnonzero(np.isfinite(h))
        return _smooth(np.interp(np.arange(len(P)), ok, h[ok]), sigma) if len(ok) else np.full(len(P), float(default))
    up_photo = np.maximum(from_photo(lines.get("upper_edge") or [], Q, street_y, 10.0), low + sz.min_rise)
    up = street_y + (np.minimum(up_photo, street_y) - street_y) * share
    tops = from_photo(lines.get("tree_tops") or [], P + N * (width + sz.sidewalk * 0.7)[:, None], np.nan, 1.5)
    return BankLine(side, P, N, s, low, up, tops, width, photo, share)


def _chords(b: BankLine, length: float, offset, start=0.0, stop=None):
    """(centre, riverward heading, chord length, station) for modules of `length` end to end along an offset line."""
    off = np.broadcast_to(np.asarray(offset, float), (len(b.P),))
    L = b.P + b.N * off[:, None]
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(L, axis=0), axis=1))]
    a, z = np.interp(start, b.s, s), np.interp(b.s[-1] if stop is None else stop, b.s, s)
    n = max(int(round((z - a) / length)), 0)
    e = np.linspace(a, z, n + 1)
    at = np.stack([np.interp(e, s, L[:, k]) for k in (0, 1)], 1)
    for i in range(n):
        d = at[i + 1] - at[i]
        l = float(np.linalg.norm(d))
        if l < 0.2:
            continue
        mid = (at[i] + at[i + 1]) / 2
        k = int(np.interp((e[i] + e[i + 1]) / 2, s, np.arange(len(s))))
        n_ = np.array([-d[1], d[0]]) / l
        n_ = n_ if n_ @ b.N[k] < 0 else -n_                            # toward the river
        yield mid, math.degrees(math.atan2(n_[0], n_[1])), l, k


def _roll(y, T, heading: float, k: int) -> float:
    """Degrees about a module's +z that lay its x along the height line y (one value a metre of bank)."""
    a, c = max(k - 4, 0), min(k + 4, len(y) - 1)
    slope = (y[c] - y[a]) / max(c - a, 1)                              # along the bank's own direction
    hx = np.array([math.cos(math.radians(heading)), -math.sin(math.radians(heading))])
    return math.degrees(math.atan(slope)) * (1.0 if hx @ T[k] > 0 else -1.0)


def dress(b: BankLine, sz: Sizes, water_y: float, rng, houses: bool = True, clear=lambda x, z, r: False, leafy=None) -> Dressed:
    """clear(x, z, r): True where something else stands (the viewer's bridge lands there). leafy: for each metre of
    bank the share of its retaining wall that the photograph has behind leaves: there trees stand on the low quay."""
    out = Dressed()
    mb = lambda k: out.surfaces.setdefault(k, rb.MeshBuilder())  # noqa: E731
    P, N, s, low, up, w = b.P, b.N, b.s, b.low, b.up, b.width
    zero, T = np.zeros(len(P)), np.gradient(P, axis=0)

    def tree_height(k, invented, vary=1.0):
        seen = float(np.clip(b.tops[k] - up[k], 3.0, 20.0)) * vary if np.isfinite(b.tops[k]) else invented
        return invented + (seen - invented) * b.share[k]

    def strip(key, d0, d1, y0, y1, facing="up", tile=1.5):
        """A strip between two offsets from the edge (arrays) at two heights."""
        d0, d1 = np.broadcast_to(d0, (len(P),)), np.broadcast_to(d1, (len(P),))
        A, B = P + N * d0[:, None], P + N * d1[:, None]
        G = np.stack([np.c_[A[:, 0], np.broadcast_to(y0, (len(P),)), A[:, 1]], np.c_[B[:, 0], np.broadcast_to(y1, (len(P),)), B[:, 1]]], 1)
        v = np.linalg.norm(G[:, 1] - G[:, 0], axis=1)
        U = np.stack([np.c_[s / tile, zero], np.c_[s / tile, v / tile]], 1)
        Nm = 0.5 * (N[:-1] + N[1:])
        f = {"up": np.tile([0.0, 1.0, 0.0], (len(Nm), 1)), "river": np.c_[-Nm[:, 0], zero[1:], -Nm[:, 1]], "inland": np.c_[Nm[:, 0], zero[1:], Nm[:, 1]]}[facing]
        mb(key).grid(G, U, f[:, None, :])
    d0 = w + sz.wall_t
    d1, d2 = d0 + sz.sidewalk, d0 + sz.sidewalk + sz.road
    d3 = d2 + sz.far_walk
    strip("cobbles", sz.quay_t - 0.05, w + 0.1, low + 0.1, low + 0.1)
    strip("flagstones", d0 - 0.1, d1, up + 0.15, up + 0.15, tile=4.0)
    strip("flagstones", d1, d1 + 0.01, up + 0.15, up, "inland", 4.0)
    strip("road", d1, d2, up, up, tile=6.0)
    strip("flagstones", d2 - 0.01, d2, up, up + 0.15, "river", 4.0)
    strip("flagstones", d2, d3 + 6.0, up + 0.15, up + 0.15, tile=4.0)
    strip("back", d3 + 6.0, d3 + 6.01, up + 0.15, low - 4.0, "inland", 3.0)
    h_q = float(np.median(low)) + 0.12 - (water_y - 0.6)
    for (x, z), h, l, k in _chords(b, sz.quay_len, 0.0):
        y0 = water_y - 0.6
        out.modules.append((QUAY, x, y0, z, h, _roll(low, T, h, k), (l / sz.quay_len * 1.004, (low[k] + 0.12 - y0) / h_q, 1.0)))
    # The wall's scale changes slowly, or its courses would step from copy to copy: what is too tall goes into the ground.
    from scipy.ndimage import maximum_filter1d
    h_w = wall_height(b, sz)
    need = _smooth(maximum_filter1d((up + sz.parapet - low + 0.3) / h_w, 61, mode="nearest"), 12.0)
    for (x, z), h, l, k in _chords(b, sz.wall_len, w):
        y0 = up[k] + sz.parapet - h_w * need[k]
        out.modules.append((WALL, x, y0, z, h, _roll(up, T, h, k), (l / sz.wall_len * 1.004, float(need[k]), 1.0)))
    # Houses where the street is as built outside: their height is invented there. Inside the picture what the
    # photograph shows over the trees is far away and stays.
    stop = s[np.flatnonzero(b.share > 0.35)[0]] if (b.share > 0.35).any() else s[-1]
    if houses and stop > 3 * sz.house_len:
        row = [c for c in _chords(b, sz.house_len, d3, 0.0, stop)]
        i, v, hs = 0, -1, 1.0
        while i < len(row):                                           # a building is one to three fronts of one height
            n = int(rng.integers(1, 4))
            v = int(rng.choice([j for j in range(sz.house_variants) if j != v] or [0]))
            hs = float(rng.choice([q for q in (0.92, 0.96, 1.0, 1.04, 1.08) if abs(q - hs) > 0.03]))   # roof lines step from building to building
            for (x, z), h, l, k in row[i:i + n]:
                out.modules.append((HOUSE + ("" if v == 0 else f"_v{v}"), x, up[k] + 0.12, z, h, 0.0, (l / sz.house_len, hs, 1.0)))
            i += n
        # On into the picture the street shrinks with its distance (the pipeline's depths are foreshortened): the same
        # fronts, small, behind the trees that the photograph has before them, and nowhere higher than those.
        at, v = stop, 0
        while at < s[-1]:
            k = min(int(np.searchsorted(s, at)), len(s) - 1)
            f = float(np.clip(0.75 * tree_height(k, sz.tree_h[0]) / sz.house_h, 0.1, 1.0))
            L = P + N * (d3 + 0.5)[:, None] if np.ndim(d3) else P + N * (d3 + 0.5)
            g = np.interp([at, min(at + f * sz.house_len, s[-1])], s, np.arange(len(s)))
            A, B = (np.array([np.interp(q, np.arange(len(s)), L[:, c]) for c in (0, 1)]) for q in g)
            d = B - A
            l = float(np.linalg.norm(d))
            if l > 0.3:
                h = math.degrees(math.atan2(*(-N[k])))
                v = int(rng.choice([j for j in range(sz.house_variants) if j != v] or [0]))
                m = (A + B) / 2
                out.modules.append((HOUSE + ("" if v == 0 else f"_v{v}"), float(m[0]), float(up[k] + 0.12), float(m[1]), h, 0.0, (l / sz.house_len * 1.01, f, f)))
            at += f * sz.house_len
    h_end = stop if houses else 0.0

    def tree_row(off, gap, squeeze=1.0, start=0.0, seen=True):
        """Trees along an offset line: as tall as the photograph's outline where it shows one. Planted by people but not
        by a ruler: young and old, a gap where one was felled, a little off the line."""
        at = start + rng.uniform(0, 4.0)
        while at < s[-1]:
            k = min(int(np.searchsorted(s, at)), len(s) - 1)
            free = 1.0 - b.share[k]                                   # outside the photograph the row is the stage's own
            inv = float(rng.uniform(*sz.tree_h)) * float(rng.choice([0.6, 0.8, 1.0, 1.0, 1.1]) if free > 0.5 else 1.0)
            h = tree_height(k, inv, float(rng.uniform(0.82, 1.1))) * squeeze
            q = P[k] + N[k] * (off[k] + rng.uniform(-0.4, 0.4) + free * rng.uniform(-1.0, 1.0))
            near = any((q[0] - t[0]) ** 2 + (q[1] - t[2]) ** 2 < (0.4 * gap * h) ** 2 for t in out.trees)
            if not near and not clear(q[0], q[1], 3.0) and rng.random() > 0.1 * free:
                out.trees.append((float(q[0]), float(up[k] + 0.15), float(q[1]), float(h), float(h * (0.8 + 0.35 * b.share[k] + rng.uniform(-0.1, 0.14)))))
            at += max(gap * h * float(rng.uniform(0.75 - 0.1 * free, 1.25 + 0.35 * free)), 2.5)
    tree_row(d0 + 0.62 * sz.sidewalk, sz.tree_gap)
    tree_row(d2 + 0.5 * sz.far_walk, 0.62, 0.97, start=h_end)          # where no houses stand: two more rows

    if leafy is not None:
        at = 2.0
        while at < s[-1]:
            k = min(int(np.searchsorted(s, at)), len(s) - 1)
            h = float((up[k] - low[k] + 1.2) * rng.uniform(0.9, 1.15))
            q = P[k] + N[k] * (w[k] - 0.28 * h)
            if leafy[k] > 0.3 and not clear(q[0], q[1], 2.0):
                out.trees.append((float(q[0]), float(low[k] + 0.1), float(q[1]), h, h * float(rng.uniform(0.75, 0.95))))
            at += max(0.75 * h * float(rng.uniform(0.85, 1.4)), 2.0)

    # Shrubs: planted along the parapet's street side, their crowns over it, and at the foot of the wall on the low quay,
    # in clumps with gaps; only where the street is the stage's own (the photograph shows its own).
    at = float(rng.uniform(3.0, 12.0))
    while at < s[-1]:
        k = min(int(np.searchsorted(s, at)), len(s) - 1)
        if b.share[k] < 0.5:
            for _ in range(int(rng.integers(2, 6))):
                at2 = min(at + float(rng.uniform(-3.0, 3.0)), s[-1])
                j = min(int(np.searchsorted(s, at2)), len(s) - 1)
                h = float(rng.uniform(1.6, 3.2))
                top = rng.random() < 0.6
                q = P[j] + N[j] * ((d0[j] + 0.9) if top else (w[j] - 0.9)) + N[j] * float(rng.uniform(-0.3, 0.3))
                if not clear(q[0], q[1], 1.5):
                    out.shrubs.append((float(q[0]), float((up[j] + 0.15) if top else (low[j] + 0.1)), float(q[1]), h, h * float(rng.uniform(1.3, 2.0))))
        at += float(rng.uniform(14.0, 40.0))

    # Stairs down from the street to the low quay against the retaining wall, now and then where the street is the stage's own.
    at = float(rng.uniform(30.0, 70.0))
    while at < s[-1] - 20:
        k = min(int(np.searchsorted(s, at)), len(s) - 1)
        rise = float(up[k] - low[k])
        if b.share[k] < 0.3 and rise > 1.5:
            run_m = 1.6 * rise
            stairs(mb("flagstones"), P, N, s, low, up, w, at, run_m, 2.6, clear)
        at += float(rng.uniform(110.0, 190.0))

    # Moorings: where a boat may lie at the low quay, outside the photograph (it has its own).
    at = float(rng.uniform(20.0, 50.0))
    while at < s[-1]:
        k = min(int(np.searchsorted(s, at)), len(s) - 1)
        if b.share[k] < 0.2 and rng.random() < 0.55:
            q = P[k] - N[k] * 0.6
            t = P[min(k + 3, len(P) - 1)] - P[max(k - 3, 0)]
            out.moorings.append((float(q[0]), float(q[1]), math.degrees(math.atan2(t[0], t[1])), float(at)))
        at += float(rng.uniform(45.0, 110.0))

    def along(step, first, fn, until=None):
        for at in np.arange(first, s[-1] if until is None else until, step):
            k = min(int(np.searchsorted(s, at)), len(s) - 1)
            fn(k, math.degrees(math.atan2(-N[k, 0], -N[k, 1])))

    def prop(kind, k, off, y, h, scale=1.0):
        q = P[k] + N[k] * off
        if not clear(q[0], q[1], 1.2):
            out.props.append((kind, float(q[0]), float(y), float(q[1]), h, scale))
    small = lambda k: 1.0 - 0.45 * b.share[k]  # noqa: E731  -- the photographed stretch is foreshortened: its trees are half size
    along(24.0, 12.0, lambda k, h: (prop("lamp", k, d0[k] + 0.6, up[k] + 0.15, 0.0, small(k)), prop("lamp", k, w[k] - 0.6, low[k] + 0.1, 0.0, 0.85 * small(k))))
    along(30.0, 9.0, lambda k, h: prop("bench", k, w[k] - 1.3, low[k] + 0.1, h, small(k)))
    along(18.0, 9.0, lambda k, h: prop("bollard", k, 1.35, low[k] + 0.1, 0.0, small(k)))
    return out


def stairs(mb, P, N, s, low, up, w, at: float, run_m: float, width: float, clear=lambda x, z, r: False) -> bool:
    """A straight flight of stone steps against the retaining wall, from the street (at `at` along the bank) down to the
    low quay `run_m` farther on: treads, risers and the side toward the river, into `mb`."""
    k0, k1 = (min(int(np.searchsorted(s, a)), len(s) - 1) for a in (at, at + run_m))
    if k1 - k0 < 3 or clear(*(P[k0] + N[k0] * w[k0]), 3.0):
        return False
    n = max(int(round((up[k0] - low[k1]) / 0.17)), 2)
    top, foot = float(up[k0] + 0.15), float(low[k1] + 0.1)
    for i in range(n):
        a, c = at + run_m * i / n, at + run_m * (i + 1) / n
        ka, kc = (min(int(np.searchsorted(s, x)), len(s) - 1) for x in (a, c))
        y = top - (top - foot) * (i + 1) / n
        inner = lambda k: P[k] + N[k] * (w[k] - 0.05)  # noqa: E731
        outer = lambda k: P[k] + N[k] * (w[k] - width)  # noqa: E731
        A, B, C, D = inner(ka), outer(ka), outer(kc), inner(kc)
        q = lambda p, h: (float(p[0]), float(h), float(p[1]))  # noqa: E731
        t, u = 0.25, width / 4.0                                     # the flagstones' texture repeats every 4 m
        T = C - B
        mb.quad(q(A, y), q(B, y), q(C, y), q(D, y), (0, 0), (u, 0), (u, t * 0.3), (0, t * 0.3), facing=(0, 1, 0))                 # tread
        yp = y + (top - foot) / n
        mb.quad(q(A, y), q(A, yp), q(B, yp), q(B, y), (0, 0), (0, t * 0.17), (u, t * 0.17), (u, 0), facing=(float(T[0]), 0.0, float(T[1])))  # riser
        mb.quad(q(B, foot - 0.05), q(C, foot - 0.05), q(C, y), q(B, y), (0, 0), (t * 0.3, 0), (t * 0.3, t * (y - foot)), (0, t * (y - foot)),
                facing=(float(-N[ka][0]), 0.0, float(-N[ka][1])))                                                                  # side
    return True


def wall_height(b: BankLine, sz: Sizes) -> float:
    """The retaining wall module's own height: what it is where the street is as built outside."""
    k = np.flatnonzero(b.share < 0.01)
    k = k if len(k) else np.arange(len(b.s))
    return float(np.median(b.up[k] - b.low[k])) + sz.parapet + 0.3


def band(b: BankLine, sz: Sizes, x, z, before: float = 0.0, behind: float = 6.0, deep: Optional[float] = None) -> tuple:
    """(inside the built band?, height of the low part there or of the street) for places: (mask, floor)."""
    from scipy.spatial import cKDTree
    q = np.stack([np.asarray(x, float).ravel(), np.asarray(z, float).ravel()], 1)
    dist, k = cKDTree(b.P).query(q, distance_upper_bound=80.0)
    ok = np.isfinite(dist)
    k = np.where(ok, k, 0)
    d = np.sum((q - b.P[k]) * b.N[k], axis=1)
    depth = b.width[k] + sz.wall_t + sz.sidewalk + sz.road + sz.far_walk + behind if deep is None else deep     # deep: this far in only
    lat = np.abs(np.sum((q - b.P[k]) * np.stack([b.N[k][:, 1], -b.N[k][:, 0]], 1), axis=1))
    inside = ok & (d >= -before) & (d <= depth) & (lat < 3.0 + 0.1 * np.abs(d))
    floor = np.where(d > b.width[k] + sz.wall_t, np.maximum(b.up[k], b.low[k]), b.low[k])
    return inside.reshape(np.shape(x)), floor.reshape(np.shape(x))


def river_mask(left: BankLine, right: BankLine, x, z) -> np.ndarray:
    """True for places between the two banks."""
    from matplotlib.path import Path as MplPath
    ring = np.concatenate([left.P, right.P[::-1]])
    q = np.stack([np.asarray(x, float).ravel(), np.asarray(z, float).ravel()], 1)
    return MplPath(ring).contains_points(q).reshape(np.shape(x))


def trim(V: np.ndarray, left: BankLine, right: BankLine, sz: Sizes, water_y: float) -> np.ndarray:
    """The terrain's vertices (n, 3) lowered: to a bed between the banks, under the paving along them."""
    V = np.array(V, float)
    x, z = V[:, 0], V[:, 2]
    wet = river_mask(left, right, x, z)
    V[wet, 1] = np.minimum(V[wet, 1], water_y - 1.5)
    for b in (left, right):
        inside, floor = band(b, sz, x, z, before=2.0, behind=12.0)
        m = inside & ~wet
        V[m, 1] = np.minimum(V[m, 1], np.minimum(floor, b.low.min())[m] - 0.4)
        foot, _ = band(b, sz, x, z, before=2.0, deep=3.5)
        V[foot, 1] = np.minimum(V[foot, 1], water_y - 1.0)            # no slope of ground through the quay wall
    return V


def add_water(V: np.ndarray, left: BankLine, right: BankLine, water_y: float, cell: float = 2.0):
    """(vertices, faces) of water for the cells between the banks that the present sheet (vertices V) leaves dry."""
    P = np.concatenate([left.P, right.P])
    lo, hi = P.min(0) - cell, P.max(0) + cell
    gx, gz = np.arange(lo[0], hi[0] + cell, cell), np.arange(lo[1], hi[1] + cell, cell)
    H, _, _ = np.histogram2d(V[:, 0], V[:, 2], bins=[np.r_[gx - cell / 2, gx[-1] + cell / 2], np.r_[gz - cell / 2, gz[-1] + cell / 2]])
    from scipy.ndimage import binary_closing, binary_dilation, binary_erosion
    have = binary_closing(H > 0, iterations=1, border_value=0)
    X, Z = np.meshgrid(gx, gz, indexing="ij")
    need = binary_dilation(river_mask(left, right, X, Z)) & ~binary_erosion(have, iterations=2)
    i, j = np.nonzero(need)
    if not len(i):
        return np.zeros((0, 3)), np.zeros((0, 3), int)
    h = cell / 2
    c = np.stack([gx[i], gz[j]], 1)
    Q = np.stack([c + d for d in ([-h, -h], [h, -h], [h, h], [-h, h])], 1)
    # the surface lies a hair under the old one, so that where they overlap the old one is seen
    out = np.concatenate([Q[..., :1], np.full(Q.shape[:2] + (1,), water_y - 0.01), Q[..., 1:]], -1).reshape(-1, 3)
    b = 4 * np.arange(len(i))[:, None]
    return out, np.concatenate([b + [0, 2, 1], b + [0, 3, 2]])


def outside_faces(tm, half_deg: float) -> np.ndarray:
    """The faces of a photographed shell that stand outside the picture (every corner more than half_deg to the side)."""
    V = np.asarray(tm.vertices, float)
    lon = np.abs(np.degrees(np.arctan2(V[:, 0], V[:, 2])))
    return (lon[np.asarray(tm.faces)] > half_deg).all(axis=1)


def between_ends(tm, left: BankLine, right: BankLine, near: float, margin: float = 2.0) -> np.ndarray:
    """The faces of a curtain farther than `near` that are seen between the far ends of the two banks."""
    V, F = np.asarray(tm.vertices, float), np.asarray(tm.faces)
    az = lambda P: np.degrees(np.arctan2(P[..., 0], P[..., 1]))  # noqa: E731
    lo, hi = az(left.P[-1]) - margin, az(right.P[-1]) + margin
    c = V[F][:, :, [0, 2]]
    a = az(c)
    return (np.hypot(c[..., 0], c[..., 1]).min(1) > near) & (a.min(1) < hi) & (a.max(1) > lo) & (np.abs(a).max(1) < 90)


def sink(V: np.ndarray, half_deg: float, floor: float, over: float = 7.0) -> np.ndarray:
    """A shell's vertices with what stands over `floor` let down to it over the last `over` degrees of the picture."""
    V = np.array(V, float)
    k = _ease((half_deg - np.abs(np.degrees(np.arctan2(V[:, 0], V[:, 2])))) / over)
    V[:, 1] = np.where(V[:, 1] > floor, floor + (V[:, 1] - floor) * k, V[:, 1])
    return V


def moored(boat: dict, rays, water_y: float, reach: float) -> Optional[dict]:
    """A photographed moored boat: where it lies (its middle), its heading along the keel, length and height."""
    a, b = (rays.on_level(boat[k], water_y, reach) for k in ("near_waterline", "far_waterline"))
    if a is None or b is None:
        return None
    L = float(np.linalg.norm(b - a))
    mid = (a + b) / 2
    top = float(rays.height([[0.0, boat["box"][1]], [1.0, boat["box"][1]]], mid[0], mid[1]))
    if not 4.0 < L < 90.0:
        return None
    return dict(x=float(mid[0]), z=float(mid[1]), length=L, height=float(np.clip(top - water_y, 0.1 * L, 0.35 * L)), dir=((b - a) / L).tolist(), what=boat["what"],
                near_m=float(np.linalg.norm(a)))
