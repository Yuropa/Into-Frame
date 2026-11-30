"""The painted population from the scene plan (docs/hybrid-scene-plan.md).

Distribution Synthesis paints a class's instances per bucket, as many copies of
each bucket as the detections of that bucket suggest. On Rainier that made a junk
bucket (a trail crop, grass blobs, mountain strips) the meadow's most common
flower, 3,470 copies, while the magenta paintbrush that fills the photograph's
foreground had 33. The plan says the opposite -- paintbrush dense across the whole
width, lupine patchy at the lower right -- and the species layer knows which bucket
stands for which species. So the painted positions stay (they are a plausible
meadow) and each one is re-dealt a species by the plan's density and where, and
takes the species' size.

A species grows in drifts (SpeciesDrifts). Dealt plant by plant, each one's
neighbours were the meadow's mix whatever it was itself: of a Rainier lupine's
five nearest plants 16% were lupine, the lupine's 11% share of the meadow, and
the foreground read as a planted bed of evenly alternating colours where the
photograph has a clump of paintbrush, a stand of lousewort, a patch of lupine.
"""
from __future__ import annotations

import math
import re
from typing import Callable, Optional

import numpy as np

DENSITY_WEIGHT = {"dense": 1.0, "common": 0.7, "patchy": 0.35, "scattered": 0.25, "sparse": 0.12, "rare": 0.05}


def density_weight(word: Optional[str]) -> float:
    w = str(word or "").lower()
    for key, val in DENSITY_WEIGHT.items():
        if key in w:
            return val
    return 0.3


class SpeciesDrifts:
    """A smooth field over the ground per species that multiplies its weight there:
    a few plane waves of wavelength_m with directions and phases drawn from the
    species' name and the seed, summed to unit variance, exp(strength * sum).
    With strength 1 a species is e times as likely on a crest as on the mean and
    1/e in a trough: patches a few metres across, shares of the whole kept (the
    fields of different species are independent, their means are 1 in the log)."""

    def __init__(self, seed: int, strength: float = 1.0, wavelength_m: tuple[float, float] = (2.5, 8.0), waves: int = 4):
        self.seed = int(seed)
        self.strength = float(strength)
        self.wavelength_m = (float(wavelength_m[0]), float(wavelength_m[1]))
        self.waves = int(waves)
        self._params: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        # Per-species multipliers that keep each species' global share (set by
        # relabel_population, used by every later draw: the foreground fill too).
        self.calibration: dict[str, float] = {}

    def _of(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        if name not in self._params:
            import zlib
            rng = np.random.default_rng((self.seed, zlib.crc32(name.encode("utf-8"))))
            lam = rng.uniform(*self.wavelength_m, size=self.waves)
            ang = rng.uniform(0.0, 2.0 * math.pi, size=self.waves)
            k = (2.0 * math.pi / lam)[:, None] * np.stack([np.cos(ang), np.sin(ang)], axis=1)
            self._params[name] = (k, rng.uniform(0.0, 2.0 * math.pi, size=self.waves))
        return self._params[name]

    def factor(self, name: str, x: float, z: float) -> float:
        if self.strength <= 0.0:
            return 1.0
        k, phase = self._of(str(name))
        s = float(np.cos(k[:, 0] * x + k[:, 1] * z + phase).sum()) * math.sqrt(2.0 / self.waves)
        return math.exp(self.strength * s)

    def factors(self, species: list[dict], x: float, z: float) -> np.ndarray:
        return np.array([self.factor(str(sp.get("name")), x, z) * self.calibration.get(str(sp.get("name")), 1.0)
                         for sp in species], dtype=float)


def zone_factor(where: Optional[str], bearing_frac: float, dist_m: float, near_m: float, off_zone: float = 0.25) -> float:
    """How much of a species' weight applies at a point, from the plan's free-text
    `where`. bearing_frac is the point's bearing over the photograph's half field
    (-1 left edge, 0 centre, 1 right edge); a point outside the described side or
    depth keeps off_zone of the weight, so a patchy species still strays."""
    text = str(where or "").lower()
    first = re.split(r"[.;,]", text)[0]
    f = 1.0
    sides = []
    if re.search(r"\bleft\b", first):
        sides.append("left")
    if re.search(r"\bright\b", first):
        sides.append("right")
    if re.search(r"\bcent(re|er)\b|\bmiddle\b", first):
        sides.append("centre")
    if sides and not re.search(r"whole width|across|throughout|everywhere|left to right", first):
        in_side = (
            ("left" in sides and bearing_frac < -0.15)
            or ("right" in sides and bearing_frac > 0.15)
            or ("centre" in sides and abs(bearing_frac) < 0.4)
        )
        if not in_side:
            f *= off_zone
    near_words = re.search(r"foreground|\blower\b|near|close|front", first)
    far_words = re.search(r"distance|background|\bfar\b|mid-?ground|middle distance", first)
    if near_words and not far_words and dist_m > near_m:
        f *= off_zone
    if far_words and not near_words and dist_m < 0.5 * near_m:
        f *= off_zone
    return f


def relabel_population(
    painted: list[tuple[int, dict]],
    species: list[dict],
    species_bucket: dict[str, int],
    bearing_frac_of: Callable[[float, float], tuple[float, float]],
    near_m: float,
    rng: np.random.Generator,
    off_zone: float = 0.25,
    drifts: Optional[SpeciesDrifts] = None,
    jitter_m: float = 0.0,
) -> tuple[dict[int, dict], dict]:
    """Re-deal painted instances across the plan's species.

    jitter_m moves each one up to that far from where it was painted: the painter's
    positions sit on a grid (Rainier's meadow: a 0.21 m pitch, a third of the
    cells taken), and from a metre above the ground the flowers stood in rows.

    painted: (index, metadata) of the class's painted instances.
    species: the plan's species entries of the class (name, density, where, size_m).
    species_bucket: species name -> the bucket whose mesh stands for it.
    bearing_frac_of: world (x, z) -> (bearing over half-fov, horizontal distance).
    Returns ({index: new metadata}, summary)."""
    usable = [sp for sp in species if sp.get("name") in species_bucket]
    summary = {"species": {}, "unplaced": [sp.get("name") for sp in species if sp.get("name") not in species_bucket],
               "before": {}, "after": {}}
    if not usable or not painted:
        return {}, summary
    weights = np.array([density_weight(sp.get("density")) for sp in usable], dtype=float)
    for sp, wt in zip(usable, weights):
        summary["species"][sp.get("name")] = {"weight": float(wt), "where": sp.get("where"), "bucket": species_bucket[sp["name"]]}
    out: dict[int, dict] = {}
    # Each instance's weights by density and where, and the drift fields' factors there.
    base = np.zeros((len(painted), len(usable)))
    drift = np.ones((len(painted), len(usable)))
    for i, (idx, meta) in enumerate(painted):
        wp = meta.get("world_position") or [0.0, 0.0, 0.0]
        bf, dist = bearing_frac_of(float(wp[0]), float(wp[2]))
        base[i] = weights * np.array([zone_factor(sp.get("where"), bf, dist, near_m, off_zone) for sp in usable])
        if drifts is not None:
            drift[i] = drifts.factors(usable, float(wp[0]), float(wp[2]))
    calib = np.ones(len(usable))
    if drifts is not None and drifts.strength > 0.0:
        # The drifts make patches, not a different meadow: per-species multipliers fitted
        # so each species' expected share with the drifts is its share without them. A
        # strong drift otherwise hands a light species its crests outright (Rainier at
        # 2.0: paintbrush 1736 -> 1356, the lousewort and the seed heads up by half).
        rows = base.sum(axis=1, keepdims=True)
        ok = rows[:, 0] > 0
        want = (base[ok] / rows[ok]).sum(axis=0)
        for _ in range(30):
            q = base[ok] * drift[ok] * calib
            have = (q / np.maximum(q.sum(axis=1, keepdims=True), 1e-12)).sum(axis=0)
            calib *= np.where(have > 0, want / np.maximum(have, 1e-12), 1.0)
            calib /= calib.max()
        summary["drift_calibration"] = {sp.get("name"): round(float(c), 3) for sp, c in zip(usable, calib)}
        drifts.calibration = {str(sp.get("name")): float(c) for sp, c in zip(usable, calib)}
    for i, (idx, meta) in enumerate(painted):
        summary["before"][meta.get("bucket")] = summary["before"].get(meta.get("bucket"), 0) + 1
        wp = meta.get("world_position") or [0.0, 0.0, 0.0]
        p = base[i] * drift[i] * calib
        if p.sum() <= 0:
            continue
        k = int(rng.choice(len(usable), p=p / p.sum()))
        sp = usable[k]
        size = float(sp.get("size_m") or meta.get("world_height") or 0.4)
        old_h = float(meta.get("world_height") or size)
        old_w = float(meta.get("world_width") or 0.5 * old_h)
        aspect = float(np.clip(old_w / max(old_h, 1e-3), 0.25, 1.0))
        new_h = size * float(rng.uniform(0.75, 1.2))
        new = dict(meta)
        new.update({
            "bucket": int(species_bucket[sp["name"]]), "world_height": new_h, "world_width": new_h * aspect,
            "plan_species": sp.get("name"), "source": "plan_population", "metric_size": True,
        })
        if jitter_m > 0.0 and meta.get("world_position"):
            r, a = jitter_m * math.sqrt(float(rng.uniform())), float(rng.uniform(0.0, 2.0 * math.pi))
            new["world_position"] = [float(wp[0]) + r * math.cos(a), float(wp[1]), float(wp[2]) + r * math.sin(a)] + list(wp[3:])
        out[idx] = new
        summary["after"][sp.get("name")] = summary["after"].get(sp.get("name"), 0) + 1
    return out, summary


DENSITY_PER_M2 = {"dense": 6.0, "common": 3.0, "patchy": 1.5, "scattered": 1.0, "sparse": 0.5, "rare": 0.2}


def density_per_m2(word: Optional[str], table: Optional[dict] = None) -> float:
    """Plants per square metre the plan's density word stands for, inside the
    foreground (the photograph's own flowers: a dense paintbrush meadow is 6-10)."""
    table = {**DENSITY_PER_M2, **{str(k).lower(): float(v) for k, v in (table or {}).items()}}
    w = str(word or "").lower()
    for key, val in table.items():
        if key in w:
            return val
    return 0.0


def fill_population(
    existing_xz: np.ndarray,
    species: list[dict],
    species_bucket: dict[str, int],
    bearing_frac_of: Callable[[float, float], tuple[float, float]],
    camera_xz: tuple[float, float],
    near_m: float,
    bf_max: float,
    cone_fraction: float,
    cls: str,
    rng: np.random.Generator,
    ok_ground: Optional[Callable[[float, float], bool]] = None,
    density_table: Optional[dict] = None,
    min_r: float = 0.7,
    min_spacing: float = 0.25,
    off_zone: float = 0.25,
    drifts: Optional[SpeciesDrifts] = None,
    clumps: Optional[SpeciesDrifts] = None,
) -> tuple[list[dict], dict]:
    """Instances that bring the foreground up to the plan's density.

    The painter copies each bucket as often as its detections suggest and spreads
    them by area, so the metres in front of the camera -- where the photograph's
    meadow is a carpet -- held 2 plants/m2 (Rainier band10: 65 of 1,423 paintbrush
    within 3 m). The plan's density words set a target per species inside near_m
    across the photographed cone (bf_max half-fields either side); the shortfall is
    sampled uniformly by area, on ground ok_ground accepts, no nearer than
    min_spacing to a plant already there, each one a species by density and where."""
    usable = [sp for sp in species if sp.get("name") in species_bucket]
    dens = np.array([density_per_m2(sp.get("density"), density_table) for sp in usable], dtype=float)
    summary = {"target_m2": float(dens.sum()), "existing": 0, "filled": 0, "tried": 0}
    if not usable or dens.sum() <= 0:
        return [], summary
    area = math.pi * (near_m ** 2 - min_r ** 2) * cone_fraction
    inside = 0
    cell = max(min_spacing, 1e-3)
    occupied: dict[tuple[int, int], list[tuple[float, float]]] = {}

    def key_of(x: float, z: float) -> tuple[int, int]:
        return int(math.floor(x / cell)), int(math.floor(z / cell))

    def occupy(x: float, z: float) -> None:
        occupied.setdefault(key_of(x, z), []).append((x, z))

    def free(x: float, z: float) -> bool:
        kx, kz = key_of(x, z)
        for i in (-1, 0, 1):
            for j in (-1, 0, 1):
                for px, pz in occupied.get((kx + i, kz + j), ()):
                    if (px - x) ** 2 + (pz - z) ** 2 < min_spacing ** 2:
                        return False
        return True

    for x, z in np.asarray(existing_xz, dtype=float).reshape(-1, 2):
        bf, d = bearing_frac_of(float(x), float(z))
        occupy(float(x), float(z))
        if d <= near_m and abs(bf) <= bf_max:
            inside += 1
    summary["existing"] = inside
    n_fill = int(max(0.0, round(dens.sum() * area - inside)))
    out: list[dict] = []
    tries = 0
    # The clump field rejects most samples in its troughs: more tries to reach the count.
    max_tries = (60 if clumps is not None and clumps.strength > 0.0 else 20) * max(n_fill, 1)
    while len(out) < n_fill and tries < max_tries:
        tries += 1
        r = math.sqrt(rng.uniform(min_r ** 2, near_m ** 2))
        a = rng.uniform(0.0, 2.0 * math.pi)
        x, z = camera_xz[0] + r * math.cos(a), camera_xz[1] + r * math.sin(a)
        bf, d = bearing_frac_of(x, z)
        if abs(bf) > bf_max or not free(x, z):
            continue
        if ok_ground is not None and not ok_ground(x, z):
            continue
        if clumps is not None and clumps.strength > 0.0:
            # Clumps and clearings: a sample is kept by a smooth density field (a crest
            # keeps all, a trough a few), so the carpet comes in drifts of plants with
            # thinner ground between, not one even spread (the ring judge, r5: "a
            # planted crop").
            keep = clumps.factor("__density__", x, z) / math.exp(1.5 * clumps.strength)
            if rng.uniform() > min(1.0, keep):
                continue
        p = dens * np.array([zone_factor(sp.get("where"), bf, d, near_m, off_zone) for sp in usable])
        if drifts is not None:
            p = p * drifts.factors(usable, x, z)
        if p.sum() <= 0:
            continue
        sp = usable[int(rng.choice(len(usable), p=p / p.sum()))]
        size = float(sp.get("size_m") or 0.4)
        h = size * float(rng.uniform(0.75, 1.2))
        out.append({
            "class": cls, "synthetic": True, "source": "plan_population", "metric_size": True,
            "world_position": [float(x), 0.0, float(z)], "world_width": 0.5 * h, "world_height": h,
            "bucket": int(species_bucket[sp["name"]]), "plan_species": sp.get("name"), "score": 0.0,
        })
        occupy(x, z)
    summary["filled"] = len(out)
    summary["tried"] = tries
    summary["area_m2"] = round(area, 1)
    return out, summary
