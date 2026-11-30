"""The panorama generator's text prompt, written from the Scene Plan.

WorldGen fills the sphere round the photograph from the photograph alone when its prompt is
empty, and it fills it with more of what the photograph shows: on Shark Fin, a cove photographed
from a clifftop became a cove all the way round, so the viewer stood on a knoll in a sandy pit
walled by cliffs. The plan already says where the camera stands and what lies behind it
(plan.camera.on_structure, plan.behind.text); this puts both into the prompt, with the place and
the sky, so the unseen half is the place's own continuation."""
from __future__ import annotations


def _get(d, *path):
    for k in path:
        if not isinstance(d, dict):
            return None
        d = d.get(k)
    return d


def panorama_prompt(plan: dict | None, max_chars: int = 600, behind_only: bool = False) -> str:
    """One sentence-list prompt; empty when there is no plan. behind_only: the prompt for a
    repaint of the half behind the viewer -- what lies there and where the viewer stands,
    without the photographed place (Shark Fin: "sea cove" put lagoons behind a clifftop)."""
    if not isinstance(plan, dict):
        return ""
    body = plan.get("plan") if isinstance(plan.get("plan"), dict) else plan
    parts: list[str] = []
    kind = _get(body, "place", "kind")
    if kind and not behind_only:
        parts.append(str(kind).rstrip("."))
    if behind_only:
        b = _get(body, "behind", "text")
        if not b:
            return ""
        b = str(b).split(";")[0].split(", ")[0].rstrip(".").strip()
        # The repaint is the ground round the viewer's feet; without this the fill model
        # paints it as seen from the photograph's height (Shark Fin: more beach far below).
        return (b[0].upper() + b[1:] + ", seen from standing height")[:max_chars]
    on = _get(body, "camera", "on_structure")
    h = _get(body, "camera", "height_m")
    if on:
        where = f"seen from {('the ' if not str(on).lower().startswith(('a ', 'an ', 'the ')) else '')}{on}"
        try:
            if h is not None and float(h) >= 4.0:
                where += f", about {float(h):.0f} m above the ground below"
        except (TypeError, ValueError):
            pass
        parts.append(where)
    behind = None if behind_only else _get(body, "behind", "text")
    if behind:
        # The first clause only: the plan's later clauses name far, wide things ("Highway 1
        # and Brussels sprout fields inland"), which WorldGen paints across the sky.
        b = str(behind).split(";")[0].split(", ")[0].rstrip(".").strip()
        if b:
            parts.append("behind the viewer: " + b[0].lower() + b[1:])
    # Not the plan's skyline: it describes the photographed horizon, which the generator
    # already sees, and naming a landmark peak there repeats the peak round the sphere.
    # The ground the photograph shows, only when the viewer stands on it: from a clifftop
    # the photographed ground is the beach below, which is not what lies round the viewer.
    ground = _get(body, "terrain", "ground")
    try:
        low = h is None or float(h) < 4.0
    except (TypeError, ValueError):
        low = True
    if ground and low and not behind_only:
        parts.append("ground: " + str(ground).rstrip("."))
    text = ". ".join(parts)
    if len(text) > max_chars:
        text = text[:max_chars].rsplit(" ", 1)[0]
    return text + "." if text else ""


def sky_band_score(rgb, hfov_deg: float, vfov_deg: float, pitch_deg: float = 0.0,
                   lat_range_deg: tuple = (25.0, 75.0), cone_margin_deg: float = 10.0) -> float:
    """How little the band above the horizon, outside the photographed cone, looks like sky:
    its mean local texture (|Laplacian| of a lightly blurred luminance), relative to the
    photographed sky's own texture in the same latitudes when the photo has some, else
    absolute. A prompt that names wide inland fields can make WorldGen paint them upside
    down across the upper sphere (Shark Fin, seed 1); a sky scores near 1, land well above."""
    import numpy as np
    from scipy.ndimage import gaussian_filter, laplace
    a = np.asarray(rgb, dtype=np.float32)
    if a.ndim == 3:
        a = a[..., :3] @ np.array([0.299, 0.587, 0.114], np.float32)
    a = a / max(float(a.max()), 1.0)
    H, W = a.shape
    tex = np.abs(laplace(gaussian_filter(a, 1.0)))
    tex = gaussian_filter(tex, 3.0)
    lat = (0.5 - (np.arange(H) + 0.5) / H) * 180.0
    lon = ((np.arange(W) + 0.5) / W - 0.5) * 360.0
    rows = (lat >= lat_range_deg[0]) & (lat <= lat_range_deg[1])
    outside = np.abs(lon) > hfov_deg / 2.0 + cone_margin_deg
    inside = np.abs(lon) < hfov_deg / 2.0 - 2.0
    photo_top = -pitch_deg + vfov_deg / 2.0
    band_out = tex[np.ix_(rows, outside)]
    rows_in = rows & (lat < photo_top - 2.0)
    if rows_in.sum() >= 4:
        ref = float(np.median(tex[np.ix_(rows_in, inside)]))
        return float(np.mean(band_out)) / max(ref, 1e-4)
    return float(np.mean(band_out)) * 1000.0
