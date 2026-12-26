"""CPU tests for the probes that read physics from video without trusting its clock: how deep a
thing floats (its mass), a known ball's hit (its mass), its ring when struck (its material), a ball
let go in frame (the clip's own clock), ring-downs (damping), the crown against the trunk, and
how those readings land on a block and in the bundle.
Run the file directly (pytest is not installed): python physics/probes/tests/test_video_probes.py"""
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from physics import archetypes as arch  # noqa: E402
from physics import blocks, plant  # noqa: E402
from physics.probes import base, hull, library  # noqa: E402

FPS = 24.0
ACCEPT = dict(by="test", reply=dict(decision="accept", same_object=True, answers_question=True, trust=dict(ratio=True, angle=True, timing=False)))


def _rec(cls, body, ext, mass, kind="model"):
    return {"class": cls, "kind": kind, "instances": 4, "scale": [1, 1, 1],
            "geometry": {"extents": list(ext), "bounds": [[-ext[0] / 2, 0, -ext[2] / 2], [ext[0] / 2, ext[1], ext[2] / 2]]},
            "physical": {"body": body, "size_m": list(ext), "mass_kg": mass, "material": "steel", "density_kg_m3": 7850, "volume_m3": 1.0,
                         "collider": "convex", "friction_static": 0.5, "friction_dynamic": 0.4, "restitution": 0.2}}


def _open_box(L=4.0, B=2.0, H=1.0):
    """A hull: a box with no lid (an open shell, as most boat meshes are)."""
    import trimesh
    box = trimesh.creation.box((L, H, B))
    box.apply_translation((0, H / 2, 0))
    keep = box.face_normals[:, 1] < 0.9                          # drop the lid
    return trimesh.Trimesh(box.vertices, box.faces[keep], process=False)


def test_hull_volume_below_a_depth_of_an_open_shell():
    prof = hull.profile_of(_open_box(), slabs=50, grid=120)
    for d in (0.2, 0.5, 0.9):
        v, a = hull.below(prof, d)
        assert abs(v / (8.0 * d) - 1) < 0.08, (d, v)              # 4 x 2 footprint, filled though the shell is open
        assert abs(a / 8.0 - 1) < 0.08, a


def _float_ctx(H=1.0):
    return dict(hull=hull.profile_of(_open_box(H=H), slabs=50, grid=120), ref_scale=1.0)


def _float_result(i, start, end, ok=True):
    reading = dict(ok=True, outcome="floats", start_share=start, share_end=end, moved=end - start)
    b = dict(size_m=[4, 1, 2])
    return dict(id=f"float_depth:{i}", reading=reading, updates=library._float_updates(b, reading, {}), review=ACCEPT if ok else dict(ACCEPT, reply=dict(ACCEPT["reply"], decision="reject")),
                accepted=ok, prompt="")


def test_float_depth_needs_both_starts_to_agree():
    p = library.PROBES["float_depth"]; ctx = _float_ctx()
    b = blocks.from_prior("boat", _rec("boat", "floating", (2.0, 1.0, 4.0), 4000.0))
    # from high and from deep, both end near a third of its height under water: 4 x 2 x 0.32 m of water
    c = base.combine_results(p, b, [_float_result(0, 0.06, 0.30), _float_result(1, 0.60, 0.34)], ctx)
    m = next(u for u in c["updates"] if u["path"] == ["mass_kg"])
    assert abs(m["value"] / (1000 * 8 * 0.32) - 1) < 0.1 and m["conf"] >= 0.5, m
    # each stayed where it was drawn: no evidence at all
    assert base.combine_results(p, b, [_float_result(0, 0.06, 0.07), _float_result(1, 0.60, 0.59)], ctx)["updates"] == []
    # moved, but to different depths: the clips disagree, no depth
    assert base.combine_results(p, b, [_float_result(0, 0.06, 0.15), _float_result(1, 0.60, 0.45)], ctx)["updates"] == []
    # one side only: a weak reading, under an agent's number
    one = base.combine_results(p, b, [_float_result(0, 0.06, 0.30)], ctx)
    assert all(u["conf"] < 0.5 for u in one["updates"])


def test_a_reading_on_the_head_scales_to_its_variants_and_stays_near_the_estimate():
    head = blocks.from_prior("boat", _rec("boat", "floating", (2.0, 1.0, 4.0), 4000.0))
    big = blocks.from_prior("boat_v1", _rec("boat", "floating", (4.0, 2.0, 8.0), 32000.0))
    for bl in (head, big):
        bl["mass_kg"] = blocks.V(float(bl["mass_kg"]["v"]), "llm", 0.5, "kg")
    r = dict(id="float_depth:x", updates=[dict(path=["mass_kg"], value=2560.0, kind="ratio", conf=0.55, unit="kg", per_size=3, ref_size_y=1.0, note="")],
             review=ACCEPT)
    base.apply(head, json.loads(json.dumps(r))); base.apply(big, json.loads(json.dumps(r)))
    assert head["mass_kg"]["v"] == 2560.0 and abs(big["mass_kg"]["v"] - 8 * 2560.0) < 1 and big["mass_kg"]["src"] == "probe:float_depth:x"
    assert abs(head["buoyancy"]["displaced_m3"]["v"] - 2.56) < 0.01                  # Archimedes follows the new mass
    wild = dict(r, id="float_depth:y", updates=[dict(r["updates"][0], value=10.0)])
    assert base.apply(head, wild) == []                                            # a hundredth of the estimate: a broken clip


def _ball_frames(ts=2.0, T=97, W=320, H=480, ppm=100.0, ground=440, r=10.0, x=60):
    """A red ball let go from rest, falling under g played `ts` times slower, then resting."""
    fr = np.full((T, H, W, 3), 210, np.uint8)
    y0 = ground - 3.6 * ppm - r
    for t in range(T):
        tt = max(t / FPS / ts - 0.1, 0.0)
        y = min(y0 + 0.5 * 9.81 * tt * tt * ppm, ground - r)
        yy, xx = np.ogrid[:H, :W]
        fr[t][(yy - y) ** 2 + (xx - x) ** 2 <= r * r] = library.CLOCK_COLOUR
    return fr


def test_a_ball_in_frame_is_the_clips_clock():
    band = np.zeros((480, 320), bool); band[:, 30:90] = True
    dc = dict(band=band, radius_px=10.0, height_m=3.6, ground_row=440, px_per_m=100.0, centre_px=(60, 440 - 360 - 10))
    for ts in (1.0, 2.0):
        ck = library.read_drop_clock(_ball_frames(ts), dc, FPS)
        assert ck["ok"] and abs(ck["time_scale"] / ts - 1) < 0.08, ck
    still = np.repeat(_ball_frames(1.0)[:1], 97, axis=0)
    assert not library.read_drop_clock(still, dc, FPS)["ok"]                        # it never falls: no clock


def test_a_period_against_the_clock_is_a_ratio_and_lands():
    b = blocks.from_prior("tree", _rec("tree", "rooted", (4.0, 10.0, 4.0), 2000.0))
    b["skeleton"]["freq_hz"] = blocks.V(0.5, "scaling", 0.4, "Hz"); blocks.retune_skeleton(b)
    reading = dict(ok=True, peak_deg=12.0, freq_clip_hz=0.3, freq_unclear=False, clock=dict(ok=True, time_scale=2.0, r2=0.99),
                   decay=dict(damping_ratio=0.12, peaks=4, r2=0.9), shape={})
    ups = library._gust_updates(b, reading, {})
    f = next(u for u in ups if u["path"] == ["skeleton", "freq_hz"])
    assert abs(f["value"] - 0.6) < 1e-9 and f["kind"] == "clock_ref"
    z = next(u for u in ups if u["path"] == ["skeleton", "damping_ratio"])
    assert z["value"] == 0.12 and z["kind"] == "ratio"
    k0 = [j["k"] for j in b["skeleton"]["joints"]]
    got = base.apply(b, dict(id="gust_response:z", updates=ups, review=ACCEPT))
    assert {"skeleton.freq_hz", "skeleton.damping_ratio"} <= {g["path"] for g in got}
    k1 = [j["k"] for j in b["skeleton"]["joints"]]
    assert abs(k1[0] / k0[0] - (0.6 / 0.5) ** 2) < 0.1, (k0, k1)                    # stiffer to ring faster
    assert b["skeleton"]["freq_hz"]["src"] == "probe:gust_response:z" and blocks.validate(b) == []
    no_clock = dict(reading, clock=dict(ok=False))
    assert not any(u["path"] == ["skeleton", "freq_hz"] for u in library._gust_updates(b, no_clock, {}))
    few = dict(reading, decay=dict(damping_ratio=0.12, peaks=2, r2=0.9))
    assert not any(u["path"] == ["skeleton", "damping_ratio"] for u in library._gust_updates(b, few, {}))


def test_where_it_bends_sets_the_joints_taper():
    lo, hi = arch.taper_for_exponent(1.4), arch.taper_for_exponent(3.0)
    assert lo < 2.0 < hi
    b = blocks.from_prior("tree", _rec("tree", "rooted", (4.0, 10.0, 4.0), 2000.0))
    k_before = [j["k"] for j in b["skeleton"]["joints"]]
    b["skeleton"]["bend_exponent"] = blocks.V(3.0, "probe:sway_steady:a", 0.5)
    blocks.retune_skeleton(b)
    k = [j["k"] for j in b["skeleton"]["joints"]]
    assert k[-1] / k[0] < k_before[-1] / k_before[0]                               # whippier at the top
    assert b["skeleton"]["bend_exponent"]["src"].startswith("probe")


def test_crown_over_trunk_and_into_the_bundle_levels():
    bands = [dict(band=0, height_frac=0.1, freq_hz=0.0, peak_share=0.0, sway_rad=0.0),
             dict(band=1, height_frac=0.3, freq_hz=0.4, peak_share=0.7, sway_rad=0.02),
             dict(band=3, height_frac=0.7, freq_hz=0.8, peak_share=0.6, sway_rad=0.03)]
    assert library.crown_over_trunk(bands)["ratio"] == 2.0
    assert library.crown_over_trunk(bands[:2]) is None
    lv = plant.levels(12.0, "tree", 0.5, {"crownBase": 0.3, "crownRadiusFrac": 0.3}, crown_ratio=2.0)
    assert abs(lv["crownFreqHz"] - 1.0) < 1e-6 and lv["levelsEvidence"]["crown_frequency"].startswith("video")


def test_the_ring_names_the_material():
    rate = 48000
    rng = np.random.default_rng(0)

    def blows(ring_s, f0, tonal=True):
        out = np.zeros(int(4.0 * rate))
        for k in range(3):
            t = np.arange(int(1.2 * rate)) / rate
            env = np.exp(-t * 6.9 / ring_s)                      # 60 dB down at ring_s
            x = (np.sin(2 * np.pi * f0 * t) + 0.5 * np.sin(2 * np.pi * 2.7 * f0 * t)) if tonal else rng.standard_normal(len(t))
            i0 = int((0.3 + 1.2 * k) * rate)
            out[i0:i0 + len(t)] += 0.5 * env * x
        return out + 1e-4 * rng.standard_normal(len(out))
    metal = library.classify_ring(library.measure_blows(blows(1.2, 1800)))
    assert metal["cls"] == "metal", metal
    wood = library.classify_ring(library.measure_blows(blows(0.12, 600, tonal=True)))
    assert wood["cls"] == "wood", wood
    dull = library.classify_ring([dict(ring_s=0.22, centroid_hz=820, tonal=0.0, over_floor_db=60.0)] * 4)   # a sandstone boulder on Gemini
    assert dull["cls"] is None and "cannot tell" in dull["why"], dull
    assert library.classify_ring([])["cls"] is None
    b = blocks.from_prior("bench", _rec("bench", "dynamic", (1.8, 0.8, 0.5), 60.0))
    b["material"] = blocks.V("timber", "llm", 0.6)
    ups = library._sound_updates(b, dict(ok=True, cls="metal", ring_s=1.0, centroid_hz=2000, tonal=0.4), {})
    assert [u["path"] for u in ups] == [["acoustic"], ["material"]]
    base.apply(b, dict(id="impact_sound:q", updates=ups, review=ACCEPT))
    assert b["acoustic"]["v"] == "metal" and b["material"]["v"] == "timber"          # a surer agent's material stands; what was heard is kept


def test_a_known_ball_gives_a_mass():
    b = blocks.from_prior("bench", _rec("bench", "dynamic", (1.8, 0.8, 0.5), 60.0))
    ups = library._collide_updates(b, dict(ok=True, moved=True, mass_ratio=2.0, restitution=0.3, ball_kg=30.0), {})
    assert ups[0]["path"] == ["mass_kg"] and ups[0]["value"] == 60.0 and ups[1].get("apply") is False
    bound = library._collide_updates(b, dict(ok=True, moved=False, mass_ratio_min=4.0, ball_kg=30.0), {})
    assert bound[0]["bound"] == "min" and bound[0]["value"] == 120.0


def test_a_clip_that_shows_the_other_ending_votes():
    assert library._against("then the roots give way and it topples over", "snapped")
    assert not library._against("then the roots give way and it topples over", "over")
    assert not library._against("either the stem snaps, or the roots give way and it topples over", "over")


def test_every_kind_gets_its_probes_and_plants_their_gale():
    tree = blocks.from_prior("tree", _rec("tree", "rooted", (4.0, 10.0, 4.0), 2000.0)); tree["material"] = blocks.V("green wood", "llm", 0.5)
    boat = blocks.from_prior("boat", _rec("boat", "floating", (2.0, 1.0, 4.0), 4000.0))
    bench = blocks.from_prior("bench", _rec("bench", "dynamic", (1.8, 0.8, 0.5), 60.0))
    assert [n for n, _ in base.wanted(tree)] == ["wind_sweep", "gust_response", "gale_failure"]
    assert [n for n, _ in base.wanted(boat)] == ["float_depth", "float_bob", "impact_sound"]
    assert [n for n, _ in base.wanted(bench)] == ["drop_bounce", "slide_tilt", "collide_reference", "impact_sound"]
    lamp = blocks.from_prior("lamp", _rec("streetlight", "rooted", (0.4, 4.0, 0.4), 200.0))
    assert "gale_failure" not in [n for n, _ in base.wanted(lamp)]                    # not a plant
    bench["questions"] = [dict(probe="slide_slope", ask="does it slide?")]
    assert [n for n, _ in base.wanted(bench)][0] == "slide_slope"
    assert [n for n, _ in base.wanted(bench, ["impact_sound"])] == ["impact_sound"]


def test_a_graft_keeps_what_a_clip_set():
    b = blocks.from_prior("tree", _rec("tree", "rooted", (4.0, 10.0, 4.0), 2000.0))
    bundle = dict(objects=dict(tree=json.loads(json.dumps(b))))
    bundle["objects"]["tree"]["skeleton"]["max_deflection_deg"] = blocks.V(12.0, "probe:sway_steady:a", 0.5)
    newer = json.loads(json.dumps(b)); newer["skeleton"]["damping_ratio"] = blocks.V(0.11, "probe:gust_response:b", 0.45)
    out, done = blocks.graft(bundle, dict(tree=newer), "skeleton")
    sk = out["objects"]["tree"]["skeleton"]
    assert sk["max_deflection_deg"]["v"] == 12.0 and sk["damping_ratio"]["v"] == 0.11
    only, done = blocks.graft(dict(objects=dict(tree=json.loads(json.dumps(b)))), dict(tree=newer), "skeleton", probe_only=True)
    assert done == ["tree"] and only["objects"]["tree"]["skeleton"]["damping_ratio"]["src"].startswith("probe")
    assert only["objects"]["tree"]["skeleton"]["freq_hz"] == b["skeleton"]["freq_hz"]
    _, none = blocks.graft(dict(objects=dict(tree=json.loads(json.dumps(b)))), dict(tree=b), "skeleton", probe_only=True)
    assert none == []


def test_the_shots_draw_what_they_say():
    from pipeline.dynamics.clip import SKY
    W, H = 512, 320
    mask = np.zeros((H, W), bool); mask[120:260, 200:330] = True
    img = np.zeros((H, W, 3), np.uint8); img[:] = SKY; img[mask] = (90, 90, 90)
    bg = img.copy(); bg[mask] = SKY
    r = dict(image=img, background=bg, mask=mask, size=(W, H), px_per_unit=50.0, base_px=(265.0, 260.0), height_units=2.8)
    c = library.add_drop_clock(r, 1.0)
    assert c["dclock"]["height_m"] > 1.0 and c["ignore"][:, int(c["dclock"]["x_px"])].any() and not c["ignore"][mask].any()
    s = library._float_compose(r, 0.5)
    assert abs(s["water_row"] - (259 - 0.5 * 140)) <= 1.5 and not s["mask"][s["water_row"]:].any()


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn(); print("PASS", name)
            except Exception as exc:  # noqa: BLE001
                fails += 1
                import traceback
                print("FAIL", name); traceback.print_exc()
    sys.exit(1 if fails else 0)
