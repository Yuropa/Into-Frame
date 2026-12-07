"""Surround review: the agent's faults become a repaint mask that never touches the photograph;
and a camera on a span over water gets no pedestal.

    cd server && CUDA_VISIBLE_DEVICES="" python pipeline/panorama/tests/test_surround_review.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from pipeline.heightmap.heightmap import span_vantage  # noqa: E402
from pipeline.panorama.surround import photo_mask  # noqa: E402
from pipeline.panorama.surround_review import clean_faults, fault_mask  # noqa: E402


def test_faults_are_held_to_the_schema():
    data = {"faults": [
        {"kind": "repeated_landmark", "what": "second tower", "box": [0.02, 0.17, 0.17, 0.36], "why": "one tower"},
        {"kind": "ugly", "what": "x", "box": [0.1, 0.1, 0.1, 0.1], "why": ""},          # not a kind
        {"kind": "impossible_object", "what": "x", "box": [0.1, 0.1, 0.0, 0.1], "why": ""},   # no area
        {"kind": "impossible_object", "what": "x", "box": "left", "why": ""},
        {"kind": "repeated_subject", "what": "boat", "box": [0.9, 0.5, 0.3, 0.2], "why": ""}]}   # runs off the edge
    out = clean_faults(data)
    assert [f["kind"] for f in out] == ["repeated_landmark", "repeated_subject"]
    assert abs(out[1]["box"][0] + out[1]["box"][2] - 1.0) < 1e-6
    assert clean_faults(None) == [] and clean_faults({"faults": None}) == []


def test_mask_covers_the_fault_and_spares_the_photograph():
    h, w = 256, 512
    keep = photo_mask(h, w, 69.0, 49.0)
    f = [{"kind": "repeated_landmark", "what": "tower", "box": [0.02, 0.17, 0.17, 0.36], "why": ""}]
    m = fault_mask(f, h, w, keep)
    assert m[int(0.3 * h), int(0.1 * w)]                 # inside the box
    assert not (m & keep).any()
    assert 0.05 < m.mean() < 0.15
    # A box at the left edge grows round the seam onto the right edge.
    edge = fault_mask([{"kind": "repeated_landmark", "what": "t", "box": [0.0, 0.3, 0.1, 0.2], "why": ""}], h, w)
    assert edge[int(0.4 * h), w - 1] and edge[int(0.4 * h), 0]
    # A box over the photograph only: nothing to repaint.
    inside = fault_mask([{"kind": "repeated_subject", "what": "b", "box": [0.47, 0.47, 0.06, 0.06], "why": ""}], h, w, keep, grow=0.0)
    assert not inside.any()
    # Faults over most of the sphere are another panorama, not a repair.
    assert not fault_mask([{"kind": "impossible_object", "what": "all", "box": [0.0, 0.0, 1.0, 0.9], "why": ""}], h, w).any()


def test_a_span_over_water_is_not_a_hill():
    assert span_vantage("bridge (likely Pont de Bir-Hakeim)", "river", 10)
    assert span_vantage("tour boat deck", "river", 4)
    assert span_vantage("pier", "sea", None)
    assert not span_vantage("bridge", None, 10)            # a bridge on a dry plan
    assert not span_vantage("bridge", "none", 10)
    assert not span_vantage("low dock", "lake", 1.0)        # a step above the water: stand on the bank
    assert not span_vantage("clifftop path", "sea", 30)
    assert not span_vantage("", "river", 10)


if __name__ == "__main__":
    test_faults_are_held_to_the_schema()
    test_mask_covers_the_fault_and_spares_the_photograph()
    test_a_span_over_water_is_not_a_hill()
    print("ok")
