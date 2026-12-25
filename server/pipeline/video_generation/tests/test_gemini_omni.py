"""Plain-script tests for the paid Gemini Omni backend: no network, no key, no money."""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import numpy as np
from PIL import Image

from pipeline.video_generation import gemini_omni_client as g


def test_pad_keeps_pixels():
    im = Image.fromarray(np.full((640, 1024, 3), 90, np.uint8))
    p, (x, y, w, h) = g.pad_to(im)
    assert abs(p.size[0] / p.size[1] - 16 / 9) < 0.01 and (w, h) == (1024, 640)
    assert np.array_equal(np.asarray(p)[y:y + h, x:x + w], np.asarray(im))


def test_find_video_shapes():
    assert g.find_video({"steps": [{"type": "model_output", "content": [{"type": "video", "mime_type": "video/mp4", "data": "AAA"}]}]})["data"] == "AAA"
    assert g.find_video({"x": [{"mimeType": "video/mp4", "uri": "files/abc"}]})["uri"] == "files/abc"
    assert g.find_video({"status": "in_progress"}) is None
    assert g.strip_bytes({"data": "A" * 1000})["data"] == "<1000 chars>"


def test_refuses_without_cap_or_key():
    with tempfile.TemporaryDirectory() as d:
        gen = g.GeminiOmniGenerator(store=Path(d), cap_usd=0.0)
        import os
        os.environ.pop("IF_VIDEO_USD", None)
        g.api_key = lambda: "k"                     # never sent: the cap stops it first
        try:
            gen.generate(Image.new("RGB", (64, 40)), "a tree", "", Path(d) / "t")
            raise AssertionError("paid without a cap")
        except RuntimeError as e:
            assert "cap" in str(e)


def test_cached_clip_is_reused_and_fitted():
    import imageio_ffmpeg
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        gen = g.GeminiOmniGenerator(store=d / "store", cap_usd=0.0)    # no cap: only a cached clip can come back
        im = Image.fromarray(np.full((40, 64, 3), 120, np.uint8))
        g.api_key = lambda: None
        try:
            gen.generate(im, "a tree", "", d / "t", width=64, height=40)
        except RuntimeError:
            pass
        (h,) = [p for p in (d / "store").iterdir()]
        subprocess.run([ff, "-y", "-loglevel", "error", "-f", "lavfi", "-i", "color=c=gray:s=1280x720:d=1", "-c:v", "libx264",
                        "-pix_fmt", "yuv420p", str(h / "raw.mp4")], check=True)
        out = gen.generate(im, "a tree", "", d / "t", width=64, height=40)
        assert Path(out).is_file() and gen.last["api_clip"] == h.name
        probe = subprocess.run([ff, "-i", out], capture_output=True, text=True).stderr
        assert "64x40" in probe, probe


def test_pending_request_is_not_resent():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        gen = g.GeminiOmniGenerator(store=d / "store", cap_usd=5.0)
        im = Image.new("RGB", (64, 40))
        g.api_key = lambda: None
        try:
            gen.generate(im, "a tree", "", d / "t")
        except RuntimeError:
            pass
        (h,) = [p for p in (d / "store").iterdir()]
        (h / "request.json").write_text(json.dumps({"pending": True}))
        g.api_key = lambda: "k"
        try:
            gen.generate(im, "a tree", "", d / "t")
            raise AssertionError("resent")
        except RuntimeError as e:
            assert "never finished" in str(e)


def test_one_clip_can_ask_for_its_own_length():
    """generate(seconds=10) is another clip (another key) at its own price; the generator's own length keeps the old key;
    the API's range is enforced before anything is sent. ClipMaker keys a 10 s clip by its frames, a default one as before."""
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        gen = g.GeminiOmniGenerator(store=d / "store", cap_usd=0.0)
        im = Image.new("RGB", (64, 40))
        g.api_key = lambda: None
        for secs in (None, 5, 10):
            try:
                gen.generate(im, "a tree", "", d / "t", seconds=secs)
            except RuntimeError:
                pass
        keys = sorted(p.name for p in (d / "store").iterdir())
        assert len(keys) == 2, keys                                  # None and 5 are the same request
        assert abs(gen.price(10) - 10 * g.USD_PER_S["720p"]) < 1e-9 and gen.price() == 5 * g.USD_PER_S["720p"]
        try:
            gen.generate(im, "a tree", "", d / "t", seconds=20)
            raise AssertionError("asked for 20 s")
        except ValueError:
            pass
        from physics.probes.clips import ClipMaker
        cm = ClipMaker(d / "c", d / "ct", video_model="gemini_omni")
        assert cm.frames_for(None) == cm.frames == 120 and cm.frames_for(10) == 240
        try:
            cm.frames_for(2.5)
            raise AssertionError("asked for 2.5 s")
        except ValueError:
            pass
        assert ClipMaker(d / "c", d / "ct", video_model="ltx2").frames_for(10) % 8 == 1


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
