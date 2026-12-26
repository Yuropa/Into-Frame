"""Gemini Omni Flash image-to-video over the Gemini API's REST interface (paid, per second of video).

Google's video model on the Gemini API since the Veo 3.1 previews were shut down (2026-10-22). The
same call as LTX2VideoGenerator.generate, so a caller picks it by name (`video_model: gemini_omni`).

Money is spent on every clip, so:
- every request is kept on disk before it is sent (`<store>/<key>/request.json`, without the image
  bytes) and every reply after (`reply.json` with the video bytes cut out, `raw.mp4` as delivered). A
  request whose clip is already there is never sent again; one whose reply never came is sent again
  only after its record is looked at (`pending` in request.json says so). Nothing here deletes them.
- a spend ledger with a cap (object_modelling.budget.Budget): the clip's price is reserved before the
  call and settled after. With no cap set (0) the generator refuses to send anything.

The API takes 16:9 or 9:16 only, no seed and no negative prompt. The first frame is padded to 16:9
with its own edge colour and the clip cropped back to the asked size, so a pixel of the first frame
is the same pixel in every frame; the negatives are appended to the prompt as words; the seed only
keys the cache (another seed is another clip). The clip is re-timed to FPS and keeps its audio.

The key is read from the keyring (service `gemini`, user `video-api`) or GEMINI_API_KEY; it is
never written anywhere.
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import subprocess
import time
from pathlib import Path

MODEL = "gemini-omni-1.2-flash"
URL = "https://generativelanguage.googleapis.com/v1beta"
FPS = 24.0
SECONDS = 5                    # clip length asked for by default (the API takes 3 to 15 s; generate(seconds=) for one clip)
SECONDS_RANGE = (3, 15)
RESOLUTION = "720p"
USD_PER_S = {"360p": 0.0233, "720p": 0.0695, "1080p": 0.104, "4k": 0.209}   # 5,792 tokens/s at 720p, $12 per 1M (2026-12)
POLL_S, TIMEOUT_S = 10.0, 1200.0
BACKGROUND = True              # ask for a background interaction: the POST returns its id at once and the clip is polled for
                               # (held-open requests began hanging for 10 min with no reply, 2026-12-26)


def api_key() -> str | None:
    key = os.environ.get("GEMINI_API_KEY")
    if key:
        return key
    try:
        import keyring
        return keyring.get_password("gemini", "video-api") or None
    except Exception:  # noqa: BLE001
        return None


def pad_to(image, aspect: float = 16 / 9):
    """The image padded (not stretched) to the aspect with the median of its border; returns (padded, box)
    where box = (x, y, w, h) of the original inside the padded image."""
    import numpy as np
    from PIL import Image
    a = np.asarray(image.convert("RGB"))
    h, w = a.shape[:2]
    if abs(w / h - aspect) < 1e-3:
        return image.convert("RGB"), (0, 0, w, h)
    W, H = (int(round(h * aspect)), h) if w / h < aspect else (w, int(round(w / aspect)))
    W, H = W + W % 2, H + H % 2
    edge = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]]).reshape(-1, 3)
    out = Image.new("RGB", (W, H), tuple(int(v) for v in np.median(edge, axis=0)))
    x, y = (W - w) // 2, (H - h) // 2
    out.paste(Image.fromarray(a), (x, y))
    return out, (x, y, w, h)


def find_video(doc) -> dict | None:
    """The first {mime_type: video/*, data | uri | file_uri | name} anywhere in a reply."""
    if isinstance(doc, dict):
        mt = str(doc.get("mime_type") or doc.get("mimeType") or "")
        if mt.startswith("video/") and any(doc.get(k) for k in ("data", "uri", "file_uri", "fileUri", "name")):
            return doc
        if doc.get("type") == "video" and any(doc.get(k) for k in ("data", "uri", "file_uri", "fileUri")):
            return doc
        for v in doc.values():
            r = find_video(v)
            if r:
                return r
    elif isinstance(doc, list):
        for v in doc:
            r = find_video(v)
            if r:
                return r
    return None


def strip_bytes(doc):
    """The reply with base64 payloads cut down to their length, for keeping as JSON."""
    if isinstance(doc, dict):
        return {k: (f"<{len(v)} chars>" if k == "data" and isinstance(v, str) and len(v) > 256 else strip_bytes(v)) for k, v in doc.items()}
    if isinstance(doc, list):
        return [strip_bytes(v) for v in doc]
    return doc


class GeminiOmniGenerator:
    def __init__(self, device=None, store: Path | None = None, ledger: Path | None = None, cap_usd: float = 0.0,
                 seconds: int = SECONDS, resolution: str = RESOLUTION, model: str = MODEL):
        root = Path(__file__).resolve().parents[3]
        self.store = Path(store) if store else root / "cache" / "video_api" / "gemini_omni"
        self.ledger = Path(ledger) if ledger else self.store / "spend.jsonl"
        self.cap = float(cap_usd if cap_usd else os.environ.get("IF_VIDEO_USD", 0) or 0)
        self.seconds, self.resolution, self.model = int(seconds), resolution, model
        self.last = {}

    @classmethod
    def model_names(cls) -> list[str]:
        return []                                  # nothing to download

    def price(self, seconds=None) -> float:
        return USD_PER_S[self.resolution] * int(seconds or self.seconds)

    def _post(self, key: str, body: dict) -> dict:
        import requests
        r = requests.post(f"{URL}/interactions", headers={"x-goog-api-key": key, "Content-Type": "application/json"},
                          data=json.dumps(body), timeout=600)
        if r.status_code >= 400:
            raise RuntimeError(f"{self.model}: HTTP {r.status_code}: {r.text[:500]}")
        return r.json()

    def _wait(self, key: str, doc: dict, where: Path) -> dict:
        """Poll an interaction that is not done yet (its reply holds no video)."""
        import requests
        iid = doc.get("id") or doc.get("name")
        t0 = time.time()
        while not find_video(doc):
            st = str(doc.get("status") or doc.get("state") or "").lower()
            if st in ("failed", "cancelled", "error") or doc.get("error"):
                raise RuntimeError(f"{self.model}: generation failed: {json.dumps(strip_bytes(doc))[:500]}")
            if not iid or time.time() - t0 > TIMEOUT_S:
                raise RuntimeError(f"{self.model}: no video in the reply (kept in {where})")
            time.sleep(POLL_S)
            path = iid if str(iid).startswith("interactions/") else f"interactions/{iid}"
            r = requests.get(f"{URL}/{path}", headers={"x-goog-api-key": key}, timeout=120)
            r.raise_for_status()
            doc = r.json()
            (where / "reply.json").write_text(json.dumps(strip_bytes(doc), indent=1))
        return doc

    def _bytes(self, key: str, v: dict) -> bytes:
        import requests
        if v.get("data"):
            return base64.b64decode(v["data"])
        uri = v.get("uri") or v.get("file_uri") or v.get("fileUri") or v.get("name")
        if not str(uri).startswith("http"):
            uri = f"{URL}/{uri}"
        name = uri.split("/v1beta/")[-1].split(":")[0]
        for _ in range(int(TIMEOUT_S / POLL_S)):          # a file is downloadable once ACTIVE
            m = requests.get(f"{URL}/{name}", headers={"x-goog-api-key": key}, timeout=60)
            if m.ok and str(m.json().get("state", "ACTIVE")).upper() != "PROCESSING":
                break
            time.sleep(POLL_S)
        r = requests.get(f"{URL}/{name}:download", params={"alt": "media"}, headers={"x-goog-api-key": key}, timeout=600, allow_redirects=True)
        r.raise_for_status()
        return r.content

    def generate(self, image, prompt: str, negative_prompt: str, temp_path: Path, seed: int = 0, width: int = 768, height: int = 512,
                 num_frames: int = 0, frame_rate: float = FPS, num_inference_steps: int = 0, on_progress=None, seconds=None) -> str:
        """num_frames and num_inference_steps are ignored (the clip is `seconds` long at FPS: this call's, or the generator's
        own); width and height are the output size. A clip of the generator's own length keeps the key it always had."""
        secs = int(seconds or self.seconds)
        if not SECONDS_RANGE[0] <= secs <= SECONDS_RANGE[1]:
            raise ValueError(f"{self.model}: {secs} s is outside the API's {SECONDS_RANGE[0]}-{SECONDS_RANGE[1]} s")
        padded, box = pad_to(image)
        buf = io.BytesIO(); padded.save(buf, format="JPEG", quality=95)
        img = buf.getvalue()
        text = prompt + (f" Avoid: {negative_prompt}." if negative_prompt else "")
        req = dict(model=self.model, prompt=text, seed=int(seed), seconds=secs, resolution=self.resolution,
                   image_sha=hashlib.sha256(img).hexdigest(), box=box, size=[int(width), int(height)])
        h = hashlib.sha256(json.dumps(req, sort_keys=True).encode()).hexdigest()[:20]
        where = self.store / h
        where.mkdir(parents=True, exist_ok=True)
        raw = where / "raw.mp4"
        (where / "first_frame.jpg").write_bytes(img)
        if not raw.is_file():
            rec = where / "request.json"
            old = json.loads(rec.read_text()) if rec.is_file() else {}
            if old.get("pending") and old.get("interaction"):
                # paid for already and Google gave its id: collect it, never send it again
                key = api_key()
                if not key:
                    raise RuntimeError("gemini_omni: no key to collect a pending clip with")
                doc = self._wait(key, {"id": old["interaction"]}, where)
                raw.write_bytes(self._bytes(key, find_video(doc)))
                rec.write_text(json.dumps(dict(old, pending=False, collected=time.strftime("%Y-%m-%d %H:%M:%S")), indent=1))
                self._settle_pending(h, secs)
            elif old.get("pending"):
                raise RuntimeError(f"{self.model}: an earlier request for this clip never finished; look at {where} "
                                   f"(reply.json) and remove its 'pending' mark to pay for it again")
            key = api_key()
            if not key:
                raise RuntimeError("gemini_omni: no key (keyring service 'gemini', user 'video-api', or GEMINI_API_KEY)")
            if self.cap <= 0:
                raise RuntimeError("gemini_omni: no spend cap set (cap_usd or IF_VIDEO_USD); refusing to pay for a clip")
            from pipeline.object_modelling.budget import Budget
            bud = Budget(self.ledger, self.cap)
            rid = bud.reserve(f"clip {h}", self.price(secs))
            rec.write_text(json.dumps(dict(req, pending=True, sent=time.strftime("%Y-%m-%d %H:%M:%S")), indent=1))
            body = dict(model=self.model,
                        input=[dict(type="image", data=base64.b64encode(img).decode(), mime_type="image/jpeg"), dict(type="text", text=text)],
                        response_format=dict(type="video", aspect_ratio="16:9", resolution=self.resolution, duration=f"{secs}s"))
            if BACKGROUND:
                body["background"] = True
            t0 = time.time()
            # if anything below fails, money may have been spent: the reservation stands in the ledger and the record stays pending
            doc = self._post(key, body)
            (where / "reply.json").write_text(json.dumps(strip_bytes(doc), indent=1))
            if doc.get("id") or doc.get("name"):          # kept at once, so a later failure can collect instead of paying again
                rec.write_text(json.dumps(dict(json.loads(rec.read_text()), interaction=doc.get("id") or doc.get("name")), indent=1))
            doc = self._wait(key, doc, where)
            raw.write_bytes(self._bytes(key, find_video(doc)))
            self._settle(bud, rid, h, secs)
            rec.write_text(json.dumps(dict(json.loads(rec.read_text()), pending=False,
                                           took_s=round(time.time() - t0, 1), usd=round(self.price(secs), 4)), indent=1))
        Path(temp_path).mkdir(parents=True, exist_ok=True)
        out = Path(temp_path) / f"omni_{h}.mp4"
        self._fit(raw, out, padded.size, box, (int(width), int(height)), frame_rate or FPS)
        self.last = dict(api_clip=h, store=str(where), usd=round(self.price(secs), 4), clip_seconds=secs, fps=frame_rate or FPS, size=[int(width), int(height)])
        return str(out)

    def _settle_pending(self, h: str, secs) -> None:
        """Settle the open reservation of a clip collected later (the ledger's last row for its id stands)."""
        if not self.ledger.is_file():
            return
        rows = [json.loads(x) for x in self.ledger.read_text().splitlines() if x.strip()]
        last = {r["id"]: r for r in rows}
        for rid, r in last.items():
            if r.get("what") == f"clip {h}" and r.get("state") == "reserved":
                from pipeline.object_modelling.budget import Budget
                self._settle(Budget(self.ledger, max(self.cap, 1e9)), rid, h, secs)

    def _settle(self, bud, rid: str, h: str, secs=None) -> None:
        row = {"id": rid, "what": f"clip {h}", "usd": self.price(secs), "state": "spent", "model": self.model,
               "seconds": int(secs or self.seconds), "resolution": self.resolution, "time": time.strftime("%H:%M:%S")}
        bud._locked(lambda f: f.write(json.dumps(row) + "\n"))

    @staticmethod
    def _fit(raw: Path, out: Path, sent_size, box, size, fps: float) -> None:
        """Crop the padding off (in the delivered clip's own pixels), scale to the asked size, re-time; audio kept."""
        try:
            import imageio_ffmpeg
            ff = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:  # noqa: BLE001
            ff = "ffmpeg"
        sw, sh = sent_size
        x, y, w, h = box
        vf = (f"crop=iw*{w}/{sw}:ih*{h}/{sh}:iw*{x}/{sw}:ih*{y}/{sh},scale={size[0]}:{size[1]}:flags=lanczos,fps={fps:g}")
        subprocess.run([ff, "-y", "-loglevel", "error", "-i", str(raw), "-vf", vf, "-c:v", "libx264", "-pix_fmt", "yuv420p",
                        "-crf", "16", "-c:a", "aac", str(out)], check=True)

    def close(self) -> None:
        pass
