"""Sound files: write FLAC (the cache) and Ogg Vorbis (the bundle), by the suffix."""
from __future__ import annotations

from pathlib import Path

import numpy as np

RATE = 48000


def write(path: Path, x: np.ndarray, quality: float = 4.0) -> Path:
    """x: float (samples,) or (samples, channels), -1..1."""
    import av
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    x = np.atleast_2d(np.asarray(x, np.float32).T)           # channels, samples
    layout = "mono" if x.shape[0] == 1 else "stereo"
    flac = path.suffix == ".flac"
    part = path.with_name(path.stem + ".part" + path.suffix)
    with av.open(str(part), "w") as c:
        st = c.add_stream("flac" if flac else "libvorbis", rate=RATE, layout=layout)
        if not flac:
            st.codec_context.options = {"q": str(quality)}
        fmt = "s16" if flac else "fltp"
        n = 4096
        for i in range(0, x.shape[1], n):
            b = np.ascontiguousarray(x[:, i:i + n])
            if flac:
                b = (np.clip(b, -1, 1) * 32767).round().astype(np.int16).T.reshape(1, -1)
            f = av.AudioFrame.from_ndarray(b, format=fmt, layout=layout)
            f.sample_rate, f.pts = RATE, i
            c.mux(st.encode(f))
        c.mux(st.encode(None))
    part.replace(path)
    return path
