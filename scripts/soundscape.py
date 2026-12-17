#!/usr/bin/env python3
"""The Soundscape stage (server/pipeline/soundscape) on a run already built, written elsewhere:

    scripts/soundscape.py plan output/<run> [--no-api] [--blocks FILE]        what would be made; no sound
    scripts/soundscape.py make output/<run> --out DIR [--no-api] [--model ltx2|none] [--seeds 3] [--blocks FILE]
    scripts/soundscape.py sheet DIR OUT.png                                   spectrograms of DIR's sounds

The run is only read. `make` needs the GPU for sounds not yet cached: run it under
`flock scratch/gpu.lock`. Inside the pipeline the same code runs as the stage "Soundscape".
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))
CACHE = ROOT / "cache" / "soundscape"


def sheet(src: Path, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from scipy import signal
    from pipeline.soundscape.generator import RATE, read_audio
    doc = json.loads((src / "soundscape.json").read_text())
    rows = [(s, f) for s in doc["sounds"] for f in s["files"][:1]]
    cols = 4; n = (len(rows) + cols - 1) // cols
    fig, ax = plt.subplots(n, cols, figsize=(16, 2.5 * n), squeeze=False)
    for a in ax.flat[len(rows):]:
        a.axis("off")
    for a, (s, f) in zip(ax.flat, rows):
        x = read_audio(src / "sounds" / f["file"]).mean(1)
        if s["kind"] == "loop":
            h = min(2 * RATE, len(x) // 2); x = np.concatenate([x[-h:], x[:h]])     # over the seam, at the middle
        fr, t, S = signal.spectrogram(x, RATE, nperseg=1024, noverlap=768 if len(x) > RATE // 4 else 960)
        a.pcolormesh(t, fr / 1000, 10 * np.log10(S + 1e-12), vmin=-110, vmax=-45, cmap="magma", shading="auto")
        a.set_ylim(0.05, 20); a.set_yscale("log"); a.set_yticks([0.1, 1, 10], ["0.1", "1", "10"])
        if s["kind"] == "loop":
            a.axvline(len(x) / 2 / RATE, color="cyan", lw=0.8, ls=":")
        a.set_title(f"{s['id']}  [{f['source']}]" + ("  (dotted: the seam)" if s["kind"] == "loop" else ""), fontsize=8); a.tick_params(labelsize=7)
    fig.supylabel("kHz"); fig.supxlabel("seconds"); fig.tight_layout(); fig.savefig(out, dpi=90)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("plan", "make"):
        p = sub.add_parser(name); p.add_argument("run", type=Path); p.add_argument("--no-api", action="store_true"); p.add_argument("--blocks", type=Path)
        if name == "make":
            p.add_argument("--out", type=Path, required=True); p.add_argument("--model", default="ltx2"); p.add_argument("--seeds", type=int, default=3)
    p = sub.add_parser("sheet"); p.add_argument("dir", type=Path); p.add_argument("png", type=Path)
    a = ap.parse_args()
    if a.cmd == "sheet":
        return sheet(a.dir, a.png)
    from pipeline.soundscape import build, plan
    if a.cmd == "plan":
        doc = plan.plan(a.run, CACHE, not a.no_api, blocks_file=a.blocks)
        for s in doc["sounds"]:
            print(f"{s['id']:34s} {s['role']:9s} {s['level_db']:4.0f} dB {s.get('driven_by', ''):9s} {s.get('evidence', ''):9s} {s.get('source', '')}  {s['prompt'][:110]}")
        print("ground", doc["ground"], "| by", doc["planned_by"], "| agent", doc["agent"], "| notes", doc["notes"])
        return
    from pipeline.soundscape.generator import make_generator
    gen = make_generator(a.model, CACHE)
    try:
        doc = build.make_run(a.run, a.out, CACHE, gen, not a.no_api, seeds=a.seeds, blocks_file=a.blocks, log=lambda m: print(m, flush=True))
        print(json.dumps(doc["summary"], indent=1))
    finally:
        if gen:
            gen.close()


if __name__ == "__main__":
    main()
