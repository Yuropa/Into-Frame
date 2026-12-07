#!/usr/bin/env python3
"""The improvement loop over one cached scene: review, build, judge, keep or roll back.

    scripts/scene-loop.py "Paris" [--iterations 2] [--deadline 07:15] [--from auto]
        [--site scratch/r6/final/site] [--port 8870] [--near-model-m 120] [--dry-run]
    scripts/scene-loop.py path/to/photo.jpg --work output/improve/photo --serve [--config C] [--no-lock]

The scene is a sample's name (server/samples/<name>.jpg) or the path of any photograph the
pipeline has built. `main.py run` ends with this loop (config.yaml `improve`, or --improve N):
it hands over the photograph's path with --serve, so the loop keeps its own copy of the web
viewer under --work, serves it on a free port and exports the scene there first.

One iteration:
  a. Scene Graph is replayed, so its review (pipeline/scene_graph/review.py) rewrites the
     to-do: what the photograph shows and the run never built, and what is built wrong.
  b. The ring judge (scripts/ring-judge.py) looks all round the scene in the web viewer; a
     second call turns its defects into to-do fixes where Graph Build has a mechanism
     (a population or treeline the picture does not have, a wrong size, a wrong distance).
     Defects with no mechanism are kept in the history for a person to read.
  c. The cheapest rerun stage that covers the pending actions is chosen: Graph Build for
     cards and overrides; Inventory Review when a single thing the object path can model
     stands nearer than --near-model-m or moves (a boat, a cart), so it becomes a 3D model
     and not a card. --from names a stage outright; a near thing that wants a model is then
     held back rather than stood up as a flat card beside the viewer.
  d. The run is rebuilt from that stage (main.py run --rerun) under the GPU lock, with a
     memory watchdog. The state before is kept as a transient snapshot.
  e. The scene is exported to the site and judged by both judges (ring, coverage).
  f. Kept only on evidence of gain, never on the absence of loss: the ring score (the mean
     of two judgments) rises by at least --ring-gain (0.2), or coverage rises by at least
     --coverage-gain (0.5) with the ring score not lower. And always rejected when the
     photograph's own view (the judge's 0 degree view) drops by more than --photo-drop
     (0.25), or when the photo-fidelity check fails (scripts/photo-fidelity.py: the scene
     drawn from the photograph's viewpoint against the photograph, before and after; a
     hero object whose outline match collapses, or a frame that reads worse, is a
     reject whatever the judges say -- that is the Eiffel Tower moved out of the picture).
     Otherwise the snapshot and the site bundle are put back and the iteration's actions
     are listed as rejected, so the next iteration does not try them again.
  g. scratch/loop/<slug>/history.json records it. The loop stops when nothing new is
     pending, the deadline leaves no room, or two iterations in a row were rejected.

  h. <work>/report.md says what each iteration did and lists the defects that no mechanism
     covers yet: those need new code, and are not dropped silently.

The loop changes nothing but the to-do: it is the scene graph that drives the build.
"""
import argparse
import datetime as dt
import hashlib
import importlib.util
import json
import os
import shlex
import shutil
import socket
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))
PY = sys.executable
MODEL = "claude-sonnet-5-5"
EST_MIN = {"Graph Build": 34, "Structure Placeholders": 80, "Inventory Review": 110}      # rebuild + export + both judges, measured
TMP_TAG = "looppre"
ENV = dict(os.environ, HF_HUB_OFFLINE="1")
CPU = dict(ENV, CUDA_VISIBLE_DEVICES="")


def say(msg: str, log: Path) -> None:
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(log, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def resolve(scene: str) -> tuple[str, Path]:
    """A sample's name or a photograph's path -> (scene name, photograph)."""
    p = Path(scene)
    if p.is_file():
        return p.stem, p.resolve()
    return scene, ROOT / "server" / "samples" / f"{scene}.jpg"


def run_dir(photo: Path) -> Path:
    return ROOT / "output" / str(uuid.UUID(bytes=hashlib.md5(photo.read_bytes()).digest()))


def serve(site: Path) -> tuple[subprocess.Popen, int]:
    """The web viewer (docs/viewer, without the published scenes) copied to `site` and served on a free port."""
    viewer = site / "viewer"
    (viewer / "scenes").mkdir(parents=True, exist_ok=True)
    for f in (ROOT / "docs" / "viewer").iterdir():
        if f.is_file():
            shutil.copy2(f, viewer / f.name)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    # viewer-serve.py holds a headless screenshot until the scene has drawn
    proc = subprocess.Popen([PY, str(ROOT / "scripts" / "viewer-serve.py"), str(site), str(port)],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(1.5)
    return proc, port


def write_report(work: Path, history: dict) -> None:
    """What each iteration did, and the defects no mechanism covers (they need new code)."""
    lines = [f"# Improvement loop: {history.get('scene')}", "", f"Run `{history.get('run')}`.", ""]
    open_defects = []
    for it in history.get("iterations", []):
        what = it.get("decision") or ("stopped: " + str(it.get("stopped")) if it.get("stopped") else "dry run")
        lines.append(f"- Iteration {it.get('iteration')}: {what}"
                     + (f", rebuilt from {it['stage']}" if it.get("stage") else "")
                     + (f"; ring {it.get('ring_before')} -> {it.get('ring_after')}, coverage {it.get('coverage_before')} -> {it.get('coverage_after')}"
                        if it.get("ring_after") is not None else (f"; ring {it.get('ring_before')}" if it.get("ring_before") is not None else ""))
                     + (f" ({it['gain']})" if it.get("gain") else "")
                     + ("; " + "; ".join(it["why_not"]) if it.get("why_not") else ""))
        if it.get("unactionable") is not None:
            open_defects = it["unactionable"]
    lines += ["", "## Defects with no mechanism yet (latest review)", ""] + ([f"- {d}" for d in open_defects] or ["- none listed"])
    (work / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def sh(cmd, env=ENV, out: Path = None, timeout=None) -> int:
    with open(out, "a") if out else open(os.devnull, "w") as f:
        return subprocess.run(cmd, cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT, timeout=timeout).returncode


def load(path: Path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return default


def counts_3d(site: Path, slug: str) -> dict:
    """Objects in the exported bundle outside terrain, water, backdrops and built pieces."""
    inst = load(site / "viewer" / "scenes" / slug / "instances.json", {}) or {}
    c = {"models_3d": 0, "placed_3d": 0, "models_flat": 0, "placed_flat": 0, "movers": len(inst.get("movers") or [])}
    for k, m in (inst.get("static") or {}).items():
        if k.startswith(("terrain", "water", "urban_", "structure_")) or "backdrop" in k or "treeline" in k:
            continue
        flat = bool(m.get("billboard")) or k.startswith(("graph_card_", "image:", "landmark_card"))
        n = len(m.get("matrices") or [])
        c["models_flat" if flat else "models_3d"] += 1
        c["placed_flat" if flat else "placed_3d"] += n
    return c


def watchdog(stop: threading.Event, log: Path, limit_gb: float = 100.0) -> None:
    """Stop a pipeline run whose process group passes limit_gb of resident memory."""
    while not stop.wait(30):
        ps = subprocess.run(["ps", "-eo", "pid,pgid,rss,args"], capture_output=True, text=True).stdout.splitlines()[1:]
        rows = [(int(a), int(b), int(c), d) for a, b, c, d in (l.split(None, 3) for l in ps if len(l.split(None, 3)) == 4)]
        for pid, pgid, _, args in rows:
            if "main.py --log-mode plain run" in args:
                tot = sum(r[2] for r in rows if r[1] == pgid) / 1048576.0
                if tot > limit_gb:
                    say(f"WATCHDOG: pipeline pid {pid} at {tot:.0f} GB; stopping it", log)
                    os.kill(pid, 15)


def picture_fixes(ring: dict, graph: dict, listing: str) -> tuple[list, list]:
    """Ring-judge defects -> to-do fixes Graph Build can apply, and the ones it cannot."""
    import anthropic
    from pipeline.scene_plan.client import resolve_anthropic_key
    defects = []
    for r in ring.get("runs", []):
        for v in r.get("views", []):
            defects += [f"view {v.get('view')}: {d}" for d in v.get("defects", [])]
        defects += [f"top fix: {d}" for d in r.get("top_fixes", [])]
    schema = {"type": "object", "required": ["fixes", "unactionable"], "properties": {
        "fixes": {"type": "array", "items": {"type": "object", "required": ["node", "issue", "detail"], "properties": {
            "node": {"type": "string"}, "issue": {"type": "string", "enum": ["spurious", "wrong_size", "wrong_position"]},
            "detail": {"type": "string"}, "height_m": {"type": "number"}, "distance_m": {"type": "number"}}}},
        "unactionable": {"type": "array", "items": {"type": "string"}}}}
    text = ("A reviewer looked all round a 3D scene rebuilt from one photograph and listed defects. Below are the defects and "
            "the scene graph's nodes. The builder can do exactly three things to an existing node: remove it when the "
            "picture has none of it (issue `spurious`: only a population node `pop_*` or the node `treeline`), give it a "
            "new height in metres (`wrong_size`, with height_m), or a new distance from the camera in metres "
            "(`wrong_position`, with distance_m). For each defect that one of these would fix, give the node id exactly as "
            "listed, the issue and the number; give a number only when the defect or the node's own values justify it. "
            "Put every other defect, in a few words each and merged where they repeat, in `unactionable` (textures, water "
            "shading, missing geometry, seams, lighting). Do not invent node ids. Call the tool.\n\nDEFECTS\n"
            + "\n".join(dict.fromkeys(defects)) + "\n\nSCENE GRAPH\n" + listing)
    client = anthropic.Anthropic(api_key=resolve_anthropic_key(), timeout=300, max_retries=2)
    ids = {n["id"] for n in graph.get("nodes", [])}
    for _ in range(3):
        msg = client.messages.create(model=MODEL, max_tokens=3000, tool_choice={"type": "auto"},
                                     tools=[{"name": "actions", "description": "Record the actions.", "input_schema": schema}],
                                     messages=[{"role": "user", "content": text}])
        got = next((b.input for b in msg.content if b.type == "tool_use"), None)
        if isinstance(got, dict) and "fixes" in got:
            fixes = []
            for f in got.get("fixes") or []:
                if f.get("node") not in ids:
                    continue
                if f["issue"] == "spurious" and not (f["node"].startswith("pop_") or f["node"] == "treeline"):
                    continue
                sug = {k: f[k] for k in ("height_m", "distance_m") if f.get(k)}
                if f["issue"] != "spurious" and not sug:
                    continue
                fixes.append({"node": f["node"], "issue": f["issue"], "detail": "picture review: " + str(f.get("detail"))[:200],
                              "suggested": sug, "source": "ring judge"})
            return fixes, list(got.get("unactionable") or [])
    return [], ["the picture review returned nothing in three tries"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scene", help="a sample's name, or the path of a photograph the pipeline has built")
    ap.add_argument("--iterations", type=int, default=2)
    ap.add_argument("--deadline", default=None, help="HH:MM today: no iteration starts that cannot finish by then")
    ap.add_argument("--max-minutes", type=float, default=None, help="no iteration starts that cannot finish within this long from now")
    ap.add_argument("--work", type=Path, default=None, help="where the loop keeps its history, judgments and report (default scratch/loop/<slug>)")
    ap.add_argument("--serve", action="store_true", help="keep and serve the loop's own viewer site (under --work unless --site is given)")
    ap.add_argument("--config", type=Path, default=None, help="pipeline configuration for the rebuilds (default server/config.yaml)")
    ap.add_argument("--no-lock", action="store_true", help="the caller already holds the GPU: do not take scratch/gpu.lock")
    ap.add_argument("--from", dest="stage", default="auto", help="auto, or a stage name to rerun from")
    ap.add_argument("--site", type=Path, default=None, help="a served viewer site (default scratch/r6/final/site on --port; <work>/site with --serve)")
    ap.add_argument("--port", type=int, default=8870)
    ap.add_argument("--near-model-m", type=float, default=120.0)
    ap.add_argument("--ring-gain", type=float, default=0.2, help="accept when the ring score rises by at least this")
    ap.add_argument("--coverage-gain", type=float, default=0.5, help="... or coverage by this, with the ring score not lower")
    ap.add_argument("--photo-drop", type=float, default=0.25, help="always reject when the judge's photo view drops by more")
    ap.add_argument("--dry-run", action="store_true", help="stop after choosing the stage")
    a = ap.parse_args()

    scene, photo = resolve(a.scene)
    if not photo.is_file():
        sys.exit(f"no photograph at {photo}")
    slug = scene.lower().replace(" ", "-")
    run = run_dir(photo)
    if not run.is_dir():
        sys.exit(f"no run for {photo.name} at {run}: build it first (main.py run)")
    work = (a.work or ROOT / "scratch" / "loop" / slug).resolve()
    work.mkdir(parents=True, exist_ok=True)
    if a.site is None:
        a.site = work / "site" if a.serve else ROOT / "scratch" / "r6" / "final" / "site"
    a.site = a.site.resolve()
    lock = [] if a.no_lock else ["flock", "scratch/gpu.lock"]
    server = None
    if a.serve:
        import atexit
        import signal
        server, a.port = serve(a.site)
        atexit.register(server.terminate)          # also when the loop is stopped from outside
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    log, hist_path = work / "loop.log", work / "history.json"
    extra_path, reject_path = work / "picture_todo.json", work / "rejected.json"
    history = load(hist_path, {"scene": scene, "run": run.name, "iterations": []})
    rejected = load(reject_path, []) or []
    deadline = None
    if a.deadline:
        h, m = (int(x) for x in a.deadline.split(":"))
        deadline = dt.datetime.now().replace(hour=h, minute=m, second=0, microsecond=0)
    if a.max_minutes is not None:
        by = dt.datetime.now() + dt.timedelta(minutes=a.max_minutes)
        deadline = min(deadline, by) if deadline else by
    spec = importlib.util.spec_from_file_location("sgj", ROOT / "scripts" / "scene-graph-judge.py")
    sgj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sgj)
    from pipeline.scene_graph.graph_build import merged_ledger, model_candidate
    site_scene = a.site / "viewer" / "scenes" / slug
    snap_dir = ROOT / "output" / "snapshots" / scene / TMP_TAG
    snap_arg = shlex.quote(str(photo))
    if not (site_scene / "manifest.json").is_file():
        # a first build has not been exported to a viewer yet
        if sh(lock + [PY, "scripts/export-web-scene.py", str(run), "--out", str(site_scene), "--slug", slug, "--name", scene,
                      "--round", "build"], ENV, work / "export_first.log") != 0:
            say(f"[{slug}] the scene could not be exported to the viewer (export_first.log); stopping", log)
            if server:
                server.terminate()
            return 1
    env_build = dict(ENV, FRAME_GRAPH_TODO_EXTRA=str(extra_path), FRAME_GRAPH_REJECT=str(reject_path), RENDER_GRASS_MAX="60000")
    os.environ["FRAME_GRAPH_TODO_EXTRA"], os.environ["FRAME_GRAPH_REJECT"] = str(extra_path), str(reject_path)

    def coverage(label: str):
        sh([PY, "scripts/scene-graph-judge.py", str(run), "--slug", slug, "--label", label], CPU, work / f"cov_{label}.log")
        return (load(ROOT / "scratch" / "sg" / slug / f"judge_{label}.json", {}) or {}).get("overall")

    def ring(i: int):
        d = work / f"ring_{i}"
        if not (d / "judge.json").is_file():
            # A telephoto photograph gives a telescope view all round: judge at a normal field of view.
            fov = (load(site_scene / "manifest.json", {}) or {}).get("camera", {}).get("fovYDeg") or 60
            q = ["--query", "fov=55"] if float(fov) < 30 else []
            sh([PY, "scripts/ring-judge.py", str(run), slug, str(d), "--port", str(a.port)] + q, CPU, work / f"ring_{i}.log")
        return load(d / "judge.json")

    def fidelity(i: int, against: int = None):
        """The scene from the photograph's viewpoint against the photograph (scripts/photo-fidelity.py)."""
        d = work / f"fid_{i}"
        if not (d / "fidelity.json").is_file():
            cmd = [PY, "scripts/photo-fidelity.py", str(run), slug, str(d), "--port", str(a.port)]
            if against is not None and (work / f"fid_{against}" / "fidelity.json").is_file():
                cmd += ["--against", str(work / f"fid_{against}" / "fidelity.json")]
            sh(cmd, CPU, work / f"fid_{i}.log")
        return load(d / "fidelity.json")

    def photo_view(r: dict):
        v = (r or {}).get("per_view_lifelike") or {}
        return v.get("0")

    def refresh_graph() -> int:
        return sh([PY, "scripts/replay-stage.py", str(run), "Scene Graph", "--out", str(run / "Scene Graph")], CPU, work / "graph.log")

    n0 = len(history["iterations"])
    rejects_in_a_row = 0
    for i in range(n0, n0 + a.iterations):
        it = {"iteration": i, "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
        say(f"[{slug}] iteration {i}", log)
        # a. the graph's own review
        if refresh_graph() != 0:
            say(f"[{slug}] Scene Graph replay failed (graph.log); stopping", log)
            it["stopped"] = "Scene Graph replay failed"
            history["iterations"].append(it)
            break
        graph = load(run / "Scene Graph" / "scene_graph.json", {}) or {}
        # b. the picture review
        r0 = ring(i)
        if not r0:
            say(f"[{slug}] no ring judgment for the standing build (ring_{i}.log); stopping", log)
            it["stopped"] = "ring judge failed"
            history["iterations"].append(it)
            break
        fixes, unactionable = picture_fixes(r0, graph, sgj.listing(graph))
        extra_path.write_text(json.dumps({"build": [], "fix": fixes}, indent=1))
        reject_path.write_text(json.dumps(rejected, indent=1))
        c0 = coverage(f"loop{i}pre")
        f0 = fidelity(i)
        it.update({"photo_view_before": photo_view(r0), "fidelity_before": f0})
        it.update({"ring_before": r0["overall"], "coverage_before": c0, "picture_fixes": fixes, "unactionable": unactionable,
                   "counts_before": counts_3d(a.site, slug)})
        say(f"[{slug}] standing: ring {r0['overall']:.2f}, coverage {c0}; picture review: {len(fixes)} fix(es), "
            f"{len(unactionable)} defect(s) with no mechanism", log)
        # c. what is pending, and the cheapest stage that covers it
        led_file = load(run / "graph_build.json", {}) or {}
        seen = {str(x.get("key")) for x in (led_file.get("applied") or []) + (led_file.get("skipped") or [])}
        modelled = {str(x.get("key")) for x in (led_file.get("skipped") or []) if "placed detection now covers" in str(x.get("why"))}
        items = merged_ledger(run).get("items", [])
        new = [x for x in items if str(x.get("key")) not in seen]
        to_model = []
        for x in items:
            e = x.get("entry") or {}
            if x.get("kind") != "build" or str(x.get("key")) in modelled:
                continue
            cat, _ = model_candidate(e)
            p = e.get("position") or [0, 0, 1e9]
            dist = float((p[0] ** 2 + p[2] ** 2) ** 0.5)
            moving = str(e.get("body")) in ("floating", "dynamic") or str(e.get("moves")) in ("floats", "rigid", "rolls")
            # ... or the review asked for it as a model outright (a building that is the picture's subject)
            if cat and (dist <= a.near_model_m or moving or e.get("model")):
                to_model.append({"key": x["key"], "category": cat, "distance_m": round(dist, 1), "moves": moving})
        tried_model = {k for h in history["iterations"] for k in h.get("to_model_keys", []) if h.get("stage") == "Inventory Review"}
        to_model = [m for m in to_model if m["key"] not in tried_model]
        stage = a.stage
        # A stand-in the review wants as a real model (a row of buildings): the stage that
        # built the stand-in builds the models, and Graph Build is downstream of it.
        # Only a row (the review boxed its buildings): one thing's model comes from the object
        # path, which has run for it already, and a rebuild from here would change nothing.
        remodel = [x["key"] for x in new if x.get("kind") == "fix" and str((x.get("entry") or {}).get("issue")) == "needs_model"
                   and len((x.get("entry") or {}).get("parts") or []) >= 2]
        if stage == "auto":
            stage = "Inventory Review" if to_model else ("Structure Placeholders" if remodel else ("Graph Build" if new else None))
        it["remodel"] = remodel
        it.update({"pending_new": [x["key"] for x in new], "to_model": to_model, "to_model_keys": [m["key"] for m in to_model]})
        if stage is None:
            say(f"[{slug}] nothing new is pending; stopping", log)
            it["stopped"] = "nothing actionable"
            history["iterations"].append(it)
            break
        left = (deadline - dt.datetime.now()).total_seconds() / 60.0 if deadline else 1e9
        if EST_MIN.get(stage, 110) > left and stage == "Inventory Review" and new and EST_MIN["Graph Build"] <= left:
            say(f"[{slug}] {len(to_model)} thing(s) want a 3D model but {left:.0f} min is left; Graph Build only", log)
            it["downgraded"] = "Inventory Review did not fit before the deadline"
            stage = "Graph Build"
        if EST_MIN.get(stage, 110) > left:
            say(f"[{slug}] {stage} needs about {EST_MIN.get(stage, 110)} min and {left:.0f} are left; stopping", log)
            it["stopped"] = "deadline"
            history["iterations"].append(it)
            break
        it["stage"] = stage
        # A thing that wants a 3D model and cannot get one this time is not stood up as a
        # flat card right beside the viewer: held back until an iteration reaches the object path.
        hold = [m["key"] for m in to_model if stage == "Graph Build" and m["distance_m"] <= a.near_model_m / 4.0]
        it["held_for_3d"] = hold
        reject_path.write_text(json.dumps(sorted(set(rejected) | set(hold)), indent=1))
        say(f"[{slug}] rerun from {stage}: {len(new)} new to-do item(s), {len(to_model)} to model in 3D", log)
        if a.dry_run:
            history["iterations"].append(it)
            break
        # d. keep the state, rebuild
        if sh(["bash", "-c", f"source ~/miniconda3/etc/profile.d/conda.sh; conda activate frame; python scripts/scene-snapshot.py save {snap_arg} --tag {TMP_TAG} --force --note 'scene-loop: state before iteration {i}'"],
              CPU, work / "snapshot.log") != 0:
            say(f"[{slug}] could not keep the state before (snapshot.log); stopping", log)
            it["stopped"] = "snapshot failed"
            history["iterations"].append(it)
            break
        site_pre = work / "site_pre"
        shutil.rmtree(site_pre, ignore_errors=True)
        shutil.copytree(site_scene, site_pre)
        stop = threading.Event()
        threading.Thread(target=watchdog, args=(stop, log), daemon=True).start()
        label = f"loop{i}"
        # The rebuild is a plain pipeline run from that stage; --improve 0 so it does not start a loop of its own.
        build = ("source ~/miniconda3/etc/profile.d/conda.sh; conda activate frame; cd server; exec python main.py --log-mode plain run "
                 f"{shlex.quote(str(photo))} --output {shlex.quote(str(ROOT / 'output'))} --rerun {shlex.quote(stage)} --improve 0 --no-debug-archive"
                 + (f" --config {shlex.quote(str(a.config.resolve()))}" if a.config else ""))
        ok = sh(lock + ["bash", "-c", build], env_build, work / f"run_{i}.out") == 0
        stop.set()
        new_ring = new_cov = None
        if ok:
            # e. export and judge
            ok = sh(lock + [PY, "scripts/export-web-scene.py", str(run), "--out", str(site_scene),
                     "--slug", slug, "--name", scene, "--round", label], ENV, work / f"export_{i}.log") == 0
        if ok:
            r1 = ring(i + 1)
            new_ring = r1["overall"] if r1 else None
            new_cov = coverage(label)
            ok = new_ring is not None
        it.update({"ring_after": new_ring, "coverage_after": new_cov, "counts_after": counts_3d(a.site, slug)})
        # f. keep or roll back: gain is needed, and the photograph's own view is never traded away
        why_not = []
        gain = None
        if ok:
            f1 = fidelity(i + 1, against=i)
            pv0, pv1 = photo_view(r0), photo_view(r1)
            it.update({"photo_view_after": pv1, "fidelity_after": f1})
            ring_gain = new_ring - r0["overall"]
            cov_gain = (new_cov - c0) if (c0 is not None and new_cov is not None) else None
            if ring_gain >= a.ring_gain:
                gain = f"ring +{ring_gain:.2f}"
            elif cov_gain is not None and cov_gain >= a.coverage_gain and ring_gain >= 0.0:
                gain = f"coverage +{cov_gain:.2f} with ring {ring_gain:+.2f}"
            else:
                why_not.append(f"no gain: ring {ring_gain:+.2f} (needs +{a.ring_gain:g}), coverage "
                               + (f"{cov_gain:+.2f}" if cov_gain is not None else "unknown") + f" (needs +{a.coverage_gain:g} with ring not lower)")
            if pv0 is not None and pv1 is not None and pv1 < pv0 - a.photo_drop:
                why_not.append(f"the photograph's own view fell {pv0:g} -> {pv1:g} on the judge")
            cmp_ = (f1 or {}).get("against")
            if f1 is None or (f0 is not None and cmp_ is None):
                why_not.append("no photo-fidelity measurement of the new build")
            elif cmp_ is not None and not cmp_.get("ok"):
                why_not += list(cmp_.get("reasons") or ["photo fidelity fell"])
        it.update({"gain": gain, "why_not": why_not})
        keep = bool(ok and not why_not)
        if keep:
            rejects_in_a_row = 0
            it["decision"] = "accepted"
            say(f"[{slug}] accepted ({gain}): ring {r0['overall']:.2f} -> {new_ring:.2f}, coverage {c0} -> {new_cov}", log)
        else:
            rejects_in_a_row += 1
            it["decision"] = "rejected" if ok else "failed"
            say(f"[{slug}] {it['decision']}: ring {r0['overall']:.2f} -> {new_ring}, coverage {c0} -> {new_cov}; "
                + ("; ".join(why_not) or "the rebuild or its judging failed") + "; putting the state back", log)
            # The snapshot tool refuses while any pipeline or render is alive: wait for it, up to ten minutes.
            for _ in range(60):
                rc = sh(["bash", "-c", f"source ~/miniconda3/etc/profile.d/conda.sh; conda activate frame; python scripts/scene-snapshot.py restore {snap_arg} --tag {TMP_TAG}"],
                        CPU, work / "snapshot.log")
                if rc == 0:
                    break
                time.sleep(10)
            it["restored"] = rc == 0
            if rc != 0:
                say(f"[{slug}] RESTORE FAILED (snapshot.log): the run folder holds the rejected build; snapshot {TMP_TAG} kept", log)
            shutil.rmtree(site_scene, ignore_errors=True)
            shutil.copytree(site_pre, site_scene)
            rejected = sorted(set(rejected) | {x["key"] for x in new} | {m["key"] for m in to_model})
            reject_path.write_text(json.dumps(rejected, indent=1))
            nxt = work / f"ring_{i + 1}"
            if nxt.is_dir():
                nxt.rename(work / f"ring_{i + 1}_rejected_{int(time.time())}")
            if (work / f"ring_{i}").is_dir():
                shutil.copytree(work / f"ring_{i}", nxt)        # the standing build's judgment carries over
            fn = work / f"fid_{i + 1}"
            if fn.is_dir():
                fn.rename(work / f"fid_{i + 1}_rejected_{int(time.time())}")
            if (work / f"fid_{i}").is_dir():
                shutil.copytree(work / f"fid_{i}", fn)
        if keep or it.get("restored"):
            if snap_dir.is_dir() and snap_dir.name == TMP_TAG and snap_dir.parent.parent == ROOT / "output" / "snapshots":
                shutil.rmtree(snap_dir)
        shutil.rmtree(site_pre, ignore_errors=True)
        reject_path.write_text(json.dumps(rejected, indent=1))
        refresh_graph()          # the graph and its to-do describe the state that stands
        it["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        history["iterations"].append(it)
        hist_path.write_text(json.dumps(history, indent=1))
        write_report(work, history)
        if rejects_in_a_row >= 2:
            say(f"[{slug}] two iterations in a row rejected; stopping", log)
            break
    hist_path.write_text(json.dumps(history, indent=1))
    write_report(work, history)
    if server:
        server.terminate()
    return 0


if __name__ == "__main__":
    sys.exit(main())
