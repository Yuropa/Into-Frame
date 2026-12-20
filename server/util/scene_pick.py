"""Which scene.json a cached run is drawn from.

Several stages write a scene.json (Scene Generation, Structure Placeholders, Exposure Fit,
Scene Edits, Object Modelling, Scene Continuity, Scene Review, ...), each carrying the edits of
the stages before it. The one to draw is the one written by the stage that comes LAST in the
pipeline's order, not the newest file on disk: replaying an earlier stage rewrites its file and
would otherwise hide every later stage's edits.

Order: the stage list in the config (server/config.yaml by default), then any stage the run
records in _stage_order.json that the config does not list (in that order), then the rest by
modification time.
"""
from __future__ import annotations

import json
from pathlib import Path

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "config.yaml"
STAGE_ORDER_FILE = "_stage_order.json"


def stage_order(run_dir: Path, config_path: Path | None = None) -> list[str]:
    """Stage names in pipeline order: the config's, then the run's own record for any others."""
    names: list[str] = []
    cfg = Path(config_path) if config_path else DEFAULT_CONFIG
    if cfg.exists():
        import yaml
        data = yaml.safe_load(cfg.read_text()) or {}
        stages = data.get("stages", []) if isinstance(data, dict) else data
        names = [e["name"] for e in stages if isinstance(e, dict) and "name" in e]
    rec = Path(run_dir) / STAGE_ORDER_FILE
    if rec.exists():
        try:
            names += [n for n in json.loads(rec.read_text()) if n not in names]
        except (ValueError, TypeError):
            pass
    return names


def last_scene_path(run_dir: Path, config_path: Path | None = None) -> Path:
    """The scene.json of the last stage, in pipeline order, that wrote one."""
    run_dir = Path(run_dir)
    cands = list(run_dir.glob("*/scene.json"))
    if not cands:
        return run_dir / "Scene Generation" / "scene.json"
    order = {n: i for i, n in enumerate(stage_order(run_dir, config_path))}
    unknown = len(order)
    # known stages by their place; unknown ones after them, newest last
    return max(cands, key=lambda p: (p.parent.name not in order, order.get(p.parent.name, unknown), p.stat().st_mtime))
