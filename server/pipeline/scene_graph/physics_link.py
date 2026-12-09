"""The physics blocks (physics/blocks.py) on the scene graph's nodes.

The Physics Blocks stage runs after Scene Graph, so this fills on a second pass or a
replay, like dynamics_link. Each node whose model has a block gets `physics.*` slots:
kind, mass, friction, restitution, wind area and drag, and for a skeleton its archetype,
first frequency, damping and furthest lean, each with the block's own source as evidence
(prior, llm, scaling, physics, probe:<id>) and its confidence.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Callable, Optional

SOURCE = "Physics Blocks"
SLOTS = (("mass_kg", ("mass_kg",), "kg"), ("friction_static", ("friction", "static"), ""), ("friction_dynamic", ("friction", "dynamic"), ""),
         ("restitution", ("restitution",), ""), ("wind_area_m2", ("wind", "area_m2"), "m2"), ("drag_coefficient", ("wind", "cd"), ""),
         ("terminal_ms", ("wind", "terminal_ms"), "m/s"), ("collider", ("collider",), ""),
         ("draft_m", ("buoyancy", "draft_m"), "m"), ("heave_hz", ("buoyancy", "heave_hz"), "Hz"),
         ("skeleton.freq_hz", ("skeleton", "freq_hz"), "Hz"), ("skeleton.damping_ratio", ("skeleton", "damping_ratio"), ""),
         ("skeleton.max_deflection_deg", ("skeleton", "max_deflection_deg"), "deg"))
# the graph's evidence words for a block's source
EVIDENCE = {"prior": "default", "scaling": "physics-scaling", "physics": "physics-scaling", "llm": "agent-prior", "geometry": "measured"}


def find(run_dir: Path) -> Optional[Path]:
    run_dir = Path(run_dir)
    cands = [p for p in [run_dir / "Physics Blocks" / "physics_objects.json"] + sorted(run_dir.glob("*/physics_objects.json")) if p.is_file()]
    return max(cands, key=lambda p: p.stat().st_mtime) if cands else None


def _strip(key: str) -> str:
    return re.sub(r"(_v\d+|_hue\d+|_card)$", "", key)


def apply(g, run_dir: Path, log: Optional[Callable[[str], None]] = None) -> dict:
    stats: dict[str, Any] = dict(file=None, linked=0, by_kind={}, probed=0)
    f = find(run_dir)
    if f is None:
        return stats
    try:
        objs = json.loads(f.read_text()).get("objects") or {}
    except Exception:  # noqa: BLE001
        return stats
    stats["file"] = f"{f.parent.name}/{f.name}"
    for n in list(g.nodes.values()):
        mesh = (n.geometry or {}).get("mesh") if isinstance(n.geometry, dict) else None
        if not mesh or "_part_" in n.id:
            continue
        b = objs.get(str(mesh)) or objs.get(_strip(str(mesh)))
        if b is None:
            continue
        n.set("physics.kind", b["kind"], EVIDENCE.get("llm") if b.get("what_it_is") else "default", "", 0.5, SOURCE)
        if (b.get("skeleton") or {}).get("archetype"):
            n.set("physics.skeleton.archetype", b["skeleton"]["archetype"], "agent-prior" if b.get("what_it_is") else "default", "", 0.5, SOURCE)
        for slot, path, unit in SLOTS:
            v = b
            for p in path:
                v = v.get(p) if isinstance(v, dict) else None
            if not isinstance(v, dict) or v.get("v") is None:
                continue
            src = str(v.get("src") or "prior")
            ev = "video-shape" if src.startswith("probe:") else EVIDENCE.get(src, "default")
            n.set(f"physics.{slot}", v["v"], ev, unit, float(v.get("conf", 0.5)), SOURCE)
        if b.get("probes"):
            stats["probed"] += 1
            n.notes.append(f"[{SOURCE}] read by probe(s): {', '.join(b['probes'][:4])}")
        stats["linked"] += 1
        stats["by_kind"][b["kind"]] = stats["by_kind"].get(b["kind"], 0) + 1
    return stats
