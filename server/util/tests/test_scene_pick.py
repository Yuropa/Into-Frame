"""Plain-script test: the scene drawn is the last stage's in pipeline order, not the newest file."""
import json
import os
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from util.scene_pick import last_scene_path, stage_order  # noqa: E402


def write(run: Path, stage: str, t: float) -> Path:
    p = run / stage / "scene.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"objects": [], "stage": stage}))
    os.utime(p, (t, t))
    return p


def main() -> int:
    with tempfile.TemporaryDirectory() as d:
        run, cfg = Path(d) / "run", Path(d) / "config.yaml"
        cfg.write_text("stages:\n  - name: Scene Generation\n  - name: Exposure Fit\n  - name: Scene Continuity\n  - name: Scene Review\n")
        now = time.time()
        # nothing written yet: Scene Generation's path
        run.mkdir()
        assert last_scene_path(run, cfg).parent.name == "Scene Generation"
        write(run, "Scene Generation", now - 400)
        write(run, "Scene Continuity", now - 300)
        write(run, "Scene Review", now - 200)
        # an earlier stage replayed later must not hide Scene Review's edits
        write(run, "Exposure Fit", now)
        assert last_scene_path(run, cfg).parent.name == "Scene Review", last_scene_path(run, cfg)
        # a stage the config does not list but the run recorded goes after the config's, in the run's order
        (run / "_stage_order.json").write_text(json.dumps(["Scene Generation", "Extra A", "Extra B"]))
        write(run, "Extra B", now - 900)
        write(run, "Extra A", now - 100)
        assert stage_order(run, cfg)[-2:] == ["Extra A", "Extra B"]
        assert last_scene_path(run, cfg).parent.name == "Extra B"
        # a stage in neither list comes after both, newest last
        write(run, "Unlisted", now - 1000)
        assert last_scene_path(run, cfg).parent.name == "Unlisted"
        # the real config: Scene Review comes after Exposure Fit and Scene Edits
        order = stage_order(run)
        for a, b in (("Exposure Fit", "Scene Review"), ("Scene Edits", "Scene Continuity"), ("Scene Generation", "Exposure Fit")):
            assert order.index(a) < order.index(b), (a, b)
    print("test_scene_pick: ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
