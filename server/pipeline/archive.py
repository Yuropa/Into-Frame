import io
import json
import subprocess
import tarfile
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

from PIL import Image as PILImage
from pipeline.pipeline_context import PipelineContext
from pipeline.pipeline_input import PipelineInputItem

EXTENSION = ".frame"
DEBUG_EXTENSION = ".debug.frame"


@contextmanager
def _xz_tar(archive_path: Path, preset: int):
    """Open a tar for xz-compressed writing, using parallel xz CLI when available."""
    try:
        out = open(archive_path, "wb")
        proc = subprocess.Popen(
            ["xz", f"-{preset}", "-T", "0"],
            stdin=subprocess.PIPE,
            stdout=out,
        )
        try:
            with tarfile.open(fileobj=proc.stdin, mode="w|") as tar:
                yield tar
        finally:
            proc.stdin.close()
            proc.wait()
            out.close()
    except FileNotFoundError:
        with tarfile.open(archive_path, "w:xz", preset=preset) as tar:
            yield tar


def _add_dir(tar: tarfile.TarFile, src_dir: Path, arcname: str, filter_fn) -> None:
    """Walk src_dir into tar, stripping PNG internal compression so xz compresses pixels directly."""
    tar.addfile(filter_fn(tar.gettarinfo(str(src_dir), arcname=arcname)))
    for path in sorted(src_dir.rglob("*")):
        # Links and sockets are not build files (Blender's HOME under a work dir leaves a link
        # into /tmp that is gone by the time the archive is written).
        if path.is_symlink() or not (path.is_dir() or path.is_file()):
            continue
        name = f"{arcname}/{path.relative_to(src_dir)}"
        tarinfo = filter_fn(tar.gettarinfo(str(path), arcname=name))
        if tarinfo is None:
            continue
        if path.is_dir():
            tar.addfile(tarinfo)
        elif path.suffix.lower() == ".png":
            # Store pixels uncompressed so xz can exploit cross-image redundancy.
            buf = io.BytesIO()
            PILImage.open(path).save(buf, format="PNG", compress_level=0)
            data = buf.getvalue()
            tarinfo.size = len(data)
            tar.addfile(tarinfo, io.BytesIO(data))
        else:
            with open(path, "rb") as f:
                tar.addfile(tarinfo, f)


def create_frame_archive(
    context_dir: Path,
    input_path: Path,
    output_dir: Path,
    stage_order: list[str],
) -> Path:
    """Package a saved pipeline context directory into a .frame archive."""
    stem = Path(input_path).stem
    archive_path = output_dir / f"{stem}{EXTENSION}"

    manifest = {
        "input_name": Path(input_path).name,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "stages": stage_order,
    }
    manifest_bytes = json.dumps(manifest, indent=2).encode()

    def _exclude_build(tarinfo: tarfile.TarInfo) -> tarfile.TarInfo | None:
        # Strip per-stage build/ directories — intermediate files, not needed for playback.
        parts = Path(tarinfo.name).parts
        if "build" in parts:
            return None
        return tarinfo

    with _xz_tar(archive_path, preset=9) as tar:
        info = tarfile.TarInfo(name="manifest.json")
        info.size = len(manifest_bytes)
        tar.addfile(info, io.BytesIO(manifest_bytes))
        _add_dir(tar, context_dir, arcname="context", filter_fn=_exclude_build)

    return archive_path


def create_debug_frame_archive(
    contexts: Sequence[tuple[PipelineInputItem, Path]],
    input_path: Path,
    output_dir: Path,
    stage_order: list[str],
    log_paths: Sequence[Path] = (),
) -> Path:
    """Package every processed sample's context directory (including build/ debug files)
    into a single .debug.frame archive, nested as context/<sample-uuid>/... per sample.

    `log_paths` are the run's own pipeline-*.log files, stored under logs/. They live
    outside the context directory (PipelineRunner._configure_logging writes them to the
    pipeline temp dir), so without this a debug archive carries every artifact a stage
    wrote as a FILE and none of what it wrote as a LOG LINE -- which is where the
    per-object decisions live: which objects failed the terrain snap, which were
    rejected for overlap, which components were folded back into the base terrain,
    the front/behind grass funnel, and the per-crop typing outcomes."""
    stem = Path(input_path).stem
    archive_path = output_dir / f"{stem}{DEBUG_EXTENSION}"

    manifest = {
        "input_name": Path(input_path).name,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "stages": stage_order,
        "debug": True,
        "samples": [
            {"uuid": item.uuid_string(), "source_path": str(item.source_path)}
            for item, _ in contexts
        ],
    }
    manifest_bytes = json.dumps(manifest, indent=2).encode()

    with _xz_tar(archive_path, preset=9) as tar:
        info = tarfile.TarInfo(name="manifest.json")
        info.size = len(manifest_bytes)
        tar.addfile(info, io.BytesIO(manifest_bytes))
        for item, context_dir in contexts:
            _add_dir(tar, context_dir, arcname=f"context/{item.uuid_string()}", filter_fn=lambda t: t)
        for log_path in log_paths:
            if log_path and Path(log_path).is_file():
                tar.add(str(log_path), arcname=f"logs/{Path(log_path).name}")

    return archive_path


def load_frame_archive(archive_path: Path, extract_dir: Path) -> tuple[PipelineContext, list[str]]:
    """Extract a .frame archive and return a loaded PipelineContext and stage order."""
    with tarfile.open(archive_path, "r:*") as tar:
        tar.extractall(extract_dir)

    stages: list[str] = []
    manifest_path = extract_dir / "manifest.json"
    if manifest_path.exists():
        with open(manifest_path) as f:
            manifest = json.load(f)
        stages = manifest.get("stages", [])

    context = PipelineContext()
    context.load(extract_dir / "context", stages)
    return context, stages
