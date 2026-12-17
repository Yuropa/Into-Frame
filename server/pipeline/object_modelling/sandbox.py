"""Run model-written Blender code where it can touch only its own work folder.

bubblewrap: the system and Blender read-only, an empty home and /tmp, no network, no
environment (so no API key), the work folder the one writable place, and a wall-clock limit.
"""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent


def blender_binary() -> Path:
    for c in (os.environ.get("BLENDER_BIN"), shutil.which("blender-5.2"), str(Path.home() / ".local/bin/blender-5.2"), shutil.which("blender")):
        if c and Path(c).exists():
            return Path(c).resolve()
    raise RuntimeError("Blender not found (set BLENDER_BIN)")


def command(work: Path, script: str, args: list[str], threads: int) -> list[str]:
    blender = blender_binary()
    cmd = ["bwrap", "--unshare-all", "--die-with-parent", "--new-session", "--clearenv",
           "--setenv", "HOME", "/work", "--setenv", "PATH", "/usr/bin:/bin", "--setenv", "LANG", "C.UTF-8",
           "--ro-bind", "/usr", "/usr", "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp"]
    for d in ("/bin", "/sbin", "/lib", "/lib64"):
        p = Path(d)
        if p.is_symlink():
            cmd += ["--symlink", os.readlink(d), d]
        elif p.is_dir():
            cmd += ["--ro-bind", d, d]
    for d in ("/etc/ld.so.cache", "/etc/fonts"):
        if Path(d).exists():
            cmd += ["--ro-bind", d, d]
    return cmd + ["--ro-bind", str(blender.parent), "/blender", "--ro-bind", str(HERE / "blender"), "/kit",
                  "--bind", str(work), "/work", "--chdir", "/work",
                  f"/blender/{blender.name}", "--background", "--factory-startup", "--threads", str(threads),
                  "--python-exit-code", "3", "--python", f"/kit/{script}", "--", *args]


def run(work: Path, script: str, args=(), timeout_s: float = 240.0, threads: int = 6) -> tuple[int, str]:
    """(exit code, output); 124 when the time limit stopped it."""
    work = Path(work).resolve()
    env = {"PATH": "/usr/bin:/bin"}
    try:
        p = subprocess.run(command(work, script, [str(a) for a in args], threads), env=env, stdin=subprocess.DEVNULL,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout_s)
        return p.returncode, p.stdout.decode("utf-8", "replace")
    except subprocess.TimeoutExpired as e:
        return 124, (e.stdout or b"").decode("utf-8", "replace") + f"\nstopped after {timeout_s:.0f} s"
