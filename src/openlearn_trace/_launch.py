"""Write a Manim scene to disk and launch the renderer in the background."""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path


def launch_scene(
    scene_code: str,
    scene_class: str,
    unique: bool = False,
    blocking: bool = False,
) -> Path:
    """Write scene code and launch `manim render` as a non-blocking process."""
    out_dir = Path("output/scenes/trace")
    out_dir.mkdir(parents=True, exist_ok=True)

    if unique:
        suffix = f"_{int(time.time() * 1000)}_{os.getpid()}"
    else:
        suffix = ""
    scene_file = out_dir / f"{scene_class}{suffix}.py"
    scene_file.write_text(scene_code, encoding="utf-8")

    cmd = [
        sys.executable,
        "-m",
        "manim",
        "render",
        "-ql",
        "-p",
        str(scene_file),
        scene_class,
    ]
    if blocking:
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
    else:
        subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    return scene_file
