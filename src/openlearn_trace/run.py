"""Friendly runner for scripts that use trace/numpy visualizations.

Usage:
    python -m openlearn_trace.run path/to/script.py
"""
from __future__ import annotations

import argparse
import runpy
import sys
from pathlib import Path

from openlearn_trace._launch import launch_scene
from openlearn_trace._scene import syntax_error_scene


def _syntax_hint(line: str) -> str | None:
    stripped = line.replace(" ", "")
    if "(," in stripped:
        return "It looks like a malformed tuple. Use `(2,)` for 1-D tuple or `(2, 3)` for 2-D."
    if ",)" in stripped and stripped.count("(") > 0:
        return "Check tuple commas/positions. Example: `(2,)` is valid, `(,2)` is invalid."
    return None


def _print_syntax_error(err: SyntaxError, file_path: Path) -> int:
    print(f"SyntaxError in {file_path}")
    if err.lineno is not None:
        print(f"  Line {err.lineno}: {err.msg}")
    if err.text:
        line = err.text.rstrip("\n")
        print(f"    {line}")
        if err.offset:
            print("    " + " " * (max(err.offset - 1, 0)) + "^")
        hint = _syntax_hint(line)
        if hint:
            print(f"\nHint: {hint}")
        try:
            scene_code = syntax_error_scene(
                message=err.msg,
                line_text=line,
                lineno=err.lineno,
                offset=err.offset,
                hint=hint,
            )
            scene_file = launch_scene(scene_code, "SyntaxErrorScene", unique=True, blocking=True)
            print(f"\nVisualization: {scene_file}")
        except Exception:
            # Keep syntax diagnostics usable even if scene generation/render fails.
            pass
    return 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run a Python script with friendly syntax diagnostics.")
    parser.add_argument("script", help="Path to Python script")
    args = parser.parse_args(argv)

    script_path = Path(args.script).expanduser().resolve()
    if not script_path.exists():
        print(f"File not found: {script_path}")
        return 1

    source = script_path.read_text(encoding="utf-8")
    try:
        compile(source, str(script_path), "exec")
    except SyntaxError as err:
        return _print_syntax_error(err, script_path)

    sys.path.insert(0, str(script_path.parent))
    runpy.run_path(str(script_path), run_name="__main__")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
