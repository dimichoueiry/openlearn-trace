"""PyTorch tracing and visualization API for OpenLearn.

Usage
-----
    import openlearn_trace.torch as ttrace
    run = ttrace.trace_model(model, sample_input)

This executes a real forward pass, captures module-level shape events,
and renders animated scenes for architecture and supported operations.
"""
from __future__ import annotations

from typing import Any

from openlearn_trace._launch import launch_scene

from .capture import capture_trace
from .scene import architecture_scene, scene_for_event
from .types import TraceEvent, TraceRun


def render_trace_run(
    run: TraceRun,
    *,
    render_architecture: bool = True,
    render_ops: bool = True,
    max_ops: int = 10,
    blocking: bool = True,
    op_types: set[str] | None = None,
) -> list[str]:
    """Render architecture and operation-level scenes for a captured run."""
    emitted_scenes: list[str] = []
    if render_architecture:
        arch_code = architecture_scene(run)
        launch_scene(arch_code, "TorchArchitectureScene", unique=True, blocking=blocking)
        emitted_scenes.append("TorchArchitectureScene")

    if not render_ops:
        return emitted_scenes

    emitted = 0
    for event in run.events:
        if emitted >= max_ops:
            break
        if op_types is not None and event.op_type not in op_types:
            continue
        resolved = scene_for_event(event)
        if resolved is None:
            continue
        code, class_name = resolved
        launch_scene(code, class_name, unique=True, blocking=blocking)
        emitted_scenes.append(class_name)
        emitted += 1
    return emitted_scenes


def render_op(
    run: TraceRun,
    op_type: str,
    *,
    nth: int = 0,
    blocking: bool = True,
) -> bool:
    """Render one specific op event from a run. Returns True if rendered."""
    seen = 0
    for event in run.events:
        if event.op_type != op_type:
            continue
        if seen < nth:
            seen += 1
            continue
        resolved = scene_for_event(event)
        if resolved is None:
            return False
        code, class_name = resolved
        launch_scene(code, class_name, unique=True, blocking=blocking)
        return True
    return False


def trace_model(
    model: Any,
    sample_input: Any,
    *,
    render: bool = True,
    render_architecture: bool = True,
    render_ops: bool = True,
    max_ops: int = 10,
    include_container_modules: bool = False,
    blocking: bool = True,
    print_ops: bool = False,
) -> TraceRun:
    """Capture a model forward pass and optionally render animated scenes."""
    run = capture_trace(
        model,
        sample_input,
        include_container_modules=include_container_modules,
    )

    if render:
        emitted = render_trace_run(
            run,
            render_architecture=render_architecture,
            render_ops=render_ops,
            max_ops=max_ops,
            blocking=blocking,
        )
        if print_ops:
            print("[trace.torch] captured ops:", run.op_types())
            print("[trace.torch] rendered scenes:", emitted)
    return run


__all__ = [
    "TraceEvent",
    "TraceRun",
    "capture_trace",
    "render_op",
    "render_trace_run",
    "trace_model",
]
