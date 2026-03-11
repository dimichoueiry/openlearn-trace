"""Data models for torch trace runs."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


Shape = tuple[int, ...]


@dataclass
class TraceEvent:
    """Single executed module event captured during forward pass."""

    name: str
    op_type: str
    input_shapes: list[Shape]
    output_shapes: list[Shape]
    params: dict[str, Any] = field(default_factory=dict)
    input_preview: list[list[float]] | None = None
    output_preview: list[list[float]] | None = None


@dataclass
class TraceRun:
    """A full trace run for one model forward pass."""

    model_name: str
    input_shapes: list[Shape]
    events: list[TraceEvent]

    def op_types(self) -> list[str]:
        """Return operation types in execution order."""
        return [event.op_type for event in self.events]
