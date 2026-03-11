"""PyTorch forward trace capture utilities."""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from .types import TraceEvent, TraceRun


ModuleFilter = Callable[[str, Any], bool]


def _shape_tuple(shape_obj: Any) -> tuple[int, ...] | None:
    """Safely convert a shape-like object into a tuple of ints."""
    try:
        shape = tuple(int(v) for v in tuple(shape_obj))
    except Exception:
        return None
    return shape


def _extract_shapes(obj: Any) -> list[tuple[int, ...]]:
    """Extract tensor-like shapes from nested structures."""
    if obj is None:
        return []

    if hasattr(obj, "shape"):
        shp = _shape_tuple(getattr(obj, "shape"))
        return [shp] if shp is not None else []

    if isinstance(obj, (list, tuple)):
        out: list[tuple[int, ...]] = []
        for item in obj:
            out.extend(_extract_shapes(item))
        return out

    return []


def _to_numpy(tensor_like: Any) -> np.ndarray | None:
    """Best-effort conversion of tensor-like values to numpy arrays."""
    try:
        if hasattr(tensor_like, "detach"):
            tensor_like = tensor_like.detach()
        if hasattr(tensor_like, "cpu"):
            tensor_like = tensor_like.cpu()
        if hasattr(tensor_like, "numpy"):
            arr = tensor_like.numpy()
        else:
            arr = np.asarray(tensor_like)
        return np.asarray(arr, dtype=float)
    except Exception:
        return None


def _first_tensor(obj: Any) -> Any:
    """Return first tensor-like object in nested structures."""
    if obj is None:
        return None
    if hasattr(obj, "shape"):
        return obj
    if isinstance(obj, (list, tuple)):
        for item in obj:
            found = _first_tensor(item)
            if found is not None:
                return found
    return None


def _preview_2d(obj: Any, max_rows: int = 6, max_cols: int = 6) -> list[list[float]] | None:
    """Extract a compact 2-D numeric preview for visualization."""
    tensor = _first_tensor(obj)
    if tensor is None:
        return None

    arr = _to_numpy(tensor)
    if arr is None or arr.size == 0:
        return None

    if arr.ndim == 0:
        return [[float(arr)]]

    if arr.ndim == 1:
        vec = arr[:max_cols]
        return [vec.astype(float).tolist()]

    # Prefer channel-map view for image-like tensors: N,C,H,W -> H,W first map.
    if arr.ndim >= 4:
        view = arr[0, 0]
    else:
        view = arr

    if view.ndim > 2:
        view = view.reshape(view.shape[0], -1)

    view = np.asarray(view, dtype=float)
    view = view[:max_rows, :max_cols]
    return view.tolist()


def _normalize_tuple_param(value: Any) -> tuple[int, ...] | Any:
    """Normalize conv/pool tuple-like params into tuples."""
    if isinstance(value, tuple):
        return tuple(int(v) for v in value)
    if isinstance(value, list):
        return tuple(int(v) for v in value)
    if isinstance(value, int):
        return (int(value), int(value))
    return value


def _module_params(module: Any) -> dict[str, Any]:
    """Collect useful module parameters for scene annotations."""
    keys = (
        "in_channels",
        "out_channels",
        "kernel_size",
        "stride",
        "padding",
        "dilation",
        "groups",
        "ceil_mode",
        "p",
    )
    params: dict[str, Any] = {}
    for key in keys:
        if hasattr(module, key):
            val = getattr(module, key)
            if key in ("kernel_size", "stride", "padding", "dilation"):
                params[key] = _normalize_tuple_param(val)
            else:
                params[key] = val

    # For conv visualizations: show one learned filter (out_channel=0, in_channel=0).
    if hasattr(module, "weight"):
        weight_arr = _to_numpy(getattr(module, "weight"))
        if weight_arr is not None and weight_arr.ndim >= 4:
            preview = weight_arr[0, 0]
            preview = np.asarray(preview, dtype=float)
            params["weight_preview"] = preview.tolist()
    return params


def capture_trace(
    model: Any,
    sample_input: Any,
    module_filter: ModuleFilter | None = None,
    include_container_modules: bool = False,
) -> TraceRun:
    """Execute model forward pass and capture leaf module events.

    Parameters
    ----------
    model:
        A ``torch.nn.Module`` instance.
    sample_input:
        Tensor input or tuple/list of tensors for forward pass.
    module_filter:
        Optional callable to include/exclude modules by ``(name, module)``.
    include_container_modules:
        If True, include modules that have children.
    """
    try:
        import torch  # type: ignore
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "openlearn_trace.torch requires PyTorch. Install it first (e.g., pip install torch)."
        ) from exc

    if not hasattr(model, "named_modules"):
        raise TypeError("capture_trace expects a torch.nn.Module-like model")

    events: list[TraceEvent] = []
    handles: list[Any] = []

    def _hook_factory(name: str):
        def _hook(module: Any, inputs: Any, output: Any) -> None:
            event = TraceEvent(
                name=name,
                op_type=module.__class__.__name__,
                input_shapes=_extract_shapes(inputs),
                output_shapes=_extract_shapes(output),
                params=_module_params(module),
                input_preview=_preview_2d(inputs),
                output_preview=_preview_2d(output),
            )
            events.append(event)

        return _hook

    for name, module in model.named_modules():
        if name == "":
            continue
        if (not include_container_modules) and any(True for _ in module.children()):
            continue
        if module_filter is not None and (not module_filter(name, module)):
            continue
        handles.append(module.register_forward_hook(_hook_factory(name)))

    args = sample_input if isinstance(sample_input, tuple) else (sample_input,)
    kwargs = {} if not isinstance(sample_input, dict) else sample_input

    try:
        with torch.no_grad():
            if isinstance(sample_input, dict):
                model(**kwargs)
            else:
                model(*args)
    finally:
        for handle in handles:
            handle.remove()

    return TraceRun(
        model_name=model.__class__.__name__,
        input_shapes=_extract_shapes(args if not isinstance(sample_input, dict) else kwargs),
        events=events,
    )
