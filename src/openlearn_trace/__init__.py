"""trace - numpy operation visualizer.

Explicit wrappers that launch a Manim animation in the background showing
why an operation succeeds or fails, then return the result / raise the error.
"""
from __future__ import annotations

import time
import numpy as np

from openlearn_trace._launch import launch_scene
from openlearn_trace._scene import (
    add_mismatch_scene,
    add_scene,
    array_scene,
    binary_elementwise_scene,
    binary_mismatch_scene,
    compare_scene,
    concatenate_scene,
    dot_scene,
    getitem_scene,
    arange_scene,
    choice_scene,
    diag_scene,
    empty_scene,
    eye_scene,
    full_scene,
    flatten_scene,
    linspace_scene,
    permutation_scene,
    rand_scene,
    mismatch_scene,
    randint_scene,
    randn_scene,
    reshape_mismatch_scene,
    reshape_scene,
    reduction_scene,
    argextreme_scene,
    squeeze_scene,
    split_scene,
    shuffle_scene,
    success_scene,
    transpose_scene,
    unary_vectorized_scene,
    expand_dims_scene,
    where_scene,
    ones_scene,
    zeros_scene,
)


def matmul(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Visualize A @ B and return the result."""
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)

    if A.ndim != 2 or B.ndim != 2:
        raise ValueError("trace.matmul requires 2-D arrays")

    m, k = A.shape
    n, p = B.shape

    if k != n:
        code = mismatch_scene(A, B)
        scene_file = launch_scene(code, "MatmulMismatchScene")
        raise ValueError(
            f"matmul: A({m}x{k}) @ B({n}x{p}) failed - inner dims don't match: {k} != {n}\n"
            f"  -> A needs a matrix with {k} rows as its right operand\n"
            f"  -> Try B.T (shape {p}x{n}) to make the inner dims match\n"
            f"  -> Visualization: {scene_file}"
        )

    result = A @ B
    code = success_scene(A, B, result)
    launch_scene(code, "MatmulScene")
    return result


def transpose(A: np.ndarray) -> np.ndarray:
    """Visualize A.T and return the transposed array."""
    A = np.asarray(A, dtype=float)
    if A.ndim != 2:
        raise ValueError("trace.transpose requires a 2-D array")

    result = A.T
    code = transpose_scene(A, result)
    launch_scene(code, "TransposeScene")
    return result


def _normalize_shape(shape: int | tuple[int, ...] | list[int]) -> tuple[int, ...]:
    if isinstance(shape, int):
        return (shape,)
    return tuple(shape)


def reshape(A: np.ndarray, new_shape: int | tuple[int, ...] | list[int]) -> np.ndarray:
    """Visualize np.reshape and return the reshaped array."""
    A = np.asarray(A, dtype=float)

    norm_shape = _normalize_shape(new_shape)

    try:
        result = np.reshape(A, norm_shape)
    except ValueError as exc:
        code = reshape_mismatch_scene(A, norm_shape)
        scene_file = launch_scene(code, "ReshapeMismatchScene")
        raise ValueError(
            f"reshape failed: cannot reshape from {A.shape} to {norm_shape} "
            f"with {A.size} total elements\n"
            f"  -> Visualization: {scene_file}"
        ) from exc

    code = reshape_scene(A, norm_shape, result)
    launch_scene(code, "ReshapeScene")
    return result


def concatenate(arrays: list[np.ndarray] | tuple[np.ndarray, ...], axis: int = 0) -> np.ndarray:
    """Visualize np.concatenate and return the concatenated array."""
    if len(arrays) < 2:
        raise ValueError("trace.concatenate requires at least two arrays")

    casted = [np.asarray(a, dtype=float) for a in arrays]
    if any(a.ndim != 2 for a in casted):
        raise ValueError("trace.concatenate currently supports only 2-D arrays")

    if axis not in (0, 1):
        raise ValueError("trace.concatenate currently supports axis=0 or axis=1")

    try:
        result = np.concatenate(casted, axis=axis)
    except ValueError as exc:
        shapes = [tuple(a.shape) for a in casted]
        raise ValueError(
            f"concatenate failed on axis={axis} for shapes {shapes}; "
            "all non-concatenation dimensions must match"
        ) from exc

    code = concatenate_scene(casted, axis, result)
    launch_scene(code, "ConcatenateScene")
    return result


def vstack(arrays: list[np.ndarray] | tuple[np.ndarray, ...]) -> np.ndarray:
    """Visualize np.vstack via concatenate(axis=0)."""
    return concatenate(arrays, axis=0)


def hstack(arrays: list[np.ndarray] | tuple[np.ndarray, ...]) -> np.ndarray:
    """Visualize np.hstack via concatenate(axis=1) for 2-D arrays."""
    return concatenate(arrays, axis=1)


def split(A, sections: int, axis: int = 0):
    """Visualize np.split and return list of arrays."""
    arr = np.asarray(A, dtype=float)
    if arr.ndim not in (1, 2):
        raise ValueError("trace.split currently supports 1-D or 2-D arrays")
    if axis not in (0, 1):
        raise ValueError("trace.split currently supports axis=0 or axis=1")
    try:
        parts = np.split(arr, sections, axis=axis)
    except ValueError as exc:
        raise ValueError(
            f"split failed: shape {arr.shape} cannot be split into {sections} sections on axis={axis}"
        ) from exc
    code = split_scene(arr, int(sections), parts)
    launch_scene(code, "SplitScene")
    return parts


def _reduction(A, *, op_name: str, func, axis=None):
    arr = np.asarray(A, dtype=float)
    norm_axis = axis
    if axis is not None:
        if not isinstance(axis, int):
            raise ValueError(f"trace.{op_name} currently supports axis=None or a single integer axis")
        if axis < -arr.ndim or axis >= arr.ndim:
            raise ValueError(
                f"trace.{op_name} axis={axis} is out of bounds for array with ndim={arr.ndim}"
            )
        norm_axis = axis % arr.ndim

    result = func(arr, axis=norm_axis) if norm_axis is not None else func(arr)
    code = reduction_scene(arr, result, op_name, norm_axis)
    launch_scene(code, "ReductionScene", unique=True, blocking=True)
    return result


def sum(A, axis=None):  # noqa: A001
    return _reduction(A, op_name="sum", func=np.sum, axis=axis)


def mean(A, axis=None):
    return _reduction(A, op_name="mean", func=np.mean, axis=axis)


def median(A, axis=None):
    return _reduction(A, op_name="median", func=np.median, axis=axis)


def std(A, axis=None):
    return _reduction(A, op_name="std", func=np.std, axis=axis)


def var(A, axis=None):
    return _reduction(A, op_name="var", func=np.var, axis=axis)


def min(A, axis=None):  # noqa: A001
    return _reduction(A, op_name="min", func=np.min, axis=axis)


def max(A, axis=None):  # noqa: A001
    return _reduction(A, op_name="max", func=np.max, axis=axis)


def argmin(A):
    arr = np.asarray(A, dtype=float)
    if arr.ndim not in (1, 2):
        raise ValueError("trace.argmin currently supports 1-D or 2-D arrays")
    idx = int(np.argmin(arr))
    val = float(arr.reshape(-1)[idx])
    code = argextreme_scene(arr if arr.ndim == 2 else arr.reshape(1, -1), idx, val, "argmin")
    launch_scene(code, "ArgExtremeScene", unique=True)
    return idx


def argmax(A):
    arr = np.asarray(A, dtype=float)
    if arr.ndim not in (1, 2):
        raise ValueError("trace.argmax currently supports 1-D or 2-D arrays")
    idx = int(np.argmax(arr))
    val = float(arr.reshape(-1)[idx])
    code = argextreme_scene(arr if arr.ndim == 2 else arr.reshape(1, -1), idx, val, "argmax")
    launch_scene(code, "ArgExtremeScene", unique=True)
    return idx


def dot(a: np.ndarray, b: np.ndarray) -> float:
    """Visualize 1-D dot product and return scalar result."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.ndim != 1 or b.ndim != 1:
        raise ValueError("trace.dot currently supports 1-D vectors")
    if a.shape[0] != b.shape[0]:
        raise ValueError(
            f"dot failed: vectors must have same length, got {a.shape[0]} and {b.shape[0]}"
        )
    result = float(np.dot(a, b))
    code = dot_scene(a, b, result)
    launch_scene(code, "DotScene")
    return result


def add(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Visualize element-wise addition and return A + B."""
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    if A.ndim != 2 or B.ndim != 2:
        raise ValueError("trace.add currently supports only 2-D arrays")
    if A.shape != B.shape:
        code = add_mismatch_scene(A, B)
        scene_file = launch_scene(code, "AddMismatchScene")
        raise ValueError(
            f"add failed: shape mismatch {A.shape} vs {B.shape}\n"
            f"  -> Visualization: {scene_file}"
        )
    result = np.add(A, B)
    code = add_scene(A, B, result)
    launch_scene(code, "AddScene")
    return result


def _binary_elementwise(A, B, *, op_name: str, symbol: str, func, scene_class: str):
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    if A.ndim != 2 or B.ndim != 2:
        raise ValueError(f"trace.{op_name} currently supports only 2-D arrays")
    if A.shape != B.shape:
        code = binary_mismatch_scene(A, B, symbol)
        scene_file = launch_scene(code, f"{scene_class}Mismatch")
        raise ValueError(
            f"{op_name} failed: shape mismatch {A.shape} vs {B.shape}\n"
            f"  -> Visualization: {scene_file}"
        )
    result = func(A, B)
    code = binary_elementwise_scene(A, B, result, op_name, symbol)
    launch_scene(code, scene_class)
    return result


def sub(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    return _binary_elementwise(A, B, op_name="sub", symbol="-", func=np.subtract, scene_class="SubScene")


def mul(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    return _binary_elementwise(A, B, op_name="mul", symbol="*", func=np.multiply, scene_class="MulScene")


def div(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    return _binary_elementwise(A, B, op_name="div", symbol="/", func=np.divide, scene_class="DivScene")


def mod(A: np.ndarray, B) -> np.ndarray:
    """Visualize element-wise modulo and return A % B."""
    A = np.asarray(A, dtype=float)
    if A.ndim != 2:
        raise ValueError("trace.mod currently supports 2-D arrays")

    if np.isscalar(B):
        Bv = np.full_like(A, float(B), dtype=float)
    else:
        Bv = np.asarray(B, dtype=float)
        if Bv.ndim == 0:
            Bv = np.full_like(A, float(Bv), dtype=float)
        elif Bv.ndim != 2 or Bv.shape != A.shape:
            raise ValueError("trace.mod requires scalar divisor or matching 2-D shape")

    result = np.mod(A, Bv)
    code = binary_elementwise_scene(A, Bv, result, "mod", "%")
    launch_scene(code, "ModScene")
    return result


def power(A: np.ndarray, B) -> np.ndarray:
    A = np.asarray(A, dtype=float)
    if A.ndim != 2:
        raise ValueError("trace.power currently supports 2-D arrays")
    if np.isscalar(B):
        Bv = np.full_like(A, float(B), dtype=float)
    else:
        Bv = np.asarray(B, dtype=float)
        if Bv.ndim != 2 or Bv.shape != A.shape:
            raise ValueError("trace.power requires scalar exponent or matching 2-D shape")
    result = np.power(A, Bv)
    code = binary_elementwise_scene(A, Bv, result, "power", "**")
    launch_scene(code, "PowerScene")
    return result


def minimum(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    return _binary_elementwise(A, B, op_name="minimum", symbol="min", func=np.minimum, scene_class="MinimumScene")


def maximum(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    return _binary_elementwise(A, B, op_name="maximum", symbol="max", func=np.maximum, scene_class="MaximumScene")


def _vectorized_unary(A: np.ndarray, op_name: str, func, scene_class: str) -> np.ndarray:
    arr = np.asarray(A, dtype=float)
    result = func(arr)

    if arr.ndim == 0:
        scene_in = arr.reshape(1, 1)
        scene_out = np.asarray(result, dtype=float).reshape(1, 1)
    elif arr.ndim == 1:
        scene_in = arr.reshape(1, -1)
        scene_out = np.asarray(result, dtype=float).reshape(1, -1)
    elif arr.ndim == 2:
        scene_in = arr
        scene_out = np.asarray(result, dtype=float)
    else:
        raise ValueError(f"trace.{op_name} currently supports scalar, 1-D, or 2-D arrays")

    code = unary_vectorized_scene(scene_in, scene_out, op_name)
    launch_scene(code, scene_class)
    return result


def sin(A: np.ndarray) -> np.ndarray:
    return _vectorized_unary(A, "sin", np.sin, "SinScene")


def exp(A: np.ndarray) -> np.ndarray:
    return _vectorized_unary(A, "exp", np.exp, "ExpScene")


def log(A: np.ndarray) -> np.ndarray:
    return _vectorized_unary(A, "log", np.log, "LogScene")


def abs(A: np.ndarray) -> np.ndarray:  # noqa: A001
    return _vectorized_unary(A, "abs", np.abs, "AbsScene")


def sqrt(A: np.ndarray) -> np.ndarray:
    return _vectorized_unary(A, "sqrt", np.sqrt, "SqrtScene")


def array(obj, dtype=None) -> np.ndarray:
    """Visualize np.array creation and return ndarray."""
    arr = np.array(obj, dtype=dtype)
    code = array_scene(arr)
    launch_scene(code, "ArrayCreateScene", unique=True, blocking=True)
    return arr


def zeros(shape, dtype=float) -> np.ndarray:
    """Visualize np.zeros creation and return ndarray."""
    arr = np.zeros(shape, dtype=dtype)
    if arr.ndim in (1, 2):
        code = zeros_scene(tuple(np.atleast_1d(np.array(shape)).tolist()), arr)
        launch_scene(code, "ZerosScene")
    return arr


def ones(shape, dtype=float) -> np.ndarray:
    """Visualize np.ones creation and return ndarray."""
    arr = np.ones(shape, dtype=dtype)
    if arr.ndim in (1, 2):
        code = ones_scene(tuple(np.atleast_1d(np.array(shape)).tolist()), arr)
        launch_scene(code, "OnesScene")
    return arr


def full(shape, fill_value, dtype=float) -> np.ndarray:
    """Visualize np.full creation and return ndarray."""
    arr = np.full(shape, fill_value, dtype=dtype)
    if arr.ndim in (1, 2):
        code = full_scene(tuple(np.atleast_1d(np.array(shape)).tolist()), float(fill_value), arr)
        launch_scene(code, "FullScene")
    return arr


def eye(n: int, dtype=float) -> np.ndarray:
    """Visualize np.eye and return identity matrix."""
    arr = np.eye(n, dtype=dtype)
    code = eye_scene(int(n), arr)
    launch_scene(code, "EyeScene")
    return arr


def diag(v) -> np.ndarray:
    """Visualize np.diag for 1-D input vector."""
    vals = np.asarray(v, dtype=float)
    if vals.ndim != 1:
        raise ValueError("trace.diag currently supports only 1-D input")
    arr = np.diag(vals)
    code = diag_scene(vals, arr)
    launch_scene(code, "DiagScene")
    return arr


def arange(start, stop=None, step=1, dtype=None) -> np.ndarray:
    """Visualize np.arange and return sequence."""
    if stop is None:
        start_val = 0
        stop_val = start
        arr = np.arange(start, dtype=dtype)
    else:
        start_val = start
        stop_val = stop
        arr = np.arange(start, stop, step, dtype=dtype)
    code = arange_scene(float(start_val), float(stop_val), float(step), np.asarray(arr, dtype=float))
    launch_scene(code, "ArangeScene")
    return arr


def linspace(start, stop, num=50) -> np.ndarray:
    """Visualize np.linspace creation and return ndarray."""
    arr = np.linspace(start, stop, num=num)
    code = linspace_scene(float(start), float(stop), int(num), arr)
    launch_scene(code, "LinspaceScene")
    return arr


def randn(*shape: int) -> np.ndarray:
    """Visualize np.random.randn sampling and return ndarray."""
    arr = np.asarray(np.random.randn(*shape), dtype=float)
    if arr.ndim in (1, 2):
        code = randn_scene(tuple(shape), arr)
        launch_scene(code, "RandnScene")
    return arr


def rand(*shape: int) -> np.ndarray:
    """Visualize np.random.rand sampling and return ndarray."""
    arr = np.asarray(np.random.rand(*shape), dtype=float)
    if arr.ndim in (1, 2):
        code = rand_scene(tuple(shape), arr)
        launch_scene(code, "RandScene")
    return arr


def randint(low, high=None, size=None, dtype=int):
    """Visualize np.random.randint and return ndarray/scalar."""
    out = np.random.randint(low, high=high, size=size, dtype=dtype)
    arr = np.asarray(out)
    low_i = int(low)
    high_i = int(high) if high is not None else int(low)
    if arr.ndim in (0, 1, 2):
        code = randint_scene(low_i if high is not None else 0, high_i, size, arr)
        launch_scene(code, "RandIntScene")
    return out


def choice(a, size=None, replace=True, p=None):
    """Visualize np.random.choice and return sample."""
    out = np.random.choice(a, size=size, replace=replace, p=p)
    arr = np.asarray(out)
    opts = np.asarray(a).reshape(-1).tolist() if not np.isscalar(a) else list(range(int(a)))
    if arr.ndim in (0, 1, 2):
        code = choice_scene(opts, size, arr)
        launch_scene(code, "ChoiceScene")
    return out


def shuffle(x) -> None:
    """Visualize np.random.shuffle in-place permutation."""
    arr = np.asarray(x)
    before = arr.copy()
    np.random.shuffle(arr)
    code = shuffle_scene(before, arr)
    launch_scene(code, "ShuffleScene")
    return None


def permutation(x):
    """Visualize np.random.permutation and return permuted output."""
    out = np.random.permutation(x)
    code = permutation_scene(repr(x), np.asarray(out))
    launch_scene(code, "PermutationScene")
    return out


def seed(s=None) -> None:
    """Set numpy random seed."""
    np.random.seed(s)
    return None


def empty(shape, dtype=float) -> np.ndarray:
    """Visualize np.empty allocation and return ndarray."""
    arr = np.empty(shape, dtype=dtype)
    if arr.ndim in (1, 2):
        code = empty_scene(tuple(np.atleast_1d(np.array(shape)).tolist()), np.asarray(arr, dtype=float))
        launch_scene(code, "EmptyScene")
    return arr


def flatten(A) -> np.ndarray:
    """Visualize flatten and return 1-D copy."""
    arr = np.asarray(A, dtype=float)
    out = arr.flatten()
    if arr.ndim in (1, 2):
        code = flatten_scene(arr, out, "flatten")
        launch_scene(code, "FlattenScene")
    return out


def ravel(A) -> np.ndarray:
    """Visualize ravel and return flattened view when possible."""
    arr = np.asarray(A, dtype=float)
    out = arr.ravel()
    if arr.ndim in (1, 2):
        code = flatten_scene(arr, out, "ravel")
        launch_scene(code, "RavelScene")
    return out


def expand_dims(A, axis=0) -> np.ndarray:
    """Visualize np.expand_dims and return expanded array."""
    arr = np.asarray(A, dtype=float)
    out = np.expand_dims(arr, axis=axis)
    code = expand_dims_scene(arr, int(axis), out)
    launch_scene(code, "ExpandDimsScene")
    return out


def squeeze(A, axis=None) -> np.ndarray:
    """Visualize np.squeeze and return squeezed array."""
    arr = np.asarray(A, dtype=float)
    out = np.squeeze(arr, axis=axis)
    code = squeeze_scene(arr, axis, out)
    launch_scene(code, "SqueezeScene")
    return out


def getitem(A, key):
    """Visualize indexing/slicing and return A[key]."""
    base = np.asarray(A)
    actual_key = np.asarray(key) if isinstance(key, np.ndarray) else key
    out = base[actual_key]
    scene_class = f"GetItemScene{time.time_ns() % 1_000_000_000}"
    code = getitem_scene(base, actual_key, out, scene_class=scene_class)
    launch_scene(code, scene_class, unique=True, blocking=True)
    return out


def greater(A, rhs):
    """Visualize A > rhs and return boolean mask."""
    base = np.asarray(A)
    mask = base > rhs
    code = compare_scene(base, ">", repr(rhs), np.asarray(mask))
    launch_scene(code, "CompareScene", unique=True, blocking=True)
    return mask


def where(cond, x, y):
    """Visualize np.where(cond, x, y) and return ndarray."""
    cond_arr = np.asarray(cond, dtype=bool)
    out = np.where(cond_arr, x, y)
    code = where_scene(cond_arr, x, y, np.asarray(out))
    launch_scene(code, "WhereScene", unique=True, blocking=True)
    return out


__all__ = [
    "array",
    "zeros",
    "ones",
    "full",
    "eye",
    "diag",
    "arange",
    "linspace",
    "randn",
    "rand",
    "randint",
    "choice",
    "shuffle",
    "permutation",
    "seed",
    "empty",
    "flatten",
    "ravel",
    "expand_dims",
    "squeeze",
    "getitem",
    "greater",
    "where",
    "matmul",
    "transpose",
    "reshape",
    "concatenate",
    "vstack",
    "hstack",
    "split",
    "sum",
    "mean",
    "median",
    "std",
    "var",
    "min",
    "max",
    "argmin",
    "argmax",
    "dot",
    "add",
    "sub",
    "mul",
    "div",
    "mod",
    "power",
    "minimum",
    "maximum",
    "abs",
    "sqrt",
    "sin",
    "exp",
    "log",
]
