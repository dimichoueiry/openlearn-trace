"""NumPy-compatible shim for trace visualizations.

Usage:
    import openlearn_trace.numpy as np
"""
from __future__ import annotations

from typing import Any

import numpy as _np

import openlearn_trace as _trace


class TracedArray:
    """Light wrapper around ndarray that visualizes key operations."""

    def __init__(self, arr: _np.ndarray):
        self._arr = _np.asarray(arr)

    def __array__(self, dtype=None):
        return _np.asarray(self._arr, dtype=dtype)

    def __repr__(self) -> str:
        return repr(self._arr)

    @property
    def shape(self):
        return self._arr.shape

    @property
    def ndim(self):
        return self._arr.ndim

    @property
    def size(self):
        return self._arr.size

    @property
    def T(self):
        if self._arr.ndim == 2:
            return _wrap(_trace.transpose(self._arr))
        return _wrap(self._arr.T)

    def tolist(self):
        return self._arr.tolist()

    def __getitem__(self, key):
        key_unwrapped = _unwrap(key)
        out = _trace.getitem(self._arr, key_unwrapped)
        return _wrap(out)

    def __gt__(self, rhs):
        out = _trace.greater(self._arr, _unwrap(rhs))
        return _wrap(out)

    def __matmul__(self, other):
        other_arr = _unwrap(other)
        if self._arr.ndim == 2 and _np.asarray(other_arr).ndim == 2:
            return _wrap(_trace.matmul(self._arr, other_arr))
        return _wrap(_np.matmul(self._arr, other_arr))

    def __add__(self, other):
        other_arr = _unwrap(other)
        if self._arr.ndim == 2 and _np.asarray(other_arr).ndim == 2 and self._arr.shape == _np.asarray(other_arr).shape:
            return _wrap(_trace.add(self._arr, other_arr))
        return _wrap(_np.add(self._arr, other_arr))

    def __sub__(self, other):
        other_arr = _unwrap(other)
        if self._arr.ndim == 2 and _np.asarray(other_arr).ndim == 2 and self._arr.shape == _np.asarray(other_arr).shape:
            return _wrap(_trace.sub(self._arr, other_arr))
        return _wrap(_np.subtract(self._arr, other_arr))

    def __mul__(self, other):
        other_arr = _unwrap(other)
        if self._arr.ndim == 2 and _np.asarray(other_arr).ndim == 2 and self._arr.shape == _np.asarray(other_arr).shape:
            return _wrap(_trace.mul(self._arr, other_arr))
        return _wrap(_np.multiply(self._arr, other_arr))

    def __truediv__(self, other):
        other_arr = _unwrap(other)
        if self._arr.ndim == 2 and _np.asarray(other_arr).ndim == 2 and self._arr.shape == _np.asarray(other_arr).shape:
            return _wrap(_trace.div(self._arr, other_arr))
        return _wrap(_np.divide(self._arr, other_arr))

    def __mod__(self, other):
        other_arr = _unwrap(other)
        if self._arr.ndim == 2 and (_np.isscalar(other_arr) or (_np.asarray(other_arr).ndim == 2 and self._arr.shape == _np.asarray(other_arr).shape)):
            return _wrap(_trace.mod(self._arr, other_arr))
        return _wrap(_np.mod(self._arr, other_arr))

    def __rmod__(self, other):
        left = _unwrap(other)
        if _np.isscalar(left) and self._arr.ndim == 2:
            return _wrap(_trace.mod(_np.full_like(self._arr, float(left), dtype=float), self._arr))
        return _wrap(_np.mod(left, self._arr))

    def __pow__(self, other):
        if self._arr.ndim == 2:
            return _wrap(_trace.power(self._arr, _unwrap(other)))
        return _wrap(_np.power(self._arr, _unwrap(other)))

    def reshape(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], (tuple, list, int)):
            target = shape[0]
        else:
            target = tuple(shape)
        return _wrap(_trace.reshape(self._arr, target))

    def flatten(self):
        return _wrap(_trace.flatten(self._arr))

    def ravel(self):
        return _wrap(_trace.ravel(self._arr))


def _unwrap(x):
    if isinstance(x, TracedArray):
        return x._arr
    return x


def _wrap(x):
    if isinstance(x, _np.ndarray):
        return TracedArray(x)
    return x


# Constructors/helpers
def array(obj, dtype=None):
    return _wrap(_trace.array(obj, dtype=dtype))


def asarray(a, dtype=None):
    return _np.asarray(_unwrap(a), dtype=dtype)


def zeros(shape, dtype=float):
    return _wrap(_trace.zeros(shape, dtype=dtype))


def ones(shape, dtype=float):
    return _wrap(_trace.ones(shape, dtype=dtype))


def full(shape, fill_value, dtype=float):
    return _wrap(_trace.full(shape, fill_value, dtype=dtype))


def eye(n, dtype=float):
    return _wrap(_trace.eye(n, dtype=dtype))


def diag(v):
    return _wrap(_trace.diag(_unwrap(v)))


def arange(start, stop=None, step=1, dtype=None):
    return _wrap(_trace.arange(start, stop=stop, step=step, dtype=dtype))


def linspace(start, stop, num=50):
    return _wrap(_trace.linspace(start, stop, num=num))


def empty(shape, dtype=float):
    return _wrap(_trace.empty(shape, dtype=dtype))


def expand_dims(a, axis=0):
    return _wrap(_trace.expand_dims(_unwrap(a), axis=axis))


def squeeze(a, axis=None):
    return _wrap(_trace.squeeze(_unwrap(a), axis=axis))


def where(cond, x, y):
    return _wrap(_trace.where(_unwrap(cond), _unwrap(x), _unwrap(y)))


class _RandomShim:
    """Proxy numpy.random with traced randn support."""

    @staticmethod
    def randn(*shape):
        return _wrap(_trace.randn(*shape))

    @staticmethod
    def rand(*shape):
        return _wrap(_trace.rand(*shape))

    @staticmethod
    def randint(low, high=None, size=None, dtype=int):
        return _wrap(_trace.randint(low, high=high, size=size, dtype=dtype))

    @staticmethod
    def choice(a, size=None, replace=True, p=None):
        return _wrap(_trace.choice(_unwrap(a), size=size, replace=replace, p=p))

    @staticmethod
    def shuffle(x):
        return _trace.shuffle(_unwrap(x))

    @staticmethod
    def permutation(x):
        return _wrap(_trace.permutation(_unwrap(x)))

    @staticmethod
    def seed(s=None):
        return _trace.seed(s)

    def __getattr__(self, name: str) -> Any:
        return getattr(_np.random, name)


random = _RandomShim()


# Wrapped trace-enabled ops
def matmul(A, B):
    return _wrap(_trace.matmul(_unwrap(A), _unwrap(B)))


def transpose(A):
    return _wrap(_trace.transpose(_unwrap(A)))


def reshape(A, new_shape):
    return _wrap(_trace.reshape(_unwrap(A), new_shape))


def concatenate(arrays, axis=0):
    return _wrap(_trace.concatenate([_unwrap(a) for a in arrays], axis=axis))


def vstack(arrays):
    return _wrap(_trace.vstack([_unwrap(a) for a in arrays]))


def hstack(arrays):
    return _wrap(_trace.hstack([_unwrap(a) for a in arrays]))


def split(a, sections, axis=0):
    return [_wrap(p) for p in _trace.split(_unwrap(a), sections, axis=axis)]


def sum(a, axis=None):  # noqa: A001
    return _trace.sum(_unwrap(a), axis=axis)


def mean(a, axis=None):
    return _trace.mean(_unwrap(a), axis=axis)


def median(a, axis=None):
    return _trace.median(_unwrap(a), axis=axis)


def std(a, axis=None):
    return _trace.std(_unwrap(a), axis=axis)


def var(a, axis=None):
    return _trace.var(_unwrap(a), axis=axis)


def min(a, axis=None):  # noqa: A001
    return _trace.min(_unwrap(a), axis=axis)


def max(a, axis=None):  # noqa: A001
    return _trace.max(_unwrap(a), axis=axis)


def argmin(a):
    return _trace.argmin(_unwrap(a))


def argmax(a):
    return _trace.argmax(_unwrap(a))


def dot(a, b):
    return _trace.dot(_unwrap(a), _unwrap(b))


def add(A, B):
    return _wrap(_trace.add(_unwrap(A), _unwrap(B)))


def mod(A, B):
    return _wrap(_trace.mod(_unwrap(A), _unwrap(B)))


def remainder(A, B):
    return mod(A, B)


def sin(A):
    return _wrap(_trace.sin(_unwrap(A)))


def exp(A):
    return _wrap(_trace.exp(_unwrap(A)))


def log(A):
    return _wrap(_trace.log(_unwrap(A)))


def abs(A):  # noqa: A001
    return _wrap(_trace.abs(_unwrap(A)))


def sqrt(A):
    return _wrap(_trace.sqrt(_unwrap(A)))


def minimum(A, B):
    return _wrap(_trace.minimum(_unwrap(A), _unwrap(B)))


def maximum(A, B):
    return _wrap(_trace.maximum(_unwrap(A), _unwrap(B)))


__all__ = [
    "TracedArray",
    "array",
    "asarray",
    "zeros",
    "ones",
    "full",
    "eye",
    "diag",
    "arange",
    "linspace",
    "empty",
    "expand_dims",
    "squeeze",
    "where",
    "random",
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
    "mod",
    "remainder",
    "abs",
    "sqrt",
    "minimum",
    "maximum",
    "sin",
    "exp",
    "log",
]


def __getattr__(name: str) -> Any:
    """Fallback to NumPy for unwrapped names."""
    return getattr(_np, name)


def __dir__() -> list[str]:
    local = set(globals().keys())
    numpy_names = set(dir(_np))
    return sorted(local | numpy_names)
