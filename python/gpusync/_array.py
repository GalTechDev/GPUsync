"""`gs.Array`: result of a kernel, kept on the device until it is read (§4.6).

- passing a `gs.Array` to another kernel: no copy to the host;
- `np.asarray(y)`, `y.numpy()`, `y[i]`, `print(y)`: wait for the computation and copy back;
- on unified memory (OpenCL), the returned NumPy array *is* the result's memory (zero-copy);
- `await y`: waits for the computation without blocking the asyncio loop (wait on a thread, GIL released);
- `np.from_dlpack(y)`, `torch.from_dlpack(y)`: DLPack export (host memory, no copy);
- `y.save("r.npy")`: writes the result to a .npy file, chunk by chunk from the GPU;
- `y + 1`, `y == 2`, `-y`, `np.add(y, 1)`: NumPy operators and ufuncs, computed on the host after reading,
  return a NumPy array (to stay on the GPU, write a kernel).
"""

from __future__ import annotations

import asyncio
import math
import threading

import numpy as np


class Array(np.lib.mixins.NDArrayOperatorsMixin):
    __slots__ = ("_h", "_lazy", "_host", "_shape", "_dtype", "_size", "_ready", "_lock", "_check", "_view", "device",
                 "__weakref__")
    __array_priority__ = 1000

    def __init__(self, handle, host: np.ndarray | None, device: str, *, shape=None, dtype=None) -> None:
        self._h = handle  # _core.DeviceArray, or None if already in host memory
        self._lazy = None  # deferred element-wise result (gs.compile(fuse=True)): (expr, args, dtype)
        self._host = host  # final destination (None until a host read is requested)
        if host is not None:
            self._shape = host.shape
            self._dtype = host.dtype
            self._size = host.size
        else:
            self._shape = tuple(shape)
            self._dtype = np.dtype(dtype)
            self._size = math.prod(self._shape)
        self._ready = handle is None
        self._lock = threading.Lock()  # read possible from a thread (await) and from the main thread
        self._check = None  # explicit mode: checks that no write was rejected
        self._view = None  # view of another array on the device: (base, offset, strides in elements)
        self.device = device

    @property
    def _handle(self):
        """The device result; a deferred element-wise result (fusion) is computed on first access."""
        if self._lazy is not None:
            from ._tensor import _force_lazy
            _force_lazy(self)
        return self._h

    @_handle.setter
    def _handle(self, value):
        self._h = value
        self._lazy = None

    # ── shape and type: known without waiting for the computation ──
    @property
    def shape(self) -> tuple:
        return self._shape

    @property
    def dtype(self) -> np.dtype:
        return self._dtype

    @property
    def ndim(self) -> int:
        return len(self._shape)

    @property
    def size(self) -> int:
        return self._size

    @property
    def nbytes(self) -> int:
        return self._size * self._dtype.itemsize

    @property
    def mode(self) -> str:
        """Execution mode (§9.1): "direct" (zero-copy), "resident" (kept on the GPU), "flux" (chunk by chunk,
        already in its destination) or "cpu"."""
        if self._view is not None:
            return "view"
        return self._handle.mode if self._handle is not None else "host"

    @property
    def zero_copy(self) -> bool:
        """Is the result computed directly in the NumPy array's memory (Direct mode)?"""
        return self.mode == "direct"

    # ── reading ──
    def numpy(self) -> np.ndarray:
        """Waits for the computation and returns the result as a NumPy array."""
        from ._tensor import _FUSION
        if _FUSION.tracing:
            _FUSION.note_use(self, ("read",))
        if self._view is not None:
            return self.contiguous().numpy()  # a copy: the view keeps following its base
        if not self._ready:
            with self._lock:
                if not self._ready:
                    if self._host is None:
                        self._host = np.empty(self._shape, dtype=self._dtype)
                    self._handle.read_into(self._host.ctypes.data)
                    self._ready = True
        if self._check is not None:
            self._check()
        return self._host

    @property
    def ready(self) -> bool:
        """Has the result already been read (no wait to expect)?"""
        return self._ready

    def __await__(self):
        """`await y`: waits for the computation and the read on a thread, then returns `y` (ready)."""
        return self._wait().__await__()

    async def _wait(self):
        if not self._ready:
            await asyncio.get_running_loop().run_in_executor(None, self.numpy)
        return self

    # ── operators: NumPy's, on the read result (§4.6) ──
    __hash__ = object.__hash__  # `==` compares values, but a gs.Array stays usable as a key (identity)

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        """`y + 1`, `np.exp(y)`, `np.maximum(y, 0)`…: arithmetic and math functions run on the array's device
        (with broadcasting) and return a gs.Array; the others (`y == 2`, `np.isnan(y)`…) read the result and let
        NumPy compute them on the host."""
        from . import _tensor

        if method == "__call__" and not kwargs:
            r = _tensor.ufunc_on_gpu(ufunc, inputs)
            if r is not None:
                return r

        def host(v):
            return v.numpy() if isinstance(v, Array) else v

        inputs = tuple(host(v) for v in inputs)
        if "out" in kwargs:
            kwargs["out"] = tuple(host(v) for v in kwargs["out"])
        r = getattr(ufunc, method)(*inputs, **kwargs)
        if method == "__call__" and not kwargs and ufunc.__name__ in _tensor.GPU_UFUNCS and isinstance(r, np.ndarray):
            # Computed on the host (cpu:0): same result type as on a GPU (f32 rather than float64).
            want = _tensor._numpy_result_type(ufunc, inputs)
            if want is not None and r.dtype != want.np:
                r = r.astype(want.np)
            return Array(None, r, self.device)
        return r

    # ── tensor operations (views, conversions) ──
    def reshape(self, *shape) -> "Array":
        """Same data, another shape (a view when possible)."""
        from . import _tensor

        return _tensor.reshape(self, shape[0] if len(shape) == 1 and isinstance(shape[0], (tuple, list)) else shape)

    def transpose(self, *axes) -> "Array":
        """Axes permuted (reversed by default): a view, no copy."""
        from . import _tensor

        return _tensor.transpose(self, axes[0] if len(axes) == 1 and isinstance(axes[0], (tuple, list)) else (axes or None))

    permute = transpose

    @property
    def T(self) -> "Array":
        return self.transpose()

    def broadcast_to(self, shape) -> "Array":
        from . import _tensor

        return _tensor.broadcast_to(self, shape)

    def astype(self, dtype) -> "Array":
        """Conversion on the device (`y.astype(gs.bf16)`, `y.astype(np.int32)`…)."""
        from . import _tensor

        return _tensor.astype(self, dtype)

    def contiguous(self) -> "Array":
        """A gs.Array with its own contiguous memory (copies a view on the device)."""
        from . import _tensor

        return _tensor.contiguous(self)

    def copy(self) -> "Array":
        from . import _tensor

        return _tensor.elementwise("a0", [self], _tensor.operand(self).dtype)

    def __float__(self) -> float:
        return float(self.numpy())

    def __int__(self) -> int:
        return int(self.numpy())

    # ── interoperability ──
    def __dlpack__(self, *, stream=None, max_version=None, dl_device=None, copy=None):
        """DLPack export of the result in host memory (waits for the computation, no copy)."""
        host = self.numpy()
        kw = {k: v for k, v in (("max_version", max_version), ("dl_device", dl_device), ("copy", copy)) if v is not None}
        try:
            return host.__dlpack__(stream=stream, **kw)
        except TypeError:  # NumPy < 2: only `stream` is accepted
            return host.__dlpack__(stream=stream)

    def __dlpack_device__(self):
        return self._host.__dlpack_device__() if self._host is not None else (1, 0)

    def save(self, path) -> None:
        """Writes the result to a .npy file (np.load reads it back). A result kept on the GPU is
        copied back chunk by chunk straight into the file, without a full copy in RAM."""
        mm = np.lib.format.open_memmap(path, mode="w+", dtype=self.dtype, shape=self.shape)
        if self._ready or mm.size == 0:
            mm[...] = self._host
        else:
            with self._lock:
                if self._ready:
                    mm[...] = self._host
                else:
                    self._handle.read_into(mm.ctypes.data)
        mm.flush()
        del mm
        if self._check is not None:
            self._check()

    def __array__(self, dtype=None, copy=None):
        a = self.numpy()
        if dtype is not None and np.dtype(dtype) != a.dtype:
            return a.astype(dtype)
        return a.copy() if copy else a

    def __len__(self) -> int:
        if not self._shape:
            raise TypeError("len() of unsized object")
        return self._shape[0]

    def __getitem__(self, key):
        """`y[2:5]`, `y[:, 0]`, `y[..., None]`: a view on the device (no copy); `y[3, 1]`: the value (read).
        Indexing with arrays (advanced indexing): NumPy, after reading."""
        from . import _tensor

        r = _tensor.getitem(self, key)
        return self.numpy()[key] if r is None else r

    def __setitem__(self, key, value) -> None:
        """`y[1:, 0] = v`: in place, on the device (basic indexing; `v` broadcast to the region)."""
        from . import _tensor

        _tensor.setitem(self, key, value)

    def __iter__(self):
        return iter(self.numpy())

    # ── reductions along axes: on the device ──
    def sum(self, axis=None, keepdims=False):
        from . import _tensor

        return _tensor.reduce(self, "sum", axis, keepdims)

    def mean(self, axis=None, keepdims=False):
        from . import _tensor

        return _tensor.reduce(self, "mean", axis, keepdims)

    def min(self, axis=None, keepdims=False):
        from . import _tensor

        return _tensor.reduce(self, "min", axis, keepdims)

    def max(self, axis=None, keepdims=False):
        from . import _tensor

        return _tensor.reduce(self, "max", axis, keepdims)

    def argmax(self, axis=None, keepdims=False):
        """Index of the maximum (int32; flattened index with axis=None), first one on ties."""
        from . import _tensor

        return _tensor.reduce(self, "argmax", axis, keepdims)

    def argmin(self, axis=None, keepdims=False):
        from . import _tensor

        return _tensor.reduce(self, "argmin", axis, keepdims)

    def norm(self, axis=None, keepdims=False):
        """Euclidean norm (L2)."""
        from . import _tensor

        return _tensor.reduce(self, "norm", axis, keepdims)

    def std(self, axis=None, keepdims=False, ddof=0):
        from . import _tensor

        return _tensor.std(self, axis, keepdims, ddof)

    def __repr__(self) -> str:
        body = np.array2string(self.numpy(), separator=", ", prefix="gs.Array(")
        return f"gs.Array({body}, dtype={self.dtype}, device='{self.device}')"

    def __str__(self) -> str:
        return str(self.numpy())


class Results(tuple):
    """Outputs of a kernel with several outputs: a tuple of gs.Array, awaitable in one go
    (`mean, std = await stats(x)`)."""

    __slots__ = ()

    def __await__(self):
        return self._wait().__await__()

    async def _wait(self):
        await asyncio.gather(*self)
        return self
