"""gs.compile: capture once, replay in a single submission.

The first call of a compiled function runs it normally while the device records every launch and copy
(wgpu: Metal, Vulkan, DX12). Later calls with the same input shapes and dtypes do not run the Python code:
they copy the new inputs into the captured ones, replay the recorded commands in one GPU submission (the
launches share compute passes), and return the same output arrays, now holding the new results.

What is frozen at capture time (as in a CUDA graph):
  - everything that is not an array argument: Python scalars, closure arrays and module attributes are read
    once (pass the values that change as arrays: parameters updated out of place, masks, random draws);
  - Python control flow: a branch taken on a value read from the device (`float(x)`, `x.numpy()`) during the
    capture is taken again on every replay. Such reads are counted (`graph.host_reads`) and warned about.

Outputs are overwritten by the next call: copy them (`gs.nn.to_device(y)`) to keep one. A change of input
shape, dtype or scalar argument captures a new graph (kept as well).
"""

from __future__ import annotations

import functools
import warnings

import numpy as np

from . import _core
from ._array import Array
from ._device import resolve

__all__ = ["compile", "Compiled"]


def _walk(x, f):
    """Applies `f` to every gs.Array of a nested structure (tuple, list, dict, autograd Tensor)."""
    from .autograd import Tensor
    if isinstance(x, Array):
        f(x)
    elif isinstance(x, Tensor):
        _walk(x.data, f)
        if x.grad is not None:
            _walk(x.grad, f)
    elif isinstance(x, (tuple, list)):
        for v in x:
            _walk(v, f)
    elif isinstance(x, dict):
        for v in x.values():
            _walk(v, f)


def _stale(a: Array) -> None:
    """The replay rewrote the array on the device: the next read must not reuse a previous host copy."""
    if a._view is not None:
        _stale(a._view[0])
    elif a._handle is not None:
        a._ready = False


def _dense(a: Array) -> Array:
    """A contiguous device array without view (its buffer is what the graph reads or receives)."""
    from . import _tensor
    if a._handle is None or a._view is not None:
        return _tensor.copy_array(a)
    return a


class _Entry:
    __slots__ = ("graph", "inputs", "out")

    def __init__(self, graph, inputs, out):
        self.graph, self.inputs, self.out = graph, inputs, out


class Compiled:
    """A function captured on first call and replayed afterwards (see `gs.compile`)."""

    def __init__(self, fn, device=None, strict=False, fuse=False):
        functools.update_wrapper(self, fn)
        self.fn = fn
        self.device = device
        self.strict = strict
        self.fuse = fuse
        self._graphs: dict = {}

    @staticmethod
    def _key(args):
        key = []
        for a in args:
            if isinstance(a, (Array, np.ndarray)):     # a NumPy array is the device array it becomes
                key.append(("a", tuple(a.shape), a.dtype.str))
            else:
                key.append(("s", type(a).__name__, a))
        return tuple(key)

    def __call__(self, *args):
        args = tuple(_host_input(a) if isinstance(a, np.ndarray) else a for a in args)
        key = self._key(args)
        entry = self._graphs.get(key)
        if entry is None:
            if any(isinstance(a, np.ndarray) for a in args):
                from .nn import to_device
                args = tuple(to_device(a, self.device) if isinstance(a, np.ndarray) else a for a in args)
            entry = self._graphs[key] = self._capture(args)
        else:
            pairs = []
            for a, ph in zip(args, entry.inputs):
                # An output of the graph passed back as the same input (a value left unchanged) is already in place.
                if ph is None or a is ph:
                    continue
                if isinstance(a, np.ndarray):    # host data: written into the graph's input, no kernel
                    if a.nbytes:
                        _core.write(ph._handle, a.ctypes.data, a.nbytes)
                else:
                    pairs.append((_dense(a)._handle, ph._handle))
            entry.graph.replay(pairs)
            _walk(entry.out, _stale)
        return entry.out

    def _capture(self, args):
        dev = resolve(self.device if self.device is not None else next(
            (a.device for a in args if isinstance(a, Array) and a._handle is not None), None))
        # The graph reads its own copy of each array argument: later calls copy their inputs there.
        inputs = [_copy(a) if isinstance(a, Array) else None for a in args]
        call_args = [ph if ph is not None else a for a, ph in zip(args, inputs)]
        from . import _tensor
        fusion = _tensor._FUSION
        if self.fuse:
            # First pass (normal run): which element-wise results have a single element-wise use.
            fusion.reset()
            fusion.tracing = True
            fusion.trace = {"exprs": [], "producer": {}, "uses": {}}
            try:
                first = self.fn(*call_args)
                _walk(first, lambda a: fusion.note_use(a, ("out",)))
                fusion.tracing = False
                fusion.make_plan()
            except BaseException:
                fusion.reset()
                raise
            del first
        _core.begin_capture(dev)
        try:
            if self.fuse:
                fusion.active, fusion.counter = True, 0
            out = self.fn(*call_args)
            fusion.active = False
            _walk(out, lambda a: a._handle)      # deferred outputs are computed inside the graph
            _tensor.force_pending()              # and the deferred arrays still referenced (saved state…)
        except BaseException:
            fusion.reset()
            _core.end_capture(dev)  # the partial graph is dropped
            raise
        finally:
            if self.fuse:
                fusion.reset()
        graph = _core.end_capture(dev)
        if graph.host_reads:
            msg = (f"gs.compile({getattr(self.fn, '__name__', 'fn')}): {graph.host_reads} read(s) from the device "
                   "during the capture; values read there are frozen in the replay")
            if self.strict:
                raise RuntimeError(msg)
            warnings.warn(msg, stacklevel=3)
        return _Entry(graph, inputs, out)

    @property
    def graphs(self):
        """Captured graphs, by argument signature (dispatches, copies, owned_bytes, host_reads)."""
        return {k: e.graph for k, e in self._graphs.items()}

    def reset(self) -> None:
        """Forgets the captured graphs (their device memory is released)."""
        self._graphs.clear()


def _host_input(a: np.ndarray) -> np.ndarray:
    """A NumPy argument as the device would hold it (f64 → f32, as gs.nn.to_device), contiguous."""
    return np.ascontiguousarray(a, np.float32 if a.dtype == np.float64 else None)


def _copy(a: Array) -> Array:
    from . import _tensor
    return _tensor.copy_array(a)


def compile(fn=None, *, device=None, strict: bool = False, fuse: bool = False):
    """`gs.compile(fn)` or `@gs.compile`: captures `fn` on its first call, replays it afterwards.

    `fuse=True`: chains of element-wise operations with an f32 result become single kernels (fewer launches and
    memory passes). The first call then runs `fn` twice: a normal run that records which results have a single
    element-wise use, then the capture, where only those are fused (nothing is computed twice). The results may
    differ from the normal run in the last bits (the compiler can contract a·b + c into one fused multiply-add).

    `fn` takes gs.Array arguments (and Python scalars, part of the signature) and returns arrays (any nesting
    of tuples, lists, dicts). NumPy arguments are accepted too: on a replay they are written straight into the
    graph's inputs (no kernel, no extra buffer), the cheapest way to pass small per-call data such as random
    draws. Arrays used without being arguments are read once, at capture time. `strict`:
    error instead of a warning when the capture reads a value back from the device. wgpu devices only.
    """
    if fn is None:
        return lambda f: Compiled(f, device, strict, fuse)
    return Compiled(fn, device, strict, fuse)
