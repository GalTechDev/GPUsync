"""Tensor layer on the GPU: views, broadcasting, element-wise operations, reductions along axes, assembly
(cat, stack, pad), indexing (gather, scatter, one_hot, where) and writes into views.

Every operation is a GPUsync kernel generated from a template, for the rank and the types of the call
(compiled once, then cached). Operands are read through an offset and strides passed as scalars: a view
(slice, transposition, broadcast) is never copied to be read.
"""

import functools
import itertools
import linecache
import math
import re
import weakref

import numpy as np

from ._array import Array
from ._types import BY_NUMPY, DType, bf16 as _bf16, f32, f64, i32

_COUNTER = itertools.count()
_FLOAT_RESULT = {"f32", "f64", "f16", "bf16"}


# ───────────────────────────── generated kernels ─────────────────────────────


def _jit(src: str, name: str, **options):
    """Kernel from generated source (registered in linecache, so that the frontend reads it as a file)."""
    import gpusync as gs

    from ._kernel import kernel

    fname = f"<gpusync-generated-{next(_COUNTER)}>"
    linecache.cache[fname] = (len(src), None, src.splitlines(True), fname)
    ns = {"gs": gs, "__name__": "gpusync._generated"}
    exec(compile(src, fname, "exec"), ns)
    return kernel(**options)(ns[name]) if options else kernel(ns[name])


def _t(dt: DType) -> str:
    return f"gs.{dt.name}"


# ───────────────────────────── operands ─────────────────────────────


class _Operand:
    """An array read through (flat buffer, offset, strides in elements), or a Python number."""

    __slots__ = ("flat", "dtype", "shape", "strides", "offset", "scalar", "device")

    def __init__(self, flat=None, dtype=None, shape=(), strides=(), offset=0, scalar=None, device=None):
        self.flat, self.dtype, self.shape, self.strides = flat, dtype, tuple(shape), tuple(strides)
        self.offset, self.scalar, self.device = offset, scalar, device


def _c_strides(shape):
    s, out = 1, []
    for n in reversed(shape):
        out.append(s)
        s *= n
    return tuple(reversed(out))


def _flat_array(a: Array) -> "Array | np.ndarray":
    """The memory of a contiguous gs.Array as a 1-D array (same buffer)."""
    if a._ready:
        return a._host.reshape(-1)
    return Array(a._handle, None, a.device, shape=(a.size,), dtype=a.dtype)


def _dtype(np_dtype) -> DType:
    dt = BY_NUMPY.get(np.dtype(np_dtype))
    if dt is None:
        raise TypeError(f"gpusync: arrays of type {np.dtype(np_dtype)} are not supported on the GPU")
    return dt


def operand(x) -> _Operand:
    if isinstance(x, (bool, int, float, np.number)) and np.ndim(x) == 0 and not isinstance(x, np.ndarray):
        return _Operand(scalar=x)
    if isinstance(x, Array):
        if x._view is not None:
            base, offset, strides = x._view
            return _Operand(_flat_array(base), _dtype(x.dtype), x.shape, strides, offset, device=x.device)
        # An array already in host memory does not choose the device: the others do.
        return _Operand(_flat_array(x), _dtype(x.dtype), x.shape, _c_strides(x.shape), 0,
                        device=None if x._ready else x.device)
    a = np.asarray(x)
    if a.dtype == np.bool_:
        a = a.astype(np.int32)
    if a.dtype == np.float64 and not isinstance(x, np.ndarray):
        a = a.astype(np.float32)  # lists of Python floats: f32, as literals in a kernel
    item = a.itemsize
    if a.size == 0 or any(s < 0 or s % item for s in a.strides):
        a = np.ascontiguousarray(a)
    extent = 1 + sum((n - 1) * s // item for n, s in zip(a.shape, a.strides)) if a.size else 0
    flat = np.lib.stride_tricks.as_strided(a, shape=(max(extent, 1),), strides=(item,), writeable=False)
    return _Operand(flat, _dtype(a.dtype), a.shape, tuple(s // item for s in a.strides), 0)


def broadcast_shapes(*shapes):
    return tuple(np.broadcast_shapes(*shapes))


def _aligned(op: _Operand, shape):
    """Strides of `op` broadcast to `shape` (0 on broadcast axes)."""
    pad = len(shape) - len(op.shape)
    st = [0] * pad + list(op.strides)
    sh = [1] * pad + list(op.shape)
    return tuple(0 if sh[k] == 1 and shape[k] != 1 else st[k] for k in range(len(shape)))


def _device(ops, device=None):
    from ._device import resolve

    if device is None:
        device = next((o.device for o in ops if o.device is not None), None)
    return resolve(device)


def _dims(shape, prefix="n"):
    """Sizes of the dimensions declared without an array (`@gs.kernel(dims=…)`): {"n0": …, "n1": …}."""
    return {f"{prefix}{d}": int(n) for d, n in enumerate(shape)}


def _dim_names(rank, prefix="n"):
    return tuple(f"{prefix}{d}" for d in range(rank))


def _index_line(rank):
    names = [f"i{k}" for k in range(rank)]
    return f"    {', '.join(names)} = gs.index()\n"


def _addr(k, rank):
    return " + ".join([f"o{k}"] + [f"i{d} * t{k}_{d}" for d in range(rank)])


# ───────────────────────────── element-wise ─────────────────────────────


@functools.cache
def _ew_kernel(expr: str, in_types: tuple, scalar_types: tuple, out: DType, rank: int, casts: tuple):
    """out[i] = expr(v0, v1, …, c0, c1, …) over an output of rank `rank`."""
    params, body = [], [_index_line(rank)]
    for k, t in enumerate(in_types):
        params.append(f"x{k}: {_t(t)}[\"s{k}\"]")
    for k in range(len(in_types)):
        params.append(f"o{k}: gs.i32")
        params += [f"t{k}_{d}: gs.i32" for d in range(rank)]
        read = f"x{k}[{_addr(k, rank)}]"
        body.append(f"    v{k} = {'gs.f32(' + read + ')' if casts[k] else read}\n")
    params += [f"c{k}: {_t(t)}" for k, t in enumerate(scalar_types)]
    dims = ", ".join(f'"n{d}"' for d in range(rank))
    name = "tensor_ew"
    src = f"def {name}({', '.join(params)}) -> {_t(out)}[{dims}]:\n" + "".join(body) + f"    return {expr}\n"
    return _jit(src, name, dims=_dim_names(rank))


def _access_kind(op: "_Operand", shape) -> tuple:
    """How an operand is read at flat cell f of an output of shape `shape`: ("flat",) if it has the output's
    C strides (index f), ("tail", m) if it is contiguous over the last axes and broadcast over the leading ones
    (index f % m), otherwise ("nd",) (unravel f into indices)."""
    st = _aligned(op, shape)
    cs = _c_strides(shape)
    if st == cs:
        return ("flat",)
    for lead in range(1, len(shape)):
        if all(s == 0 for s in st[:lead]) and st[lead:] == _c_strides(shape[lead:]):
            return ("tail", int(math.prod(shape[lead:])))
    return ("nd",)


@functools.cache
def _ew_kernel_bf16_pairs(expr: str, in_types: tuple, scalar_types: tuple, rank: int, casts: tuple,
                          kinds: tuple = None):
    """bf16 output, two cells per thread: cells 2w and 2w + 1 (flat, row-major order) are computed and their
    bf16 bits written as one u32 word. The generic path writes each 16-bit half with two atomics (a word is
    shared by two threads); here no word is shared. Operands read at the flat index (or modulo their size when
    broadcast over the leading axes) skip the unravelling of the index (integer divisions)."""
    kinds = kinds or tuple(("nd",) for _ in in_types)
    params = []
    for k, t in enumerate(in_types):
        params.append(f"x{k}: {_t(t)}[\"s{k}\"]")
    for k in range(len(in_types)):
        params.append(f"o{k}: gs.i32")
        params += [f"t{k}_{d}: gs.i32" for d in range(rank)]
    params += [f"c{k}: {_t(t)}" for k, t in enumerate(scalar_types)]
    params += [f"n{d}: gs.i32" for d in range(rank)]
    params += [f"m{k}: gs.i32" for k in range(len(in_types))]
    body = ["    w = gs.index()\n"]
    nd = any(kd[0] == "nd" for kd in kinds)
    for h in range(2):
        body.append(f"    f = w * 2 + {h}\n")
        if nd:
            body.append("    rem = f\n")
            for d in reversed(range(rank)):
                if d == 0:
                    body.append("    i0 = rem\n")
                else:
                    body.append(f"    i{d} = rem % n{d}\n")
                    body.append(f"    rem = rem // n{d}\n")
        for k in range(len(in_types)):
            if kinds[k][0] == "flat":
                read = f"x{k}[o{k} + f]"
            elif kinds[k][0] == "tail":
                read = f"x{k}[o{k} + f % m{k}]"
            else:
                read = f"x{k}[{_addr(k, rank)}]"
            body.append(f"    v{k} = {'gs.f32(' + read + ')' if casts[k] else read}\n")
        body.append(f"    b = gs.bitcast(gs.f32({expr}), gs.u32)\n")
        body.append(f"    h{h} = (b + gs.u32(32767) + ((b >> gs.u32(16)) & gs.u32(1))) >> gs.u32(16)\n")
        body.append(f"    if (b & gs.u32(2147483647)) > gs.u32(2139095040):\n")
        body.append(f"        h{h} = (b >> gs.u32(16)) | gs.u32(64)\n")
    body.append("    return h0 | (h1 << gs.u32(16))\n")
    src = f"def tensor_ew_bf16({', '.join(params)}) -> gs.u32[\"nw\"]:\n" + "".join(body)
    return _jit(src, "tensor_ew_bf16", dims=("nw",))


# ───────────────────────────── element-wise fusion (gs.compile(fuse=True)) ─────────────────────────────
# While `_FUSION.active`, an element-wise operation with an f32 result is not launched: it returns a deferred
# array holding its expression and arguments (`Array._lazy`). An element-wise operation that receives a deferred
# array inlines its expression into its own, so a chain of them becomes a single kernel. Any other use (another
# kernel, a view, a read) reads `Array._handle`, which computes the deferred array first: the rest of the library
# is unchanged. A deferred argument used twice by the same expression is computed once on its own (no
# duplicated work), and expressions stay bounded (arrays, length).

class _FusionState:
    """Element-wise fusion in two passes (gs.compile(fuse=True)):

    1. `tracing`: a normal run numbers the element-wise calls and records every use of their results (by another
       element-wise call, any other kernel, a read, the function's outputs);
    2. `active` with `plan`: during the capture, the result of call i is deferred only if its single use is an
       element-wise call, which inlines it: nothing is computed twice. If the calls stop matching the first
       pass, deferral stops for the rest of the capture (the deferred arrays are computed on demand)."""

    def __init__(self):
        self.active = False
        self.tracing = False
        self.in_ew = False       # inside elementwise's own launch (its arguments are counted there)
        self.counter = 0
        self.plan = None         # call number -> (expression, deferrable)
        self.trace = None        # pass 1: {"exprs": [...], "producer": {handle id: call}, "uses": {call: [...]}}
        self.pending = []        # weak references to the deferred arrays of the current scope

    def reset(self):
        self.active = self.tracing = self.in_ew = False
        self.counter = 0
        self.plan = self.trace = None
        self.pending = []

    def note_use(self, a, kind):
        """Pass 1: `a` (an array, or a view of one) is used by `kind` (("ew", call), ("k",), ("read",)…)."""
        if not isinstance(a, Array):
            return
        base = a._view[0] if a._view is not None else a
        h = base._h
        if h is None:
            return
        p = self.trace["producer"].get(id(h))
        if p is not None:
            self.trace["uses"].setdefault(p, []).append(kind)

    def make_plan(self):
        exprs, uses = self.trace["exprs"], self.trace["uses"]
        plan = {}
        for i, (expr, out) in enumerate(exprs):
            u = uses.get(i, [])
            plan[i] = (expr, out == "f32" and len(u) == 1 and u[0][0] == "ew")
        self.plan, self.trace = plan, None


def _base_handle_id(a):
    base = a._view[0] if a._view is not None else a
    return id(base._h) if base._h is not None else None


_FUSION = _FusionState()
_FUSE_MAX_ARRAYS = 10
_FUSE_MAX_EXPR = 600
_FUSE_DTYPES = {np.dtype(np.float32)} | ({np.dtype(_bf16.np)} if np.dtype(_bf16.np) != np.dtype(np.uint16) else set())
_A_RE = re.compile(r"\ba(\d+)\b")


def _fusable_arg(a) -> bool:
    if isinstance(a, Array):
        return a._lazy is not None or (np.dtype(a.dtype) in _FUSE_DTYPES and a.device != "cpu:0")
    return isinstance(a, (float, int)) and not isinstance(a, bool)


def _inline_lazy(expr: str, args):
    """`expr` and `args` with the deferred arguments' expressions inlined (when within bounds)."""
    if not any(isinstance(a, Array) and a._lazy is not None for a in args):
        return expr, args
    uses = {}
    for m in _A_RE.finditer(expr):
        uses[int(m.group(1))] = uses.get(int(m.group(1)), 0) + 1
    new_args, index_of, sub = [], {}, {}

    def add(a):
        if isinstance(a, Array):
            key = id(a)
            if key not in index_of:
                index_of[key] = len(new_args)
                new_args.append(a)
            return index_of[key]
        new_args.append(a)
        return len(new_args) - 1

    for k, a in enumerate(args):
        lz = a._lazy if isinstance(a, Array) else None
        if lz is not None and uses.get(k, 0) == 1 and sum(1 for b in args if b is a) == 1:
            pexpr, pargs, _ = lz
            m = [add(pa) for pa in pargs]
            sub[k] = "(" + _A_RE.sub(lambda mm: f"a{m[int(mm.group(1))]}", pexpr) + ")"
        else:
            sub[k] = f"a{add(a)}"
    fused = _A_RE.sub(lambda mm: sub[int(mm.group(1))], expr)
    n_arrays = sum(1 for a in new_args if isinstance(a, Array))
    if n_arrays > _FUSE_MAX_ARRAYS or len(fused) > _FUSE_MAX_EXPR:
        return expr, list(args)      # too large: the deferred arguments are computed on their own
    return fused, new_args


def _force_lazy(x: Array) -> None:
    """Computes a deferred array (its arguments too, recursively through `_handle`)."""
    expr, args, dt = x._lazy
    x._lazy = None
    active = _FUSION.active
    _FUSION.active = False
    try:
        r = elementwise(expr, args, dt, _internal=True)
    finally:
        _FUSION.active = active
    x._h, x._host, x._ready = r._h, None, False


def force_pending() -> None:
    """Computes the deferred arrays of the scope that are still referenced (end of a gs.compile capture)."""
    for ref in _FUSION.pending:
        x = ref()
        if x is not None and x._lazy is not None:
            _force_lazy(x)
    _FUSION.pending.clear()


def elementwise(expr: str, args, out_dtype: DType, *, device=None, float_inputs=False, _internal=False) -> Array:
    """Runs `expr` (DSL expression of v0… for the arrays, c0… for the numbers, in order) element by element
    over the broadcast shape of the arrays."""
    F = _FUSION
    if F.tracing and not _internal:
        call = F.counter
        F.counter += 1
        F.trace["exprs"].append((expr, out_dtype.name))
        for a in args:
            F.note_use(a, ("ew", call))
        F.in_ew = True
        try:
            r = _elementwise(expr, args, out_dtype, device, float_inputs)
        finally:
            F.in_ew = False
        F.trace["producer"][id(r._h)] = call
        return r
    if F.active and not _internal:
        call = F.counter
        F.counter += 1
        entry = F.plan.get(call) if F.plan is not None else None
        if entry is None or entry[0] != expr:
            F.plan = None                      # the calls no longer match the first pass: stop deferring
        defer = F.plan is not None and entry[1]
        # float_inputs only converts integer arrays: fusable arguments are all floating-point already.
        if out_dtype.name in ("f32", "bf16") and all(_fusable_arg(a) for a in args):
            expr, args = _inline_lazy(expr, args)
            if defer:
                out = _deferred(expr, args, out_dtype, device)
                if out is not None:
                    return out
    return _elementwise(expr, args, out_dtype, device, float_inputs)


def _deferred(expr, args, out_dtype, device):
    """A deferred f32 result of `expr` (None when it cannot be deferred)."""
    arrays = [a for a in args if isinstance(a, Array)]
    if out_dtype.name != "f32" or not arrays or (device is not None and any(a.device != device for a in arrays)):
        return None
    shape = broadcast_shapes(*[a.shape for a in arrays])
    dev = arrays[0].device
    if any(a.device != dev for a in arrays) or math.prod(shape or (1,)) == 0:
        return None
    out = Array(None, None, dev, shape=shape, dtype=np.float32)
    out._ready = False
    out._lazy = (expr, list(args), out_dtype)
    _FUSION.pending.append(weakref.ref(out))
    return out


def _elementwise(expr, args, out_dtype, device, float_inputs):
    ops = [operand(a) for a in args]
    arrays = [o for o in ops if o.scalar is None]
    shape = broadcast_shapes(*[o.shape for o in arrays]) if arrays else ()
    rank_shape = shape or (1,)
    dev = _device(arrays, device)
    # Rename the placeholders: arrays first (v), numbers second (c), in the order of `args`.
    va, ca, mapping = 0, 0, {}
    for k, o in enumerate(ops):
        if o.scalar is None:
            mapping[f"a{k}"] = f"v{va}"
            va += 1
        else:
            mapping[f"a{k}"] = f"c{ca}"
            ca += 1
    for key in sorted(mapping, key=len, reverse=True):
        expr = expr.replace(key, mapping[key])
    scalar_types = tuple(_scalar_type(o.scalar, out_dtype) for o in ops if o.scalar is not None)
    casts = tuple(float_inputs and o.dtype.name not in _FLOAT_RESULT for o in arrays)
    total = math.prod(rank_shape)
    if out_dtype.name == "bf16" and arrays and total % 2 == 0 and total > 0:
        kinds = tuple(_access_kind(o, rank_shape) for o in arrays)
        k = _ew_kernel_bf16_pairs(expr, tuple(o.dtype for o in arrays), scalar_types, len(rank_shape), casts,
                                  tuple((kd[0],) for kd in kinds))
        call = [o.flat for o in arrays]
        for o in arrays:
            call.append(o.offset)
            call += list(_aligned(o, rank_shape) if shape else (0,))
        call += [o.scalar for o in ops if o.scalar is not None]
        call += [int(n) for n in rank_shape]
        call += [kd[1] if kd[0] == "tail" else 1 for kd in kinds]
        words = k(*call, device=dev, dims={"nw": total // 2})
        return Array(words._handle, None, words.device, shape=tuple(shape) or (1,), dtype=out_dtype.np) \
            if shape else Array(words._handle, None, words.device, shape=(1,), dtype=out_dtype.np)
    k = _ew_kernel(expr, tuple(o.dtype for o in arrays), scalar_types, out_dtype, len(rank_shape), casts)
    call = [o.flat for o in arrays]
    for o in arrays:
        call.append(o.offset)
        call += list(_aligned(o, rank_shape) if shape else (0,))
    call += [o.scalar for o in ops if o.scalar is not None]
    r = k(*call, device=dev, dims=_dims(rank_shape))
    return reshape(r, shape) if shape != rank_shape else r


def _scalar_type(v, out: DType) -> DType:
    if isinstance(v, (bool, np.bool_)):
        return i32
    if isinstance(v, (int, np.integer)) and out.name not in _FLOAT_RESULT:
        return out
    return f64 if out == f64 else f32


_UNARY = {
    "negative": "-a0", "positive": "a0", "absolute": "abs(a0)", "exp": "gs.exp(a0)", "exp2": "gs.exp2(a0)",
    "log": "gs.log(a0)", "log2": "gs.log2(a0)", "log1p": "gs.log1p(a0)", "expm1": "gs.expm1(a0)",
    "sqrt": "gs.sqrt(a0)", "square": "a0 * a0", "reciprocal": "1.0 / a0", "sin": "gs.sin(a0)",
    "cos": "gs.cos(a0)", "tan": "gs.tan(a0)", "tanh": "gs.tanh(a0)", "floor": "gs.floor(a0)",
    "ceil": "gs.ceil(a0)",
}
_BINARY = {
    "add": "a0 + a1", "subtract": "a0 - a1", "multiply": "a0 * a1", "true_divide": "a0 / a1",
    "divide": "a0 / a1", "floor_divide": "a0 // a1", "remainder": "a0 % a1", "power": "a0 ** a1",
    "maximum": "gs.max(a0, a1)", "minimum": "gs.min(a0, a1)", "arctan2": "gs.atan2(a0, a1)",
}
GPU_UFUNCS = set(_UNARY) | set(_BINARY)
_FLOAT_FUNCS = {"exp", "exp2", "log", "log2", "log1p", "expm1", "sqrt", "sin", "cos", "tan", "tanh",
                "true_divide", "divide", "power", "arctan2", "reciprocal"}


def _numpy_result_type(ufunc, args):
    """Type NumPy would give, mapped to GPUsync's (float64 only if an operand is float64); cached by the
    operands' types (Python numbers: by their kind)."""
    key = (ufunc, tuple(np.dtype(a.dtype) if isinstance(a, (Array, np.ndarray)) else type(a) for a in args))
    hit = _RESULT_TYPES.get(key)
    if hit is None:
        hit = _RESULT_TYPES[key] = _numpy_result_type_uncached(ufunc, args)
    return hit


_RESULT_TYPES: dict = {}


def _numpy_result_type_uncached(ufunc, args):
    samples = [np.ones(1, a.dtype) if isinstance(a, (Array, np.ndarray)) else a for a in args]
    with np.errstate(all="ignore"):
        dt = np.dtype(ufunc(*samples).dtype)
    has64 = any(isinstance(a, (Array, np.ndarray)) and np.dtype(a.dtype) == np.float64 for a in args)
    if dt == np.float64 and not has64:
        dt = np.dtype(np.float32)
    if dt == np.int64 and not any(isinstance(a, (Array, np.ndarray)) and np.dtype(a.dtype) == np.int64 for a in args):
        dt = np.dtype(np.int32)
    return BY_NUMPY.get(dt)


def ufunc_on_gpu(ufunc, args):
    """`ufunc(*args)` on the GPU, or None if it is not supported there (the caller falls back to NumPy)."""
    name = ufunc.__name__
    expr = _UNARY.get(name) if len(args) == 1 else _BINARY.get(name) if len(args) == 2 else None
    if expr is None:
        return None
    for a in args:
        if isinstance(a, (Array, np.ndarray)) and np.dtype(a.dtype) not in BY_NUMPY:
            return None
    out = _numpy_result_type(ufunc, args)
    if out is None:
        return None
    if name in ("floor", "ceil", "remainder", "floor_divide") and out.name in _FLOAT_RESULT and any(
            isinstance(a, (Array, np.ndarray)) and np.dtype(a.dtype).kind in "iu" for a in args):
        return None
    if all(not isinstance(a, Array) or a.device == "cpu:0" for a in args):
        return None  # nothing on a GPU: NumPy is faster than the interpreter
    return elementwise(expr, args, out, float_inputs=name in _FLOAT_FUNCS or out.name in _FLOAT_RESULT)


def astype(x, dtype) -> Array:
    """Conversion to `dtype` (gs.f32…, or a NumPy type), on the GPU (float → integer: truncation)."""
    to = dtype if isinstance(dtype, DType) else _dtype(dtype)
    src = operand(x).dtype
    if to.name in ("f16", "bf16"):
        expr = "gs.f32(a0)" if src == f64 else "a0"  # written rounded to nearest even
    elif to == src:
        expr = "a0"
    else:
        expr = f"gs.{to.name}(a0)"
    return elementwise(expr, [x], to)


def empty(shape, dtype=f32, device=None) -> Array:
    """An array of `shape` on the device, contents undefined: the destination of a kernel that writes it whole
    (`@gs.kernel(native_writes=…)`). In host memory (zeros) on cpu:0. During gs.compile, taken from the graph's
    memory like any intermediate result."""
    from . import _core
    from ._device import resolve

    to = dtype if isinstance(dtype, DType) else _dtype(dtype)
    shape = (int(shape),) if np.ndim(shape) == 0 else tuple(int(d) for d in shape)
    dev = resolve(device)
    n = math.prod(shape)
    if dev == "cpu:0" or n == 0:
        return Array(None, np.zeros(shape, to.np), dev)
    return Array(_core.empty(dev, to.name, n), None, dev, shape=shape, dtype=to.np)


def contiguous(x) -> Array:
    """A gs.Array with its own contiguous memory (copy of a view)."""
    if isinstance(x, Array) and x._view is None:
        return x
    return elementwise("a0", [x], operand(x).dtype)


def where(cond, a, b) -> Array:
    """`a` where `cond` is non-zero, `b` elsewhere (broadcast)."""
    ta = _dtype(np.result_type(*[np.ones(1, v.dtype) if hasattr(v, "dtype") else v for v in (a, b)]))
    if ta == f64 and not any(hasattr(v, "dtype") and np.dtype(v.dtype) == np.float64 for v in (a, b)):
        ta = f32
    return elementwise("a1 if a0 != 0 else a2", [cond, a, b], ta)


# ───────────────────────────── views ─────────────────────────────


def _view(base: Array, shape, strides, offset) -> Array:
    v = Array(None, None, base.device, shape=tuple(shape), dtype=base.dtype)
    v._ready = False
    v._view = (base, int(offset), tuple(int(s) for s in strides))
    return v


def _parts(x: Array):
    """(base array, strides, offset) of a gs.Array that is still on the device."""
    if x._view is not None:
        base, offset, strides = x._view
        return base, strides, offset
    return x, _c_strides(x.shape), 0


def _on_host(x: Array) -> bool:
    return x._ready and x._view is None


def reshape(x, shape) -> Array:
    """Same data, another shape: a view when the memory allows it, a copy otherwise."""
    size = x.size if isinstance(x, Array) else np.size(x)
    shape = tuple(int(s) for s in (shape if isinstance(shape, (tuple, list)) else (shape,)))
    if -1 in shape:
        known = math.prod(s for s in shape if s != -1)
        shape = tuple(size // known if s == -1 else s for s in shape)
    if math.prod(shape) != size:
        raise ValueError(f"cannot reshape an array of {size} elements into shape {shape}")
    if not isinstance(x, Array):
        return Array(None, np.asarray(x).reshape(shape), "cpu:0")
    if x._lazy is not None:
        if shape == x.shape:
            return x
        expr, args, dt = x._lazy
        if all(not isinstance(a, Array) or (a.shape == x.shape and a._view is None) for a in args):
            out = Array(None, None, x.device, shape=shape, dtype=x.dtype)    # still deferred: reshaped inputs
            out._ready = False
            out._lazy = (expr, [reshape(a, shape) if isinstance(a, Array) else a for a in args], dt)
            _FUSION.pending.append(weakref.ref(out))
            return out
    if _on_host(x):
        return Array(None, x._host.reshape(shape), x.device)
    if x._view is None:
        if shape == x.shape:
            return x
        return Array(x._handle, None, x.device, shape=shape, dtype=x.dtype)
    base, strides, offset = _parts(x)
    st = _reshape_strides(x.shape, strides, shape)
    if st is None:
        return reshape(contiguous(x), shape)
    return _view(base, shape, st, offset)


def _reshape_strides(old_shape, old_strides, new_shape):
    """Strides of a reshape without copy (NumPy's _attempt_nocopy_reshape), or None if a copy is needed."""
    if math.prod(old_shape) == 0:
        return None
    old = [(n, s) for n, s in zip(old_shape, old_strides) if n != 1]
    od, ost = [n for n, _ in old], [s for _, s in old]
    nd = list(new_shape)
    ns = [0] * len(nd)
    oi, oj, ni, nj = 0, 1, 0, 1
    while ni < len(nd) and oi < len(od):
        np_, op = nd[ni], od[oi]
        while np_ != op:
            if np_ < op:
                np_ *= nd[nj]
                nj += 1
            else:
                op *= od[oj]
                oj += 1
        for ok in range(oi, oj - 1):
            if ost[ok] != od[ok + 1] * ost[ok + 1]:
                return None
        ns[nj - 1] = ost[oj - 1]
        for nk in range(nj - 1, ni, -1):
            ns[nk - 1] = ns[nk] * nd[nk]
        ni, nj, oi, oj = nj, nj + 1, oj, oj + 1
    return tuple(ns)


def transpose(x, axes=None) -> Array:
    """Axes permuted (reversed by default): a view."""
    x = _as_array(x)
    axes = tuple(range(x.ndim))[::-1] if axes is None else tuple(a % x.ndim for a in axes)
    if sorted(axes) != list(range(x.ndim)):
        raise ValueError(f"transpose: axes {axes} are not a permutation of {x.ndim} axes")
    if _on_host(x):
        return Array(None, x._host.transpose(axes), x.device)
    base, strides, offset = _parts(x)
    return _view(base, [x.shape[a] for a in axes], [strides[a] for a in axes], offset)


def broadcast_to(x, shape) -> Array:
    """`x` repeated along new or length-1 axes (stride 0): a view."""
    x = _as_array(x)
    shape = tuple(shape)
    broadcast_shapes(x.shape, shape)
    if tuple(np.broadcast_shapes(x.shape, shape)) != shape:
        raise ValueError(f"cannot broadcast {x.shape} to {shape}")
    if _on_host(x):
        return Array(None, np.broadcast_to(x._host, shape), x.device)
    base, strides, offset = _parts(x)
    pad = len(shape) - x.ndim
    st = [0] * pad + [0 if x.shape[k] == 1 and shape[pad + k] != 1 else strides[k] for k in range(x.ndim)]
    return _view(base, shape, st, offset)


def getitem(x: Array, key):
    """Basic indexing (integers, slices, `...`, `None`): a view; a full integer index: the value (read)."""
    key = key if isinstance(key, tuple) else (key,)
    if any(isinstance(k, (list, np.ndarray, Array)) or (isinstance(k, bool)) for k in key):
        return None  # advanced indexing: NumPy, after reading
    if _on_host(x):
        r = x._host[key]
        return Array(None, r, x.device) if isinstance(r, np.ndarray) else r
    n_ell = sum(k is Ellipsis for k in key)
    if n_ell > 1:
        raise IndexError("an index can only have a single ellipsis ('...')")
    used = sum(1 for k in key if k is not None and k is not Ellipsis)
    if used > x.ndim:
        raise IndexError(f"too many indices for an array of {x.ndim} dimension(s)")
    if n_ell:
        i = key.index(Ellipsis)
        key = key[:i] + (slice(None),) * (x.ndim - used) + key[i + 1:]
    else:
        key = key + (slice(None),) * (x.ndim - used)
    base, strides, offset = _parts(x)
    shape, st, axis = [], [], 0
    for k in key:
        if k is None:
            shape.append(1)
            st.append(0)
            continue
        n = x.shape[axis]
        if isinstance(k, slice):
            start, stop, step = k.indices(n)
            length = len(range(start, stop, step))
            offset += start * strides[axis]
            shape.append(length)
            st.append(step * strides[axis])
        else:
            i = int(k)
            if not -n <= i < n:
                raise IndexError(f"index {i} is out of bounds for axis {axis} with size {n}")
            offset += (i % n) * strides[axis]
        axis += 1
    v = _view(base, shape, st, offset)
    if not shape:
        return contiguous(reshape(v, (1,))).numpy()[0]
    return v


def _as_array(x) -> Array:
    return x if isinstance(x, Array) else Array(None, np.asarray(x), "cpu:0")


# ───────────────────────────── reductions ─────────────────────────────

_RED_INIT = {"sum": "0", "sumsq": "0", "max": "-gs.inf", "min": "gs.inf"}


@functools.cache
def _red_kernel(op: str, tin: DType, tacc: DType, tout: DType, rout: int, nred: int, scale: bool, root: bool):
    """Partial reductions: out[p, i…] = reduce over the reduced coordinates k ≡ p (mod P) (flattened, last
    axis fastest). `scale`: × a factor at the end (mean); `root`: square root at the end (norm)."""
    idx = ", ".join(["p"] + [f"i{d}" for d in range(rout)])
    params = [f"x: {_t(tin)}[\"s\"]"]
    params += ["o: gs.i32"] + [f"t{d}: gs.i32" for d in range(rout)]
    params += [f"r{j}: gs.i32" for j in range(nred)] + [f"u{j}: gs.i32" for j in range(nred)]
    params += ["kk: gs.i32", "parts: gs.i32", f"f: {_t(f64 if tacc == f64 else f32)}"]
    is_int = tacc.name not in _FLOAT_RESULT
    arg = op in ("argmax", "argmin")
    if arg:
        init = "-gs.inf" if op == "argmax" else "gs.inf"
    elif is_int:
        init = {"sum": "0", "sumsq": "0", "max": "-2147483647 - 1", "min": "2147483647"}[op]
    else:
        init = "0.0" if op in ("sum", "sumsq") else _RED_INIT[op]
    acc_cast = f"gs.{tacc.name}({init})"
    lines = [f"    {idx} = gs.index()\n" if rout else "    p = gs.index()\n",
             "    off0 = " + " + ".join(["o"] + [f"i{d} * t{d}" for d in range(rout)]) + "\n",
             f"    acc = {acc_cast}\n", "    best = -1\n" if arg else "",
             "    for k in range(p, kk, parts):\n", "        q = k\n", "        off = off0\n"]
    for j in range(nred - 1, 0, -1):
        lines += [f"        off += (q % r{j}) * u{j}\n", f"        q = q // r{j}\n"]
    lines.append("        off += q * u0\n")
    read = "x[off]" if tin.name not in ("f16", "bf16") or not is_int else "x[off]"
    lines.append(f"        v = {read}\n")
    lines.append({
        "sum": "        acc += v\n", "sumsq": "        acc += v * v\n",
        "max": "        acc = gs.max(acc, v)\n", "min": "        acc = gs.min(acc, v)\n",
        "argmax": "        if v > acc or best < 0:\n            acc = v\n            best = k\n",
        "argmin": "        if v < acc or best < 0:\n            acc = v\n            best = k\n",
    }[op])
    res = "acc"
    if root:
        res = f"gs.sqrt({res})"
    if scale:
        res = f"{res} * f"
    dims = ", ".join(['"np"'] + [f'"n{d}"' for d in range(rout)])
    if arg:
        ret = f"-> ({_t(tacc)}[{dims}], gs.i32[{dims}]):\n"
        lines.append(f"    return {res}, best\n")
    else:
        ret = f"-> {_t(tout)}[{dims}]:\n"
        lines.append(f"    return {res}\n")
    src = f"def tensor_reduce({', '.join(params)}) " + ret + "".join(lines)
    return _jit(src, "tensor_reduce", dims=("np",) + _dim_names(rout))


@functools.cache
def _argred2_kernel(tv: DType, op: str, rout: int):
    """Second pass of argmax / argmin: the best of the P partials (smallest index on ties)."""
    idx = ", ".join(f"i{d}" for d in range(rout))
    dims_in = ", ".join(['"np"'] + [f'"n{d}"' for d in range(rout)])
    dims_out = ", ".join(f'"n{d}"' for d in range(rout))
    cmp = ">" if op == "argmax" else "<"
    sub = ", ".join(["p"] + [f"i{d}" for d in range(rout)])
    src = (f"def tensor_argreduce(v: {_t(tv)}[{dims_in}], ix: gs.i32[{dims_in}]) -> gs.i32[{dims_out}]:\n"
           f"    {idx} = gs.index()\n" if rout > 1 else
           f"def tensor_argreduce(v: {_t(tv)}[{dims_in}], ix: gs.i32[{dims_in}]) -> gs.i32[{dims_out}]:\n"
           f"    i0 = gs.index()\n")
    src += (f"    best = ix[0, {idx}]\n    bv = v[0, {idx}]\n"
            f"    for p in range(1, v.shape[0]):\n"
            f"        j = ix[{sub}]\n        w = v[{sub}]\n"
            f"        if j >= 0 and (best < 0 or w {cmp} bv or (w == bv and j < best)):\n"
            f"            best = j\n            bv = w\n"
            f"    return best\n")
    return _jit(src, "tensor_argreduce")


GROUP = 256


@functools.cache
def _red_group_kernel(op: str, tin: DType, tacc: DType, tout: DType, rout: int, nred: int, scale: bool, root: bool):
    """Reduction by groups of 256 threads: output (i…, p, lane); the group (i…, p) reduces the coordinates
    k = p·256 + lane + m·(P·256) (coalesced), then combines its 256 partials in shared memory (tree). Every
    lane returns the group's result; lane 0 is the one used."""
    arg = op in ("argmax", "argmin")
    ta = tacc.name
    idx = ", ".join([f"i{d}" for d in range(rout)] + ["p", "l"])
    params = [f"x: {_t(tin)}[\"s\"]", "o: gs.i32"] + [f"t{d}: gs.i32" for d in range(rout)]
    params += [f"r{j}: gs.i32" for j in range(nred)] + [f"u{j}: gs.i32" for j in range(nred)]
    params += ["kk: gs.i32", "parts: gs.i32", f"f: {_t(f64 if tacc == f64 else f32)}"]
    if arg:
        init = "-gs.inf" if op == "argmax" else "gs.inf"
    elif ta not in _FLOAT_RESULT:
        init = {"sum": "0", "sumsq": "0", "max": "-2147483647 - 1", "min": "2147483647"}[op]
    else:
        init = "0.0" if op in ("sum", "sumsq") else _RED_INIT[op]
    L = [f"    {idx} = gs.index()\n", "    lane = gs.lane()\n", f"    sv = gs.shared(gs.{ta}, {GROUP})\n"]
    if arg:
        L.append(f"    si = gs.shared(gs.i32, {GROUP})\n")
    L += ["    off0 = " + " + ".join(["o"] + [f"i{d} * t{d}" for d in range(rout)]) + "\n",
          f"    acc = gs.{ta}({init})\n", "    best = -1\n" if arg else "",
          f"    for k in range(p * {GROUP} + lane, kk, parts * {GROUP}):\n", "        q = k\n", "        off = off0\n"]
    for j in range(nred - 1, 0, -1):
        L += [f"        off += (q % r{j}) * u{j}\n", f"        q = q // r{j}\n"]
    L += ["        off += q * u0\n", f"        v = gs.{ta}(x[off])\n"]
    better = ">" if op == "argmax" else "<"
    L.append({
        "sum": "        acc += v\n", "sumsq": "        acc += v * v\n",
        "max": "        acc = gs.max(acc, v)\n", "min": "        acc = gs.min(acc, v)\n",
    }.get(op, f"        if best < 0 or v {better} acc:\n            acc = v\n            best = k\n"))
    L.append("    sv[lane] = acc\n")
    if arg:
        L.append("    si[lane] = best\n")
    L.append("    gs.barrier()\n")
    s_ = GROUP // 2
    while s_ >= 1:
        L.append(f"    if lane < {s_}:\n")
        if op in ("sum", "sumsq"):
            L.append(f"        sv[lane] = sv[lane] + sv[lane + {s_}]\n")
        elif op in ("max", "min"):
            L.append(f"        sv[lane] = gs.{op}(sv[lane], sv[lane + {s_}])\n")
        else:
            L += [f"        ib = si[lane + {s_}]\n", f"        vb = sv[lane + {s_}]\n", "        ia = si[lane]\n",
                  "        va = sv[lane]\n", "        if ib >= 0:\n",
                  f"            if ia < 0 or vb {better} va or (vb == va and ib < ia):\n",
                  "                sv[lane] = vb\n                si[lane] = ib\n"]
        L.append("    gs.barrier()\n")
        s_ //= 2
    res = "sv[0]"
    if root:
        res = f"gs.sqrt({res})"
    if scale:
        res = f"{res} * f"
    dims = ", ".join([f'"n{d}"' for d in range(rout)] + ['"np"', '"lanes"'])
    if arg:
        ret = f"-> ({_t(tacc)}[{dims}], gs.i32[{dims}]):\n"
        L.append(f"    return {res}, si[0]\n")
    else:
        ret = f"-> {_t(tout)}[{dims}]:\n"
        L.append(f"    return {res}\n")
    src = f"def tensor_reduce_group({', '.join(params)}) " + ret + "".join(L)
    return _jit(src, "tensor_reduce_group", group=GROUP, dims=_dim_names(rout) + ("np", "lanes"))


def _axes(axis, ndim):
    if axis is None:
        return tuple(range(ndim))
    axes = (axis,) if isinstance(axis, int) else tuple(axis)
    axes = tuple(sorted(a % ndim for a in axes))
    if len(set(axes)) != len(axes):
        raise ValueError("reduction: repeated axis")
    return axes


def reduce(x, op: str, axis=None, keepdims: bool = False):
    """sum, mean, max, min, norm (L2), argmax, argmin along `axis` (None: every axis) on the device."""
    x = _as_array(x)
    if x.device == "cpu:0" or _on_host(x):
        h = x.numpy()
        r = {"sum": np.sum, "mean": np.mean, "max": np.max, "min": np.min, "argmax": np.argmax,
             "argmin": np.argmin}.get(op)
        if op == "norm":
            out = np.sqrt(np.sum(np.square(h.astype(np.float32)), axis=axis, keepdims=keepdims))
        elif op in ("argmax", "argmin"):
            out = r(h, axis=axis, keepdims=keepdims) if axis is not None else r(h)
            out = np.asarray(out).astype(np.int32)
        else:
            out = r(h, axis=axis, keepdims=keepdims)
        return Array(None, np.asarray(out), x.device)
    if op in ("argmax", "argmin") and axis is not None and not isinstance(axis, int):
        raise ValueError(f"{op}: a single axis (or None)")
    src = operand(x)
    axes = _axes(axis, x.ndim)
    keep = [d for d in range(x.ndim) if d not in axes]
    out_shape = tuple(x.shape[d] for d in keep)
    red = [x.shape[d] for d in axes] or [1]
    red_st = [src.strides[d] for d in axes] or [0]
    kk = math.prod(red)
    if kk == 0:
        raise ValueError(f"{op} of an empty array")
    tin = src.dtype
    is_float = tin.name in _FLOAT_RESULT
    tacc = (f64 if tin == f64 else f32) if (is_float or op in ("mean", "norm")) else i32
    if op in ("argmax", "argmin") and not is_float:
        tacc = f32
    final = {"mean": f32 if not is_float else tin, "norm": f32 if not is_float else tin}.get(op, tin if is_float else i32)
    if op in ("max", "min") and not is_float:
        final = tin
    base_op = {"mean": "sum", "norm": "sumsq"}.get(op, op)
    outs = math.prod(out_shape)
    arg = op in ("argmax", "argmin")
    if kk > 128:
        res = _reduce_groups(x, src, op, base_op, keep, out_shape, red, red_st, kk, outs, tin, tacc, final, arg)
        if keepdims:
            res = reshape(res, tuple(1 if d in axes else x.shape[d] for d in range(x.ndim)))
        return res
    parts = 1 if outs >= 4096 or kk <= 2048 else max(1, min(65536 // max(outs, 1), kk // 64, 4096))
    rout = len(out_shape)
    call = [src.flat] + [src.offset] + [src.strides[d] for d in keep] + red + red_st + [kk, parts]
    rdims = {"np": parts, **_dims(out_shape)}
    single = parts == 1
    scale = (op == "mean") and single
    root = (op == "norm") and single
    k1 = _red_kernel(base_op, tin, tacc, final if single and not arg else tacc, rout, len(red), scale, root)
    r = k1(*call, 1.0 / kk if op == "mean" else 1.0, device=x.device, dims=rdims)
    if arg:
        vals, idx = r
        res = _argred2_kernel(tacc, op, max(rout, 1))(*(
            (vals, idx) if rout else (reshape(vals, (parts, 1)), reshape(idx, (parts, 1)))))
        res = reshape(res, out_shape)
    elif single:
        res = reshape(r, out_shape)
    else:
        # Second pass over the P partials (axis 0, contiguous).
        k2 = _red_kernel({"sumsq": "sum"}.get(base_op, base_op), tacc, tacc, final, rout, 1, op == "mean",
                         op == "norm")
        call2 = [reshape(r, (-1,))] + [0] + list(_c_strides(out_shape)) + [parts, outs, parts, 1]
        res = reshape(k2(*call2, 1.0 / kk if op == "mean" else 1.0, dims={"np": 1, **_dims(out_shape)}), out_shape)
    if keepdims:
        res = reshape(res, tuple(1 if d in axes else x.shape[d] for d in range(x.ndim)))
    return res


def _reduce_groups(x, src, op, base_op, keep, out_shape, red, red_st, kk, outs, tin, tacc, final, arg):
    """Long reductions (more than 128 values per output): groups of 256 threads, shared memory; with few
    outputs, P groups per output (≈ 64K threads in all), then a second pass over the P partials."""
    rout = len(out_shape)
    parts = 1 if outs >= GROUP else max(1, min(GROUP // outs, kk // (16 * GROUP)))
    single = parts == 1
    k = _red_group_kernel(base_op, tin, tacc, final if single and not arg else tacc, rout, len(red),
                          single and op == "mean", single and op == "norm")
    call = [src.flat, src.offset] + [src.strides[d] for d in keep] + red + red_st + [kk, parts]
    r = k(*call, 1.0 / kk, device=x.device, dims={**_dims(out_shape), "np": parts, "lanes": GROUP})
    if arg:
        vals, idx = (getitem(a, (..., 0)) for a in r)  # (outputs…, P)
        if single:
            return reshape(contiguous(idx), out_shape)
        perm = (rout,) + tuple(range(rout))
        v2, i2 = transpose(vals, perm), transpose(idx, perm)  # (P, outputs…)
        if not rout:
            v2, i2 = reshape(v2, (parts, 1)), reshape(i2, (parts, 1))
        return reshape(_argred2_kernel(tacc, op, max(rout, 1))(v2, i2), out_shape)
    part = getitem(r, (..., 0))  # (outputs…, P): a view
    if single:
        return reshape(contiguous(part), out_shape)
    second = {"sum": "sum", "sumsq": "sum", "max": "max", "min": "min"}[base_op]
    res = reduce(part, second, axis=-1)
    if op == "mean":
        res = elementwise("a0 * a1", [res, 1.0 / kk], final)
    elif op == "norm":
        res = elementwise("gs.sqrt(a0)", [res], final)
    elif operand(res).dtype != final:
        res = astype(res, final)
    return reshape(res, out_shape)


def norm(x, axis=None, keepdims: bool = False):
    """Euclidean norm (L2) along `axis` (None: of every element)."""
    return reduce(x, "norm", axis, keepdims)


def std(x, axis=None, keepdims: bool = False, ddof: int = 0):
    """Standard deviation (two passes: mean, then mean of the squared deviations)."""
    x = _as_array(x)
    m = reduce(x, "mean", axis, keepdims=True)
    d = elementwise("(a0 - a1) * (a0 - a1)", [x, m], f32 if operand(x).dtype != f64 else f64)
    n = math.prod(x.shape[a] for a in _axes(axis, x.ndim))
    v = reduce(d, "sum", axis, keepdims)
    return elementwise("gs.sqrt(a0 / a1)", [v, float(max(n - ddof, 1))], operand(v).dtype)


# ───────────────────────────── assembly ─────────────────────────────


def _result_type(arrays):
    dts = {_dtype(a.dtype) if isinstance(a, Array) else operand(a).dtype for a in arrays}   # no computation forced
    if len(dts) == 1:
        return dts.pop()
    if all(d.name in _FLOAT_RESULT for d in dts):
        return f64 if f64 in dts else f32
    return _dtype(np.result_type(*[np.ones(1, d.np) for d in dts]))


@functools.cache
def _cat_kernel(types: tuple, out: DType, rank: int, axis: int):
    n = len(types)
    params = [f"x{k}: {_t(t)}[\"s{k}\"]" for k, t in enumerate(types)]
    for k in range(n):
        params += [f"o{k}: gs.i32"] + [f"t{k}_{d}: gs.i32" for d in range(rank)]
    params += [f"e{k}: gs.i32" for k in range(1, n)]
    lines = [_index_line(rank)]
    for k in range(n):
        coords = [f"i{d}" if d != axis else ("i%d" % d if k == 0 else f"(i{d} - e{k})") for d in range(rank)]
        addr = " + ".join([f"o{k}"] + [f"{c} * t{k}_{d}" for d, c in enumerate(coords)])
        if k < n - 1:
            lines.append(f"    if i{axis} < e{k + 1}:\n        return x{k}[{addr}]\n")
        else:
            lines.append(f"    return x{k}[{addr}]\n")
    dims = ", ".join(f'"n{d}"' for d in range(rank))
    src = f"def tensor_cat({', '.join(params)}) -> {_t(out)}[{dims}]:\n" + "".join(lines)
    return _jit(src, "tensor_cat", dims=_dim_names(rank))


def cat(arrays, axis: int = 0) -> Array:
    """Concatenation along `axis` (as `np.concatenate`, `torch.cat`), on the device."""
    arrays = list(arrays)
    if not arrays:
        raise ValueError("cat: at least one array")
    if len(arrays) > 16:  # by groups of 16 inputs
        return cat([cat(arrays[k:k + 16], axis) for k in range(0, len(arrays), 16)], axis)
    ops = [operand(a) for a in arrays]
    rank = len(ops[0].shape)
    axis %= rank
    for o in ops:
        if len(o.shape) != rank or any(o.shape[d] != ops[0].shape[d] for d in range(rank) if d != axis):
            raise ValueError(f"cat: shapes {[op.shape for op in ops]} differ outside axis {axis}")
    shape = list(ops[0].shape)
    shape[axis] = sum(o.shape[axis] for o in ops)
    out = _result_type(arrays)
    ends = list(itertools.accumulate(o.shape[axis] for o in ops))[:-1]
    call = [o.flat for o in ops]
    for o in ops:
        call += [o.offset] + list(o.strides)
    k = _cat_kernel(tuple(o.dtype for o in ops), out, rank, axis)
    return k(*call, *ends, device=_device(ops), dims=_dims(shape))


def stack(arrays, axis: int = 0) -> Array:
    """Arrays of the same shape stacked along a new axis."""
    arrays = [_as_array(a) if not isinstance(a, Array) else a for a in arrays]
    rank = arrays[0].ndim + 1
    axis %= rank
    return cat([reshape(a, a.shape[:axis] + (1,) + a.shape[axis:]) for a in arrays], axis)


@functools.cache
def _pad_kernel(t: DType, rank: int, mode: str):
    params = [f"x: {_t(t)}[\"s\"]"]
    params += ["o: gs.i32"] + [f"t{d}: gs.i32" for d in range(rank)]
    params += [f"lo{d}: gs.i32" for d in range(rank)] + [f"m{d}: gs.i32" for d in range(rank)]
    params += ["value: gs.f32"]
    lines = [_index_line(rank)]
    for d in range(rank):
        lines.append(f"    j{d} = i{d} - lo{d}\n")
        if mode == "constant":
            lines.append(f"    if j{d} < 0 or j{d} >= m{d}:\n        return value\n")
        elif mode == "reflect":
            lines.append(f"    if j{d} < 0:\n        j{d} = -j{d}\n    if j{d} >= m{d}:\n        j{d} = 2 * (m{d} - 1) - j{d}\n")
        else:  # edge (replicate)
            lines.append(f"    j{d} = gs.min(gs.max(j{d}, 0), m{d} - 1)\n")
    addr = " + ".join(["o"] + [f"j{d} * t{d}" for d in range(rank)])
    lines.append(f"    return x[{addr}]\n")
    dims = ", ".join(f'"n{d}"' for d in range(rank))
    src = f"def tensor_pad({', '.join(params)}) -> {_t(t)}[{dims}]:\n" + "".join(lines)
    return _jit(src, "tensor_pad", dims=_dim_names(rank))


def pad(x, pad_width, mode: str = "constant", value: float = 0.0) -> Array:
    """Padding (as `np.pad`): `pad_width` an int, a pair (before, after) or one pair per axis; `mode`
    "constant" (`value`), "reflect" (mirror without repeating the edge, pad < size) or "edge" (replicate)."""
    if mode == "replicate":
        mode = "edge"
    if mode not in ("constant", "reflect", "edge"):
        raise ValueError(f"pad: mode 'constant', 'reflect' or 'edge', got {mode!r}")
    o = operand(x)
    rank = len(o.shape)
    pw = np.broadcast_to(np.asarray(pad_width, dtype=np.int64).reshape(-1, 2) if np.ndim(pad_width) else
                         np.full((1, 2), pad_width), (rank, 2))
    if (pw < 0).any():
        raise ValueError("pad: negative widths")
    if mode == "reflect" and any(pw[d].max() >= o.shape[d] for d in range(rank) if pw[d].max() > 0):
        raise ValueError("pad: reflect needs widths smaller than the size of each axis")
    shape = [o.shape[d] + int(pw[d, 0] + pw[d, 1]) for d in range(rank)]
    call = [o.flat] + [o.offset] + list(o.strides)
    call += [int(pw[d, 0]) for d in range(rank)] + list(o.shape) + [float(value)]
    return _pad_kernel(o.dtype, rank, mode)(*call, device=_device([o]), dims=_dims(shape))


# ───────────────────────────── indexing ─────────────────────────────


@functools.cache
def _gather_kernel(t: DType, ti: DType, rank: int, axis: int):
    params = [f"x: {_t(t)}[\"s\"]", f"ix: {_t(ti)}[\"si\"]"]
    params += ["o: gs.i32"] + [f"t{d}: gs.i32" for d in range(rank)]
    params += ["oi: gs.i32"] + [f"u{d}: gs.i32" for d in range(rank)] + ["m: gs.i32"]
    lines = [_index_line(rank)]
    lines.append("    j = gs.i32(ix[" + " + ".join(["oi"] + [f"i{d} * u{d}" for d in range(rank)]) + "])\n")
    lines.append("    if j < 0:\n        j += m\n")
    lines.append("    if j < 0 or j >= m:\n        return 0\n")
    addr = " + ".join(["o"] + [(f"j * t{d}" if d == axis else f"i{d} * t{d}") for d in range(rank)])
    lines.append(f"    return x[{addr}]\n")
    dims = ", ".join(f'"n{d}"' for d in range(rank))
    src = f"def tensor_gather({', '.join(params)}) -> {_t(t)}[{dims}]:\n" + "".join(lines)
    return _jit(src, "tensor_gather", dims=_dim_names(rank))


def gather(x, axis: int, index) -> Array:
    """`out[i…] = x[i…]` with the coordinate along `axis` replaced by `index[i…]` (as `torch.gather`,
    `np.take_along_axis`); `index` broadcast against `x` outside `axis`; out-of-range indices give 0."""
    o, ix = operand(x), operand(index)
    rank = len(o.shape)
    axis %= rank
    if len(ix.shape) != rank:
        raise ValueError(f"gather: index of rank {rank} expected, got shape {ix.shape}")
    if ix.dtype.name in _FLOAT_RESULT:
        raise TypeError("gather: integer indices expected")
    shape = list(ix.shape)
    for d in range(rank):
        if d != axis and o.shape[d] != ix.shape[d]:
            shape[d] = broadcast_shapes((o.shape[d],), (ix.shape[d],))[0]
    xs = list(o.strides)
    for d in range(rank):
        if d != axis and o.shape[d] == 1 and shape[d] != 1:
            xs[d] = 0
    call = [o.flat, ix.flat] + [o.offset] + xs + [ix.offset] + list(_aligned(ix, shape))
    return _gather_kernel(o.dtype, ix.dtype, rank, axis)(*call, o.shape[axis], device=_device([o, ix]),
                                                          dims=_dims(shape))


def take(x, indices, axis: int = 0) -> Array:
    """`x` indexed by an integer array along `axis` (as `np.take`): embeddings, `x[labels]`."""
    shape = tuple(x.shape)
    rank = len(shape)
    axis %= rank
    idx = indices if isinstance(indices, Array) else np.asarray(indices)
    ishape = tuple(idx.shape)
    n = math.prod(ishape)
    col = reshape(idx, tuple(n if d == axis else 1 for d in range(rank)))
    full = tuple(n if d == axis else shape[d] for d in range(rank))
    r = gather(x, axis, broadcast_to(col, full))
    return reshape(r, shape[:axis] + ishape + shape[axis + 1:])


@functools.cache
def _one_hot_kernel(ti: DType, out: DType):
    src = (f"def tensor_one_hot(ix: {_t(ti)}[\"n\"]) -> {_t(out)}[\"n\", \"c\"]:\n"
           "    i, c = gs.index()\n"
           "    return 1.0 if gs.i32(ix[i]) == c else 0.0\n")
    return _jit(src, "tensor_one_hot", dims=("c",))


def one_hot(labels, num_classes: int, dtype=f32) -> Array:
    """(…, num_classes) array with 1 at each label, 0 elsewhere."""
    shape = tuple(labels.shape) if hasattr(labels, "shape") else np.shape(labels)
    flat = reshape(labels if isinstance(labels, Array) else np.asarray(labels), (-1,))
    ti = operand(flat).dtype
    if ti.name in _FLOAT_RESULT:
        raise TypeError("one_hot: integer labels expected")
    to = dtype if isinstance(dtype, DType) else _dtype(dtype)
    r = _one_hot_kernel(ti, to)(flat, device=_device([operand(flat)]), dims={"c": int(num_classes)})
    return reshape(r, shape + (num_classes,))


@functools.cache
def _topk_kernel(t: DType, rank: int, k: int, largest: bool):
    """One thread per output cell (row…, j): the k best of its row by insertion, then the j-th."""
    idx = ", ".join([f"i{d}" for d in range(rank - 1)] + ["jj"])
    params = [f"x: {_t(t)}[\"s\"]"]
    params += ["o: gs.i32"] + [f"t{d}: gs.i32" for d in range(rank - 1)] + ["ln: gs.i32", "sl: gs.i32"]
    worse = "-gs.inf" if largest else "gs.inf"
    better = ">" if largest else "<"
    lines = [f"    {idx} = gs.index()\n" if rank > 1 else "    jj = gs.index()\n",
             f"    vals = gs.local(gs.f32, {k})\n", f"    ids = gs.local(gs.i32, {k})\n",
             f"    for q in range({k}):\n        vals[q] = {worse}\n        ids[q] = -1\n",
             "    base = " + " + ".join(["o"] + [f"i{d} * t{d}" for d in range(rank - 1)]) + "\n",
             "    for t in range(ln):\n", "        v = x[base + t * sl]\n",
             f"        if ids[{k - 1}] < 0 or v {better} vals[{k - 1}]:\n",
             f"            pos = {k - 1}\n",
             f"            for q in range({k - 1}, 0, -1):\n",
             f"                if ids[q - 1] < 0 or v {better} vals[q - 1]:\n",
             "                    vals[q] = vals[q - 1]\n                    ids[q] = ids[q - 1]\n                    pos = q - 1\n",
             "                else:\n                    break\n",
             "            vals[pos] = v\n            ids[pos] = t\n",
             "    return vals[jj], ids[jj]\n"]
    dims = ", ".join([f'"n{d}"' for d in range(rank - 1)] + ['"k"'])
    src = f"def tensor_topk({', '.join(params)}) -> ({_t(t)}[{dims}], gs.i32[{dims}]):\n" + "".join(lines)
    return _jit(src, "tensor_topk", dims=_dim_names(rank - 1) + ("k",))


def topk(x, k: int, axis: int = -1, largest: bool = True):
    """The `k` largest (or smallest) values along `axis` and their indices (int32), best first (first index
    on ties)."""
    o = operand(x)
    rank = len(o.shape)
    axis %= rank
    n = o.shape[axis]
    if not 1 <= k <= n:
        raise ValueError(f"topk: k = {k} outside 1…{n}")
    if k > 64:
        raise ValueError("topk: k ≤ 64 (insertion in a local array)")
    keep = [d for d in range(rank) if d != axis]
    call = [o.flat] + [o.offset] + [o.strides[d] for d in keep]
    call += [n, o.strides[axis]]
    vals, ids = _topk_kernel(o.dtype, rank, k, largest)(*call, device=_device([o]),
                                                        dims={**_dims([o.shape[d] for d in keep]), "k": k})
    if axis != rank - 1:
        perm = list(range(rank - 1))
        perm.insert(axis, rank - 1)
        vals, ids = transpose(vals, perm), transpose(ids, perm)
    return vals, ids


@functools.cache
def _scatter_kernel(ts: DType, ti: DType, tacc: DType, rank: int, axis: int, op: str):
    grid = tuple(f"n{d}" for d in range(rank))
    params = [f"src: {_t(ts)}[\"ss\"]", f"ix: {_t(ti)}[\"si\"]"]
    params += ["os: gs.i32"] + [f"t{d}: gs.i32" for d in range(rank)]
    params += ["oi: gs.i32"] + [f"u{d}: gs.i32" for d in range(rank)]
    params += [f"acc: gs.Out[{_t(tacc)}[{', '.join(repr(f'm{d}') for d in range(rank))}]]"]
    lines = [_index_line(rank),
             "    j = gs.i32(ix[" + " + ".join(["oi"] + [f"i{d} * u{d}" for d in range(rank)]) + "])\n",
             "    v = src[" + " + ".join(["os"] + [f"i{d} * t{d}" for d in range(rank)]) + "]\n"]
    target = ", ".join("j" if d == axis else f"i{d}" for d in range(rank))
    fn = {"add": "gs.atomic_add", "write": "gs.write"}[op]
    lines.append(f"    {fn}(acc, ({target},), v)\n" if rank == 1 else f"    {fn}(acc, ({target}), v)\n")
    src = f"def tensor_scatter({', '.join(params)}):\n" + "".join(lines)
    return _jit(src, "tensor_scatter", grid=grid, dims=_dim_names(rank) + _dim_names(rank, "m"))


def _scatter(x, axis, index, src, op):
    xo = operand(x)
    rank = len(xo.shape)
    axis %= rank
    so, io = operand(src), operand(index)
    if len(io.shape) != rank:
        raise ValueError(f"scatter: index of rank {rank} expected, got shape {io.shape}")
    shape = list(io.shape)
    tacc = xo.dtype if xo.dtype.name in ("f32", "i32", "u32") else f32
    if op == "add" and tacc.name not in ("f32", "i32", "u32"):
        tacc = f32
    start = astype(x, tacc) if xo.dtype != tacc else copy_array(x)
    call = [so.flat, io.flat] + [so.offset] + list(_aligned(so, shape))
    call += [io.offset] + list(io.strides)
    r = _scatter_kernel(so.dtype, io.dtype, tacc, rank, axis, op)(*call, out=start, device=start.device,
                                                                   dims={**_dims(shape), **_dims(xo.shape, "m")})
    return r


def copy_array(x) -> Array:
    return elementwise("a0", [x], operand(x).dtype)


def scatter_add(x, axis: int, index, src) -> Array:
    """A copy of `x` where `src[i…]` is added at the coordinate `index[i…]` along `axis` (as
    `torch.scatter_add`): atomic additions, any duplicates; f32, i32 or u32 (16-bit types: result in f32)."""
    return _scatter(x, axis, index, src, "add")


def scatter(x, axis: int, index, src) -> Array:
    """A copy of `x` where `src[i…]` is written at the coordinate `index[i…]` along `axis` (as
    `torch.scatter`; with duplicates, one of the writes wins)."""
    return _scatter(x, axis, index, src, "write")


# ───────────────────────────── writes into a view ─────────────────────────────


@functools.cache
def _setitem_kernel(t: DType, tv: DType, kinds: tuple, zero: bool = False):
    """New content of an array: the value inside the region selected by basic indexing, the old content
    elsewhere (`zero`: zeros elsewhere, without reading an old array). `kinds[d]`: "i" (integer index) or "s"
    (slice) for each axis of the array."""
    rank = len(kinds)
    params = ([] if zero else [f"x: {_t(t)}[\"s\"]"]) + [f"val: {_t(tv)}[\"sv\"]"] + [f"sz{d}: gs.i32" for d in range(rank)]
    params += [f"a{d}: gs.i32" for d in range(rank)] + [f"b{d}: gs.i32" for d in range(rank)]
    params += [f"m{d}: gs.i32" for d in range(rank)] + ["ov: gs.i32"] + [f"w{d}: gs.i32" for d in range(rank)]
    lines = [_index_line(rank)]
    flat = " + ".join(f"i{d} * {'*'.join([f'sz{e}' for e in range(d + 1, rank)]) or '1'}" for d in range(rank))
    lines.append("    old = 0.0\n" if zero else f"    old = x[{flat}]\n")
    for d in range(rank):
        if kinds[d] == "i":
            lines.append(f"    if i{d} != a{d}:\n        return old\n")
        else:
            lines.append(f"    q{d} = (i{d} - a{d}) // b{d}\n")
            lines.append(f"    if q{d} * b{d} != i{d} - a{d} or q{d} < 0 or q{d} >= m{d}:\n        return old\n")
    addr = " + ".join(["ov"] + [f"q{d} * w{d}" for d in range(rank) if kinds[d] == "s"])
    lines.append(f"    return val[{addr}]\n")
    dims = ", ".join(f'"n{d}"' for d in range(rank))
    name = "tensor_slice_into_zeros" if zero else "tensor_setitem"
    src = f"def {name}({', '.join(params)}) -> {_t(t)}[{dims}]:\n" + "".join(lines)
    return _jit(src, name, dims=_dim_names(rank))


def setitem(x: Array, key, value) -> None:
    """`x[key] = value` in place: basic indexing on a gs.Array on the device (the array gets a new buffer,
    so its views see the change); other cases on the host."""
    keyt = key if isinstance(key, tuple) else (key,)
    advanced = any(isinstance(k, (list, np.ndarray, Array, bool)) for k in keyt)
    if x._view is not None:
        raise TypeError("writing into a view: write through its base array (y[1:, 0] = …), not into y[1:][:, 0]")
    if _on_host(x) or x.device == "cpu:0" or advanced:
        host = x.numpy().copy() if not _on_host(x) else x._host
        host[key] = np.asarray(value.numpy() if isinstance(value, Array) else value)
        x._handle, x._host, x._ready = None, host, True
        return
    kinds, call_tail, v = _slice_plan(x.shape, keyt, value, x.dtype)
    xo = operand(x)
    new = _setitem_kernel(xo.dtype, v.dtype, tuple(kinds))(xo.flat, *call_tail, device=x.device, dims=_dims(x.shape))
    x._handle, x._host, x._ready = new._handle, None, False


def slice_into_zeros(shape, key, value, device, dtype=None) -> Array:
    """An array of `shape` (zeros) holding `value` in the region `key` (basic indexing: integers, slices, `...`,
    `None`), in a single pass: the gradient of `x[key]` (`zeros; z[key] = g` reads and writes it twice)."""
    keyt = key if isinstance(key, tuple) else (key,)
    dt = np.dtype(dtype) if dtype is not None else np.dtype(np.float32)
    kinds, call_tail, v = _slice_plan(tuple(shape), keyt, value, dt)
    t = BY_NUMPY[dt]
    return _setitem_kernel(t, v.dtype, tuple(kinds), zero=True)(*call_tail, device=device, dims=_dims(tuple(shape)))


def _slice_plan(shape, keyt, value, dtype):
    """Kinds of axes ("i" / "s"), the kernel arguments after the old array, and the value operand."""
    ndim = len(shape)
    # Region selected by the key, axis by axis of x.
    if any(k is Ellipsis for k in keyt):
        i = keyt.index(Ellipsis)
        used = sum(1 for k in keyt if k is not None and k is not Ellipsis)
        keyt = keyt[:i] + (slice(None),) * (ndim - used) + keyt[i + 1:]
    keyt = tuple(k for k in keyt if k is not None)
    if len(keyt) > ndim:
        raise IndexError(f"too many indices for an array of {ndim} dimension(s)")
    keyt = keyt + (slice(None),) * (ndim - len(keyt))
    kinds, starts, steps, lens, region = [], [], [], [], []
    for d, k in enumerate(keyt):
        n = shape[d]
        if isinstance(k, slice):
            a, b, c = k.indices(n)
            kinds.append("s")
            starts.append(a)
            steps.append(c)
            lens.append(len(range(a, b, c)))
            region.append(lens[-1])
        else:
            i = int(k)
            if not -n <= i < n:
                raise IndexError(f"index {i} is out of bounds for axis {d} with size {n}")
            kinds.append("i")
            starts.append(i % n)
            steps.append(1)
            lens.append(1)
    v = operand(value if not isinstance(value, (int, float)) else np.asarray(value, dtype))
    region = tuple(region)
    if v.shape != region:
        broadcast_shapes(v.shape, region)
    vst = list(_aligned(v, region)) if region else []
    w, j = [], 0
    for d in range(ndim):
        if kinds[d] == "s":
            w.append(vst[j])
            j += 1
        else:
            w.append(0)
    return kinds, [v.flat] + list(shape) + starts + steps + lens + [v.offset] + w, v


# ───────────────────────────── fused softmax ─────────────────────────────


def _tree(op, var="sh"):
    """Combination of the 256 values of `sh` in shared memory (tree, barriers in uniform control flow)."""
    out, s_ = [], GROUP // 2
    while s_ >= 1:
        rhs = f"gs.max({var}[lane], {var}[lane + {s_}])" if op == "max" else f"{var}[lane] + {var}[lane + {s_}]"
        out += [f"    if lane < {s_}:\n", f"        {var}[lane] = {rhs}\n", "    gs.barrier()\n"]
        s_ //= 2
    return out


@functools.cache
def _softmax_kernel(t: DType, out: DType, cells: int, log: bool):
    """One group of 256 threads per row: max and sum of exponentials reduced in shared memory, then each
    thread writes its `cells` values (row padded to 256 · cells)."""
    L = ["    r, j0 = gs.index()\n", "    lane = gs.lane()\n", f"    sh = gs.shared(gs.f32, {GROUP})\n",
         "    base = o + r * sr\n", "    m = -gs.inf\n",
         f"    for c in range(lane, n, {GROUP}):\n", "        m = gs.max(m, gs.f32(x[base + c * sc]))\n",
         "    sh[lane] = m\n", "    gs.barrier()\n"]
    L += _tree("max")
    L += ["    mx = sh[0]\n", "    gs.barrier()\n", "    s = 0.0\n",
          f"    for c in range(lane, n, {GROUP}):\n", "        s += gs.exp(gs.f32(x[base + c * sc]) - mx)\n",
          "    sh[lane] = s\n", "    gs.barrier()\n"]
    L += _tree("sum")
    L += ["    tot = sh[0]\n", "    lt = gs.log(tot)\n"]
    L += _write_cells(cells, "gs.f32(x[base + c * sc]) - mx - lt" if log else "gs.exp(gs.f32(x[base + c * sc]) - mx) / tot")
    src = (f"def tensor_softmax(x: {_t(t)}[\"s\"], n: gs.i32, o: gs.i32, sr: gs.i32, sc: gs.i32) "
           f"-> {_t(out)}[\"rows\", \"cp\"]:\n" + "".join(L))
    return _jit(src, "tensor_softmax", group=GROUP, cells=cells if cells > 1 else None, dims=("rows", "cp"))


_PACK_BF16 = ("    b{h} = gs.bitcast(gs.f32({v}), gs.u32)\n"
              "    w{h} = (b{h} + gs.u32(32767) + ((b{h} >> gs.u32(16)) & gs.u32(1))) >> gs.u32(16)\n"
              "    if (b{h} & gs.u32(2147483647)) > gs.u32(2139095040):\n"
              "        w{h} = (b{h} >> gs.u32(16)) | gs.u32(64)\n")


def _write_pairs(pairs, value, indent="    "):
    """Final section with a bf16 result: each thread writes the u32 words lane + k·256 (k < pairs), word w
    holding cells 2w and 2w + 1 (0 beyond the row's end): no word shared between threads, no atomic."""
    if pairs == 1:   # one word per thread: returned (cells= needs at least 2)
        out = ["    c0 = 2 * lane\n"]
        for h in range(2):
            out.append(f"    c = c0 + {h}\n    u{h} = 0.0\n    if c < n:\n        u{h} = {value}\n")
            out += [line + "\n" for line in _PACK_BF16.format(h=h, v=f"u{h}").splitlines()]
        out.append("    return w0 | (w1 << gs.u32(16))\n")
        return out
    out = [f"    for k in range({pairs}):\n", f"        c0 = 2 * (lane + k * {GROUP})\n"]
    for h in range(2):
        out.append(f"        c = c0 + {h}\n        u{h} = 0.0\n        if c < n:\n            u{h} = {value}\n")
        out += ["        " + line + "\n" for line in _PACK_BF16.format(h=h, v=f"u{h}").splitlines()]
    out.append("        gs.store(k, w0 | (w1 << gs.u32(16)))\n")
    return out


@functools.cache
def _softmax_kernel_bf16(t: DType, pairs: int, log: bool):
    """`_softmax_kernel` with a bf16 result written as words of two values (row padded to 512 · pairs)."""
    L = ["    r, j0 = gs.index()\n", "    lane = gs.lane()\n", f"    sh = gs.shared(gs.f32, {GROUP})\n",
         "    base = o + r * sr\n", "    m = -gs.inf\n",
         f"    for c in range(lane, n, {GROUP}):\n", "        m = gs.max(m, gs.f32(x[base + c * sc]))\n",
         "    sh[lane] = m\n", "    gs.barrier()\n"]
    L += _tree("max")
    L += ["    mx = sh[0]\n", "    gs.barrier()\n", "    s = 0.0\n",
          f"    for c in range(lane, n, {GROUP}):\n", "        s += gs.exp(gs.f32(x[base + c * sc]) - mx)\n",
          "    sh[lane] = s\n", "    gs.barrier()\n"]
    L += _tree("sum")
    L += ["    tot = sh[0]\n", "    lt = gs.log(tot)\n"]
    L += _write_pairs(pairs, "gs.f32(x[base + c * sc]) - mx - lt" if log else "gs.exp(gs.f32(x[base + c * sc]) - mx) / tot")
    src = (f"def tensor_softmax_bf16(x: {_t(t)}[\"s\"], n: gs.i32, o: gs.i32, sr: gs.i32, sc: gs.i32) "
           f"-> gs.u32[\"rows\", \"cw\"]:\n" + "".join(L))
    return _jit(src, "tensor_softmax_bf16", group=GROUP, cells=pairs if pairs > 1 else None, dims=("rows", "cw"))


@functools.cache
def _softmax_grad_kernel_typed(ty: DType, tg: DType, out: DType, units: int, log: bool):
    """Backward of the fused softmax for y, g of any float type, read by rows through (offset, row stride,
    element stride) — no copy of a view —, result in `out` (bf16: words of two values)."""
    yv, gv = "gs.f32(y[oy + r * sry + c * scy])", "gs.f32(g[og + r * srg + c * scg])"
    L = ["    r, j0 = gs.index()\n", "    lane = gs.lane()\n", f"    sh = gs.shared(gs.f32, {GROUP})\n",
         "    s = 0.0\n", f"    for c in range(lane, n, {GROUP}):\n",
         (f"        s += {gv}\n" if log else f"        s += {gv} * {yv}\n"),
         "    sh[lane] = s\n", "    gs.barrier()\n"]
    L += _tree("sum")
    L += ["    tot = sh[0]\n"]
    value = f"{gv} - gs.exp({yv}) * tot" if log else f"{yv} * ({gv} - tot)"
    params = (f"y: {_t(ty)}[\"sy\"], g: {_t(tg)}[\"sg\"], n: gs.i32, oy: gs.i32, sry: gs.i32, scy: gs.i32, "
              "og: gs.i32, srg: gs.i32, scg: gs.i32")
    if out.name == "bf16":
        L += _write_pairs(units, value)
        src = f"def tensor_softmax_grad_t({params}) -> gs.u32[\"rows\", \"cw\"]:\n" + "".join(L)
        return _jit(src, "tensor_softmax_grad_t", group=GROUP, cells=units if units > 1 else None, dims=("rows", "cw"))
    L += _write_cells(units, value)
    src = f"def tensor_softmax_grad_t({params}) -> gs.f32[\"rows\", \"cp\"]:\n" + "".join(L)
    return _jit(src, "tensor_softmax_grad_t", group=GROUP, cells=units if units > 1 else None, dims=("rows", "cp"))


# Short rows (n ≤ _SHORT_ROW): 8 rows per group of 256 threads, 32 threads per row. Each row reduces in 5 steps
# in shared memory (instead of 8 steps for one row spread over 256 threads), the per-row maximum and sum go to
# shared memory, and the write phase covers the group's tile (8 rows × padded width) cell by cell — or word by
# word for a bf16 result (two values per u32, no atomic). The row count is padded to a multiple of 8.
_SHORT_ROW = 2048
_RPG = 8   # rows per group


def _short_rows_head(stat_lines):
    """Common prologue: the group's first row and this thread's row; `stat_lines` compute the per-row values."""
    return ["    i0, j0 = gs.index()\n", "    lane = gs.lane()\n", "    sub = lane % 32\n",
            "    rr = lane // 32\n", "    rowbase = (i0 * pw + j0 - lane) // pw\n", "    row = rowbase + rr\n",
            "    sh = gs.shared(gs.f32, 256)\n", f"    st0 = gs.shared(gs.f32, {_RPG})\n",
            f"    st1 = gs.shared(gs.f32, {_RPG})\n"] + stat_lines


def _seg_tree(op):
    """Reduction of sh over the 32 threads of each row (5 steps, whole-group barriers)."""
    comb = "gs.max(sh[lane], sh[lane + s])" if op == "max" else "sh[lane] + sh[lane + s]"
    return ["    gs.barrier()\n", "    s = 16\n", "    while s > 0:\n", "        if sub < s:\n",
            f"            sh[lane] = {comb}\n", "        gs.barrier()\n", "        s = s // 2\n"]


def _short_rows_write(units, value, packed):
    """Write phase over the tile: cell (or word) t = lane + k·256 → row t // pw, column t % pw."""
    out = []
    loop = units > 1
    ind = "        " if loop else "    "
    if loop:
        out.append(f"    for k in range({units}):\n        t = lane + k * 256\n")
    else:
        out.append("    t = lane\n")
    out.append(f"{ind}rl = t // pw\n{ind}col = t % pw\n{ind}rw = rowbase + rl\n")
    out.append(f"{ind}mx = st0[rl]\n{ind}tot = st1[rl]\n")
    if packed:
        for h in range(2):
            out.append(f"{ind}c = col * 2 + {h}\n{ind}u{h} = 0.0\n{ind}if c < n and rw < nr:\n{ind}    u{h} = {value}\n")
            out += [ind + line + "\n" for line in _PACK_BF16.format(h=h, v=f"u{h}").splitlines()]
        res = "w0 | (w1 << gs.u32(16))"
    else:
        out.append(f"{ind}c = col\n{ind}v = 0.0\n{ind}if c < n and rw < nr:\n{ind}    v = {value}\n")
        res = "v"
    out.append(f"{ind}gs.store(k, {res})\n" if loop else f"    return {res}\n")
    return out


@functools.cache
def _softmax_short_kernel(t: DType, packed: bool, units: int, log: bool):
    xr = "gs.f32(x[o + (row // r1) * so + (row % r1) * sr + c * sc])"
    stats = ["    m = -gs.inf\n", "    if row < nr:\n", "        for c in range(sub, n, 32):\n",
             f"            m = gs.max(m, {xr})\n", "    sh[lane] = m\n"]
    stats += _seg_tree("max")
    stats += ["    mx0 = sh[rr * 32]\n", "    gs.barrier()\n", "    s0 = 0.0\n", "    if row < nr:\n",
              "        for c in range(sub, n, 32):\n", f"            s0 += gs.exp({xr} - mx0)\n", "    sh[lane] = s0\n"]
    stats += _seg_tree("sum")
    stats += ["    if sub == 0:\n", "        st0[rr] = mx0\n", "        st1[rr] = sh[rr * 32]\n", "    gs.barrier()\n"]
    xw = "gs.f32(x[o + (rw // r1) * so + (rw % r1) * sr + c * sc])"
    value = f"{xw} - mx - gs.log(tot)" if log else f"gs.exp({xw} - mx) / tot"
    L = _short_rows_head(stats) + _short_rows_write(units, value, packed)
    out = "gs.u32" if packed else "gs.f32"
    src = (f"def tensor_softmax_short(x: {_t(t)}[\"s\"], n: gs.i32, nr: gs.i32, o: gs.i32, r1: gs.i32, so: gs.i32, "
           f"sr: gs.i32, sc: gs.i32, pw: gs.i32) -> {out}[\"rows\", \"cp\"]:\n" + "".join(L))
    return _jit(src, "tensor_softmax_short", group=256, cells=units if units > 1 else None, dims=("rows", "cp"))


@functools.cache
def _softmax_grad_short_kernel(ty: DType, tg: DType, packed: bool, units: int, log: bool):
    yr = "gs.f32(y[oy + (row // ry1) * soy + (row % ry1) * sry + c * scy])"
    gr = "gs.f32(g[og + (row // rg1) * sog + (row % rg1) * srg + c * scg])"
    stats = ["    a = 0.0\n", "    if row < nr:\n", "        for c in range(sub, n, 32):\n",
             (f"            a += {gr}\n" if log else f"            a += {gr} * {yr}\n"), "    sh[lane] = a\n"]
    stats += _seg_tree("sum")
    stats += ["    if sub == 0:\n", "        st1[rr] = sh[rr * 32]\n", "    gs.barrier()\n"]
    yw = "gs.f32(y[oy + (rw // ry1) * soy + (rw % ry1) * sry + c * scy])"
    gw = "gs.f32(g[og + (rw // rg1) * sog + (rw % rg1) * srg + c * scg])"
    value = f"{gw} - gs.exp({yw}) * tot" if log else f"{yw} * ({gw} - tot)"
    L = _short_rows_head(stats) + _short_rows_write(units, value, packed)
    out = "gs.u32" if packed else "gs.f32"
    src = (f"def tensor_softmax_grad_short(y: {_t(ty)}[\"sy\"], g: {_t(tg)}[\"sg\"], n: gs.i32, nr: gs.i32, "
           f"oy: gs.i32, ry1: gs.i32, soy: gs.i32, sry: gs.i32, scy: gs.i32, og: gs.i32, rg1: gs.i32, sog: gs.i32, "
           f"srg: gs.i32, scg: gs.i32, pw: gs.i32) "
           f"-> {out}[\"rows\", \"cp\"]:\n" + "".join(L))
    return _jit(src, "tensor_softmax_grad_short", group=256, cells=units if units > 1 else None, dims=("rows", "cp"))


def _rows_view2(x):
    """(operand, rows, n, r1, so, sr, sc): `x` seen as rows over its last axis, row r at
    offset + (r // r1)·so + (r % r1)·sr — the leading axes merged into at most two groups (e.g. a batch of
    matrices cropped from padded ones: rows within a matrix, then matrices). None if that is not possible."""
    rv = _rows_view(x)
    if rv is not None:
        o, rows, n, sr, sc = rv
        return o, rows, n, max(rows, 1), 0, sr, sc
    o = operand(x)
    lead_shape, lead_st = o.shape[:-1], o.strides[:-1]
    if len(lead_shape) < 2:
        return None
    outer_shape, outer_st = lead_shape[:-1], lead_st[:-1]
    for k in range(len(outer_shape) - 1):
        if outer_shape[k] > 1 and outer_st[k] != outer_st[k + 1] * outer_shape[k + 1]:
            return None
    r1 = lead_shape[-1]
    return o, math.prod(lead_shape), o.shape[-1], r1, outer_st[-1], lead_st[-1], o.strides[-1]


def _short_layout(n, rows, packed):
    """(padded width pw — values, or words when packed —, cells per thread, padded rows) for the short-row
    kernels: the group tile, 256 × cells, holds exactly 8 rows of pw."""
    width = -(-n // 2) if packed else n
    pw = -(-width // 32) * 32
    return pw, pw * _RPG // 256, -(-rows // _RPG) * _RPG


def _short_result(r, x_shape, rows, n, packed, dtype):
    """(padded rows, pw) result → array of x_shape: rows cropped, words reinterpreted, columns cropped (views)."""
    if packed:
        r = Array(r._handle, None, r.device, shape=(r.shape[0], r.shape[1] * 2), dtype=dtype.np)
    if r.shape[0] != rows:
        r = getitem(r, (slice(0, rows),))
        r = getitem(r, (slice(None), slice(0, n))) if r.shape[1] != n else r
        return reshape(r, x_shape)
    r = reshape(r, tuple(x_shape[:-1]) + (r.shape[1],))
    return r if r.shape[-1] == n else getitem(r, (Ellipsis, slice(0, n)))


def _padded_rows_result(r, x_shape, n, dtype=None):
    """Result (rows, padded) of a per-row kernel as an array of `x_shape`: reshaped to (*lead, padded) without
    copy, then the first n columns as a view (no copy). `dtype`: reinterpretation of u32 words as bf16."""
    padded = r.shape[-1]
    if dtype is not None:
        padded *= 2
        r = Array(r._handle, None, r.device, shape=(r.shape[0], padded), dtype=dtype.np)
    r = reshape(r, tuple(x_shape[:-1]) + (padded,))
    return r if padded == n else getitem(r, (Ellipsis, slice(0, n)))


@functools.cache
def _softmax_grad_kernel(cells: int, log: bool):
    """Backward of the fused softmax, per row: softmax: y·(g − Σ g·y); log-softmax: g − exp(y)·Σ g."""
    L = ["    r, j0 = gs.index()\n", "    lane = gs.lane()\n", f"    sh = gs.shared(gs.f32, {GROUP})\n",
         "    s = 0.0\n", f"    for c in range(lane, n, {GROUP}):\n",
         ("        s += g[r * n + c]\n" if log else "        s += g[r * n + c] * y[r * n + c]\n"),
         "    sh[lane] = s\n", "    gs.barrier()\n"]
    L += _tree("sum")
    L += ["    tot = sh[0]\n"]
    L += _write_cells(cells, "g[r * n + c] - gs.exp(y[r * n + c]) * tot" if log else "y[r * n + c] * (g[r * n + c] - tot)")
    src = ("def tensor_softmax_grad(y: gs.f32[\"s\"], g: gs.f32[\"s\"], n: gs.i32) -> gs.f32[\"rows\", \"cp\"]:\n"
           + "".join(L))
    return _jit(src, "tensor_softmax_grad", group=GROUP, cells=cells if cells > 1 else None, dims=("rows", "cp"))



def _write_cells(cells, value):
    """Final section: each thread writes the cells lane + k·256 (k < cells), 0 beyond the row's end."""
    if cells == 1:
        return ["    c = lane\n", "    v = 0.0\n", "    if c < n:\n", f"        v = {value}\n", "    return v\n"]
    return [f"    for k in range({cells}):\n", f"        c = lane + k * {GROUP}\n", "        v = 0.0\n",
            "        if c < n:\n", f"            v = {value}\n", "        gs.store(k, v)\n"]


def _rows_view(x):
    """(operand, rows, n, row stride, element stride) of `x` seen as rows over its last axis, or None if its
    leading axes do not merge into one stride."""
    o = operand(x)
    if not o.shape:
        return None
    n, rows = o.shape[-1], math.prod(o.shape[:-1])
    lead_shape, lead_st = o.shape[:-1], o.strides[:-1]
    sr = lead_st[-1] if lead_shape else 0
    for k in range(len(lead_shape) - 1):
        if lead_shape[k] > 1 and lead_st[k] != lead_st[k + 1] * lead_shape[k + 1]:
            return None
    return o, rows, n, sr, o.strides[-1]


def softmax(x, axis: int = -1, log: bool = False) -> Array:
    """softmax (or log-softmax) along `axis`, stable (max subtracted): one fused kernel per call along the last
    axis (a view of another axis is moved there first)."""
    x = x if isinstance(x, Array) else _as_array(x)
    nd = x.ndim
    axis %= nd
    if axis != nd - 1:
        perm = [d for d in range(nd) if d != axis] + [axis]
        inv = list(np.argsort(perm))
        return transpose(softmax(transpose(x, perm), -1, log), inv)
    rv = _rows_view(x)
    if rv is None:
        r2 = _rows_view2(x)
        if r2 is not None and r2[2] <= _SHORT_ROW:   # e.g. a matmul result cropped from its padding
            o, rows, n, r1, so, sr, sc = r2
            out = o.dtype if o.dtype.name in ("f32", "bf16") else f32
            packed = out.name == "bf16"
            pw, units, prows = _short_layout(n, rows, packed)
            r = _softmax_short_kernel(o.dtype, packed, units, log)(o.flat, n, rows, o.offset, r1, so, sr, sc, pw,
                                                                  device=_device([o]), dims={"rows": prows, "cp": pw})
            return _short_result(r, x.shape, rows, n, packed, out)
        return softmax(contiguous(x), -1, log)
    o, rows, n, sr, sc = rv
    cells = max(1, -(-n // GROUP))
    if cells > 64:
        raise ValueError("softmax: rows of at most 16,384 values")
    out = o.dtype if o.dtype.name in _FLOAT_RESULT else f32
    if n <= _SHORT_ROW and out.name in ("f32", "bf16"):
        packed = out.name == "bf16"
        pw, units, prows = _short_layout(n, rows, packed)
        r = _softmax_short_kernel(o.dtype, packed, units, log)(o.flat, n, rows, o.offset, rows, 0, sr, sc, pw,
                                                              device=_device([o]), dims={"rows": prows, "cp": pw})
        return _short_result(r, x.shape, rows, n, packed, out)
    if out.name == "bf16":
        pairs = -(-n // (2 * GROUP))
        r = _softmax_kernel_bf16(o.dtype, pairs, log)(o.flat, n, o.offset, sr, sc, device=_device([o]),
                                                      dims={"rows": rows, "cw": pairs * GROUP})
        return _padded_rows_result(r, x.shape, n, out)
    r = _softmax_kernel(o.dtype, out, cells, log)(o.flat, n, o.offset, sr, sc, device=_device([o]),
                                                   dims={"rows": rows, "cp": cells * GROUP})
    return _padded_rows_result(r, x.shape, n)


def softmax_grad(y, g, log: bool = False, out_dtype=None) -> Array:
    """Gradient of `softmax` along the last axis from its output `y` and the gradient `g` (f32 or bf16 each,
    read through their strides when their rows merge), result in `out_dtype` (f32 by default, or bf16)."""
    out = out_dtype or f32
    y2, g2 = _rows_view2(y), _rows_view2(g)
    if y2 is not None and g2 is not None and tuple(y.shape) == tuple(g.shape) and y2[2] <= _SHORT_ROW:
        (oy, rows, n, ry1, soy, sry, scy), (og, _, _, rg1, sog, srg, scg) = y2, g2
        packed = out.name == "bf16"
        pw, units, prows = _short_layout(n, rows, packed)
        r = _softmax_grad_short_kernel(oy.dtype, og.dtype, packed, units, log)(
            oy.flat, og.flat, n, rows, oy.offset, ry1, soy, sry, scy, og.offset, rg1, sog, srg, scg, pw,
            device=_device([oy, og]), dims={"rows": prows, "cp": pw})
        return _short_result(r, y.shape, rows, n, packed, out)
    ry, rg = _rows_view(y), _rows_view(g)
    if ry is not None and rg is not None and tuple(y.shape) == tuple(g.shape):
        (oy, rows, n, sry, scy), (og, _, _, srg, scg) = ry, rg
        if out.name == "bf16":
            pairs = -(-n // (2 * GROUP))
            r = _softmax_grad_kernel_typed(oy.dtype, og.dtype, out, pairs, log)(
                oy.flat, og.flat, n, oy.offset, sry, scy, og.offset, srg, scg, device=_device([oy, og]),
                dims={"rows": rows, "cw": pairs * GROUP})
            return _padded_rows_result(r, y.shape, n, out)
        cells = max(1, -(-n // GROUP))
        r = _softmax_grad_kernel_typed(oy.dtype, og.dtype, f32, cells, log)(
            oy.flat, og.flat, n, oy.offset, sry, scy, og.offset, srg, scg, device=_device([oy, og]),
            dims={"rows": rows, "cp": cells * GROUP})
        return _padded_rows_result(r, y.shape, n)
    y, g = contiguous(y), contiguous(g)
    y = y if y.dtype == np.float32 else astype(y, f32)
    g = g if g.dtype == np.float32 else astype(g, f32)
    n = y.shape[-1]
    rows = y.size // n
    cells = max(1, -(-n // GROUP))
    r = _softmax_grad_kernel(cells, log)(reshape(y, (-1,)), reshape(g, (-1,)), n,
                                         dims={"rows": rows, "cp": cells * GROUP})
    if cells * GROUP != n:
        r = contiguous(getitem(r, (slice(None), slice(0, n))))
    return reshape(r, y.shape)
