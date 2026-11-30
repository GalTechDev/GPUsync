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

import numpy as np

from ._array import Array
from ._types import BY_NUMPY, DType, f32, f64, i32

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


def elementwise(expr: str, args, out_dtype: DType, *, device=None, float_inputs=False) -> Array:
    """Runs `expr` (DSL expression of v0… for the arrays, c0… for the numbers, in order) element by element
    over the broadcast shape of the arrays."""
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
    dts = {operand(a).dtype for a in arrays}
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
def _setitem_kernel(t: DType, tv: DType, kinds: tuple):
    """New content of an array: the value inside the region selected by basic indexing, the old content
    elsewhere. `kinds[d]`: "i" (integer index) or "s" (slice) for each axis of the array."""
    rank = len(kinds)
    params = [f"x: {_t(t)}[\"s\"]", f"val: {_t(tv)}[\"sv\"]"] + [f"sz{d}: gs.i32" for d in range(rank)]
    params += [f"a{d}: gs.i32" for d in range(rank)] + [f"b{d}: gs.i32" for d in range(rank)]
    params += [f"m{d}: gs.i32" for d in range(rank)] + ["ov: gs.i32"] + [f"w{d}: gs.i32" for d in range(rank)]
    lines = [_index_line(rank)]
    flat = " + ".join(f"i{d} * {'*'.join([f'sz{e}' for e in range(d + 1, rank)]) or '1'}" for d in range(rank))
    lines.append(f"    old = x[{flat}]\n")
    for d in range(rank):
        if kinds[d] == "i":
            lines.append(f"    if i{d} != a{d}:\n        return old\n")
        else:
            lines.append(f"    q{d} = (i{d} - a{d}) // b{d}\n")
            lines.append(f"    if q{d} * b{d} != i{d} - a{d} or q{d} < 0 or q{d} >= m{d}:\n        return old\n")
    addr = " + ".join(["ov"] + [f"q{d} * w{d}" for d in range(rank) if kinds[d] == "s"])
    lines.append(f"    return val[{addr}]\n")
    dims = ", ".join(f'"n{d}"' for d in range(rank))
    src = f"def tensor_setitem({', '.join(params)}) -> {_t(t)}[{dims}]:\n" + "".join(lines)
    return _jit(src, "tensor_setitem", dims=_dim_names(rank))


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
    # Region selected by the key, axis by axis of x.
    if any(k is Ellipsis for k in keyt):
        i = keyt.index(Ellipsis)
        used = sum(1 for k in keyt if k is not None and k is not Ellipsis)
        keyt = keyt[:i] + (slice(None),) * (x.ndim - used) + keyt[i + 1:]
    keyt = tuple(k for k in keyt if k is not None)
    if len(keyt) > x.ndim:
        raise IndexError(f"too many indices for an array of {x.ndim} dimension(s)")
    keyt = keyt + (slice(None),) * (x.ndim - len(keyt))
    kinds, starts, steps, lens, region = [], [], [], [], []
    for d, k in enumerate(keyt):
        n = x.shape[d]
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
    v = operand(value if not isinstance(value, (int, float)) else np.asarray(value, x.dtype))
    region = tuple(region)
    if v.shape != region:
        broadcast_shapes(v.shape, region)
    vst = list(_aligned(v, region)) if region else []
    w, j = [], 0
    for d in range(x.ndim):
        if kinds[d] == "s":
            w.append(vst[j])
            j += 1
        else:
            w.append(0)
    xo = operand(x)
    call = [xo.flat, v.flat] + list(x.shape) + starts + steps + lens + [v.offset] + w
    new = _setitem_kernel(xo.dtype, v.dtype, tuple(kinds))(*call, device=x.device, dims=_dims(x.shape))
    x._handle, x._host, x._ready = new._handle, None, False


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
        return softmax(contiguous(x), -1, log)
    o, rows, n, sr, sc = rv
    cells = max(1, -(-n // GROUP))
    if cells > 64:
        raise ValueError("softmax: rows of at most 16,384 values")
    out = o.dtype if o.dtype.name in _FLOAT_RESULT else f32
    r = _softmax_kernel(o.dtype, out, cells, log)(o.flat, n, o.offset, sr, sc, device=_device([o]),
                                                   dims={"rows": rows, "cp": cells * GROUP})
    if cells * GROUP != n:
        r = contiguous(getitem(r, (slice(None), slice(0, n))))
    return reshape(r, x.shape)


def softmax_grad(y, g, log: bool = False) -> Array:
    """Gradient of `softmax` along the last axis from its output `y` (f32) and the gradient `g` (f32)."""
    y, g = contiguous(y), contiguous(g)
    n = y.shape[-1]
    rows = y.size // n
    cells = max(1, -(-n // GROUP))
    r = _softmax_grad_kernel(cells, log)(reshape(y, (-1,)), reshape(g, (-1,)), n,
                                         dims={"rows": rows, "cp": cells * GROUP})
    if cells * GROUP != n:
        r = contiguous(getitem(r, (slice(None), slice(0, n))))
    return reshape(r, y.shape)
