"""Math functions usable in a kernel (`gs.sqrt(x)`…).

Inside a kernel they are translated to native GPU functions. Outside a kernel they are the matching
NumPy functions: the original Python function stays runnable as is.
"""

import functools as _functools
import math as _m

import numpy as _np

sqrt = _np.sqrt
exp = _np.exp
exp2 = _np.exp2
log = _np.log
log2 = _np.log2
sin = _np.sin
cos = _np.cos
tan = _np.tan
tanh = _np.tanh
atan2 = _np.arctan2
floor = _np.floor
ceil = _np.ceil
pow = _np.power
abs = _np.abs
log1p = _np.log1p
expm1 = _np.expm1
_erf = _np.vectorize(_m.erf, otypes=[_np.float64])


def erf(x):
    """Error function (NumPy has none: `math.erf` element by element, in the type of `x`)."""
    a = _np.asarray(x)
    out = _erf(a).astype(a.dtype if a.dtype.kind == "f" else _np.float64)
    return out[()] if out.ndim == 0 else out


def rsqrt(x):
    """1 / sqrt(x)."""
    return 1 / _np.sqrt(x)


def min(*values):
    """Element-wise minimum of 2 values or more (np.minimum takes only 2)."""
    return _functools.reduce(_np.minimum, values)


def max(*values):
    """Element-wise maximum of 2 values or more (np.maximum takes only 2)."""
    return _functools.reduce(_np.maximum, values)



def bitcast(value, dtype):
    """Same bits read as another type of the same size: `gs.bitcast(x, gs.u32)` (f32 / i32 / u32,
    f64 / i64 / u64). Python numbers count as 32-bit values, as in a kernel."""
    a = _np.asarray(value)
    if type(value) in (bool, int, float) and a.dtype.itemsize == 8:
        a = a.astype(_np.float32 if a.dtype.kind == "f" else _np.int32)
    if a.dtype.itemsize != dtype.np.itemsize:
        raise TypeError(f"gs.bitcast: {a.dtype} → gs.{dtype.name}: the two types must have the same size")
    out = a.view(dtype.np)
    return out[()] if out.ndim == 0 else out


from ._random import randn, random, random_u32  # noqa: E402  (also usable in kernels)


def mulhi(a, b):
    """High half of the full product of two integers of the same type (32 or 64 bits): for u32,
    (a * b) >> 32 computed without overflow. In a kernel: native GPU instruction when there is one."""
    a, b = _np.asarray(a), _np.asarray(b)
    bits = a.dtype.itemsize * 8
    full = a.astype(object) * b.astype(object)
    return _np.asarray(full >> bits).astype(a.dtype)


def _bits(a):
    a = _np.asarray(a)
    if a.dtype.kind not in "iu":
        raise TypeError("gs.popcount / gs.clz / gs.ctz expect integers")
    return a, a.dtype.itemsize * 8, a.astype(_np.uint64) & _np.uint64((1 << (a.dtype.itemsize * 8)) - 1)


def popcount(x):
    """Number of bits set in an integer (32 or 64 bits), as the same type. In a kernel: native GPU instruction."""
    a, bits, u = _bits(x)
    return _np.asarray(_np.vectorize(lambda v: bin(int(v)).count("1"), otypes=[_np.int64])(u)).astype(a.dtype)


def clz(x):
    """Number of leading zero bits (the width of the type for 0)."""
    a, bits, u = _bits(x)
    return _np.asarray(_np.vectorize(lambda v: bits - int(v).bit_length(), otypes=[_np.int64])(u)).astype(a.dtype)


def ctz(x):
    """Number of trailing zero bits (the width of the type for 0)."""
    a, bits, u = _bits(x)
    f = lambda v: bits if int(v) == 0 else (int(v) & -int(v)).bit_length() - 1
    return _np.asarray(_np.vectorize(f, otypes=[_np.int64])(u)).astype(a.dtype)


def index():
    """In an indexed kernel: coordinates of the output cell being computed (`i, j = gs.index()`).

    Outside a kernel there is no current cell: call the kernel, not the Python function.
    """
    raise RuntimeError("gs.index() only makes sense inside a kernel (@gs.kernel) with named dimensions")


def local(dtype, n):
    """Array local to each cell (`buf = gs.local(gs.f32, 64)`), zero-filled, of constant size."""
    return _np.zeros(n, dtype=dtype.np)


def shared(dtype, n):
    """In a kernel with group=: array shared by the group's threads (`t = gs.shared(gs.f32, 256)`),
    zero-filled, of constant size. Writing then reading a cell of another thread needs gs.barrier()."""
    return _np.zeros(n, dtype=dtype.np)


def lane():
    """In a kernel with group=: position of the thread in its group, from 0 to group − 1."""
    raise RuntimeError("gs.lane() only makes sense inside a kernel with group= (@gs.kernel(group=256))")


def barrier():
    """In a kernel with group=: waits for every thread of the group; their writes to gs.shared
    are visible afterwards. Every thread of the group must reach the same barrier."""
    raise RuntimeError("gs.barrier() only makes sense inside a kernel with group= (@gs.kernel(group=256))")


def store(k, value):
    """In a kernel with cells=: writes the thread's k-th output cell (cells start + r + k·group)."""
    raise RuntimeError("gs.store() only makes sense inside a kernel with cells= (@gs.kernel(group=1024, cells=8))")


def matmul_u8(c, a, b, m, n, k):
    """In a kernel with group=: byte matrix product, collective (the whole group, barrier
    before and after). a: m rows of k bytes, b: n columns of k bytes (4 bytes per u32 word, least
    significant byte first); c[i·n + j] += Σ_t a[i, t]·b[j, t], sums modulo 2³². Tensor Cores with CUDA
    (Ampere and later), a portable loop elsewhere."""
    ab = _np.asarray(a, dtype=_np.uint32)[: m * k // 4].view(_np.uint8).reshape(m, k).astype(_np.uint64)
    bb = _np.asarray(b, dtype=_np.uint32)[: n * k // 4].view(_np.uint8).reshape(n, k).astype(_np.uint64)
    prod = (ab @ bb.T) & 0xFFFFFFFF
    cc = _np.asarray(c)
    cc[: m * n] = ((cc[: m * n].astype(_np.uint64) + prod.reshape(-1)) & 0xFFFFFFFF).astype(cc.dtype)


def atomic_add(out, index, value):
    """In a kernel with grid=: out[index] += value, without conflicts between grid cells."""
    _np.add.at(out, index, value)


def atomic_min(out, index, value):
    """In a kernel with grid=: out[index] = min(out[index], value), without conflicts."""
    _np.minimum.at(out, index, value)


def atomic_max(out, index, value):
    """In a kernel with grid=: out[index] = max(out[index], value), without conflicts."""
    _np.maximum.at(out, index, value)


def atomic_or(out, index, value):
    """In a kernel with grid=: out[index] |= value (integers), without conflicts: sets bits of a mask."""
    _np.bitwise_or.at(out, index, value)


def atomic_and(out, index, value):
    """In a kernel with grid=: out[index] &= value (integers), without conflicts: clears bits of a mask."""
    _np.bitwise_and.at(out, index, value)


def write(out, index, value):
    """In a kernel with grid=: out[index] = value. If several cells write the same place, one of them wins.

    With `out=` set to an array that is still on the GPU, the kernel changes it in place: only the cells written
    move, the rest of the array is not copied (editing a few voxels of a large world)."""
    out[index] = value


pi = _m.pi
e = _m.e
tau = _m.tau
inf = _m.inf
nan = _m.nan

__all__ = [
    "sqrt", "exp", "exp2", "log", "log2", "sin", "cos", "tan", "tanh", "atan2",
    "floor", "ceil", "pow", "abs", "min", "max", "erf", "log1p", "expm1", "rsqrt", "bitcast", "random", "randn", "random_u32", "mulhi", "popcount", "clz", "ctz", "index", "local", "shared", "lane", "barrier", "matmul_u8", "store", "atomic_add", "atomic_min", "atomic_max", "atomic_or", "atomic_and", "write", "pi", "e", "tau", "inf", "nan",
]
