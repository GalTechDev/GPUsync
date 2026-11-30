"""Floating-point matrix product: `gs.matmul(a, b)` in f32, f16 and bf16, batched, transposed or strided.

Written with GPUsync kernels. On a GPU, 64 × 64 output tiles: a group of 256 threads, 4 × 4 cells per thread,
the operands staged in shared memory 16 values of k at a time, accumulated in f32. The tiles are written in a
padded "tile-major" f32 buffer (`group=` needs whole tiles), then put back in order, converted to the output
type, by a second kernel. On `cpu:0`, one interpreted thread per cell.

The operands are read through strides (in elements), passed as scalars: a transposed or strided NumPy view
is read in place, without a copy, and a batch dimension of stride 0 broadcasts an operand over the batch.
"""


import functools

import numpy as np

from ._array import Array
from ._device import resolve
from ._types import BY_NUMPY, bf16, f16, f32

TILE = 64
_FLOATS = ("f32", "f16", "bf16")


@functools.cache
def _tiled(ta, tb):
    """Tiled kernel for operands of types `ta`, `tb` (any of f32, f16, bf16)."""
    from ._kernel import kernel
    import gpusync as gs

    @kernel(group=256, cells=16)
    def matmul_tiles(a: ta["la"], b: tb["lb"], tiles: gs.i32["nb", "tm", "tn"], cells: gs.i32["t"], M: gs.i32,
                     N: gs.i32, K: gs.i32, sab: gs.i32, sam: gs.i32, sak: gs.i32, sbb: gs.i32, sbk: gs.i32,
                     sbn: gs.i32) -> gs.f32["nb", "tm", "tn", "t"]:
        bt, ti, tj, t0 = gs.index()
        r = gs.lane()
        a_s = gs.shared(gs.f32, 1024)  # 64 rows × 16 values of k
        b_s = gs.shared(gs.f32, 1024)  # 16 values of k × 64 columns
        acc = gs.local(gs.f32, 16)
        ri = (r // 16) * 4  # first row of the thread's 4 × 4 cells, in the tile
        cj = (r % 16) * 4  # first column
        abase = bt * sab
        bbase = bt * sbb
        for k0 in range(0, K, 16):
            for q in range(4):
                e = r + q * 256
                gi = ti * 64 + e // 16
                gk = k0 + e % 16
                va = 0.0
                if gi < M and gk < K:
                    va = a[abase + gi * sam + gk * sak]
                a_s[e] = va
                hk = k0 + e // 64
                gj = tj * 64 + e % 64
                vb = 0.0
                if hk < K and gj < N:
                    vb = b[bbase + hk * sbk + gj * sbn]
                b_s[e] = vb
            gs.barrier()
            for kk in range(16):
                a0 = a_s[(ri + 0) * 16 + kk]
                a1 = a_s[(ri + 1) * 16 + kk]
                a2 = a_s[(ri + 2) * 16 + kk]
                a3 = a_s[(ri + 3) * 16 + kk]
                b0 = b_s[kk * 64 + cj + 0]
                b1 = b_s[kk * 64 + cj + 1]
                b2 = b_s[kk * 64 + cj + 2]
                b3 = b_s[kk * 64 + cj + 3]
                acc[0] += a0 * b0
                acc[1] += a0 * b1
                acc[2] += a0 * b2
                acc[3] += a0 * b3
                acc[4] += a1 * b0
                acc[5] += a1 * b1
                acc[6] += a1 * b2
                acc[7] += a1 * b3
                acc[8] += a2 * b0
                acc[9] += a2 * b1
                acc[10] += a2 * b2
                acc[11] += a2 * b3
                acc[12] += a3 * b0
                acc[13] += a3 * b1
                acc[14] += a3 * b2
                acc[15] += a3 * b3
            gs.barrier()
        # Cell c of thread r is tile cell r + 256·c: row ri + c // 4, column cj + c % 4 (see _untile).
        for c in range(16):
            gs.store(c, acc[c])

    return matmul_tiles


@functools.cache
def _untile(to):
    """Tile-major f32 buffer → (batch, M, N) in type `to`."""
    from ._kernel import kernel
    import gpusync as gs

    @kernel
    def matmul_untile(t: gs.f32["nb", "tm", "tn", "t"], rows: gs.i32["m"], cols: gs.i32["n"]) -> to["nb", "m", "n"]:
        bt, i, j = gs.index()
        ii = i % 64
        jj = j % 64
        r = (ii // 4) * 16 + jj // 4
        c = (ii % 4) * 4 + jj % 4
        return t[bt, i // 64, j // 64, r + 256 * c]

    return matmul_untile


@functools.cache
def _naive(ta, tb, to):
    """One thread per cell (the interpreter, `cpu:0`: groups of 256 system threads would be slow)."""
    from ._kernel import kernel
    import gpusync as gs

    @kernel
    def matmul_cells(a: ta["la"], b: tb["lb"], shape: gs.i32["nb", "m", "n"], K: gs.i32, sab: gs.i32,
                     sam: gs.i32, sak: gs.i32, sbb: gs.i32, sbk: gs.i32, sbn: gs.i32) -> to["nb", "m", "n"]:
        bt, i, j = gs.index()
        s = 0.0
        pa = bt * sab + i * sam
        pb = bt * sbb + j * sbn
        for k in range(K):
            s += a[pa + k * sak] * b[pb + k * sbk]
        return s

    return matmul_cells


def _dtype_of(x):
    dt = BY_NUMPY.get(np.dtype(x.dtype))
    if dt is None or dt.name not in _FLOATS:
        raise TypeError(f"gs.matmul: f32, f16 or bf16 operands expected, got {x.dtype}")
    return dt


def _operand(x, name):
    """(flat operand, shape, strides in elements): a flat view of the memory read, without a copy when
    possible (NumPy views with non-negative strides, gs.Array results)."""
    if isinstance(x, Array) and x._view is not None:
        x = x.contiguous()
    if isinstance(x, Array):
        if x._ready:
            return _operand(x._host, name)
        flat = Array(x._handle, None, x.device, shape=(x.size,), dtype=x.dtype)
        strides = tuple(int(s) for s in np.cumprod((1,) + x.shape[:0:-1])[::-1])
        return flat, x.shape, strides
    a = np.asarray(x)
    if a.ndim < 2:
        raise ValueError(f"gs.matmul: '{name}' must have at least 2 dimensions, got shape {a.shape}")
    item = a.itemsize
    if a.size == 0 or any(s < 0 or s % item for s in a.strides):
        a = np.ascontiguousarray(a)
    extent = 1 + sum((n - 1) * s // item for n, s in zip(a.shape, a.strides))
    flat = np.lib.stride_tricks.as_strided(a, shape=(extent,), strides=(item,), writeable=False)
    return flat, a.shape, tuple(s // item for s in a.strides)


def _batch_stride(shape, strides, batch):
    """Single stride over the (flattened) batch dimensions, or None if they do not merge."""
    if len(shape) == 2:
        return 0
    lead_shape, lead_strides = shape[:-2], strides[:-2]
    if tuple(lead_shape) != tuple(batch[len(batch) - len(lead_shape):]) or len(lead_shape) != len(batch):
        return None
    for k in range(len(lead_shape) - 1):
        if lead_shape[k] > 1 and lead_strides[k] != lead_strides[k + 1] * lead_shape[k + 1]:
            return None
    return lead_strides[-1] if lead_shape[-1] > 1 else (lead_strides[-2] * lead_shape[-2] if len(lead_shape) > 1 else 0)


def matmul(a, b, *, transpose_a: bool = False, transpose_b: bool = False, out_dtype=None, device=None) -> Array:
    """Matrix product `a @ b` on the GPU, accumulated in f32.

    - `a`: (..., M, K) (or (..., K, M) with `transpose_a=True`), `b`: (..., K, N) (or (..., N, K) with
      `transpose_b=True`); NumPy arrays (views with any non-negative strides, read in place) or `gs.Array`
      results;
    - leading dimensions: the batch (same on both sides, or absent on one side: that operand is shared by
      the whole batch);
    - types: f32, f16, bf16 (mixed allowed); result in `out_dtype` (`gs.f32`, `gs.f16`, `gs.bf16`), by
      default the type of the operands when they agree, f32 otherwise; rounded once, to nearest even.

    Returns a `gs.Array` of shape (..., M, N) (on the device: it can feed the next kernel directly).
    """
    ta, tb = _dtype_of(a), _dtype_of(b)
    to = out_dtype if out_dtype is not None else (ta if ta == tb else f32)
    if to not in (f32, f16, bf16):
        raise TypeError(f"gs.matmul: out_dtype must be gs.f32, gs.f16 or gs.bf16, got {to!r}")
    fa, sha, sta = _operand(a, "a")
    fb, shb, stb = _operand(b, "b")
    if len(sha) < 2 or len(shb) < 2:
        raise ValueError(f"gs.matmul: operands of at least 2 dimensions expected, got {sha} and {shb}")
    # (M, K) and (K, N) views of the last two axes.
    (m, ka), (sam, sak) = (sha[-2:], sta[-2:]) if not transpose_a else (sha[-1:-3:-1], sta[-1:-3:-1])
    (kb, n), (sbk, sbn) = (shb[-2:], stb[-2:]) if not transpose_b else (shb[-1:-3:-1], stb[-1:-3:-1])
    if ka != kb:
        raise ValueError(f"gs.matmul: inner dimensions differ: a {tuple(sha)} gives k = {ka}, b {tuple(shb)} gives k = {kb}")
    ba, bb = tuple(sha[:-2]), tuple(shb[:-2])
    if ba and bb and ba != bb:
        raise ValueError(f"gs.matmul: batch dimensions differ: {ba} and {bb} (one side may have none)")
    batch = ba or bb
    sab, sbb = _batch_stride(sha, sta, batch), _batch_stride(shb, stb, batch)
    if sab is None or sbb is None:  # batch axes that do not merge into one stride: copy
        a2 = np.ascontiguousarray(np.asarray(a)) if sab is None else a
        b2 = np.ascontiguousarray(np.asarray(b)) if sbb is None else b
        return matmul(a2, b2, transpose_a=transpose_a, transpose_b=transpose_b, out_dtype=to, device=device)
    nb = int(np.prod(batch, dtype=np.int64)) if batch else 1
    k = ka
    for size in (fa.size if isinstance(fa, Array) else fa.shape[0], fb.size if isinstance(fb, Array) else fb.shape[0]):
        if size >= 2**31:
            raise ValueError("gs.matmul: operands of more than 2³¹ − 1 elements are not supported")
    if device is None:
        device = next((x.device for x in (a, b) if isinstance(x, Array)), None)
    dev = resolve(device)
    out_shape = (*batch, m, n)
    if m == 0 or n == 0 or nb == 0:
        return Array(None, np.zeros(out_shape, to.np), dev)
    strides = (sab, sam, sak, sbb, sbk, sbn)
    if dev == "cpu:0" or k == 0:
        r = _naive(ta, tb, to)(fa, fb, _shape_carrier(nb, m, n), k, *strides, device=dev)
    else:
        tm, tn = -(-m // TILE), -(-n // TILE)
        t = _tiled(ta, tb)(fa, fb, _shape_carrier(nb, tm, tn), _shape_carrier(TILE * TILE), m, n, k, *strides,
                           device=dev)
        r = _untile(to)(t, _shape_carrier(m), _shape_carrier(n), device=dev)
    return _reshaped(r, out_shape)


@functools.cache
def _carrier(shape):
    return np.zeros(shape, np.int32)


def _shape_carrier(*shape):
    """Small i32 array whose only role is to give its dimensions to an indexed kernel."""
    return _carrier(tuple(int(s) for s in shape))


def _reshaped(r: Array, shape) -> Array:
    if tuple(r.shape) == tuple(shape):
        return r
    if r._view is not None:
        from . import _tensor

        return _tensor.reshape(r, shape)
    if r._ready:
        return Array(None, r._host.reshape(shape), r.device)
    return Array(r._handle, None, r.device, shape=tuple(shape), dtype=r.dtype)


# ───────────────────────────── convolution ─────────────────────────────


@functools.cache
def _im2col(t):
    """(N, C, H, W) → columns (N, C·kh·kw, Ho·Wo) of the convolution, zero outside the image (padding)."""
    from ._kernel import kernel
    import gpusync as gs

    @kernel
    def conv_im2col(x: t["n", "c", "h", "w"], ck: gs.i32["r"], pos: gs.i32["p"], kh: gs.i32, kw: gs.i32,
                    stride: gs.i32, pad: gs.i32, wo: gs.i32) -> t["n", "r", "p"]:
        b, r, p = gs.index()
        c = r // (kh * kw)
        q = r % (kh * kw)
        ii = (p // wo) * stride - pad + q // kw
        jj = (p % wo) * stride - pad + q % kw
        v = 0.0
        if ii >= 0 and ii < x.shape[2] and jj >= 0 and jj < x.shape[3]:
            v = x[b, c, ii, jj]
        return v

    return conv_im2col


@functools.cache
def _add_bias(t, tb):
    from ._kernel import kernel
    import gpusync as gs

    @kernel
    def conv_bias(y: t["n", "o", "p"], bias: tb["o"]) -> t["n", "o", "p"]:
        b, o, p = gs.index()
        return y[b, o, p] + bias[o]

    return conv_bias


def _as_shape(x, shape):
    """Same data, another shape (NumPy reshape, or a gs.Array: a view, or a copy if the memory requires it)."""
    if isinstance(x, Array):
        from . import _tensor

        return _tensor.reshape(x, shape)
    return np.ascontiguousarray(x).reshape(shape)


def _conv_geometry(x_shape, w_shape, stride, padding):
    if len(x_shape) != 4 or len(w_shape) != 4:
        raise ValueError(f"gs.conv2d: x (N, C, H, W) and w (O, C, kh, kw) expected, got {tuple(x_shape)} and {tuple(w_shape)}")
    n, c, h, wd = x_shape
    o, cw, kh, kw = w_shape
    if c != cw:
        raise ValueError(f"gs.conv2d: x has {c} channels, w expects {cw}")
    ho = (h + 2 * padding - kh) // stride + 1
    wo = (wd + 2 * padding - kw) // stride + 1
    if ho <= 0 or wo <= 0 or stride < 1 or padding < 0:
        raise ValueError(f"gs.conv2d: empty output (image {h}×{wd}, kernel {kh}×{kw}, stride {stride}, padding {padding})")
    return n, c, h, wd, o, kh, kw, ho, wo


def conv2d(x, w, bias=None, *, stride: int = 1, padding: int = 0, out_dtype=None, device=None) -> Array:
    """2-D convolution (cross-correlation, as `torch.nn.functional.conv2d`), NCHW layout.

    `x` (N, C, H, W), `w` (O, C, kh, kw), `bias` (O,) or None; f32, f16 or bf16 (accumulated in f32).
    Computed as im2col (a kernel builds the (N, C·kh·kw, Ho·Wo) columns) followed by `gs.matmul`.
    Returns a `gs.Array` (N, O, Ho, Wo), Ho = (H + 2·padding − kh) // stride + 1 (same for Wo).
    """
    tx, tw = _dtype_of(x), _dtype_of(w)
    n, c, h, wd, o, kh, kw, ho, wo = _conv_geometry(x.shape, w.shape, stride, padding)
    if device is None:
        device = next((v.device for v in (x, w, bias) if isinstance(v, Array)), None)
    dev = resolve(device)
    cols = _im2col(tx)(x, _shape_carrier(c * kh * kw), _shape_carrier(ho * wo), kh, kw, stride, padding, wo,
                       device=dev)
    y = matmul(_as_shape(w, (o, c * kh * kw)), cols, out_dtype=out_dtype, device=dev)  # (N, O, Ho·Wo)
    if bias is not None:
        if tuple(np.shape(bias)) != (o,):
            raise ValueError(f"gs.conv2d: bias of shape ({o},) expected, got {tuple(np.shape(bias))}")
        y = _add_bias(BY_NUMPY[np.dtype(y.dtype)], _dtype_of(bias))(y, bias, device=dev)
    return _reshaped(y, (n, o, ho, wo))
