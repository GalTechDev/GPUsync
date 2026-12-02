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
from ._device import _by_id, resolve
from ._types import BY_NUMPY, bf16, f16, f32

TILE = 64
_FLOATS = ("f32", "f16", "bf16")


@functools.cache
def _tiled(ta, tb):
    """Tiled kernel for operands of types `ta`, `tb` (any of f32, f16, bf16)."""
    from ._kernel import kernel
    import gpusync as gs

    @kernel(group=256, cells=16, dims=("nb", "tm", "tn", "t"))
    def matmul_tiles(a: ta["la"], b: tb["lb"], M: gs.i32, N: gs.i32, K: gs.i32, sab: gs.i32, sam: gs.i32, sak: gs.i32, sbb: gs.i32, sbk: gs.i32,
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

    @kernel(dims=("m", "n"))
    def matmul_untile(t: gs.f32["nb", "tm", "tn", "t"]) -> to["nb", "m", "n"]:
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

    @kernel(dims=("nb", "m", "n"))
    def matmul_cells(a: ta["la"], b: tb["lb"], K: gs.i32, sab: gs.i32,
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


def matmul(a, b, *, transpose_a: bool = False, transpose_b: bool = False, out_dtype=None, device=None,
           view_ok: bool = False) -> Array:
    """Matrix product `a @ b` on the GPU, accumulated in f32.

    - `a`: (..., M, K) (or (..., K, M) with `transpose_a=True`), `b`: (..., K, N) (or (..., N, K) with
      `transpose_b=True`); NumPy arrays (views with any non-negative strides, read in place) or `gs.Array`
      results;
    - leading dimensions: the batch (same on both sides, or absent on one side: that operand is shared by
      the whole batch);
    - `view_ok`: on matrix units, when M or N is not a multiple of 64, return a view on the padded result
      instead of a cropped copy (for consumers that read views through their strides).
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
    if k > 0 and dev != "cpu:0" and _by_id(dev).matrix_units:
        return _matmul_units(fa, fb, ta, tb, to, nb, m, n, k, strides, dev, out_shape, view_ok)
    if dev == "cpu:0" or k == 0:
        r = _naive(ta, tb, to)(fa, fb, k, *strides, device=dev, dims={"nb": nb, "m": m, "n": n})
    else:
        tm, tn = -(-m // TILE), -(-n // TILE)
        t = _tiled(ta, tb)(fa, fb, m, n, k, *strides, device=dev,
                           dims={"nb": nb, "tm": tm, "tn": tn, "t": TILE * TILE})
        r = _untile(to)(t, device=dev, dims={"m": m, "n": n})
    return _reshaped(r, out_shape)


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

    @kernel(dims=("r", "p"))
    def conv_im2col(x: t["n", "c", "h", "w"], kh: gs.i32, kw: gs.i32,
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
    cols = _im2col(tx)(x, kh, kw, stride, padding, wo, device=dev, dims={"r": c * kh * kw, "p": ho * wo})
    y = matmul(_as_shape(w, (o, c * kh * kw)), cols, out_dtype=out_dtype, device=dev)  # (N, O, Ho·Wo)
    if bias is not None:
        if tuple(np.shape(bias)) != (o,):
            raise ValueError(f"gs.conv2d: bias of shape ({o},) expected, got {tuple(np.shape(bias))}")
        y = _add_bias(BY_NUMPY[np.dtype(y.dtype)], _dtype_of(bias))(y, bias, device=dev)
    return _reshaped(y, (n, o, ho, wo))


# ───────────────────────────── matrix units (Metal simdgroup matrices) ─────────────────────────────


_BF16_HELPERS = """fn gs_unpack_bf16(w: u32, i: u32) -> f32 {
    return bitcast<f32>(((w >> ((i & 1u) * 16u)) & 0xffffu) << 16u);
}
fn gs_pack_bf16(v: f32) -> u32 {
    let x = bitcast<u32>(v);
    if ((x & 0x7fffffffu) > 0x7f800000u) { return (x >> 16u) | 0x40u; }
    return (x + 0x7fffu + ((x >> 16u) & 1u)) >> 16u;
}"""


def _native_matmul_wgsl(bk: int = 32, ta: str = "f32", tb: str = "f32", to: str = "f32") -> str:
    """Native WGSL of `_mu_kernel` (same bindings and parameters as the generated module): a 64 × 64 output
    tile per group of 128 threads (4 simdgroups of 32, a 32 × 32 quadrant each: 4 × 4 cooperative 8 × 8
    f32 accumulators), k by steps of 32 staged in shared memory; padded output (nb, mp, np).

    bf16 operands (`ta`, `tb`) are read as 16-bit halves of u32 words and converted to f32 while the tiles are
    staged (no separate conversion pass). A bf16 result (`to`) goes through an f32 tile in shared memory, then
    each thread writes whole words of two values (the padded width np is even: no word is shared between
    threads, no atomic)."""
    acc = [f"c{i}{j}" for i in range(4) for j in range(4)]

    def arr(t):
        return "u32" if t == "bf16" else "f32"

    def load(name, t, idx):
        return f"gs_unpack_bf16({name}[u32({idx}) >> 1u], u32({idx}))" if t == "bf16" else f"{name}[{idx}]"
    lines = [
        "enable wgpu_cooperative_matrix;",
        "// GPUsync — gs.matmul on matrix units (native WGSL, simdgroup matrices)",
        f"@group(0) @binding(0) var<storage, read> p0_a: array<{arr(ta)}>;",
        f"@group(0) @binding(1) var<storage, read> p1_b: array<{arr(tb)}>;",
        f"@group(0) @binding(2) var<storage, read_write> gs_out0: array<{arr(to)}>;",
        "@group(0) @binding(3) var<storage, read> gs_params: array<u32>;",
        f"var<workgroup> tile_a: array<f32, {64 * bk}>;  // 64 rows × {bk} values of k",
        f"var<workgroup> tile_b: array<f32, {64 * bk}>;  // {bk} values of k × 64 columns",
    ]
    if "bf16" in (ta, tb, to):
        lines.append(_BF16_HELPERS)
    lines += [
        "@compute @workgroup_size(128)",
        "fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32, "
        "@builtin(num_workgroups) nwg: vec3<u32>) {",
        "    let wg = wid.x + wid.y * nwg.x;",
        "    if (wg * 128u >= gs_params[17]) { return; }",
        "    let M = bitcast<i32>(gs_params[0]);",
        "    let N = bitcast<i32>(gs_params[1]);",
        "    let K = bitcast<i32>(gs_params[2]);",
        "    let sab = bitcast<i32>(gs_params[3]);",
        "    let sam = bitcast<i32>(gs_params[4]);",
        "    let sak = bitcast<i32>(gs_params[5]);",
        "    let sbb = bitcast<i32>(gs_params[6]);",
        "    let sbk = bitcast<i32>(gs_params[7]);",
        "    let sbn = bitcast<i32>(gs_params[8]);",
        "    let mp = gs_params[12];",
        "    let np = gs_params[13];",
        "    let row0 = gs_params[14];",
        "    let obase = gs_params[16];",
        "    let tiles_j = np / 64u;",
        "    let per_batch = (mp / 64u) * tiles_j;",
        "    let bl = wg / per_batch;  // batch, relative to this launch",
        "    let bt = i32(bl + row0);",
        "    let rem = wg % per_batch;",
        "    let ti = rem / tiles_j;",
        "    let tj = rem % tiles_j;",
        "    let sg = lid / 32u;",
        "    let qr = (sg / 2u) * 32u;",
        "    let qc = (sg % 2u) * 32u;",
    ]
    lines += [f"    var {c}: coop_mat8x8<f32, C>;" for c in acc]
    lines += [
        "    let inside = i32(ti * 64u + 64u) <= M && i32(tj * 64u + 64u) <= N;",
        "    let abase = bt * sab + i32(ti * 64u) * sam;",
        "    let bbase = bt * sbb + i32(tj * 64u) * sbn;",
        f"    for (var k0 = 0i; k0 < K; k0 = k0 + {bk}i) {{",
        f"        if (inside && k0 + {bk}i <= K) {{",
        "            // interior tile: no bounds checks",
        f"            for (var e = lid; e < {64 * bk}u; e = e + 128u) {{",
        f"                tile_a[e] = {load('p0_a', ta, f'abase + i32(e / {bk}u) * sam + (k0 + i32(e % {bk}u)) * sak')};",
        f"                tile_b[e] = {load('p1_b', tb, 'bbase + (k0 + i32(e / 64u)) * sbk + i32(e % 64u) * sbn')};",
        "            }",
        "        } else {",
        f"            for (var e = lid; e < {64 * bk}u; e = e + 128u) {{",
        f"                let gi = i32(ti * 64u + e / {bk}u);",
        f"                let gk = k0 + i32(e % {bk}u);",
        "                var va = 0.0f;",
        f"                if (gi < M && gk < K) {{ va = {load('p0_a', ta, 'bt * sab + gi * sam + gk * sak')}; }}",
        "                tile_a[e] = va;",
        "                let hk = k0 + i32(e / 64u);",
        "                let gj = i32(tj * 64u + e % 64u);",
        "                var vb = 0.0f;",
        f"                if (hk < K && gj < N) {{ vb = {load('p1_b', tb, 'bt * sbb + hk * sbk + gj * sbn')}; }}",
        "                tile_b[e] = vb;",
        "            }",
        "        }",
        "        workgroupBarrier();",
        f"        for (var kk = 0u; kk < {bk}u; kk = kk + 8u) {{",
    ]
    for i in range(4):
        lines.append(f"            let a{i} = coopLoadT<coop_mat8x8<f32, A>>(&tile_a[(qr + {8 * i}u) * {bk}u + kk], {bk}u);")
    for j in range(4):
        lines.append(f"            let b{j} = coopLoadT<coop_mat8x8<f32, B>>(&tile_b[kk * 64u + qc + {8 * j}u], 64u);")
    for i in range(4):
        for j in range(4):
            lines.append(f"            c{i}{j} = coopMultiplyAdd(a{i}, b{j}, c{i}{j});")
    lines += [
        "        }",
        "        workgroupBarrier();",
        "    }",
    ]
    if to == "bf16":
        # The 64 × 64 f32 result is staged in the operand tiles, free once the k loop is over (rows 0–31 in
        # tile_a, 32–63 in tile_b: 2 × 2048 values). A third 16 KiB tile would bring shared memory to the
        # 32 KiB limit, measured 30 times slower on Apple M5 Pro.
        assert 64 * bk == 2048, bk
        for i in range(4):
            for j in range(4):
                lines.append(f"    if (qr == 0u) {{ coopStoreT(c{i}{j}, &tile_a[{8 * i}u * 64u + qc + {8 * j}u], 64u); }}"
                             f" else {{ coopStoreT(c{i}{j}, &tile_b[{8 * i}u * 64u + qc + {8 * j}u], 64u); }}")
        lines += [
            "    workgroupBarrier();",
            "    let tile0 = obase + bl * mp * np + ti * 64u * np + tj * 64u;  // even: np and tj * 64 are",
            "    for (var w = lid; w < 2048u; w = w + 128u) {",
            "        let r = w / 32u;",
            "        let c = (w % 32u) * 2u;",
            "        let e = (r % 32u) * 64u + c;",
            "        var lo = 0u;",
            "        var hi = 0u;",
            "        if (r < 32u) { lo = gs_pack_bf16(tile_a[e]); hi = gs_pack_bf16(tile_a[e + 1u]); }",
            "        else { lo = gs_pack_bf16(tile_b[e]); hi = gs_pack_bf16(tile_b[e + 1u]); }",
            "        gs_out0[(tile0 + r * np + c) >> 1u] = lo | (hi << 16u);",
            "    }",
        ]
    else:
        lines.append("    let base = obase + bl * mp * np + (ti * 64u + qr) * np + tj * 64u + qc;")
        for i in range(4):
            for j in range(4):
                lines.append(f"    coopStoreT(c{i}{j}, &gs_out0[base + {8 * i}u * np + {8 * j}u], np);")
    lines.append("}")
    return "\n".join(lines) + "\n"


# Native Metal matmul (GPUSYNC_MSL=0: the WGSL version on Metal too, for comparison).
_MSL = __import__("os").environ.get("GPUSYNC_MSL", "1") != "0"


def _native_matmul_msl(ta: str = "f32", tb: str = "f32", to: str = "f32") -> str:
    """Metal Shading Language version of `_native_matmul_wgsl` (same bindings, parameters and 64 × 64 tiles), for
    Metal devices: simdgroup matrices without the bounds checks wgpu adds to WGSL, and float4 loads into the
    tiles when the operand rows are contiguous. bf16 is read and written as 16-bit values."""
    def ctype(t):
        return "ushort" if t == "bf16" else "float"

    def ld(name, t, idx):
        return f"as_type<float>(uint({name}[{idx}]) << 16)" if t == "bf16" else f"{name}[{idx}]"

    def ld4(name, t, idx):
        if t == "bf16":
            return (f"float4(as_type<float>(uint({name}[{idx}]) << 16), as_type<float>(uint({name}[{idx} + 1]) << 16), "
                    f"as_type<float>(uint({name}[{idx} + 2]) << 16), as_type<float>(uint({name}[{idx} + 3]) << 16))")
        return f"*(device const packed_float4*)(&{name}[{idx}])"
    out = [
        "#include <metal_stdlib>",
        "#include <metal_simdgroup_matrix>",
        "using namespace metal;",
        "// GPUsync — gs.matmul on Metal (native MSL, simdgroup matrices)",
        "static inline ushort gs_pack_bf16(float v) {",
        "    uint x = as_type<uint>(v);",
        "    if ((x & 0x7fffffffu) > 0x7f800000u) { return ushort((x >> 16) | 0x40u); }",
        "    return ushort((x + 0x7fffu + ((x >> 16) & 1u)) >> 16);",
        "}",
        f"kernel void gs_main(device const {ctype(ta)}* A [[buffer(0)]], device const {ctype(tb)}* B [[buffer(1)]],",
        f"                    device {ctype(to)}* C [[buffer(2)]], device const uint* P [[buffer(3)]],",
        "                    uint3 wid [[threadgroup_position_in_grid]], uint3 nwg [[threadgroups_per_grid]],",
        "                    uint lid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {",
        "    threadgroup float sm[2 * 64 * 32];",
        "    threadgroup float* ta = sm;",
        "    threadgroup float* tb = sm + 64 * 32;",
        "    const uint wg = wid.x + wid.y * nwg.x;",
        "    if (wg * 128u >= P[17]) { return; }",
        "    const int M = int(P[0]), N = int(P[1]), K = int(P[2]);",
        "    const int sab = int(P[3]), sam = int(P[4]), sak = int(P[5]);",
        "    const int sbb = int(P[6]), sbk = int(P[7]), sbn = int(P[8]);",
        "    const uint mp = P[12], np = P[13], row0 = P[14], obase = P[16];",
        "    const uint tiles_j = np / 64u;",
        "    const uint per_batch = (mp / 64u) * tiles_j;",
        "    const uint bl = wg / per_batch;",
        "    const int bt = int(bl + row0);",
        "    const uint rem = wg % per_batch;",
        "    const uint ti = rem / tiles_j, tj = rem % tiles_j;",
        "    const uint qr = (sg / 2u) * 32u, qc = (sg % 2u) * 32u;",
        # 16 named accumulators: an array of simdgroup matrices indexed in loops spills to memory (4x slower)
        *[f"    simdgroup_float8x8 c{i}{j} = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);"
          for i in range(4) for j in range(4)],
        "    const bool inside = int(ti * 64u + 64u) <= M && int(tj * 64u + 64u) <= N;",
        "    const int abase = bt * sab + int(ti * 64u) * sam;",
        "    const int bbase = bt * sbb + int(tj * 64u) * sbn;",
        "    for (int k0 = 0; k0 < K; k0 += 32) {",
        "        if (inside && k0 + 32 <= K) {",
        "            if (sak == 1) {   // A rows contiguous along k: 4 values per load",
        "                for (uint e = lid * 4u; e < 2048u; e += 512u) {",
        "                    const int i = int(e / 32u), kk = int(e % 32u);",
        f"                    *(threadgroup float4*)(&ta[e]) = float4({ld4('A', ta, 'abase + i * sam + k0 + kk')});",
        "                }",
        "            } else {",
        "                for (uint e = lid; e < 2048u; e += 128u) {",
        f"                    ta[e] = {ld('A', ta, 'abase + int(e / 32u) * sam + (k0 + int(e % 32u)) * sak')};",
        "                }",
        "            }",
        "            if (sbn == 1) {   // B rows contiguous along n",
        "                for (uint e = lid * 4u; e < 2048u; e += 512u) {",
        "                    const int kk = int(e / 64u), j = int(e % 64u);",
        f"                    *(threadgroup float4*)(&tb[e]) = float4({ld4('B', tb, 'bbase + (k0 + kk) * sbk + j')});",
        "                }",
        "            } else {",
        "                for (uint e = lid; e < 2048u; e += 128u) {",
        f"                    tb[e] = {ld('B', tb, 'bbase + (k0 + int(e / 64u)) * sbk + int(e % 64u) * sbn')};",
        "                }",
        "            }",
        "        } else {",
        "            for (uint e = lid; e < 2048u; e += 128u) {",
        "                const int gi = int(ti * 64u + e / 32u), gk = k0 + int(e % 32u);",
        f"                ta[e] = (gi < M && gk < K) ? {ld('A', ta, 'bt * sab + gi * sam + gk * sak')} : 0.0f;",
        "                const int hk = k0 + int(e / 64u), gj = int(tj * 64u + e % 64u);",
        f"                tb[e] = (hk < K && gj < N) ? {ld('B', tb, 'bt * sbb + hk * sbk + gj * sbn')} : 0.0f;",
        "            }",
        "        }",
        "        threadgroup_barrier(mem_flags::mem_threadgroup);",
        "        for (uint kk = 0; kk < 32u; kk += 8u) {",
        *[f"            simdgroup_float8x8 a{i}; simdgroup_load(a{i}, &ta[(qr + {8 * i}u) * 32u + kk], 32);"
          for i in range(4)],
        *[f"            simdgroup_float8x8 b{j}; simdgroup_load(b{j}, &tb[kk * 64u + qc + {8 * j}u], 64);"
          for j in range(4)],
        *[f"            simdgroup_multiply_accumulate(c{i}{j}, a{i}, b{j}, c{i}{j});" for i in range(4) for j in range(4)],
        "        }",
        "        threadgroup_barrier(mem_flags::mem_threadgroup);",
        "    }",
    ]
    if to == "bf16":
        out += [
            *[f"    simdgroup_store(c{i}{j}, &sm[(qr + {8 * i}u) * 64u + qc + {8 * j}u], 64);"
              for i in range(4) for j in range(4)],
            "    threadgroup_barrier(mem_flags::mem_threadgroup);",
            "    const uint tile0 = obase + bl * mp * np + ti * 64u * np + tj * 64u;",
            "    for (uint e = lid; e < 4096u; e += 128u) {",
            "        C[tile0 + (e / 64u) * np + e % 64u] = gs_pack_bf16(sm[e]);",
            "    }",
        ]
    else:
        out += [
            "    const uint base = obase + bl * mp * np + (ti * 64u + qr) * np + tj * 64u + qc;",
            *[f"    simdgroup_store(c{i}{j}, &C[base + {8 * i}u * np + {8 * j}u], np);"
              for i in range(4) for j in range(4)],
        ]
    out.append("}")
    return "\n".join(out) + "\n"


def _matmul_units(fa, fb, ta, tb, to, nb, m, n, k, strides, dev, out_shape, view_ok=False):
    """gs.matmul on matrix units: f32 and bf16 operands read natively (f16 converted first), 64 × 64 tiles.
    When M or N is not a multiple of 64, the padding is cropped by a copy — or, with `view_ok`, the result is a
    view on the padded output (no copy: for a caller whose consumers read views through their strides; a
    view consumed by several kernels that need contiguous memory would be copied by each of them)."""
    from . import _tensor

    # f32 and bf16 are read natively by the kernel (bf16 converted while staging the tiles); f16 is converted
    # to f32 first. The result is written in f32 or bf16 directly.
    if ta not in (f32, bf16):
        fa, ta = _tensor.astype(fa, f32), f32
    if tb not in (f32, bf16):
        fb, tb = _tensor.astype(fb, f32), f32
    ko = to if to in (f32, bf16) else f32
    mp, np_ = -(-m // TILE) * TILE, -(-n // TILE) * TILE
    layout = _mpp_choice(dev, ta.name, tb.name, ko.name, strides)
    if layout is not None:
        # matmul2d writes the exact (nb, m, n) result: no padding to crop
        r = _mpp_exact_kernel(ta.name, tb.name, ko.name, *layout, _MPP_RELAXED)(
            fa, fb, k, *strides, device=dev, dims={"nb": nb, "m": m, "n": n})
        if to != ko:
            r = _tensor.astype(r, to)
        return _reshaped(r, out_shape)
    r = _mu_kernel(ta.name, tb.name, ko.name)(fa, fb, m, n, k, *strides, device=dev,
                                              dims={"nb": nb, "mp": mp, "np": np_})
    if (mp, np_) != (m, n):
        r = _tensor.getitem(r, (slice(None), slice(0, m), slice(0, n)))
        if not view_ok:
            r = _tensor.contiguous(r)
    if to != ko:
        r = _tensor.astype(r, to)
    return _reshaped(r, out_shape)


# ── Metal 4 tensor operations (MetalPerformancePrimitives matmul2d: matrix accelerators of recent Apple GPUs) ──

# Type combinations matmul2d accepts among those gs.matmul produces (left, right, result).
_MPP_TYPES = {("f32", "f32", "f32"), ("bf16", "bf16", "f32"), ("bf16", "bf16", "bf16"), ("bf16", "f32", "f32"),
              ("f32", "bf16", "f32")}
_MPP_ENV = __import__("os").environ.get("GPUSYNC_MPP", "1") != "0"
# Reduced precision allowed (faster: ~6 instead of ~4.6 TFLOP/s in f32 on Apple M5 Pro, but f32 products lose bits).
_MPP_RELAXED = __import__("os").environ.get("GPUSYNC_MATMUL_RELAXED", "0") == "1"


def _native_matmul_mpp(ta: str, tb: str, to: str, lt: bool, rt: bool, relaxed: bool = False) -> str:
    """MSL of `_mu_kernel` (same bindings, parameters and 64 × 64 output tiles, padded output) where each
    threadgroup of 4 simdgroups runs a Metal 4 `matmul2d` on tensors built over the buffers. The operands need a
    unit stride on their inner dimension: `lt` / `rt` say that A is stored k-major (transpose_a) or B n-major
    (transpose_b); edges (M, N, K not multiples of 64) are bounds-checked by the operation."""
    ct = {"bf16": "bfloat", "f32": "float"}
    a_ext = "dextents<int32_t, 2>(M, K), array<int32_t, 2>({1, sak})" if lt else \
        "dextents<int32_t, 2>(K, M), array<int32_t, 2>({1, sam})"
    b_ext = "dextents<int32_t, 2>(K, N), array<int32_t, 2>({1, sbn})" if rt else \
        "dextents<int32_t, 2>(N, K), array<int32_t, 2>({1, sbk})"
    b2 = lambda v: "true" if v else "false"  # noqa: E731
    return f"""#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
// GPUsync — gs.matmul on Metal 4 tensor operations (matmul2d)
kernel void gs_main(device {ct[ta]}* A [[buffer(0)]], device {ct[tb]}* B [[buffer(1)]],
                    device {ct[to]}* C [[buffer(2)]], device const uint* P [[buffer(3)]],
                    uint3 wid [[threadgroup_position_in_grid]], uint3 nwg [[threadgroups_per_grid]]) {{
    const uint wg = wid.x + wid.y * nwg.x;
    if (wg * 128u >= P[17]) {{ return; }}
    const int M = int(P[0]), N = int(P[1]), K = int(P[2]);
    const int sab = int(P[3]), sam = int(P[4]), sak = int(P[5]);
    const int sbb = int(P[6]), sbk = int(P[7]), sbn = int(P[8]);
    const uint mp = P[12], np = P[13], row0 = P[14], obase = P[16];
    const uint tiles_j = np / 64u;
    const uint per_batch = (mp / 64u) * tiles_j;
    const uint bl = wg / per_batch;
    const int bt = int(bl + row0);
    const uint rem = wg % per_batch;
    const int ti = int(rem / tiles_j), tj = int(rem % tiles_j);
    auto tA = tensor<device {ct[ta]}, dextents<int32_t, 2>, tensor_inline>(A + bt * sab, {a_ext});
    auto tB = tensor<device {ct[tb]}, dextents<int32_t, 2>, tensor_inline>(B + bt * sbb, {b_ext});
    auto tC = tensor<device {ct[to]}, dextents<int32_t, 2>, tensor_inline>(C + obase + bl * mp * np,
        dextents<int32_t, 2>(int(np), int(mp)), array<int32_t, 2>({{1, int(np)}}));
    constexpr auto desc = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), {b2(lt)}, {b2(rt)}, {b2(relaxed)});
    matmul2d<desc, execution_simdgroups<4>> op;
    auto mA = tA.slice({"ti * 64, 0" if lt else "0, ti * 64"});   // run() takes its operands by reference
    auto mB = tB.slice({"0, tj * 64" if rt else "tj * 64, 0"});
    auto mC = tC.slice(tj * 64, ti * 64);
    op.run(mA, mB, mC);
}}
"""


def _native_matmul_mpp_exact(ta: str, tb: str, to: str, lt: bool, rt: bool, relaxed: bool = False) -> str:
    """MSL of `_naive` (bindings and parameters of the one-thread-per-cell kernel, output exactly (nb, m, n), no
    padding): threadgroups of 256 threads (8 simdgroups) run Metal 4 `matmul2d` on 128 × 64 tiles, looping over
    the tiles (the grid has one thread per output cell, far more threadgroups than tiles: the extra ones exit).
    Edges are bounds-checked by the operation; the launch may cover a block of batches (row0, obase)."""
    ct = {"bf16": "bfloat", "f32": "float"}
    a_ext = "dextents<int32_t, 2>(M, K), array<int32_t, 2>({1, sak})" if lt else \
        "dextents<int32_t, 2>(K, M), array<int32_t, 2>({1, sam})"
    b_ext = "dextents<int32_t, 2>(K, N), array<int32_t, 2>({1, sbn})" if rt else \
        "dextents<int32_t, 2>(N, K), array<int32_t, 2>({1, sbk})"
    b2 = lambda v: "true" if v else "false"  # noqa: E731
    return f"""#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
// GPUsync - gs.matmul on Metal 4 tensor operations (matmul2d), exact output
kernel void gs_main(device {ct[ta]}* A [[buffer(0)]], device {ct[tb]}* B [[buffer(1)]],
                    device {ct[to]}* C [[buffer(2)]], device const uint* P [[buffer(3)]],
                    uint3 wid [[threadgroup_position_in_grid]], uint3 nwg [[threadgroups_per_grid]]) {{
    const int K = int(P[0]);
    const int sab = int(P[1]), sam = int(P[2]), sak = int(P[3]);
    const int sbb = int(P[4]), sbk = int(P[5]), sbn = int(P[6]);
    const int M = int(P[10]), N = int(P[11]);
    const int row0 = int(P[12]);
    const uint obase = P[14];
    const uint nbl = P[15] / uint(M * N);
    const uint ti_n = uint((M + 127) / 128), tj_n = uint((N + 63) / 64);
    const uint per = ti_n * tj_n;
    const uint total = nbl * per;
    const uint ngroups = nwg.x * nwg.y;
    constexpr auto desc = matmul2d_descriptor(128, 64, static_cast<int>(dynamic_extent), {b2(lt)}, {b2(rt)}, {b2(relaxed)});
    matmul2d<desc, execution_simdgroups<8>> op;
    for (uint t = wid.x + wid.y * nwg.x; t < total; t += ngroups) {{
        const uint bl = t / per, rem = t % per;
        const int ti = int(rem / tj_n), tj = int(rem % tj_n);
        const int bt = row0 + int(bl);
        auto tA = tensor<device {ct[ta]}, dextents<int32_t, 2>, tensor_inline>(A + bt * sab, {a_ext});
        auto tB = tensor<device {ct[tb]}, dextents<int32_t, 2>, tensor_inline>(B + bt * sbb, {b_ext});
        auto tC = tensor<device {ct[to]}, dextents<int32_t, 2>, tensor_inline>(C + obase + bl * uint(M * N),
            dextents<int32_t, 2>(N, M), array<int32_t, 2>({{1, N}}));
        auto mA = tA.slice({"ti * 128, 0" if lt else "0, ti * 128"});
        auto mB = tB.slice({"0, tj * 64" if rt else "tj * 64, 0"});
        auto mC = tC.slice(tj * 64, ti * 128);
        op.run(mA, mB, mC);
    }}
}}
"""


@functools.cache
def _mpp_exact_kernel(ta: str, tb: str, to: str, lt: bool, rt: bool, relaxed: bool):
    """`_naive`'s definition (fallback) with the exact-output matmul2d version on Metal."""
    from . import _tensor
    src = (
        f"def matmul_cells(a: gs.{ta}[\"la\"], b: gs.{tb}[\"lb\"], K: gs.i32, sab: gs.i32, sam: gs.i32, sak: gs.i32, "
        f"sbb: gs.i32, sbk: gs.i32, sbn: gs.i32) -> gs.{to}[\"nb\", \"m\", \"n\"]:\n"
        "    bt, i, j = gs.index()\n"
        "    s = 0.0\n"
        "    for k in range(K):\n"
        "        s += gs.f32(a[bt * sab + i * sam + k * sak]) * gs.f32(b[bt * sbb + j * sbn + k * sbk])\n"
        "    return s\n"
    )
    return _tensor._jit(src, "matmul_cells", dims=("nb", "m", "n"),
                        native_msl=_native_matmul_mpp_exact(ta, tb, to, lt, rt, relaxed))


def _mu_src(ta: str, tb: str, to: str) -> str:
    """DSL definition of the matrix-unit product (fallback on devices without the native versions)."""
    return (
        f"def matmul_mu(a: gs.{ta}[\"la\"], b: gs.{tb}[\"lb\"], M: gs.i32, N: gs.i32, K: gs.i32, sab: gs.i32, "
        f"sam: gs.i32, sak: gs.i32, sbb: gs.i32, sbk: gs.i32, sbn: gs.i32) -> gs.{to}[\"nb\", \"mp\", \"np\"]:\n"
        "    bt, i0, j0 = gs.index()\n"
        "    npad = (N + 63) // 64 * 64\n"
        "    for c in range(32):\n"
        "        i = i0 + (j0 + c * 128) // npad\n"
        "        j = (j0 + c * 128) % npad\n"
        "        s = 0.0\n"
        "        if i < M and j < N:\n"
        "            for k in range(K):\n"
        "                s += gs.f32(a[bt * sab + i * sam + k * sak]) * gs.f32(b[bt * sbb + k * sbk + j * sbn])\n"
        "        gs.store(c, s)\n"
    )


@functools.cache
def _mpp_kernel(ta: str, tb: str, to: str, lt: bool, rt: bool, relaxed: bool):
    from . import _tensor
    return _tensor._jit(_mu_src(ta, tb, to), "matmul_mu", group=128, cells=32, dims=("nb", "mp", "np"),
                        native_msl=_native_matmul_mpp(ta, tb, to, lt, rt, relaxed))


_MPP_OK: dict = {}


def _mpp_available(dev: str) -> bool:
    """Does `dev` compile Metal 4 tensor operations (macOS 26 and later)? Probed once per device by compiling
    the f32 kernel (a 1 × 1 launch, nothing read back)."""
    if dev not in _MPP_OK:
        ok = _MPP_ENV and _MSL and dev.startswith("metal")
        if ok:
            from . import _core
            try:
                one = _tensor_ones(dev)
                _mpp_kernel("f32", "f32", "f32", False, False, False)(
                    one, one, 1, 1, 1, 1, 1, 1, 1, 1, 1, device=dev, dims={"nb": 1, "mp": 64, "np": 64})
            except _core.GpusyncError:
                ok = False
        _MPP_OK[dev] = ok
    return _MPP_OK[dev]


def _tensor_ones(dev):
    from .nn import to_device
    return to_device(np.ones(1, np.float32), dev)


def _mpp_choice(dev: str, ta: str, tb: str, to: str, strides):
    """The matmul2d kernel for this call, or None (types or layout it does not take, other devices)."""
    if (ta, tb, to) not in _MPP_TYPES:
        return None
    _sab, sam, sak, _sbb, sbk, sbn = strides[:6]
    if sak == 1:
        lt = False
    elif sam == 1:
        lt = True
    else:
        return None
    if sbn == 1:
        rt = False
    elif sbk == 1:
        rt = True
    else:
        return None
    if not _mpp_available(dev):
        return None
    return lt, rt


@functools.cache
def _mu_kernel(ta: str = "f32", tb: str = "f32", to: str = "f32"):
    """f32 matrix product on matrix units: the DSL body is the definition (and the fallback), the native
    WGSL above replaces it on devices with `matrix_units`. Output padded to multiples of 64."""
    from ._kernel import kernel
    import gpusync as gs

    if (ta, tb, to) == ("f32", "f32", "f32"):
        @kernel(group=128, cells=32, dims=("nb", "mp", "np"), native_wgsl=_native_matmul_wgsl(),
                native_msl=_MSL and _native_matmul_msl())
        def matmul_mu(a: gs.f32["la"], b: gs.f32["lb"], M: gs.i32, N: gs.i32, K: gs.i32, sab: gs.i32, sam: gs.i32,
                      sak: gs.i32, sbb: gs.i32, sbk: gs.i32, sbn: gs.i32) -> gs.f32["nb", "mp", "np"]:
            bt, i0, j0 = gs.index()
            npad = (N + 63) // 64 * 64
            for c in range(32):
                i = i0 + (j0 + c * 128) // npad
                j = (j0 + c * 128) % npad
                s = 0.0
                if i < M and j < N:
                    for k in range(K):
                        s += a[bt * sab + i * sam + k * sak] * b[bt * sbb + k * sbk + j * sbn]
                gs.store(c, s)

        return matmul_mu
    # Other types: the same definition (fallback) with the declared types, and the native WGSL for them.
    from . import _tensor

    src = (
        f"def matmul_mu(a: gs.{ta}[\"la\"], b: gs.{tb}[\"lb\"], M: gs.i32, N: gs.i32, K: gs.i32, sab: gs.i32, "
        f"sam: gs.i32, sak: gs.i32, sbb: gs.i32, sbk: gs.i32, sbn: gs.i32) -> gs.{to}[\"nb\", \"mp\", \"np\"]:\n"
        "    bt, i0, j0 = gs.index()\n"
        "    npad = (N + 63) // 64 * 64\n"
        "    for c in range(32):\n"
        "        i = i0 + (j0 + c * 128) // npad\n"
        "        j = (j0 + c * 128) % npad\n"
        "        s = 0.0\n"
        "        if i < M and j < N:\n"
        "            for k in range(K):\n"
        "                s += gs.f32(a[bt * sab + i * sam + k * sak]) * gs.f32(b[bt * sbb + k * sbk + j * sbn])\n"
        "        gs.store(c, s)\n"
    )
    return _tensor._jit(src, "matmul_mu", group=128, cells=32, dims=("nb", "mp", "np"),
                        native_wgsl=_native_matmul_wgsl(32, ta, tb, to),
                        native_msl=_MSL and _native_matmul_msl(ta, tb, to))
