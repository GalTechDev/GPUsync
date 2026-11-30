"""16-bit floats (gs.f16, gs.bf16): storage types, f32 arithmetic, rounding to nearest even.

Compared bit for bit with NumPy (f16) and with the reference bf16 rounding on every device, and on
wgpu both with native `shader-f16` and with the emulation (16-bit halves of u32 words).
"""

import os
import subprocess
import sys

import numpy as np
import pytest

import gpusync as gs
from gpusync._device import _set_transfer_limits

DEVICES = [d.id for d in gs.devices()]
RNG = np.random.default_rng(16)
EMULATED = os.environ.get("GPUSYNC_SHADER_F16") == "0"
# NumPy warns when it converts NaN patterns between float types: expected here.
pytestmark = pytest.mark.filterwarnings("ignore:invalid value encountered in cast:RuntimeWarning")


def bits(a) -> np.ndarray:
    """Raw 16-bit patterns of an f16 / bf16 array (whatever the host type of bf16)."""
    a = np.asarray(a)
    assert a.dtype.itemsize == 2, a.dtype
    return a.view(np.uint16)


def same_floats(got, ref):
    """Same 16-bit patterns, except that any NaN matches any NaN."""
    g, r = bits(got), bits(ref)
    gf, rf = f16_or_bf16_to_f32(got), f16_or_bf16_to_f32(ref)
    nan = np.isnan(rf)
    assert np.array_equal(np.isnan(gf), nan), "NaN mismatch"
    bad = np.flatnonzero((g != r) & ~nan)
    assert bad.size == 0, f"{bad.size} mismatch(es), e.g. index {bad[0]}: {g[bad[0]]:#06x} instead of {r[bad[0]]:#06x}"


def f16_or_bf16_to_f32(a) -> np.ndarray:
    a = np.asarray(a)
    return a.astype(np.float32) if a.dtype == np.float16 else gs.bf16.decode(a)


def all_patterns(dtype) -> np.ndarray:
    """The 65,536 values of a 16-bit float type."""
    return np.arange(1 << 16, dtype=np.uint32).astype(np.uint16).view(dtype)


def tricky_f32(n=20_000) -> np.ndarray:
    """Random f32 bit patterns (every exponent), plus edge cases of the f16 / bf16 rounding."""
    x = RNG.integers(0, 1 << 32, n, dtype=np.uint64).astype(np.uint32).view(np.float32)
    special = np.array(
        [0.0, -0.0, 1.0, -1.0, 65504.0, 65519.99, 65520.0, -65520.0, 1e9, np.inf, -np.inf, np.nan,
         2.0**-14, 2.0**-24, 2.0**-25, 2.0**-25 * 1.0001, 3 * 2.0**-25, 2.0**-26, 1e-30,
         1.0 + 2.0**-11, 1.0 + 3 * 2.0**-11, 1.0 + 2.0**-8, 1.0 + 3 * 2.0**-8, 3.4e38, -3.4e38],
        dtype=np.float32,
    )
    return np.concatenate([special, x])


# ───────────────────────────── kernels ─────────────────────────────


@gs.kernel
def to_f16(x: gs.f32[:]) -> gs.f16[:]:
    return x


@gs.kernel
def to_bf16(x: gs.f32[:]) -> gs.bf16[:]:
    return x


@gs.kernel
def from_f16(x: gs.f16[:]) -> gs.f32[:]:
    return x


@gs.kernel
def from_bf16(x: gs.bf16[:]) -> gs.f32[:]:
    return x


@gs.kernel
def copy_both(x: gs.f16[:], y: gs.bf16[:]) -> (gs.f16[:], gs.bf16[:]):
    return x, y


@gs.kernel
def axpy16(x: gs.f16[:], y: gs.f16[:], a: gs.f32) -> gs.f16[:]:
    return a * x + y


@gs.kernel
def axpy_b16(x: gs.bf16[:], y: gs.bf16[:], a: gs.f32) -> gs.bf16[:]:
    return a * x + y


@gs.kernel
def mixed(x: gs.f16[:], y: gs.bf16[:], z: gs.f32[:]) -> (gs.f32[:], gs.f16[:], gs.bf16[:]):
    # Every operand is an f32: the result is rounded only when written.
    s = x * y + z
    return s, s, gs.sqrt(gs.abs(s)) - x


@gs.kernel
def math16(x: gs.f16[:]) -> (gs.f16[:], gs.bf16[:]):
    return gs.exp(x * 0.25), gs.tanh(x)


@gs.kernel
def row_sum(x: gs.bf16["n", "k"]) -> gs.bf16["n"]:
    """Sum of a row, accumulated in f32, rounded once."""
    i = gs.index()
    s = 0.0
    for j in range(x.shape[1]):
        s += x[i, j]
    return s


@gs.kernel
def row_dot(a: gs.f16["n", "k"], b: gs.f16["k"]) -> gs.f16["n"]:
    i = gs.index()
    s = 0.0
    for j in range(a.shape[1]):
        s += a[i, j] * b[j]
    return s


@gs.kernel(group=64, cells=4)
def scale_cells(x: gs.f16["n"]) -> gs.bf16["n"]:
    i = gs.index()
    for k in range(4):
        gs.store(k, 2.0 * i + k)


# ───────────────────────────── round trips ─────────────────────────────


@pytest.mark.parametrize("dev", DEVICES)
def test_f16_read_is_exact(dev):
    x = all_patterns(np.float16)
    got = np.asarray(from_f16(x, device=dev))
    ref = x.astype(np.float32)
    nan = np.isnan(ref)
    assert np.array_equal(np.isnan(got), nan)
    assert np.array_equal(got[~nan].view(np.uint32), ref[~nan].view(np.uint32))


@pytest.mark.parametrize("dev", DEVICES)
def test_bf16_read_is_exact(dev):
    x = all_patterns(gs.bf16.np)
    got = np.asarray(from_bf16(x, device=dev))
    ref = gs.bf16.decode(x)
    nan = np.isnan(ref)
    assert np.array_equal(np.isnan(got), nan)
    assert np.array_equal(got[~nan].view(np.uint32), ref[~nan].view(np.uint32))


@pytest.mark.parametrize("dev", DEVICES)
def test_f16_write_rounds_like_numpy(dev):
    x = tricky_f32()
    with np.errstate(over="ignore"):
        ref = x.astype(np.float16)
    got = to_f16(x, device=dev)
    assert np.asarray(got).dtype == np.float16
    same_floats(got, ref)


@pytest.mark.parametrize("dev", DEVICES)
def test_bf16_write_rounds_to_nearest_even(dev):
    x = tricky_f32()
    got = to_bf16(x, device=dev)
    assert np.asarray(got).dtype == gs.bf16.np
    same_floats(got, gs.bf16.encode(x))


@pytest.mark.parametrize("dev", DEVICES)
@pytest.mark.parametrize("n", [1, 2, 3, 7, 1001, 65_537])
def test_copy_any_length(dev, n):
    """Odd lengths: the last 32-bit word is half used (emulated stores, 4-byte copies)."""
    x = all_patterns(np.float16)[RNG.integers(0, 1 << 16, n)]
    y = all_patterns(gs.bf16.np)[RNG.integers(0, 1 << 16, n)]
    a, b = copy_both(x, y, device=dev)
    same_floats(a, x)
    same_floats(b, y)


# ───────────────────────────── arithmetic ─────────────────────────────


def ref16(v):
    with np.errstate(over="ignore"):
        return np.asarray(v, dtype=np.float32).astype(np.float16)


@pytest.mark.parametrize("dev", DEVICES)
def test_axpy(dev):
    n = 10_001
    x = RNG.standard_normal(n).astype(np.float16)
    y = RNG.standard_normal(n).astype(np.float16)
    same_floats(axpy16(x, y, 1.5, device=dev), ref16(np.float32(1.5) * x.astype(np.float32) + y.astype(np.float32)))
    xb, yb = gs.bf16.encode(RNG.standard_normal(n) * 1e3), gs.bf16.encode(RNG.standard_normal(n))
    same_floats(
        axpy_b16(xb, yb, -0.75, device=dev),
        gs.bf16.encode(np.float32(-0.75) * gs.bf16.decode(xb) + gs.bf16.decode(yb)),
    )


@pytest.mark.parametrize("dev", DEVICES)
def test_mixed_types_compute_in_f32(dev):
    n = 4099
    x = RNG.standard_normal(n).astype(np.float16)
    y = gs.bf16.encode(RNG.standard_normal(n))
    z = RNG.standard_normal(n).astype(np.float32)
    s, h, b = mixed(x, y, z, device=dev)
    xs, ys = x.astype(np.float32), gs.bf16.decode(y)
    ref = xs * ys + z
    np.testing.assert_allclose(np.asarray(s), ref, rtol=1e-6, atol=1e-6)
    assert np.asarray(s).dtype == np.float32
    same_floats(h, ref16(np.asarray(s)))  # rounded from the same f32 value
    # sqrt: correctly rounded in f32 almost everywhere; at most one bf16 step apart.
    want = gs.bf16.decode(gs.bf16.encode(np.sqrt(np.abs(ref)) - xs))
    np.testing.assert_allclose(gs.bf16.decode(b), want, rtol=2**-7, atol=1e-6)


@pytest.mark.parametrize("dev", DEVICES)
def test_transcendental(dev):
    x = (RNG.standard_normal(5000) * 4).astype(np.float16)
    e, t = math16(x, device=dev)
    xs = x.astype(np.float32)
    # GPU f32 exp / tanh are a few ulps off: at most one f16 / bf16 step after rounding.
    np.testing.assert_allclose(np.asarray(e).astype(np.float32), np.exp(xs * 0.25), rtol=2**-10)
    np.testing.assert_allclose(gs.bf16.decode(t), np.tanh(xs), rtol=2**-7, atol=1e-6)


@pytest.mark.parametrize("dev", DEVICES)
def test_indexed_accumulates_in_f32(dev):
    n, k = 300, 257
    x = gs.bf16.encode(RNG.random((n, k)))
    got = gs.bf16.decode(row_sum(x, device=dev))
    ref = gs.bf16.decode(x).astype(np.float64).sum(axis=1)
    # One rounding at the end (an accumulation in bf16 would drift by several percent here).
    np.testing.assert_allclose(got, ref, rtol=2**-8)

    a = RNG.standard_normal((n, 33)).astype(np.float16)
    b = RNG.standard_normal(33).astype(np.float16)
    ref = (a.astype(np.float64) @ b.astype(np.float64))
    np.testing.assert_allclose(np.asarray(row_dot(a, b, device=dev)).astype(np.float64), ref, rtol=2**-10, atol=2e-3)


@pytest.mark.parametrize("dev", DEVICES)
def test_cells_store(dev):
    n = 64 * 4 * 3  # whole tiles of group × cells
    got = gs.bf16.decode(scale_cells(np.zeros(n, np.float16), device=dev))
    # Cell c of the thread of rank r in group g: start + r + k·64, value 2·i + k (i = first cell).
    ref = np.empty(n, np.float32)
    for g in range(n // 256):
        for r in range(64):
            i = g * 256 + r
            for k in range(4):
                ref[i + k * 64] = 2.0 * i + k
    np.testing.assert_array_equal(got, gs.bf16.decode(gs.bf16.encode(ref)))


@pytest.mark.parametrize("dev", DEVICES)
def test_chained_on_device(dev):
    """A resident f16 / bf16 result feeds the next kernel without going through the host."""
    x = RNG.standard_normal(3001).astype(np.float16)
    y = RNG.standard_normal(3001).astype(np.float16)
    r1 = axpy16(x, y, 2.0, device=dev)
    r2 = axpy16(r1, y, -1.0, device=dev)
    assert r2.dtype == np.float16
    x32, y32 = x.astype(np.float32), y.astype(np.float32)
    same_floats(r2, ref16(np.float32(-1.0) * ref16(2 * x32 + y32).astype(np.float32) + y32))


@pytest.mark.parametrize("config", ["flux", "resident_by_blocks"])
@pytest.mark.parametrize("dev", [d for d in DEVICES if d != "cpu:0"])
def test_transfer_modes_odd_sizes(dev, config):
    """Chunked transfers (chunks of 4,000 bytes) of arrays whose size is not a multiple of 4 bytes."""
    limits = {
        "flux": dict(chunk_bytes=4000, budget_bytes=1, direct_chunk_bytes=12_000),
        "resident_by_blocks": dict(chunk_bytes=4000, budget_bytes=None, direct_chunk_bytes=12_000),
    }[config]
    n = 20_001
    x = RNG.standard_normal(n).astype(np.float16)
    y = gs.bf16.encode(RNG.standard_normal(n))
    _set_transfer_limits(**limits)
    try:
        a, b = copy_both(x, y, device=dev)
        a, b = np.asarray(a), np.asarray(b)
    finally:
        _set_transfer_limits()
    same_floats(a, x)
    same_floats(b, y)


# ───────────────────────────── host side ─────────────────────────────


def test_host_types():
    assert gs.f16.np == np.float16
    try:
        import ml_dtypes
    except ImportError:
        assert gs.bf16.np == np.uint16  # raw bits
    else:
        assert gs.bf16.np == ml_dtypes.bfloat16
    v = np.array([1.0, -2.5, 1 + 2**-8, 1 + 3 * 2**-8, np.inf, 3.4e38], np.float32)
    assert gs.bf16.decode(gs.bf16.encode(v)).tolist() == [1.0, -2.5, 1.0, 1 + 2**-6, np.inf, np.inf]
    assert np.isnan(gs.bf16.decode(gs.bf16.encode(np.float32("nan"))))
    assert gs.bf16.decode(gs.bf16(0.1)) == np.float32(0.10009765625)
    assert gs.f16(0.1) == np.float16(0.1)


def test_bf16_host_rounding_matches_ml_dtypes():
    ml_dtypes = pytest.importorskip("ml_dtypes")
    x = tricky_f32()
    ref = x.astype(ml_dtypes.bfloat16)
    assert np.array_equal(bits(gs.bf16.encode(x))[~np.isnan(x)], bits(ref)[~np.isnan(x)])


@pytest.mark.parametrize("dev", DEVICES)
def test_cast_auto(dev):
    k = gs.kernel(cast="auto")(axpy_b16.py_func)
    x = np.linspace(-3, 3, 101)  # float64: converted (rounded to nearest even) to bf16
    got = k(x, x.astype(np.float32), 1.0, device=dev)
    xb = gs.bf16.decode(gs.bf16.encode(x))
    same_floats(got, gs.bf16.encode(xb + xb))
    with pytest.raises(gs.TypeMismatch, match="bf16"):
        axpy_b16(x, x, 1.0, device=dev)


def test_devices_report_native_f16():
    for d in gs.devices():
        assert isinstance(d.f16, bool)
        if d.backend == "cpu":
            assert not d.f16


# ───────────────────────────── errors ─────────────────────────────


def test_storage_only():
    with pytest.raises(gs.GpusyncError, match="storage type"):
        @gs.kernel
        def scalar_half(x: gs.f32[:], s: gs.f16) -> gs.f32[:]:
            return x * s

        scalar_half(np.ones(4, np.float32), 1.0)
    with pytest.raises(gs.GpusyncError, match="storage type"):
        @gs.kernel
        def cast_half(x: gs.f32[:]) -> gs.f32[:]:
            return gs.f16(x)

        cast_half(np.ones(4, np.float32))
    with pytest.raises(gs.GpusyncError, match="storage type"):
        @gs.kernel
        def local_half(x: gs.f32["n"]) -> gs.f32["n"]:
            i = gs.index()
            buf = gs.local(gs.bf16, 4)
            buf[0] = x[i]
            return buf[0]

        local_half(np.ones(4, np.float32))
    with pytest.raises(gs.GpusyncError, match="bf16"):
        @gs.kernel(grid="x")
        def out_half(x: gs.f32["n"], acc: gs.Out[gs.bf16[4]]):
            i = gs.index()
            gs.atomic_add(acc, i % 4, x[i])

        out_half(np.ones(8, np.float32))


# ───────────────────────────── emulation on wgpu ─────────────────────────────


@pytest.mark.skipif(EMULATED, reason="already running with the emulation")
@pytest.mark.skipif(not any(d.f16 for d in gs.devices()), reason="no device with native shader-f16")
def test_wgpu_emulation_without_shader_f16():
    """Same tests on wgpu without `shader-f16`: f16 arrays as halves of u32 words."""
    env = dict(os.environ, GPUSYNC_SHADER_F16="0")
    r = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", __file__, "-k", "not emulation"],
        capture_output=True, text=True, env=env, timeout=600,
    )
    assert r.returncode == 0, r.stdout[-4000:] + r.stderr[-2000:]
