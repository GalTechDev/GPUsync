"""gs.bitcast and the functions erf, log1p, expm1, rsqrt: compared with float64 references on every
device (software versions in WGSL, native ones in OpenCL / CUDA, libm in the interpreter)."""

import math

import numpy as np
import pytest

import gpusync as gs

DEVICES = [d.id for d in gs.devices()]
RNG = np.random.default_rng(7)
pytestmark = pytest.mark.filterwarnings("ignore:divide by zero:RuntimeWarning")


def info(dev):
    return next(d for d in gs.devices() if d.id == dev)


@gs.kernel
def reinterpret(x: gs.f32[:]) -> (gs.u32[:], gs.i32[:], gs.f32[:], gs.f32[:]):
    u = gs.bitcast(x, gs.u32)
    # The classic fast inverse square root: integer arithmetic on the bits of a float.
    y = gs.bitcast(0x5F3759DF - (gs.bitcast(x, gs.i32) >> 1), gs.f32)
    return u, gs.bitcast(u, gs.i32), gs.bitcast(u ^ 0x80000000, gs.f32), y


@gs.kernel
def reinterpret64(x: gs.f64[:]) -> (gs.u64[:], gs.f64[:]):
    u = gs.bitcast(x, gs.u64)
    return u, gs.bitcast(gs.bitcast(u, gs.i64) + 1, gs.f64)


@gs.kernel
def special(x: gs.f32[:]) -> (gs.f32[:], gs.f32[:], gs.f32[:], gs.f32[:]):
    return gs.erf(x), gs.log1p(x), gs.expm1(x), gs.rsqrt(gs.abs(x))


@gs.kernel
def special64(x: gs.f64[:]) -> (gs.f64[:], gs.f64[:], gs.f64[:], gs.f64[:]):
    return gs.erf(x), gs.log1p(x), gs.expm1(x), gs.rsqrt(gs.abs(x))


@gs.kernel
def gelu(x: gs.bf16[:]) -> gs.bf16[:]:
    """Exact GELU (the stem of the model): bf16 storage, f32 computation."""
    return 0.5 * x * (1.0 + gs.erf(x * 0.70710678))


@gs.kernel
def softplus(x: gs.f32[:]) -> gs.f32[:]:
    """Numerically stable softplus: log1p(exp(-|x|)) + max(x, 0)."""
    return gs.log1p(gs.exp(-gs.abs(x))) + gs.max(x, 0.0)


@pytest.mark.parametrize("dev", DEVICES)
def test_bitcast_f32(dev):
    x = np.concatenate([[0.0, -0.0, 1.0, -2.5, np.inf, -np.inf, 1e-40], RNG.standard_normal(1000)]).astype(np.float32)
    u, i, neg, y = reinterpret(x, device=dev)
    np.testing.assert_array_equal(np.asarray(u), x.view(np.uint32))
    np.testing.assert_array_equal(np.asarray(i), x.view(np.int32))
    got, want = np.asarray(neg).view(np.uint32), (-x).view(np.uint32)
    sub = (x != 0) & (np.abs(x) < np.finfo(np.float32).tiny)  # subnormal: may be flushed to ±0 (Vulkan on NVIDIA)
    np.testing.assert_array_equal(got[~sub], want[~sub])
    assert all(g in (w, w & 0x80000000) for g, w in zip(got[sub].tolist(), want[sub].tolist()))
    pos = (x > 1e-30) & np.isfinite(x)
    np.testing.assert_allclose(np.asarray(y)[pos], 1 / np.sqrt(x[pos]), rtol=0.04)  # one-shot approximation


@pytest.mark.parametrize("dev", [d for d in DEVICES if info(d).f64 and info(d).backend not in ("metal", "vulkan", "dx12")])
def test_bitcast_f64(dev):
    x = RNG.standard_normal(100)
    u, nxt = reinterpret64(x, device=dev)
    np.testing.assert_array_equal(np.asarray(u), x.view(np.uint64))
    np.testing.assert_array_equal(np.asarray(nxt), (x.view(np.int64) + 1).view(np.float64))


def test_bitcast_f64_refused_by_wgsl():
    with pytest.raises(gs.GpusyncError, match="bitcast"):
        reinterpret64.source("wgsl")


def test_bitcast_host():
    assert gs.bitcast(1.0, gs.u32) == 0x3F800000
    assert gs.bitcast(np.float32(-2.0), gs.i32) == np.float32(-2.0).view(np.int32)
    np.testing.assert_array_equal(gs.bitcast(np.arange(3, dtype=np.uint32), gs.f32), np.arange(3, dtype=np.uint32).view(np.float32))
    with pytest.raises(TypeError, match="same size"):
        gs.bitcast(np.float64(1.0), gs.u32)


def test_bitcast_needs_same_size():
    with pytest.raises(gs.GpusyncError, match="same size"):
        @gs.kernel
        def bad(x: gs.f32[:]) -> gs.u64[:]:
            return gs.bitcast(x, gs.u64)

        bad(np.ones(2, np.float32))


def inputs():
    return np.concatenate([
        np.logspace(-30, 1.5, 3000), -np.logspace(-30, -1e-4, 1500), RNG.uniform(-6, 6, 3000), [0.0, -0.0],
    ])


REFS = [np.vectorize(math.erf), np.log1p, np.expm1, lambda v: 1 / np.sqrt(np.abs(v))]


def max_rel_err(got, ref):
    got = np.asarray(got, np.float64)
    ok = np.isfinite(ref)
    return np.max(np.abs(got[ok] - ref[ok]) / np.maximum(np.abs(ref[ok]), 1e-300))


@pytest.mark.filterwarnings("ignore:invalid value encountered in log1p:RuntimeWarning")
@pytest.mark.parametrize("dev", DEVICES)
def test_special_functions_f32(dev):
    x = inputs().astype(np.float32)
    outs = special(x, device=dev)
    x64 = x.astype(np.float64)
    # A few f32 ulps; Metal's own exp drifts a little more for large arguments (expm1(30)).
    for name, got, ref, tol in zip(["erf", "log1p", "expm1", "rsqrt"], outs, REFS, [5e-7, 5e-7, 3e-6, 5e-7]):
        err = max_rel_err(got, ref(x64))
        assert err < tol, f"{name}: relative error {err:.2e}"
    # Near 0, log1p and expm1 keep full precision (log(1 + x) would return 0 there).
    tiny = np.asarray(outs[1])[:20]
    np.testing.assert_allclose(tiny, x[:20], rtol=1e-6)


@pytest.mark.filterwarnings("ignore:invalid value encountered in log1p:RuntimeWarning")
@pytest.mark.parametrize("dev", [d for d in DEVICES if info(d).f64_math])
def test_special_functions_f64(dev):
    x = inputs()
    for name, got, ref in zip(["erf", "log1p", "expm1", "rsqrt"], special64(x, device=dev), REFS):
        err = max_rel_err(got, ref(x))
        assert err < 1e-13, f"{name}: relative error {err:.2e}"


@pytest.mark.parametrize("dev", DEVICES)
def test_gelu_and_softplus(dev):
    x = RNG.standard_normal(5000).astype(np.float32) * 4
    xb = gs.bf16.encode(x)
    xs = gs.bf16.decode(xb).astype(np.float64)
    ref = 0.5 * xs * (1 + np.vectorize(math.erf)(xs / math.sqrt(2)))
    np.testing.assert_allclose(gs.bf16.decode(gelu(xb, device=dev)), ref, rtol=2**-7, atol=1e-6)
    x = np.concatenate([x, [-200.0, 200.0, 0.0]]).astype(np.float32)
    ref = np.logaddexp(0, x.astype(np.float64))
    np.testing.assert_allclose(np.asarray(softplus(x, device=dev)), ref, rtol=2e-6, atol=1e-30)


def test_host_versions():
    x = np.array([-1.0, 0.0, 0.5], np.float32)
    assert gs.erf(x).dtype == np.float32
    np.testing.assert_allclose(gs.erf(x), [math.erf(v) for v in x], rtol=1e-6)
    assert gs.erf(0.5) == pytest.approx(math.erf(0.5))
    np.testing.assert_allclose(gs.rsqrt(np.float32(4.0)), 0.5)
    np.testing.assert_allclose(gs.log1p(1e-10), 1e-10)
    np.testing.assert_allclose(gs.expm1(1e-10), 1e-10)
