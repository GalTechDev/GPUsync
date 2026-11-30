"""gs.matmul: float matrix product (f32, f16, bf16), batched, transposed, strided; compared with NumPy
in float64 on every device."""

import numpy as np
import pytest

import gpusync as gs

DEVICES = [d.id for d in gs.devices()]
RNG = np.random.default_rng(11)
NP = {"f32": np.float32, "f16": np.float16, "bf16": gs.bf16.np}


def make(shape, dt):
    x = RNG.standard_normal(shape).astype(np.float32)
    return gs.bf16.encode(x) if dt == "bf16" else x.astype(NP[dt])


def f64(x):
    x = np.asarray(x)
    return gs.bf16.decode(x).astype(np.float64) if x.dtype == gs.bf16.np else x.astype(np.float64)


def check(got, a, b, *, ta=False, tb=False, out="f32"):
    a64, b64 = f64(a), f64(b)
    if ta:
        a64 = np.swapaxes(a64, -1, -2)
    if tb:
        b64 = np.swapaxes(b64, -1, -2)
    ref = a64 @ b64
    got = np.asarray(got)
    assert got.shape == ref.shape, (got.shape, ref.shape)
    assert got.dtype == NP[out], got.dtype
    k = a64.shape[-1]
    # f32 accumulation (order differs from NumPy's), then one rounding to the output type.
    eps = {"f32": 2**-23, "f16": 2**-10, "bf16": 2**-7}[out]
    scale = np.sqrt(k) * 4 + 1
    np.testing.assert_allclose(f64(got), ref, rtol=2 * eps, atol=scale * 1e-6 + 2 * eps)


@pytest.mark.parametrize("dev", DEVICES)
@pytest.mark.parametrize("m, k, n", [(1, 1, 1), (5, 7, 3), (64, 64, 64), (100, 37, 130), (65, 129, 63), (3, 300, 2)])
def test_shapes_f32(dev, m, k, n):
    a, b = make((m, k), "f32"), make((k, n), "f32")
    check(gs.matmul(a, b, device=dev), a, b)


@pytest.mark.parametrize("dev", DEVICES)
@pytest.mark.parametrize("da, db", [("f16", "f16"), ("bf16", "bf16"), ("f32", "bf16"), ("f16", "f32")])
def test_types(dev, da, db):
    a, b = make((70, 90), da), make((90, 50), db)
    out = da if da == db else "f32"
    check(gs.matmul(a, b, device=dev), a, b, out=out)
    check(gs.matmul(a, b, out_dtype=gs.bf16, device=dev), a, b, out="bf16")
    check(gs.matmul(a, b, out_dtype=gs.f32, device=dev), a, b, out="f32")


@pytest.mark.parametrize("dev", DEVICES)
def test_transposes(dev):
    a, b = make((40, 70), "f32"), make((90, 40), "f32")  # aᵀ: 70 × 40, bᵀ: 40 × 90
    check(gs.matmul(a, b, transpose_a=True, transpose_b=True, device=dev), a, b, ta=True, tb=True)
    # A transposed NumPy view is read in place (strides), with the same result.
    check(gs.matmul(a.T, b.T, device=dev), a.T, b.T)
    c = make((70, 40), "bf16")
    check(gs.matmul(c, b, transpose_b=True, device=dev), c, b, tb=True, out="f32")


@pytest.mark.parametrize("dev", DEVICES)
def test_strided_views(dev):
    big = make((80, 120), "f16")
    a = big[::2, 1::3]  # 40 × 40, strides (240, 3) elements
    b = make((60, 50), "f16")[::-1][10:50]  # negative stride: copied
    check(gs.matmul(a, b, device=dev), a, b, out="f16")


@pytest.mark.parametrize("dev", DEVICES)
def test_batched(dev):
    a, b = make((3, 33, 20), "bf16"), make((3, 20, 17), "bf16")
    check(gs.matmul(a, b, device=dev), a, b, out="bf16")
    # One side without batch: shared by the whole batch (Linear on (B, T, C)).
    w = make((20, 17), "bf16")
    check(gs.matmul(a, w, device=dev), a, np.broadcast_to(w, (3, 20, 17)), out="bf16")
    # Batch only on the right: (M, K) @ (B, K, N).
    x, y = make((40, 33), "f32"), make((4, 33, 9), "f32")
    check(gs.matmul(x, y, device=dev), np.broadcast_to(x, (4, 40, 33)), y)
    # Several batch axes, attention-like: q kᵀ per (batch, head).
    q, kk = make((2, 4, 33, 16), "f32"), make((2, 4, 29, 16), "f32")
    check(gs.matmul(q, kk, transpose_b=True, device=dev), q, kk, tb=True)
    # Batch axes that do not merge into one stride: copied, same result.
    qv = make((4, 2, 33, 16), "f32").transpose(1, 0, 2, 3)
    check(gs.matmul(qv, kk, transpose_b=True, device=dev), qv, kk, tb=True)


@pytest.mark.parametrize("dev", [d for d in DEVICES if d != "cpu:0"])
def test_chained_on_device(dev):
    """A gs.matmul result stays on the device and feeds the next product (and a kernel)."""
    x, w1, w2 = make((128, 64), "bf16"), make((64, 96), "bf16"), make((96, 32), "bf16")
    h = gs.matmul(x, w1, device=dev)
    assert isinstance(h, gs.Array) and h.shape == (128, 96) and h.dtype == gs.bf16.np
    y = gs.matmul(h, w2)  # on h's device
    assert y.device == dev
    ref = f64(gs.bf16.encode((f64(x) @ f64(w1)).astype(np.float32))) @ f64(w2)
    np.testing.assert_allclose(f64(y), ref, rtol=2**-6, atol=0.05)


def test_large_k_accuracy():
    """f32 accumulation over a long k: far better than accumulating in bf16."""
    k = 4096
    a = gs.bf16.encode(np.full((2, k), 0.01, np.float32))
    b = gs.bf16.encode(np.ones((k, 2), np.float32))
    got = np.asarray(gs.matmul(a, b, out_dtype=gs.f32))
    np.testing.assert_allclose(got, k * float(gs.bf16.decode(a)[0, 0]), rtol=1e-5)


def test_errors():
    a, b = make((3, 4), "f32"), make((5, 6), "f32")
    with pytest.raises(ValueError, match="inner dimensions"):
        gs.matmul(a, b)
    with pytest.raises(TypeError, match="f32, f16 or bf16"):
        gs.matmul(a.astype(np.float64), make((4, 2), "f32"))
    with pytest.raises(ValueError, match="batch"):
        gs.matmul(make((2, 3, 4), "f32"), make((3, 4, 5), "f32"))
    with pytest.raises(ValueError, match="2 dimensions"):
        gs.matmul(np.ones(4, np.float32), make((4, 2), "f32"))
    with pytest.raises(TypeError, match="out_dtype"):
        gs.matmul(a, make((4, 2), "f32"), out_dtype=gs.i32)
