"""gs.conv2d (im2col + gs.matmul), compared with a float64 NumPy reference on every device."""

import numpy as np
import pytest

import gpusync as gs

DEVICES = [d.id for d in gs.devices()]
RNG = np.random.default_rng(5)


def conv_ref(x, w, b, stride, pad):
    """Direct convolution in float64 (cross-correlation, NCHW)."""
    n, c, h, wd = x.shape
    o, _, kh, kw = w.shape
    xp = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    ho, wo = (h + 2 * pad - kh) // stride + 1, (wd + 2 * pad - kw) // stride + 1
    y = np.zeros((n, o, ho, wo))
    for i in range(kh):
        for j in range(kw):
            patch = xp[:, :, i : i + stride * ho : stride, j : j + stride * wo : stride]
            y += np.einsum("nchw,oc->nohw", patch, w[:, :, i, j])
    return y if b is None else y + b[None, :, None, None]


def f64(a):
    a = np.asarray(a)
    return gs.bf16.decode(a).astype(np.float64) if a.dtype == gs.bf16.np else a.astype(np.float64)


@pytest.mark.parametrize("dev", DEVICES)
@pytest.mark.parametrize("k, stride, pad", [(3, 2, 1), (3, 1, 1), (1, 1, 0), (5, 2, 2), (4, 3, 0)])
def test_conv_f32(dev, k, stride, pad):
    x = RNG.standard_normal((2, 3, 21, 19)).astype(np.float32)
    w = RNG.standard_normal((8, 3, k, k)).astype(np.float32)
    b = RNG.standard_normal(8).astype(np.float32)
    y = gs.conv2d(x, w, b, stride=stride, padding=pad, device=dev)
    ref = conv_ref(x.astype(np.float64), w.astype(np.float64), b, stride, pad)
    assert y.shape == ref.shape and y.dtype == np.float32
    np.testing.assert_allclose(np.asarray(y), ref, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("dev", DEVICES)
def test_stem_bf16(dev):
    """CIFAR stem: 3×3, stride 2, bf16 activations and weights, no bias."""
    x = gs.bf16.encode(RNG.random((4, 3, 32, 32)))
    w = gs.bf16.encode(RNG.standard_normal((32, 3, 3, 3)) * 0.2)
    y = gs.conv2d(x, w, stride=2, padding=1, device=dev)
    assert y.shape == (4, 32, 16, 16) and y.dtype == gs.bf16.np
    ref = conv_ref(f64(x), f64(w), None, 2, 1)
    np.testing.assert_allclose(f64(y), ref, rtol=2**-7, atol=1e-2)
    y32 = gs.conv2d(x, w, stride=2, padding=1, out_dtype=gs.f32, device=dev)
    np.testing.assert_allclose(np.asarray(y32), ref, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("dev", [d for d in DEVICES if d != "cpu:0"])
def test_chained_on_device(dev):
    x = RNG.standard_normal((1, 4, 16, 16)).astype(np.float32)
    w1 = RNG.standard_normal((8, 4, 3, 3)).astype(np.float32) * 0.3
    w2 = RNG.standard_normal((2, 8, 3, 3)).astype(np.float32) * 0.3
    h = gs.conv2d(x, w1, padding=1, device=dev)
    y = gs.conv2d(h, w2, stride=2)
    assert y.device == dev and y.shape == (1, 2, 7, 7)
    ref = conv_ref(conv_ref(x.astype(float), w1.astype(float), None, 1, 1), w2.astype(float), None, 2, 0)
    np.testing.assert_allclose(np.asarray(y), ref, rtol=1e-4, atol=1e-4)


def test_errors():
    x = np.zeros((1, 3, 8, 8), np.float32)
    with pytest.raises(ValueError, match="channels"):
        gs.conv2d(x, np.zeros((4, 2, 3, 3), np.float32))
    with pytest.raises(ValueError, match="empty output"):
        gs.conv2d(x, np.zeros((4, 3, 9, 9), np.float32))
    with pytest.raises(ValueError, match="bias"):
        gs.conv2d(x, np.zeros((4, 3, 3, 3), np.float32), np.zeros(3, np.float32))
