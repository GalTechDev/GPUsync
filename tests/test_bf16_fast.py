"""Fast bf16 paths: gs.matmul reading and writing bf16 natively on matrix units (no conversion passes, bf16
result staged in the operand tiles), the matrix-unit result returned as a view when M or N is not a multiple
of 64, and element-wise operations with a bf16 result computed two cells per thread (one u32 word, no atomic)."""

import numpy as np
import pytest

import gpusync as gs

GPUS = [d.id for d in gs.devices() if d.id != "cpu:0"]
BF = gs.bf16
# Without ml_dtypes a bf16 array is plain uint16 on the host: tensor operations then treat it as integers.
NEEDS_ML_DTYPES = pytest.mark.skipif(BF.np == np.uint16, reason="bf16 tensor operations need ml_dtypes")


def _bf(x, dev):
    return gs.nn.to_device(np.ascontiguousarray(x, np.float32), dev).astype(BF)


def _f32(a):
    a = np.asarray(a)
    return BF.decode(a) if a.dtype == np.uint16 else a.astype(np.float32)


def _round_bf16(x):
    return _f32(BF.encode(np.asarray(x, np.float32)))


@pytest.mark.parametrize("dev", GPUS)
@pytest.mark.parametrize("shape", [(3, 70, 33, 129), (2, 64, 32, 128), (1, 321, 32, 321)])
@pytest.mark.parametrize("transpose_b", [False, True])
def test_matmul_bf16_operands(dev, shape, transpose_b):
    b_, m, k, n = shape
    rng = np.random.default_rng(0)
    a = _bf(rng.standard_normal((b_, m, k)), dev)
    b = _bf(rng.standard_normal((b_, n, k) if transpose_b else (b_, k, n)), dev)
    av, bv = _f32(a).astype(np.float64), _f32(b).astype(np.float64)
    ref = np.matmul(av, np.swapaxes(bv, -1, -2) if transpose_b else bv)
    y32 = _f32(gs.matmul(a, b, transpose_b=transpose_b, out_dtype=gs.f32))
    np.testing.assert_allclose(y32, ref, rtol=1e-5, atol=1e-4 * np.abs(ref).max())
    y16 = gs.matmul(a, b, transpose_b=transpose_b, out_dtype=BF)
    assert y16.shape == (b_, m, n)
    # bf16 result: the f32 product rounded once to bf16
    np.testing.assert_array_equal(_f32(y16), _round_bf16(y32))


@pytest.mark.parametrize("dev", GPUS)
def test_matmul_result_view_is_read_correctly(dev):
    rng = np.random.default_rng(1)
    a = gs.nn.to_device(rng.standard_normal((2, 70, 16)).astype(np.float32), dev)
    y = gs.matmul(a, a, transpose_b=True)                        # 70 × 70: a view on the 128 × 128 padding
    ref = np.asarray(a) @ np.swapaxes(np.asarray(a), -1, -2)
    np.testing.assert_allclose(np.asarray(y), ref, rtol=1e-5, atol=1e-4)
    np.testing.assert_allclose(np.asarray(y * 2.0 + 1.0), ref * 2 + 1, rtol=1e-5, atol=1e-4)   # read through strides
    np.testing.assert_allclose(np.asarray(gs.matmul(y, a)), ref @ np.asarray(a), rtol=1e-4, atol=1e-3)


@NEEDS_ML_DTYPES
@pytest.mark.parametrize("dev", GPUS)
def test_elementwise_bf16_pairs(dev):
    rng = np.random.default_rng(2)
    x = _bf(rng.standard_normal((4, 3, 7, 10)), dev)              # 840 cells: even
    w = _bf(rng.standard_normal(10), dev)                        # broadcast over the leading axes ("tail")
    xv, wv = _f32(x), _f32(w)
    y = x * 0.5
    assert y.dtype == x.dtype and y.shape == x.shape
    np.testing.assert_array_equal(_f32(y), _round_bf16(xv * 0.5))                       # flat operand
    np.testing.assert_array_equal(_f32(x * w), _round_bf16(xv * wv))                    # tail operand
    v = x[:, :, 2:, ::2]                                                                # strided view ("nd")
    np.testing.assert_array_equal(_f32(v * 2.0), _round_bf16(xv[:, :, 2:, ::2] * 2.0))
    col = _bf(rng.standard_normal((4, 1, 1, 1)), dev)                                   # leading broadcast ("nd")
    np.testing.assert_array_equal(_f32(x + col), _round_bf16(xv + _f32(col)))


@pytest.mark.parametrize("dev", GPUS)
def test_elementwise_bf16_odd_size_falls_back(dev):
    x = _bf(np.arange(7, dtype=np.float32) - 3.0, dev)          # odd: the generic per-cell path
    np.testing.assert_array_equal(_f32(x * 3.0), _round_bf16(_f32(x) * 3.0))


@pytest.mark.parametrize("dev", GPUS)
@pytest.mark.parametrize("n", [321, 512, 70])
def test_softmax_bf16_and_grad(dev, n):
    rng = np.random.default_rng(3)
    x32 = (rng.standard_normal((6, 5, n)) * 3).astype(np.float32)
    x = _bf(x32, dev)
    xv = _f32(x).astype(np.float64)
    e = np.exp(xv - xv.max(-1, keepdims=True))
    p = e / e.sum(-1, keepdims=True)
    y = gs.autograd.softmax(gs.autograd.Tensor(x), axis=-1).data
    assert y.dtype == x.dtype and y.shape == x.shape
    # exp in f32 on the device: at most one bf16 step away from the float64 reference rounded to bf16
    np.testing.assert_allclose(_f32(y), _round_bf16(p.astype(np.float32)), rtol=2 ** -7, atol=1e-30)
    g = rng.standard_normal(x32.shape).astype(np.float32)
    yv = _f32(y).astype(np.float64)
    ref = yv * (g - (g * yv).sum(-1, keepdims=True))
    from gpusync import _tensor
    d32 = np.asarray(_tensor.softmax_grad(y, gs.nn.to_device(g, dev)))
    np.testing.assert_allclose(d32, ref, rtol=1e-4, atol=1e-5)
    d16 = _tensor.softmax_grad(y, gs.nn.to_device(g, dev), out_dtype=BF)
    np.testing.assert_array_equal(_f32(d16), _round_bf16(d32))
    yt = gs.autograd.Tensor(x, requires_grad=True)
    gs.autograd.sum(gs.autograd.softmax(yt, axis=-1) * gs.nn.to_device(g, dev)).backward()
    np.testing.assert_allclose(np.asarray(yt.grad), ref, rtol=2e-2, atol=2e-3)


@pytest.mark.parametrize("dev", GPUS)
@pytest.mark.parametrize("dt", ["f32", "bf16"])
def test_softmax_on_cropped_matmul_view(dev, dt):
    """softmax and its gradient read a batch of matrices cropped from their padding (rows at two strides)."""
    rng = np.random.default_rng(4)
    t = gs.f32 if dt == "f32" else BF
    q = gs.nn.to_device(rng.standard_normal((2, 3, 70, 16)).astype(np.float32), dev).astype(t)
    s = gs.matmul(q, q, transpose_b=True, out_dtype=t, view_ok=True)        # (2, 3, 70, 70) view of 128 × 128
    from gpusync import _tensor
    sv = _f32(_tensor.contiguous(s)).astype(np.float64)
    e = np.exp(sv - sv.max(-1, keepdims=True))
    p = e / e.sum(-1, keepdims=True)
    y = _tensor.softmax(s, -1)
    np.testing.assert_allclose(_f32(y), p, rtol=2 ** -7, atol=1e-6)
    g = gs.matmul(q, q, transpose_b=True, out_dtype=t, view_ok=True)
    gv, yv = _f32(_tensor.contiguous(g)).astype(np.float64), _f32(_tensor.contiguous(y)).astype(np.float64)
    ref = yv * (gv - (gv * yv).sum(-1, keepdims=True))
    np.testing.assert_allclose(np.asarray(_tensor.softmax_grad(y, g)), ref, rtol=1e-3, atol=1e-4)
