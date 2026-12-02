"""Tensor layer on the device: views, broadcasting, element-wise operators, reductions along axes,
assembly, indexing and writes into views; compared with NumPy on every device."""

import numpy as np
import pytest

import gpusync as gs

DEVICES = [d.id for d in gs.devices()]
GPUS = [d for d in DEVICES if d != "cpu:0"]
RNG = np.random.default_rng(21)


@gs.kernel
def ident(x: gs.f32[:]) -> gs.f32[:]:
    return x


@gs.kernel
def ident_i(x: gs.i32[:]) -> gs.i32[:]:
    return x


@gs.kernel
def ident_b(x: gs.bf16[:]) -> gs.bf16[:]:
    return x


def dev_array(a, dev):
    """A result kept on the device (or in host memory with cpu:0)."""
    a = np.asarray(a)
    k = {np.dtype(np.float32): ident, np.dtype(np.int32): ident_i}.get(a.dtype, ident_b)
    return k(a, device=dev)


def same(got, ref, exact=False, rtol=1e-5, atol=1e-6):
    assert isinstance(got, gs.Array), type(got)
    g = np.asarray(got)
    assert g.shape == np.shape(ref), (g.shape, np.shape(ref))
    if exact:
        np.testing.assert_array_equal(g, ref)
    else:
        np.testing.assert_allclose(g.astype(np.float64), np.asarray(ref, np.float64), rtol=rtol, atol=atol)


A = RNG.standard_normal((4, 5, 6)).astype(np.float32)


# ───────────────────────────── views ─────────────────────────────


@pytest.mark.parametrize("dev", DEVICES)
def test_views(dev):
    y = dev_array(A, dev)
    same(y[1:, ::2, 3], A[1:, ::2, 3], exact=True)
    same(y[..., ::-1], A[..., ::-1], exact=True)
    same(y[:, None, 2], A[:, None, 2], exact=True)
    same(y.T, A.T, exact=True)
    same(y.transpose(2, 0, 1), A.transpose(2, 0, 1), exact=True)
    same(y.transpose(1, 0, 2).reshape(5, -1), A.transpose(1, 0, 2).reshape(5, -1), exact=True)  # copy
    same(y.reshape(20, 6)[3:7], A.reshape(20, 6)[3:7], exact=True)  # no copy
    same(y[2].broadcast_to((3, 5, 6)), np.broadcast_to(A[2], (3, 5, 6)), exact=True)
    assert y[1, 2, 3] == A[1, 2, 3]
    with pytest.raises(IndexError):
        y[4]
    if dev != "cpu:0":
        assert y[1:].mode == "view" and y.T.mode == "view"


@pytest.mark.parametrize("dev", GPUS)
def test_view_into_kernel_and_matmul(dev):
    y = dev_array(A, dev)
    same(ident(y[:, 1:4, ::3]), A[:, 1:4, ::3], exact=True)
    same(gs.matmul(y[0], y[1].T), A[0].astype(np.float64) @ A[1].T, rtol=1e-5, atol=1e-5)


# ───────────────────────────── element-wise ─────────────────────────────


@pytest.mark.parametrize("dev", DEVICES)
def test_operators_broadcasting(dev):
    y = dev_array(A, dev)
    b = RNG.standard_normal(6).astype(np.float32)
    same(y * 2 + 1, A * 2 + 1)
    same(y - b, A - b)
    same(b / (np.abs(y) + 1), b / (np.abs(A) + 1))
    same(y[:, :1] * y[0], A[:, :1] * A[0])
    same(-y ** 2, -(A**2), rtol=1e-6)
    same(np.maximum(y, 0.0), np.maximum(A, 0))
    same(np.exp(y[:, 0]), np.exp(A[:, 0]), rtol=1e-6)
    same(np.sqrt(np.abs(y)), np.sqrt(np.abs(A)), rtol=1e-6)
    same(np.tanh(y) + np.log1p(np.abs(y)), np.tanh(A) + np.log1p(np.abs(A)), rtol=1e-5)
    same(gs.where(A > 0, y, -1.0), np.where(A > 0, A, -1))
    # Comparisons stay on the host (NumPy booleans).
    assert isinstance(y > 0, np.ndarray) and (y > 0).dtype == np.bool_


@pytest.mark.parametrize("dev", DEVICES)
def test_types(dev):
    i = dev_array(RNG.integers(-50, 50, (3, 7)).astype(np.int32), dev)
    ih = np.asarray(i)
    same(i * 3 + 1, ih * 3 + 1, exact=True)
    same(i // 4, ih // 4, exact=True)
    same(i % 5, ih % 5, exact=True)
    same(i / 2, (ih / 2).astype(np.float32))  # true division: f32
    assert (i / 2).dtype == np.float32
    if gs.bf16.np == np.uint16:
        pytest.skip("bf16 tensor operations need ml_dtypes (a bf16 array is plain uint16 without it)")
    b = dev_array(gs.bf16.encode(A), dev)
    r = b * 2.0 + 1.0
    assert r.dtype == gs.bf16.np
    np.testing.assert_array_equal(gs.bf16.decode(r.numpy()),
                                  gs.bf16.decode(gs.bf16.encode(gs.bf16.decode(gs.bf16.encode(A)) * 2 + 1)))
    same(b.astype(gs.f32), gs.bf16.decode(gs.bf16.encode(A)), exact=True)
    same(dev_array(A, dev).astype(np.int32), A.astype(np.int32), exact=True)
    assert dev_array(A, dev).astype(gs.f16).dtype == np.float16


# ───────────────────────────── reductions ─────────────────────────────


@pytest.mark.parametrize("dev", DEVICES)
@pytest.mark.parametrize("shape", [(7,), (3, 1000), (4, 5, 6), (200_000,), (2, 150_000)])
def test_reductions(dev, shape):
    a = RNG.standard_normal(shape).astype(np.float32)
    y = dev_array(a, dev)
    a64 = a.astype(np.float64)
    for axis in [None, 0, -1] + ([(0, 2)] if len(shape) == 3 else []):
        same(y.sum(axis=axis), a64.sum(axis=axis), rtol=1e-4, atol=1e-3)
        same(y.mean(axis=axis), a64.mean(axis=axis), rtol=1e-4, atol=1e-5)
        same(y.max(axis=axis), a.max(axis=axis), exact=True)
        same(y.min(axis=axis, keepdims=True), a.min(axis=axis, keepdims=True), exact=True)
        same(y.norm(axis=axis), np.sqrt((a64**2).sum(axis=axis)), rtol=1e-4)
        same(y.std(axis=axis), a64.std(axis=axis), rtol=1e-3, atol=1e-5)
        if axis is None or isinstance(axis, int):
            same(y.argmax(axis=axis), np.argmax(a, axis=axis).astype(np.int32), exact=True)
            same(y.argmin(axis=axis), np.argmin(a, axis=axis).astype(np.int32), exact=True)


@pytest.mark.parametrize("dev", DEVICES)
def test_reduction_types_and_ties(dev):
    i = dev_array(np.array([[3, 9, 9, 1], [-2, -2, -5, 0]], np.int32), dev)
    same(i.sum(axis=1), np.array([22, -9]), exact=True)
    same(i.max(axis=1), np.array([9, 0]), exact=True)
    same(i.argmax(axis=1), np.array([1, 3]), exact=True)  # first index on ties
    same(i.argmin(), np.array(6), exact=True)
    assert float(dev_array(A, dev).sum()) == pytest.approx(float(A.astype(np.float64).sum()), rel=1e-5)


# ───────────────────────────── assembly, indexing ─────────────────────────────


@pytest.mark.parametrize("dev", DEVICES)
def test_cat_stack_pad(dev):
    y = dev_array(A, dev)
    b = RNG.standard_normal((4, 2, 6)).astype(np.float32)
    same(gs.cat([y, b, y[:, :1]], axis=1), np.concatenate([A, b, A[:, :1]], axis=1), exact=True)
    same(gs.cat([y] * 20, axis=0), np.concatenate([A] * 20), exact=True)  # by groups of 16
    same(gs.stack([y[0], y[3]], axis=1), np.stack([A[0], A[3]], axis=1), exact=True)
    for mode, np_mode in [("constant", "constant"), ("reflect", "reflect"), ("edge", "edge")]:
        pw = ((0, 0), (2, 1), (3, 3))
        same(gs.pad(y, pw, mode), np.pad(A, pw, np_mode), exact=True)
    same(gs.pad(y, 1, value=-1.0), np.pad(A, 1, constant_values=-1), exact=True)
    # CIFAR augmentation: reflect pad of 4, then a random 32 × 32 crop (a view).
    img = RNG.random((2, 3, 32, 32)).astype(np.float32)
    p = gs.pad(dev_array(img, dev), ((0, 0), (0, 0), (4, 4), (4, 4)), "reflect")
    same(p[:, :, 3:35, 5:37], np.pad(img, ((0, 0), (0, 0), (4, 4), (4, 4)), "reflect")[:, :, 3:35, 5:37], exact=True)


@pytest.mark.parametrize("dev", DEVICES)
def test_indexing(dev):
    y = dev_array(A, dev)
    ix = RNG.integers(0, 6, (4, 5, 3))
    same(gs.gather(y, 2, ix), np.take_along_axis(A, ix, 2), exact=True)
    same(gs.take(y, np.array([[3, 1], [0, 0]]), axis=1), np.take(A, [[3, 1], [0, 0]], axis=1), exact=True)
    emb = RNG.standard_normal((10, 8)).astype(np.float32)
    labels = np.array([[1, 9], [0, 1]])
    same(gs.take(dev_array(emb, dev), labels), emb[labels], exact=True)
    same(gs.one_hot(np.array([2, 0, 1]), 4), np.eye(4, dtype=np.float32)[[2, 0, 1]], exact=True)
    vals, idx = gs.topk(y, 3, axis=1)
    ref = np.argsort(-A, axis=1, kind="stable")[:, :3]
    same(idx, ref.astype(np.int32), exact=True)
    same(vals, np.take_along_axis(A, ref, 1), exact=True)
    # Top-5 of logits (evaluation): smallest values too.
    logits = RNG.standard_normal((64, 100)).astype(np.float32)
    _, top5 = gs.topk(dev_array(logits, dev), 5)
    same(top5, np.argsort(-logits, axis=1, kind="stable")[:, :5].astype(np.int32), exact=True)
    _, low = gs.topk(dev_array(logits, dev), 2, largest=False)
    same(low, np.argsort(logits, axis=1, kind="stable")[:, :2].astype(np.int32), exact=True)


@pytest.mark.parametrize("dev", DEVICES)
def test_scatter(dev):
    src = RNG.standard_normal((4, 5, 6)).astype(np.float32)
    idx = RNG.integers(0, 2, (4, 5, 6))
    base = RNG.standard_normal((4, 2, 6)).astype(np.float32)
    ref = base.copy()
    np.add.at(ref, (np.arange(4)[:, None, None], idx, np.arange(6)[None, None, :]), src)
    same(gs.scatter_add(dev_array(base, dev), 1, idx, src), ref, rtol=1e-5, atol=1e-5)
    # Histogram-style counts in i32.
    counts = gs.scatter_add(np.zeros((1, 10), np.int32), 1, RNG.integers(0, 10, (1, 1000)), np.ones((1, 1000), np.int32))
    assert int(np.asarray(counts).sum()) == 1000
    # Writes without duplicates.
    perm = np.argsort(RNG.random((3, 7)), axis=1)
    vals = RNG.standard_normal((3, 7)).astype(np.float32)
    ref = np.zeros((3, 7), np.float32)
    np.put_along_axis(ref, perm, vals, 1)
    same(gs.scatter(np.zeros((3, 7), np.float32), 1, perm, vals), ref, exact=True)


@pytest.mark.parametrize("dev", DEVICES)
def test_setitem(dev):
    y = dev_array(A, dev)
    view = y[1:]  # a view follows its base
    if dev != "cpu:0":  # still on the device: a view is not written into directly
        with pytest.raises(TypeError, match="base array"):
            y[1:][0] = 1.0
    ref = A.copy()
    y[1:3, ::2, 0] = 5.0
    ref[1:3, ::2, 0] = 5.0
    y[0] = np.arange(6, dtype=np.float32)  # broadcast over the region (5, 6)
    ref[0] = np.arange(6)
    y[..., -1] = y[..., 0] * 2  # a value computed on the device
    ref[..., -1] = ref[..., 0] * 2
    y[2, 3, 4] = -7.0
    ref[2, 3, 4] = -7
    same(y, ref, exact=True)
    same(view, ref[1:], exact=True)
    y[np.array([0, 3]), 1] = 0.5  # advanced indexing: on the host
    ref[[0, 3], 1] = 0.5
    same(y, ref, exact=True)
    if gs.bf16.np == np.uint16:
        pytest.skip("bf16 tensor operations need ml_dtypes (a bf16 array is plain uint16 without it)")
    b = dev_array(gs.bf16.encode(A), dev)
    b[:, 0] = 1.0
    rb = gs.bf16.encode(A)
    rb[:, 0] = gs.bf16.encode(np.float32(1.0))
    np.testing.assert_array_equal(np.asarray(b).view(np.uint16), rb.view(np.uint16))
