"""gs.matmul on Metal 4 tensor operations (matmul2d): every layout and type combination it takes, edges, views,
operands shared by the batch, and the fallback for layouts it does not take."""

import numpy as np
import pytest

import gpusync as gs
from gpusync import _linalg

METAL = [d.id for d in gs.devices() if d.backend == "metal"]
pytestmark = pytest.mark.skipif(not METAL or not _linalg._mpp_available(METAL[0]) if METAL else True,
                                reason="Metal 4 tensor operations unavailable")
BF = gs.bf16


def _f32(a):
    a = np.asarray(a)
    return BF.decode(a) if a.dtype == np.uint16 else a.astype(np.float32)


def _dev(x, t):
    a = gs.nn.to_device(np.ascontiguousarray(x, np.float32))
    return a if t == "f32" else a.astype(BF)


@pytest.mark.parametrize("types", sorted(_linalg._MPP_TYPES))
@pytest.mark.parametrize("ta", [False, True])
@pytest.mark.parametrize("tb", [False, True])
@pytest.mark.parametrize("shape", [(3, 70, 129, 33), (2, 64, 64, 64), (1, 321, 321, 32)])
def test_layouts_and_types(types, ta, tb, shape):
    lt, rt, to = types
    nb, m, n, k = shape
    r = np.random.default_rng(0)
    a = _dev(r.standard_normal((nb, k, m) if ta else (nb, m, k)), lt)
    b = _dev(r.standard_normal((nb, n, k) if tb else (nb, k, n)), rt)
    av, bv = _f32(a).astype(np.float64), _f32(b).astype(np.float64)
    ref = (np.swapaxes(av, -1, -2) if ta else av) @ (np.swapaxes(bv, -1, -2) if tb else bv)
    y = gs.matmul(a, b, transpose_a=ta, transpose_b=tb, out_dtype=gs.f32 if to == "f32" else BF)
    tol = 2 ** -7 if to == "bf16" else 1e-5
    np.testing.assert_allclose(_f32(y), ref, rtol=tol, atol=tol * np.abs(ref).max())


def test_matmul2d_is_used_on_metal():
    strides = (0, 16, 1, 0, 8, 1)
    assert _linalg._mpp_choice(METAL[0], "f32", "f32", "f32", strides) is not None
    assert _linalg._mpp_choice(METAL[0], "f32", "f32", "bf16", strides) is None      # type it does not take
    assert _linalg._mpp_choice(METAL[0], "f32", "f32", "f32", (0, 2, 3, 0, 8, 1)) is None   # no unit stride


def test_shared_weight_and_views():
    r = np.random.default_rng(1)
    x = gs.nn.to_device(r.standard_normal((4, 50, 40)).astype(np.float32))
    w = gs.nn.to_device(r.standard_normal((24, 32)).astype(np.float32))
    xv = x[:, 3:47, 4:36]                                   # rows of 40 values, 32 used: non-tight strides
    y = gs.matmul(xv, w, transpose_b=True)
    ref = np.asarray(x)[:, 3:47, 4:36] @ np.asarray(w).T
    np.testing.assert_allclose(np.asarray(y), ref, rtol=1e-5, atol=1e-4)


def test_layout_without_unit_stride_falls_back():
    r = np.random.default_rng(2)
    x = gs.nn.to_device(r.standard_normal((6, 40, 40)).astype(np.float32))
    v = x[:, ::2, ::2]                                       # neither stride is 1
    np.testing.assert_allclose(np.asarray(gs.matmul(v, v)), np.asarray(x)[:, ::2, ::2] @ np.asarray(x)[:, ::2, ::2],
                               rtol=1e-5, atol=1e-4)
