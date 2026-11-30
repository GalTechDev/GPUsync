"""Performance paths (section 3): dimensions without arrays (`dims=`), long `gs.batch()`, fused softmax,
matrix units for gs.matmul, optional automatic batching — each checked for correctness."""

import os
import subprocess
import sys

import numpy as np
import pytest

import gpusync as gs

DEVICES = [d.id for d in gs.devices()]
GPUS = [d for d in DEVICES if d != "cpu:0"]
WGPU = [d.id for d in gs.devices() if d.backend in ("metal", "vulkan", "dx12")]
HERE = os.path.dirname(os.path.abspath(__file__))


@gs.kernel(dims=("n", "m"))
def grid_sum(x: gs.f32["k"]) -> gs.f32["n", "m"]:
    """An output sized by `dims=` rather than by an input."""
    i, j = gs.index()
    return x[0] * i + j


@pytest.mark.parametrize("dev", DEVICES)
def test_dims_without_arrays(dev):
    r = np.asarray(grid_sum(np.array([10.0], np.float32), dims={"n": 3, "m": 4}, device=dev))
    np.testing.assert_array_equal(r, 10 * np.arange(3)[:, None] + np.arange(4)[None, :])
    with pytest.raises(TypeError, match="missing"):
        grid_sum(np.ones(1, np.float32), dims={"n": 3})
    with pytest.raises(TypeError, match="unknown"):
        grid_sum(np.ones(1, np.float32), dims={"n": 3, "m": 4, "z": 1})


@gs.kernel
def inc(a: gs.f32[:]) -> gs.f32[:]:
    return a + 1.0


@pytest.mark.parametrize("dev", WGPU)
def test_long_batch(dev):
    """More than 2,048 passes in one gs.batch(): Metal used to lose the device; now submitted every 256."""
    x = gs.nn.to_device(np.zeros(1000, np.float32), dev)
    with gs.batch(dev):
        y = x
        for _ in range(3000):
            y = inc(y)
    np.testing.assert_array_equal(np.asarray(y), 3000.0)


@pytest.mark.parametrize("dev", DEVICES)
@pytest.mark.parametrize("shape", [(5, 7), (3, 4, 300), (64, 1000), (2, 256), (7, 513)])
def test_fused_softmax(dev, shape):
    rng = np.random.default_rng(1)
    xh = (rng.standard_normal(shape) * 3).astype(np.float32)
    x = gs.nn.to_device(xh, dev)
    z = xh.astype(np.float64)
    e = np.exp(z - z.max(-1, keepdims=True))
    ref = e / e.sum(-1, keepdims=True)
    np.testing.assert_allclose(np.asarray(gs._tensor.softmax(x)), ref, rtol=1e-5, atol=1e-7)
    np.testing.assert_allclose(np.asarray(gs._tensor.softmax(x, log=True)), np.log(ref), rtol=1e-5, atol=1e-5)
    # Another axis, through a transposition.
    ref0 = np.exp(z - z.max(0)) / np.exp(z - z.max(0)).sum(0)
    np.testing.assert_allclose(np.asarray(gs._tensor.softmax(x, axis=0)), ref0, rtol=1e-5, atol=1e-7)


def test_matrix_units_reported():
    for d in gs.devices():
        assert isinstance(d.matrix_units, bool)
        if d.backend != "metal":
            assert not d.matrix_units


def _rerun(env, *args):
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", *args],
                       cwd=HERE, env=dict(os.environ, **env), capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-1500:]


@pytest.mark.skipif(not any(d.matrix_units for d in gs.devices()), reason="no matrix units here")
def test_matmul_without_matrix_units():
    """The SIMT path (64 × 64 tiles in shared memory) stays correct when matrix units are turned off."""
    _rerun({"GPUSYNC_MATRIX_UNITS": "0"}, "test_matmul_float.py", "test_conv.py")


@pytest.mark.skipif(not WGPU, reason="no wgpu device")
def test_automatic_batching_opt_in():
    """GPUSYNC_AUTOBATCH=1 (launches recorded and submitted by groups): same results."""
    _rerun({"GPUSYNC_AUTOBATCH": "1"}, "test_tensor.py", "test_autograd.py", "-k", "not cpu")
