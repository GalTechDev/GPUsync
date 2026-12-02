"""@gs.kernel(native_writes=...): native code writing, besides its outputs, arrays of other shapes in place."""

import numpy as np
import pytest

import gpusync as gs

METAL = [d.id for d in gs.devices() if d.backend == "metal"]

# Bindings: x, t (written), y (output), gs_params = [n, m, row0, inrow, obase, total].
MSL = """#include <metal_stdlib>
using namespace metal;
kernel void gs_main(device const float* x [[buffer(0)]], device float* t [[buffer(1)]],
                    device float* y [[buffer(2)]], device const uint* P [[buffer(3)]],
                    uint i [[thread_position_in_grid]]) {
    if (i >= P[5]) { return; }
    int n = int(P[0]), m = int(P[1]);
    int r = int(i) + int(P[2]);
    device const float* row = x + (r - int(P[3])) * m;
    float s = 0.0f;
    for (int j = 0; j < m; j++) { s += row[j]; t[j * n + r] = row[j]; }
    y[i + P[4]] = s;
}
"""


@gs.kernel(group=32, native_msl=MSL, native_writes=("t",))
def rowsum_t(x: gs.f32["n", "m"], t: gs.f32["m", "n"]) -> gs.f32["n"]:
    """Sums of the rows of x; the native code also writes t = xᵀ."""
    i = gs.index()
    s = 0.0
    for j in range(x.shape[1]):
        s += x[i, j]
    return s


@pytest.mark.parametrize("dev", METAL)
def test_results_of_different_shapes(dev):
    x = np.random.default_rng(0).standard_normal((320, 7)).astype(np.float32)
    with gs.device(dev):
        t0 = gs.empty((7, 320))
        y, t = rowsum_t(gs.nn.to_device(x), t0)
    assert y.shape == (320,) and t.shape == (7, 320)
    np.testing.assert_allclose(np.asarray(y), x.sum(1), rtol=1e-5, atol=1e-5)
    np.testing.assert_array_equal(np.asarray(t), x.T)
    np.testing.assert_array_equal(np.asarray(t0), x.T)  # written in place


@pytest.mark.parametrize("dev", METAL)
def test_written_array_must_be_on_the_device(dev):
    with gs.device(dev), pytest.raises(gs.TypeMismatch, match="native_writes"):
        rowsum_t(gs.nn.to_device(np.ones((4, 3), np.float32)), np.zeros((3, 4), np.float32))


@pytest.mark.parametrize("dev", METAL)
def test_in_a_compiled_graph(dev):
    def f(x):
        y, t = rowsum_t(x, gs.empty((x.shape[1], x.shape[0])))
        return y * 2.0, t + 1.0          # t read after the kernel that writes it

    rng = np.random.default_rng(1)
    with gs.device(dev):
        g = gs.compile(f)
        for _ in range(3):
            x = rng.standard_normal((64, 5)).astype(np.float32)
            y, t = g(gs.nn.to_device(x))
            np.testing.assert_allclose(np.asarray(y), 2 * x.sum(1), rtol=1e-5, atol=1e-5)
            np.testing.assert_array_equal(np.asarray(t), x.T + 1)


def test_needs_native_code():
    with pytest.raises(gs.GpusyncError, match="native_writes"):
        @gs.kernel(native_writes=("t",))
        def no_native(x: gs.f32["n"], t: gs.f32["n"]) -> gs.f32["n"]:
            i = gs.index()
            return x[i]


def test_unknown_parameter():
    with pytest.raises(gs.GpusyncError, match="no parameter 'u'"):
        @gs.kernel(native_msl=MSL, native_writes=("u",))
        def wrong(x: gs.f32["n"], t: gs.f32["n"]) -> gs.f32["n"]:
            i = gs.index()
            return x[i]


def test_other_devices_refuse_it():
    others = [d.id for d in gs.devices() if d.backend != "metal"]
    dev = others[0] if others else "cpu:0"
    with gs.device(dev), pytest.raises(gs.GpusyncError):
        rowsum_t(gs.nn.to_device(np.ones((4, 3), np.float32)), gs.empty((3, 4)))
