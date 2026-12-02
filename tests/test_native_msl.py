"""@gs.kernel(native_msl=...): a Metal Shading Language version replacing the generated code on Metal devices."""

import numpy as np
import pytest

import gpusync as gs

METAL = [d.id for d in gs.devices() if d.backend == "metal"]

# Deliberately different from the Python body (a - b instead of a + b): shows which version ran.
MSL = """#include <metal_stdlib>
using namespace metal;
kernel void gs_main(device const float* a [[buffer(0)]], device const float* b [[buffer(1)]],
                    device float* out [[buffer(2)]], device const uint* P [[buffer(3)]],
                    uint i [[thread_position_in_grid]]) {
    if (i < P[0]) { out[i] = a[i] - b[i]; }
}
"""


@gs.kernel(native_msl=MSL)              # threadgroups of 256 threads (no group=)
def sub_on_metal(a: gs.f32[:], b: gs.f32[:]) -> gs.f32[:]:
    return a + b


@pytest.mark.parametrize("dev", METAL)
def test_msl_replaces_the_generated_code_on_metal(dev):
    a = gs.nn.to_device(np.arange(1000, dtype=np.float32), dev)
    b = gs.nn.to_device(np.ones(1000, np.float32), dev)
    np.testing.assert_array_equal(np.asarray(sub_on_metal(a, b)), np.arange(1000) - 1.0)


def test_python_body_elsewhere():
    others = [d.id for d in gs.devices() if d.backend not in ("metal",)]
    with gs.device(others[0] if others else "cpu:0"):
        y = sub_on_metal(np.arange(10, dtype=np.float32), np.ones(10, np.float32))
    np.testing.assert_array_equal(np.asarray(y), np.arange(10) + 1.0)


@pytest.mark.parametrize("dev", METAL)
def test_msl_kernels_are_captured_by_compile(dev):
    with gs.device(dev):
        f = gs.compile(lambda a, b: sub_on_metal(a, b) * 2.0)
        for k in range(3):
            a = gs.nn.to_device(np.full(256, float(k), np.float32))
            b = gs.nn.to_device(np.ones(256, np.float32))
            np.testing.assert_array_equal(np.asarray(f(a, b)), 2.0 * (k - 1))


@pytest.mark.parametrize("dev", METAL)
def test_msl_compilation_error_is_reported(dev):
    @gs.kernel(native_msl="#include <metal_stdlib>\nkernel void gs_main( this is not MSL")
    def broken(a: gs.f32[:]) -> gs.f32[:]:
        return a

    with pytest.raises(gs.GpusyncError, match="MSL"):
        broken(gs.nn.to_device(np.ones(4, np.float32), dev))
