"""Counter-based random numbers (Philox4x32-10): known answers, identical streams on every device and
on the host, statistics, gs.Generator state."""

import numpy as np
import pytest

import gpusync as gs
from gpusync._random import philox

DEVICES = [d.id for d in gs.devices()]
INT64 = [d.id for d in gs.devices() if d.int64]


@gs.kernel
def draws(i: gs.i32[:], seed: gs.u32, j: gs.i32) -> (gs.u32[:], gs.f32[:], gs.f32[:]):
    return gs.random_u32(seed, i, j), gs.random(seed, i, j), gs.randn(seed, i, j)


@gs.kernel
def draws64(i: gs.i64[:], seed: gs.u64, j: gs.u64) -> gs.u32[:]:
    return gs.random_u32(seed, i, j)


@gs.kernel
def drop_path(x: gs.bf16["n", "d"], seed: gs.u32, step: gs.i32, keep: gs.f32) -> gs.bf16["n", "d"]:
    """DropPath: one draw per sample (row), shared by its features, rescaled by 1 / keep."""
    i, k = gs.index()
    if gs.random(seed, i, step) < keep:
        return x[i, k] / keep
    return 0.0


@gs.kernel
def two_args(x: gs.f32[:]) -> gs.f32[:]:
    return gs.random(42, gs.i32(x))


KAT = [  # Random123 kat_vectors, philox4x32_10: (key, counter, output)
    ((0, 0), (0, 0, 0, 0), (0x6627E8D5, 0xE169C58D, 0xBC57AC4C, 0x9B00DBD8)),
    ((0xFFFFFFFF,) * 2, (0xFFFFFFFF,) * 4, (0x408F276D, 0x41C83B0E, 0xA20BC7C6, 0x6D5451FD)),
    ((0xA4093822, 0x299F31D0), (0x243F6A88, 0x85A308D3, 0x13198A2E, 0x03707344),
     (0xD16CFE09, 0x94FDCCEB, 0x5001E420, 0x24126EA1)),
]


def as_args(key, ctr):
    """Key / counter words → (seed, i, j) of gs.random_u32: counter = (i lo, j lo, i hi, j hi)."""
    return key[0] | key[1] << 32, ctr[0] | ctr[2] << 32, ctr[1] | ctr[3] << 32


@pytest.mark.parametrize("key, ctr, out", KAT)
def test_known_answers_host(key, ctr, out):
    assert tuple(int(w) for w in philox(*as_args(key, ctr))) == out


@pytest.mark.parametrize("dev", INT64)
def test_known_answers_kernel(dev):
    for key, ctr, out in KAT:
        seed, i, j = as_args(key, ctr)
        got = draws64(np.array([i], np.uint64).view(np.int64), seed, j, device=dev)
        assert int(np.asarray(got)[0]) == out[0]


@pytest.mark.parametrize("dev", DEVICES)
def test_same_stream_everywhere(dev):
    i = np.arange(-1000, 200_000, dtype=np.int32)  # negative counters: their 32 bits
    u, r, n = draws(i, 2024, 7, device=dev)
    np.testing.assert_array_equal(np.asarray(u), gs.random_u32(2024, i, 7))
    np.testing.assert_array_equal(np.asarray(r), gs.random(2024, i, 7))
    # randn: the GPU's log / cos may differ by a few ulps (cos(2π·u) near its zeros: ~1e-5 absolute on the
    # paravirtual Metal device of the CI's macOS runners).
    np.testing.assert_allclose(np.asarray(n), gs.randn(2024, i, 7), rtol=1e-5, atol=3e-5)
    # Two-argument form: j = 0.
    np.testing.assert_array_equal(np.asarray(two_args(np.arange(100, dtype=np.float32), device=dev)),
                                  gs.random(42, np.arange(100), 0))


def test_statistics():
    n = 1_000_000
    i = np.arange(n)
    r = gs.random(99, i, 3)
    assert r.dtype == np.float32 and r.min() >= 0.0 and r.max() < 1.0
    counts = np.bincount((r * 100).astype(np.int64), minlength=100)
    chi2 = ((counts - n / 100) ** 2 / (n / 100)).sum()
    assert chi2 < 160  # 99 degrees of freedom: p ≈ 1e-4
    z = gs.randn(99, i, 3)
    assert abs(z.mean()) < 0.005 and abs(z.std() - 1) < 0.005
    assert abs((z**3).mean()) < 0.01 and abs((z**4).mean() - 3) < 0.03  # skewness, kurtosis
    # Different j, different seed: independent streams.
    assert abs(np.corrcoef(r, gs.random(99, i, 4))[0, 1]) < 0.005
    assert abs(np.corrcoef(r, gs.random(100, i, 3))[0, 1]) < 0.005
    bits = gs.random_u32(5, i)
    for b in range(32):
        assert abs(((bits >> b) & 1).mean() - 0.5) < 0.003


@pytest.mark.parametrize("dev", DEVICES)
def test_drop_path_with_generator(dev):
    gen = gs.Generator(seed=17)
    x = gs.bf16.encode(np.ones((4096, 8), np.float32))
    step = gen.next()
    y = gs.bf16.decode(drop_path(x, gen.seed, step, 0.75, device=dev))
    kept = gs.random(17, np.arange(4096), step) < 0.75
    want = np.broadcast_to(np.where(kept[:, None], np.float32(1 / 0.75), 0), (4096, 8)).astype(np.float32)
    np.testing.assert_array_equal(y, gs.bf16.decode(gs.bf16.encode(want)))
    assert 0.73 < kept.mean() < 0.77
    # The next step draws other samples.
    assert (gs.random(17, np.arange(4096), gen.next()) < 0.75).tolist() != kept.tolist()


def test_generator_state():
    gen = gs.Generator(1234)
    a = gen.random((3, 4))
    saved = gen.state
    assert saved == {"seed": 1234, "offset": 1}
    b, c = gen.randn(5), gen.random_u32(2)
    restored = gs.Generator()
    restored.state = saved
    np.testing.assert_array_equal(restored.randn(5), b)
    np.testing.assert_array_equal(restored.random_u32(2), c)
    np.testing.assert_array_equal(a.reshape(-1), gs.random(1234, np.arange(12), 0))
    assert gen.next(10) == 3 and gen.next() == 13
    assert repr(gen) == "gs.Generator(seed=1234, offset=14)"


def test_errors():
    with pytest.raises(gs.GpusyncError, match="integer"):
        @gs.kernel
        def float_counter(x: gs.f32[:]) -> gs.f32[:]:
            return gs.random(1, x)

        float_counter(np.ones(2, np.float32))
    with pytest.raises(gs.GpusyncError, match="seed, i"):
        @gs.kernel
        def one_arg(x: gs.f32[:]) -> gs.f32[:]:
            return gs.random(1)

        one_arg(np.ones(2, np.float32))
