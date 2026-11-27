"""Bitwise operations (&, |, ^, ~, <<, >>) and gs.mulhi, on the four integer types, compared with
NumPy (and with Python for shifts beyond the width) on every device."""

import numpy as np
import pytest

import gpusync as gs

from test_index import check

DEVICES = [d.id for d in gs.devices()]
RNG = np.random.default_rng(7)


def has_int64(dev):
    return next(d for d in gs.devices() if d.id == dev).int64


@gs.kernel
def bits32(x: gs.i32[:], y: gs.i32[:], n: gs.i32[:]) -> (gs.i32[:], gs.i32[:], gs.i32[:], gs.i32[:], gs.i32[:], gs.i32[:], gs.i32[:]):
    return x & y, x | y, x ^ y, ~x, x << n, x >> n, (x << 3) ^ (y >> 5)


@gs.kernel
def bitsu32(x: gs.u32[:], y: gs.u32[:], n: gs.u32[:]) -> (gs.u32[:], gs.u32[:], gs.u32[:], gs.u32[:], gs.u32[:], gs.u32[:]):
    return x & 0xFFFF, x | y, x ^ y, ~x, x << n, x >> n


@gs.kernel
def bits64(x: gs.i64[:], y: gs.i64[:], n: gs.i64[:]) -> (gs.i64[:], gs.i64[:], gs.i64[:], gs.i64[:], gs.i64[:], gs.i64[:]):
    return x & y, x | y, x ^ ~y, x << n, x >> n, x << 40


@gs.kernel
def bitsu64(x: gs.u64[:], y: gs.u64[:], n: gs.u64[:]) -> (gs.u64[:], gs.u64[:], gs.u64[:], gs.u64[:]):
    return x & y, x ^ y, x << n, (x >> n) | (y >> 63)


@gs.kernel
def hi32(a: gs.u32[:], b: gs.u32[:], c: gs.i32[:], d: gs.i32[:]) -> (gs.u32[:], gs.i32[:]):
    return gs.mulhi(a, b), gs.mulhi(c, d)


@gs.kernel
def hi64(a: gs.u64[:], b: gs.u64[:], c: gs.i64[:], d: gs.i64[:]) -> (gs.u64[:], gs.i64[:]):
    return gs.mulhi(a, b), gs.mulhi(c, d)


@gs.kernel
def montgomery(a: gs.u32[:], b: gs.u32[:], p: gs.u32, pinv: gs.u32) -> gs.u32[:]:
    """Montgomery product a·b·2⁻³² mod p (p < 2³¹) in 32-bit arithmetic only."""
    lo = a * b
    hi = gs.mulhi(a, b)
    m = lo * pinv
    t = hi - gs.mulhi(m, p)
    return t + p if t >= 0x80000000 else t


@gs.kernel
def flags(x: gs.i32[:], y: gs.i32[:]) -> gs.i32[:]:
    a = x > 0
    b = y > 0
    r = 0
    r |= 1 if a & b else 0
    r |= 2 if a | b else 0
    r |= 4 if a ^ b else 0
    r <<= 1
    return r


def shift_ref(x, n, width, left):
    """Shift with GPUsync semantics: count read as unsigned, ≥ width → 0 / −1."""
    out = []
    for v, k in zip(x.tolist(), n.tolist()):
        k = k % (1 << width)  # unsigned
        if left:
            r = (v << k) if k < width else 0
            r &= (1 << width) - 1
        else:
            r = v >> k if k < width else (-1 if v < 0 else 0)
        out.append(r)
    out = np.array(out, dtype=object)
    if left:
        out = out.astype(np.uint64 if width == 64 else np.uint32)
    return out.astype(x.dtype)


@pytest.mark.parametrize("dev", DEVICES)
def test_bits_i32_u32(dev):
    x = RNG.integers(-(1 << 31), 1 << 31, 4000, dtype=np.int32)
    y = RNG.integers(-(1 << 31), 1 << 31, 4000, dtype=np.int32)
    n = RNG.integers(-3, 40, 4000, dtype=np.int32)
    a, o, e, inv, sl, sr, mix = bits32(x, y, n, device=dev)
    check(a, x & y)
    check(o, x | y)
    check(e, x ^ y)
    check(inv, ~x)
    check(sl, shift_ref(x, n, 32, True))
    check(sr, shift_ref(x, n, 32, False))
    check(mix, (x << 3) ^ (y >> 5))

    u = x.view(np.uint32)
    v = y.view(np.uint32)
    m = n.view(np.uint32)
    a, o, e, inv, sl, sr = bitsu32(u, v, m, device=dev)
    check(a, u & 0xFFFF)
    check(o, u | v)
    check(e, u ^ v)
    check(inv, ~u)
    check(sl, shift_ref(u, m, 32, True))
    check(sr, shift_ref(u, m, 32, False))


@pytest.mark.parametrize("dev", DEVICES)
def test_bits_i64_u64(dev):
    if not has_int64(dev):
        pytest.skip("no 64-bit integers")
    x = RNG.integers(-(1 << 63), (1 << 63) - 1, 3000, dtype=np.int64)
    y = RNG.integers(-(1 << 63), (1 << 63) - 1, 3000, dtype=np.int64)
    n = RNG.integers(-2, 70, 3000, dtype=np.int64)
    a, o, e, sl, sr, c = bits64(x, y, n, device=dev)
    check(a, x & y)
    check(o, x | y)
    check(e, x ^ ~y)
    check(sl, shift_ref(x, n, 64, True))
    check(sr, shift_ref(x, n, 64, False))
    check(c, shift_ref(x, np.full_like(x, 40), 64, True))

    u, v, m = x.view(np.uint64), y.view(np.uint64), n.view(np.uint64)
    a, e, sl, sr = bitsu64(u, v, m, device=dev)
    check(a, u & v)
    check(e, u ^ v)
    check(sl, shift_ref(u, m, 64, True))
    check(sr, shift_ref(u, m, 64, False) | (v >> np.uint64(63)))


@pytest.mark.parametrize("dev", DEVICES)
def test_mulhi(dev):
    a = RNG.integers(0, 1 << 32, 4000, dtype=np.uint32)
    b = RNG.integers(0, 1 << 32, 4000, dtype=np.uint32)
    hu, hs = hi32(a, b, a.view(np.int32), b.view(np.int32), device=dev)
    check(hu, gs.mulhi(a, b))
    check(hs, gs.mulhi(a.view(np.int32), b.view(np.int32)))
    if has_int64(dev):
        c = RNG.integers(0, 1 << 64, 4000, dtype=np.uint64)
        d = RNG.integers(0, 1 << 64, 4000, dtype=np.uint64)
        hu, hs = hi64(c, d, c.view(np.int64), d.view(np.int64), device=dev)
        check(hu, gs.mulhi(c, d))
        check(hs, gs.mulhi(c.view(np.int64), d.view(np.int64)))


@pytest.mark.parametrize("dev", DEVICES)
def test_montgomery(dev):
    p = 998_244_353
    pinv = pow(p, -1, 1 << 32)  # p·pinv ≡ 1 mod 2³²
    a = RNG.integers(0, p, 5000, dtype=np.uint32)
    b = RNG.integers(0, p, 5000, dtype=np.uint32)
    r = montgomery(a, b, p, pinv, device=dev)
    rinv = pow(1 << 32, -1, p)
    ref = np.array([(int(x) * int(y) * rinv) % p for x, y in zip(a, b)], np.uint32)
    check(np.asarray(r) % p, ref)


@pytest.mark.parametrize("dev", DEVICES)
def test_booleans(dev):
    x = RNG.integers(-5, 5, 1000, dtype=np.int32)
    y = RNG.integers(-5, 5, 1000, dtype=np.int32)
    a, b = x > 0, y > 0
    ref = ((a & b) * 1 | (a | b) * 2 | (a ^ b) * 4) << 1
    check(flags(x, y, device=dev), ref.astype(np.int32))


def test_messages(tmp_path):
    import importlib.util

    def load(src, name):
        path = tmp_path / f"{name}.py"
        path.write_text("import gpusync as gs\n\n" + src)
        spec = importlib.util.spec_from_file_location(name, path)
        spec.loader.exec_module(importlib.util.module_from_spec(spec))

    with pytest.raises(gs.TypeMismatch, match="expects integers"):
        load("@gs.kernel\ndef k(x: gs.f32[:]) -> gs.f32[:]:\n    return x & 1\n", "k1")
    with pytest.raises(gs.TypeMismatch, match="~ expects an integer"):
        load("@gs.kernel\ndef k(x: gs.f32[:]) -> gs.f32[:]:\n    return ~x\n", "k2")
    with pytest.raises(gs.TypeMismatch, match="mulhi"):
        load("@gs.kernel\ndef k(x: gs.f32[:]) -> gs.f32[:]:\n    return gs.mulhi(x, x)\n", "k3")


@gs.kernel
def literals(x: gs.i64[:]) -> gs.i64[:]:
    return x + ((1 << 40) | 0xFF) - (~5 ^ 3) + (-17 >> 2)


def test_literal_folding():
    x = np.arange(10, dtype=np.int64)
    check(literals(x, device="cpu"), x + ((1 << 40) | 0xFF) - (~5 ^ 3) + (-17 >> 2))


# ── gs.popcount, gs.clz, gs.ctz ──


@gs.kernel
def counts_i32(x: gs.i32[:]) -> (gs.i32[:], gs.i32[:], gs.i32[:]):
    return gs.popcount(x), gs.clz(x), gs.ctz(x)


@gs.kernel
def counts_u32(x: gs.u32[:]) -> (gs.u32[:], gs.u32[:], gs.u32[:]):
    return gs.popcount(x), gs.clz(x), gs.ctz(x)


@gs.kernel
def counts_i64(x: gs.i64[:]) -> (gs.i64[:], gs.i64[:], gs.i64[:]):
    return gs.popcount(x), gs.clz(x), gs.ctz(x)


@gs.kernel
def counts_u64(x: gs.u64[:]) -> (gs.u64[:], gs.u64[:], gs.u64[:]):
    return gs.popcount(x), gs.clz(x), gs.ctz(x)


def _expected(x, bits):
    u = [int(v) & ((1 << bits) - 1) for v in x]
    pop = [bin(v).count("1") for v in u]
    clz = [bits - v.bit_length() for v in u]
    ctz = [bits if v == 0 else (v & -v).bit_length() - 1 for v in u]
    return [np.array(a, dtype=x.dtype) for a in (pop, clz, ctz)]


@pytest.mark.parametrize("dev", DEVICES)
@pytest.mark.parametrize("dtype, kernel", [(np.int32, counts_i32), (np.uint32, counts_u32), (np.int64, counts_i64), (np.uint64, counts_u64)])
def test_bit_counts(dev, dtype, kernel):
    """Edge cases (0, all ones, one bit, sign bit) and random values, against Python integers."""
    bits = np.dtype(dtype).itemsize * 8
    if bits == 64 and not has_int64(dev):
        pytest.skip("no 64-bit integers on this device")
    info = np.iinfo(dtype)
    edge = [0, 1, 2, 3, info.max, info.min, 1 << (bits - 2), (1 << (bits - 2)) + 1]
    rand = RNG.integers(info.min, info.max, 1000, dtype=dtype, endpoint=True)
    x = np.concatenate([np.array(edge, dtype=dtype), rand])
    got = [np.asarray(g) for g in kernel(x, device=dev)]
    for g, e, name in zip(got, _expected(x, bits), ("popcount", "clz", "ctz")):
        np.testing.assert_array_equal(g, e, err_msg=f"{name} {np.dtype(dtype).name}")


def test_bit_counts_outside_a_kernel_and_type_errors():
    x = np.array([0, 1, 0b1011000, -1], dtype=np.int32)
    assert gs.popcount(x).tolist() == [0, 1, 3, 32]
    assert gs.clz(x).tolist() == [32, 31, 25, 0]
    assert gs.ctz(x).tolist() == [32, 0, 3, 0]
    with pytest.raises(gs.TypeMismatch, match="gs.popcount"):

        @gs.kernel
        def bad(x: gs.f32[:]) -> gs.f32[:]:
            return gs.popcount(x)
