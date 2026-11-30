"""Counter-based random numbers: Philox4x32-10, the same stream on the host and in kernels.

In a kernel, `gs.random(seed, i, j)` (uniform f32 in [0, 1)), `gs.randn(seed, i, j)` (standard normal f32)
and `gs.random_u32(seed, i, j)` are pure functions of their arguments: no state, the same value on every
device for the same (seed, i, j). The usual pattern: `i` the element, `j` the step (or the draw), taken from a
`gs.Generator` on the host, whose state is two integers (seed, offset) easy to save and restore.
"""

from __future__ import annotations

import numpy as np

_M0, _M1 = np.uint64(0xD2511F53), np.uint64(0xCD9E8D57)
_W0, _W1 = np.uint32(0x9E3779B9), np.uint32(0xBB67AE85)
_LO = np.uint64(0xFFFFFFFF)
_TWO_M24 = np.float32(1.0 / 16_777_216.0)


def _words(v) -> tuple[np.ndarray, np.ndarray]:
    """Integer (or array) → (low, high) 32-bit words, two's complement for negatives."""
    a = np.asarray(v)
    if a.dtype.kind not in "biu":
        if a.dtype.kind == "O" or (a.ndim == 0 and isinstance(v, int)):
            a = np.asarray(int(v) & 0xFFFFFFFFFFFFFFFF, dtype=np.uint64)
        else:
            raise TypeError(f"random numbers: integer seed and counters expected, got {a.dtype}")
    # 32-bit integers: their bits, high word 0 (as in kernels); 64-bit ones: two's complement.
    u = a.astype(np.uint64) if a.dtype.itemsize == 8 else a.astype(np.uint32).astype(np.uint64)
    return (u & _LO).astype(np.uint32), (u >> np.uint64(32)).astype(np.uint32)


def philox(seed, i, j=0) -> tuple[np.ndarray, ...]:
    """The 4 random words (uint32) of Philox4x32-10 for key = seed, counter = (i, j) (as in kernels:
    counter words (i low, j low, i high, j high)). Arguments broadcast like NumPy arrays."""
    with np.errstate(over="ignore"):
        k0, k1 = _words(seed)
        (c0, c2), (c1, c3) = _words(i), _words(j)
        k0, k1, c0, c1, c2, c3 = np.broadcast_arrays(k0, k1, c0, c1, c2, c3)
        k0, k1 = k0.copy(), k1.copy()
        for _ in range(10):
            p0 = _M0 * c0.astype(np.uint64)
            p1 = _M1 * c2.astype(np.uint64)
            c0, c1, c2, c3 = (
                (p1 >> np.uint64(32)).astype(np.uint32) ^ c1 ^ k0,
                (p1 & _LO).astype(np.uint32),
                (p0 >> np.uint64(32)).astype(np.uint32) ^ c3 ^ k1,
                (p0 & _LO).astype(np.uint32),
            )
            k0 = k0 + _W0
            k1 = k1 + _W1
    return c0, c1, c2, c3


def _scalar(a):
    return a[()] if a.ndim == 0 else a


def random_u32(seed, i, j=0):
    """First random word (uint32), as `gs.random_u32` in a kernel."""
    return _scalar(philox(seed, i, j)[0])


def random(seed, i, j=0):
    """Uniform float32 in [0, 1) (the top 24 bits of the first word), as `gs.random` in a kernel."""
    return _scalar((philox(seed, i, j)[0] >> np.uint32(8)).astype(np.float32) * _TWO_M24)


def randn(seed, i, j=0):
    """Standard normal float32 (Box-Muller on the first two words), as `gs.randn` in a kernel (the GPU's
    log and cos may differ by a few ulps)."""
    w0, w1, _, _ = philox(seed, i, j)
    u1 = ((w0 >> np.uint32(8)).astype(np.float32) + np.float32(1)) * _TWO_M24
    u2 = (w1 >> np.uint32(8)).astype(np.float32) * _TWO_M24
    return _scalar(np.sqrt(np.float32(-2) * np.log(u1)) * np.cos(np.float32(2 * np.pi) * u2))


class Generator:
    """Seed and counter of a random stream (state: two integers, see `state`).

    Each draw reserves a new value of the `j` counter, to pass to a kernel::

        gen = gs.Generator(1234)
        noise = add_noise(x, gen.seed, gen.next())   # in the kernel: gs.randn(seed, i, j)

    `gen.random(shape)` / `gen.randn(shape)` draw on the host, with the same stream as kernels
    (element of flat index `i` = `gs.random(seed, i, j)`).
    """

    __slots__ = ("seed", "offset")

    def __init__(self, seed: int = 0, offset: int = 0) -> None:
        self.seed = int(seed) & 0xFFFFFFFFFFFFFFFF
        self.offset = int(offset)

    def next(self, count: int = 1) -> int:
        """Reserves `count` consecutive values of `j` and returns the first one."""
        j = self.offset
        self.offset += int(count)
        return j

    @property
    def state(self) -> dict:
        """State to save (checkpoints): `{"seed": ..., "offset": ...}`."""
        return {"seed": self.seed, "offset": self.offset}

    @state.setter
    def state(self, s: dict) -> None:
        self.seed = int(s["seed"]) & 0xFFFFFFFFFFFFFFFF
        self.offset = int(s["offset"])

    def _draw(self, f, shape):
        shape = (shape,) if np.ndim(shape) == 0 else tuple(shape)
        i = np.arange(int(np.prod(shape, dtype=np.int64)), dtype=np.uint64)
        return f(self.seed, i, self.next()).reshape(shape)

    def random(self, shape) -> np.ndarray:
        """Uniform float32 array in [0, 1)."""
        return self._draw(random, shape)

    def randn(self, shape) -> np.ndarray:
        """Standard normal float32 array."""
        return self._draw(randn, shape)

    def random_u32(self, shape) -> np.ndarray:
        """Random uint32 array."""
        return self._draw(random_u32, shape)

    def __repr__(self) -> str:
        return f"gs.Generator(seed={self.seed}, offset={self.offset})"
