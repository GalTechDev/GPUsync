"""Data augmentation on the GPU, for batches of images (N, C, H, W) in f32, values in [0, 1].

- `random_crop_flip`: crop after a padding (reflect by default) and horizontal mirror, in one kernel;
- `mixup_cutmix`: MixUp or CutMix on the batch (as timm's `Mixup`, batch mode), with soft targets;
- `autoaugment`: the AutoAugment CIFAR-10 policy (Cubuk et al., 2019): 25 sub-policies of two operations, one
  drawn per image; geometric operations with nearest interpolation and a fill of 0, magnitudes as torchvision's
  (10 bins). Not bit for bit identical to torchvision (rounding and centre conventions), same distribution.

Every draw comes from a `gs.Generator` (Philox): the augmentation is reproducible and its state is saved by
`gs.optim.save_checkpoint`.
"""

import functools
import math

import numpy as np

from ._array import Array
from ._random import Generator

__all__ = ["random_crop_flip", "mixup_cutmix", "autoaugment", "CIFAR10_POLICY"]


def _T():
    from . import _tensor

    return _tensor


def _kern(src, name, **kw):
    return _T()._jit(src, name, **kw)


def _images(x):
    x = x if isinstance(x, Array) else np.ascontiguousarray(x, np.float32)
    if len(x.shape) != 4:
        raise ValueError(f"augmentation: images (N, C, H, W) expected, got shape {tuple(x.shape)}")
    if np.dtype(x.dtype) != np.float32:
        x = _T().astype(x, np.float32)
    return x


def _numpy_rng(gen: Generator) -> np.random.Generator:
    """A NumPy generator seeded from the Philox stream (Beta draws, permutations)."""
    return np.random.default_rng(np.asarray(gen.random_u32(4), np.uint64))


# ───────────────────────────── crop and flip ─────────────────────────────


@functools.cache
def _crop_flip_kernel(mode):
    reflect = mode == "reflect"
    edge = ("    if si < 0:\n        si = -si\n    if si >= h:\n        si = 2 * (h - 1) - si\n"
            "    if sj < 0:\n        sj = -sj\n    if sj >= w:\n        sj = 2 * (w - 1) - sj\n") if reflect else (
            "    if si < 0 or si >= h or sj < 0 or sj >= w:\n        return 0.0\n")
    return _kern(
        "def crop_flip(x: gs.f32[\"n\", \"c\", \"h\", \"w\"], dy: gs.i32[\"n\"], dx: gs.i32[\"n\"], fl: gs.i32[\"n\"],\n"
        "              pad: gs.i32) -> gs.f32[\"n\", \"c\", \"h\", \"w\"]:\n"
        "    b, c, i, j = gs.index()\n"
        "    h = x.shape[2]\n    w = x.shape[3]\n"
        "    jj = w - 1 - j if fl[b] != 0 else j\n"
        "    si = i + dy[b] - pad\n    sj = jj + dx[b] - pad\n" + edge +
        "    return x[b, c, si, sj]\n", "crop_flip")


def random_crop_flip(x, generator: Generator, padding: int = 4, flip: bool = True, mode: str = "reflect") -> Array:
    """Random crop of the image's size after a padding of `padding` pixels ("reflect" or "constant": zeros),
    then a horizontal mirror with probability 1/2: torchvision's RandomCrop(padding, padding_mode) +
    RandomHorizontalFlip, in one pass."""
    x = _images(x)
    n = x.shape[0]
    r = generator.random_u32((n, 3))
    dy = (r[:, 0] % (2 * padding + 1)).astype(np.int32)
    dx = (r[:, 1] % (2 * padding + 1)).astype(np.int32)
    fl = ((r[:, 2] & 1) if flip else np.zeros(n)).astype(np.int32)
    return _crop_flip_kernel(mode)(x, dy, dx, fl, padding)


# ───────────────────────────── MixUp / CutMix ─────────────────────────────


@functools.cache
def _cutmix_kernel():
    return _kern(
        "def cutmix(x: gs.f32[\"n\", \"c\", \"h\", \"w\"], perm: gs.i32[\"n\"], y0: gs.i32, y1: gs.i32, x0: gs.i32,\n"
        "           x1: gs.i32) -> gs.f32[\"n\", \"c\", \"h\", \"w\"]:\n"
        "    b, c, i, j = gs.index()\n"
        "    if i >= y0 and i < y1 and j >= x0 and j < x1:\n"
        "        return x[perm[b], c, i, j]\n"
        "    return x[b, c, i, j]\n", "cutmix")


def mixup_cutmix(x, labels, num_classes: int, generator: Generator, *, mixup_alpha: float = 0.8,
                 cutmix_alpha: float = 1.0, switch_prob: float = 0.5, prob: float = 1.0,
                 label_smoothing: float = 0.0):
    """MixUp or CutMix on the batch (one λ and one pairing per batch, as timm's `Mixup(mode="batch")`).
    Returns (images, soft targets (N, num_classes) in f32) for `gs.autograd.cross_entropy`."""
    import gpusync as gs

    x = _images(x)
    n, _, h, w = x.shape
    rng = _numpy_rng(generator)
    labels = np.asarray(labels).astype(np.int64)
    off = label_smoothing / num_classes
    onehot = np.full((n, num_classes), off, np.float32)
    onehot[np.arange(n), labels] = 1.0 - label_smoothing + off
    if rng.random() >= prob or (mixup_alpha <= 0 and cutmix_alpha <= 0):
        return x, onehot
    perm = rng.permutation(n).astype(np.int32)
    use_cutmix = cutmix_alpha > 0 and (mixup_alpha <= 0 or rng.random() < switch_prob)
    if use_cutmix:
        lam = rng.beta(cutmix_alpha, cutmix_alpha)
        cut = math.sqrt(1.0 - lam)
        ch, cw = int(h * cut), int(w * cut)
        cy, cx = int(rng.integers(h)), int(rng.integers(w))
        y0, y1 = max(cy - ch // 2, 0), min(cy + ch // 2, h)
        x0, x1 = max(cx - cw // 2, 0), min(cx + cw // 2, w)
        lam = 1.0 - (y1 - y0) * (x1 - x0) / (h * w)  # the area actually replaced
        out = _cutmix_kernel()(x, perm, y0, y1, x0, x1)
    else:
        lam = float(rng.beta(mixup_alpha, mixup_alpha))
        out = x * lam + gs.take(x, perm, axis=0) * (1.0 - lam)
    target = (lam * onehot + (1.0 - lam) * onehot[perm]).astype(np.float32)
    return out, target


# ───────────────────────────── AutoAugment ─────────────────────────────

# (operation, probability, magnitude bin) × 2, from the AutoAugment paper (CIFAR-10 policy).
CIFAR10_POLICY = [
    (("Invert", 0.1, None), ("Contrast", 0.2, 6)),
    (("Rotate", 0.7, 2), ("TranslateX", 0.3, 9)),
    (("Sharpness", 0.8, 1), ("Sharpness", 0.9, 3)),
    (("ShearY", 0.5, 8), ("TranslateY", 0.7, 9)),
    (("AutoContrast", 0.5, None), ("Equalize", 0.9, None)),
    (("ShearY", 0.2, 7), ("Posterize", 0.3, 7)),
    (("Color", 0.4, 3), ("Brightness", 0.6, 7)),
    (("Sharpness", 0.3, 9), ("Brightness", 0.7, 9)),
    (("Equalize", 0.6, None), ("Equalize", 0.5, None)),
    (("Contrast", 0.6, 7), ("Sharpness", 0.6, 5)),
    (("Color", 0.7, 7), ("TranslateX", 0.5, 8)),
    (("Equalize", 0.3, None), ("AutoContrast", 0.4, None)),
    (("TranslateY", 0.4, 3), ("Sharpness", 0.2, 6)),
    (("Brightness", 0.9, 6), ("Color", 0.2, 8)),
    (("Solarize", 0.5, 2), ("Invert", 0.0, None)),
    (("Equalize", 0.2, None), ("AutoContrast", 0.6, None)),
    (("Equalize", 0.2, None), ("Equalize", 0.6, None)),
    (("Color", 0.9, 9), ("Equalize", 0.6, None)),
    (("AutoContrast", 0.8, None), ("Solarize", 0.2, 8)),
    (("Brightness", 0.1, 3), ("Color", 0.7, 0)),
    (("Solarize", 0.4, 5), ("AutoContrast", 0.9, None)),
    (("TranslateY", 0.9, 9), ("TranslateY", 0.7, 9)),
    (("AutoContrast", 0.9, None), ("Solarize", 0.4, 3)),
    (("Equalize", 0.8, None), ("Invert", 0.1, None)),
    (("TranslateY", 0.7, 9), ("AutoContrast", 0.9, None)),
]

_SIGNED = {"ShearX", "ShearY", "TranslateX", "TranslateY", "Rotate", "Brightness", "Color", "Contrast", "Sharpness"}


def _magnitude(op, bin_, h, w):
    """torchvision's magnitude for `op` at bin `bin_` (10 bins)."""
    space = {
        "ShearX": np.linspace(0.0, 0.3, 10), "ShearY": np.linspace(0.0, 0.3, 10),
        "TranslateX": np.linspace(0.0, 150.0 / 331.0 * w, 10), "TranslateY": np.linspace(0.0, 150.0 / 331.0 * h, 10),
        "Rotate": np.linspace(0.0, 30.0, 10),
        "Brightness": np.linspace(0.0, 0.9, 10), "Color": np.linspace(0.0, 0.9, 10),
        "Contrast": np.linspace(0.0, 0.9, 10), "Sharpness": np.linspace(0.0, 0.9, 10),
        "Posterize": 8 - (np.arange(10) / ((10 - 1) / 4)).round().astype(int),
        "Solarize": np.linspace(255.0, 0.0, 10),
    }
    return float(space[op][bin_]) if op in space else 0.0


@functools.cache
def _affine_kernel():
    """Inverse map per image: source (x, y) = M · (j, i, 1), nearest pixel, 0 outside."""
    return _kern(
        "def aa_affine(x: gs.f32[\"n\", \"c\", \"h\", \"w\"], m: gs.f32[\"n\", \"six\"]) -> gs.f32[\"n\", \"c\", \"h\", \"w\"]:\n"
        "    b, c, i, j = gs.index()\n"
        "    fx = m[b, 0] * j + m[b, 1] * i + m[b, 2]\n"
        "    fy = m[b, 3] * j + m[b, 4] * i + m[b, 5]\n"
        "    sx = gs.i32(gs.floor(fx + 0.5))\n"
        "    sy = gs.i32(gs.floor(fy + 0.5))\n"
        "    if sx < 0 or sx >= x.shape[3] or sy < 0 or sy >= x.shape[2]:\n"
        "        return 0.0\n"
        "    return x[b, c, sy, sx]\n", "aa_affine")


@functools.cache
def _color_kernel():
    """Per image: kind 0 copy, 1 brightness, 2 color, 3 contrast, 4 sharpness, 5 posterize, 6 solarize,
    7 invert, 8 autocontrast, 9 equalize (through a LUT)."""
    return _kern(
        "def aa_color(x: gs.f32[\"n\", \"c\", \"h\", \"w\"], kind: gs.i32[\"n\"], f: gs.f32[\"n\"], mean: gs.f32[\"n\"],\n"
        "             lo: gs.f32[\"n\", \"c\"], hi: gs.f32[\"n\", \"c\"], lut: gs.f32[\"n\", \"c\", \"bins\"]) -> gs.f32[\"n\", \"c\", \"h\", \"w\"]:\n"
        "    b, c, i, j = gs.index()\n"
        "    v = x[b, c, i, j]\n"
        "    k = kind[b]\n"
        "    if k == 0:\n        return v\n"
        "    r = v\n"
        "    if k == 1:\n        r = v * f[b]\n"
        "    if k == 2:\n"
        "        g = 0.299 * x[b, 0, i, j] + 0.587 * x[b, 1, i, j] + 0.114 * x[b, 2, i, j]\n"
        "        r = g + f[b] * (v - g)\n"
        "    if k == 3:\n        r = mean[b] + f[b] * (v - mean[b])\n"
        "    if k == 4:\n"
        "        if i > 0 and j > 0 and i < x.shape[2] - 1 and j < x.shape[3] - 1:\n"
        "            s = 4.0 * v\n"
        "            for di in range(-1, 2):\n"
        "                for dj in range(-1, 2):\n"
        "                    s += x[b, c, i + di, j + dj]\n"
        "            blur = s / 13.0\n"
        "            r = blur + f[b] * (v - blur)\n"
        "    if k == 5:\n"
        "        q = gs.u32(gs.floor(gs.min(gs.max(v, 0.0), 1.0) * 255.0 + 0.5))\n"
        "        bits = gs.u32(f[b])\n"
        "        mask = (255 << (8 - bits)) & 255\n"
        "        r = gs.f32(q & mask) / 255.0\n"
        "    if k == 6:\n        r = 1.0 - v if v >= f[b] else v\n"
        "    if k == 7:\n        r = 1.0 - v\n"
        "    if k == 8:\n"
        "        if hi[b, c] > lo[b, c]:\n"
        "            r = (v - lo[b, c]) / (hi[b, c] - lo[b, c])\n"
        "    if k == 9:\n"
        "        qi = gs.i32(gs.floor(gs.min(gs.max(v, 0.0), 1.0) * 255.0 + 0.5))\n"
        "        r = lut[b, c, qi]\n"
        "    return gs.min(gs.max(r, 0.0), 1.0)\n", "aa_color")


@functools.cache
def _equalize_lut_kernel():
    """PIL's ImageOps.equalize LUT per (image, channel), from the 256-bin histogram."""
    return _kern(
        "def aa_eq_lut(hist: gs.i32[\"m\", \"bins\"]) -> gs.f32[\"m\", \"bins\"]:\n"
        "    r, k = gs.index()\n"
        "    total = 0\n    last = 0\n"
        "    for t in range(256):\n"
        "        total += hist[r, t]\n"
        "        if hist[r, t] != 0:\n            last = hist[r, t]\n"
        "    step = (total - last) // 255\n"
        "    if step == 0:\n        return gs.f32(k) / 255.0\n"
        "    before = 0\n"
        "    for t in range(k):\n        before += hist[r, t]\n"
        "    return gs.f32(gs.min((before + step // 2) // step, 255)) / 255.0\n", "aa_eq_lut")


def _equalize_lut(x):
    import gpusync as gs

    n, c, h, w = x.shape
    quant = _T().elementwise("gs.i32(gs.floor(gs.min(gs.max(a0, 0.0), 1.0) * 255.0 + 0.5))", [x], gs.i32)
    flat = _T().reshape(quant, (n * c, h * w))
    hist = gs.scatter_add(np.zeros((n * c, 256), np.int32), 1, flat, np.ones((1, 1), np.int32))  # src broadcast
    return _T().reshape(_equalize_lut_kernel()(hist), (n, c, 256))


_GEOMETRIC = {"ShearX", "ShearY", "TranslateX", "TranslateY", "Rotate"}
_KIND = {"Brightness": 1, "Color": 2, "Contrast": 3, "Sharpness": 4, "Posterize": 5, "Solarize": 6, "Invert": 7,
         "AutoContrast": 8, "Equalize": 9}


def _affine_matrix(op, mag, h, w):
    """Inverse map (output → source) of a torchvision AutoAugment geometric operation."""
    cx, cy = (w - 1) * 0.5, (h - 1) * 0.5
    if op == "ShearX":
        return [1, mag, 0, 0, 1, 0]
    if op == "ShearY":
        return [1, 0, 0, mag, 1, 0]
    if op == "TranslateX":
        return [1, 0, -int(mag), 0, 1, 0]
    if op == "TranslateY":
        return [1, 0, 0, 0, 1, -int(mag)]
    t = math.radians(mag)
    c, s = math.cos(t), math.sin(t)
    return [c, s, cx - c * cx - s * cy, -s, c, cy + s * cx - c * cy]


def autoaugment(x, generator: Generator, policy=None) -> Array:
    """AutoAugment (CIFAR-10 policy by default) on a batch of RGB images (N, 3, H, W) in [0, 1]: each image
    draws one sub-policy, each of its two operations is applied with its probability and a random sign."""
    import gpusync as gs

    x = _images(x)
    n, ch, h, w = x.shape
    if ch != 3:
        raise ValueError("autoaugment: RGB images (N, 3, H, W) expected")
    policy = policy or CIFAR10_POLICY
    rng = _numpy_rng(generator)
    choice = rng.integers(len(policy), size=n)
    apply = rng.random((n, 2))
    signs = np.where(rng.random((n, 2)) < 0.5, -1.0, 1.0)
    for stage in range(2):
        ops = [policy[choice[b]][stage] for b in range(n)]
        on = [apply[b, stage] < ops[b][1] for b in range(n)]
        # Geometric operations: one affine kernel for the whole batch.
        mats = np.tile(np.array([1, 0, 0, 0, 1, 0], np.float32), (n, 1))
        geo = False
        for b, (op, _, bin_) in enumerate(ops):
            if on[b] and op in _GEOMETRIC:
                mag = _magnitude(op, bin_, h, w) * signs[b, stage]
                mats[b] = _affine_matrix(op, mag, h, w)
                geo = True
        if geo:
            x = _affine_kernel()(x, mats)
        # Colour operations: one kernel, one kind per image.
        kind = np.zeros(n, np.int32)
        fac = np.zeros(n, np.float32)
        for b, (op, _, bin_) in enumerate(ops):
            if not on[b] or op not in _KIND:
                continue
            kind[b] = _KIND[op]
            mag = _magnitude(op, bin_, h, w)
            if op in ("Brightness", "Color", "Contrast", "Sharpness"):
                fac[b] = 1.0 + mag * signs[b, stage]
            elif op == "Posterize":
                fac[b] = mag
            elif op == "Solarize":
                fac[b] = mag / 255.0
        if not kind.any():
            continue
        gray = x[:, 0] * 0.299 + x[:, 1] * 0.587 + x[:, 2] * 0.114
        mean = gray.mean(axis=(1, 2)) if (kind == 3).any() else np.zeros(n, np.float32)
        lo = x.min(axis=(2, 3)) if (kind == 8).any() else np.zeros((n, 3), np.float32)
        hi = x.max(axis=(2, 3)) if (kind == 8).any() else np.zeros((n, 3), np.float32)
        lut = _equalize_lut(x) if (kind == 9).any() else np.zeros((n, 3, 1), np.float32)
        if not (kind == 9).any():
            lut = np.zeros((n, 3, 256), np.float32)
        x = _color_kernel()(x, kind, fac, mean, lo, hi, lut)
    return x
