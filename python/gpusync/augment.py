"""Data augmentation on the GPU, for batches of images (N, C, H, W) in f32, values in [0, 1].

- `random_crop_flip`: crop after a padding (reflect by default) and horizontal mirror, in one kernel;
- `mixup_cutmix`: MixUp or CutMix on the batch (as timm's `Mixup`, batch mode), with soft targets;
- `autoaugment`: the AutoAugment CIFAR-10 policy (Cubuk et al., 2019): 25 sub-policies of two operations, one
  drawn per image; geometric operations with nearest interpolation and a fill of 0, magnitudes as torchvision's
  (10 bins). Not bit for bit identical to torchvision (rounding and centre conventions), same distribution.
- `Pipeline`: the three in a fixed sequence of kernels, for `gs.compile`: the draws are made on the host
  (`draw`: two small arrays and the targets), the device only reads them (`apply`), so a captured training step
  replays the augmentation with new draws. Same draws, same images as the three functions above.

Every draw comes from a `gs.Generator` (Philox): the augmentation is reproducible and its state is saved by
`gs.optim.save_checkpoint`.
"""

import functools
import math

import numpy as np

from ._array import Array
from ._random import Generator

__all__ = ["random_crop_flip", "mixup_cutmix", "autoaugment", "Pipeline", "CIFAR10_POLICY"]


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
    """out[b] = crop and mirror of x[p[rs, b]]: offsets p[r0, b], p[r0 + 1, b], mirror p[r0 + 2, b]; on == 0: the
    image as is (a gather)."""
    reflect = mode == "reflect"
    edge = ("    if si < 0:\n        si = -si\n    if si >= h:\n        si = 2 * (h - 1) - si\n"
            "    if sj < 0:\n        sj = -sj\n    if sj >= w:\n        sj = 2 * (w - 1) - sj\n") if reflect else (
            "    if si < 0 or si >= h or sj < 0 or sj >= w:\n        return 0.0\n")
    return _kern(
        "def crop_flip(x: gs.f32[\"m\", \"c\", \"h\", \"w\"], p: gs.i32[\"k\", \"n\"], rs: gs.i32, r0: gs.i32,\n"
        "              pad: gs.i32, on: gs.i32) -> gs.f32[\"n\", \"c\", \"h\", \"w\"]:\n"
        "    b, c, i, j = gs.index()\n"
        "    if on == 0:\n        return x[p[rs, b], c, i, j]\n"
        "    h = x.shape[2]\n    w = x.shape[3]\n"
        "    jj = w - 1 - j if p[r0 + 2, b] != 0 else j\n"
        "    si = i + p[r0, b] - pad\n    sj = jj + p[r0 + 1, b] - pad\n" + edge +
        "    return x[p[rs, b], c, si, sj]\n", "crop_flip")


def _crop_draw(n, generator, padding, flip, per_batch=False):
    """(dy, dx, mirror) per image, int32 (3, n); `per_batch`: one draw for the whole batch."""
    if per_batch:
        return np.repeat(_crop_draw(1, generator, padding, flip), n, axis=1)
    r = generator.random_u32((n, 3))
    dy = r[:, 0] % (2 * padding + 1)
    dx = r[:, 1] % (2 * padding + 1)
    fl = (r[:, 2] & 1) if flip else np.zeros(n, np.uint32)
    return np.stack([dy, dx, fl]).astype(np.int32)


def random_crop_flip(x, generator: Generator, padding: int = 4, flip: bool = True, mode: str = "reflect") -> Array:
    """Random crop of the image's size after a padding of `padding` pixels ("reflect" or "constant": zeros),
    then a horizontal mirror with probability 1/2: torchvision's RandomCrop(padding, padding_mode) +
    RandomHorizontalFlip, in one pass."""
    x = _images(x)
    n = x.shape[0]
    p = np.concatenate([np.arange(n, dtype=np.int32)[None], _crop_draw(n, generator, padding, flip)])
    return _crop_flip_kernel(mode)(x, p, 0, 1, padding, 1)


# ───────────────────────────── MixUp / CutMix ─────────────────────────────


@functools.cache
def _mix_kernel():
    """MixUp / CutMix of image b with image p[pr, b]; f[o:o + 7] = (mode, λ, 1 − λ, y0, y1, x0, x1), mode 0: none,
    1: MixUp, 2: CutMix (box [y0, y1) × [x0, x1) taken from the other image)."""
    return _kern(
        "def mix(x: gs.f32[\"n\", \"c\", \"h\", \"w\"], p: gs.i32[\"k\", \"n\"], pr: gs.i32, f: gs.f32[\"q\"],\n"
        "        o: gs.i32) -> gs.f32[\"n\", \"c\", \"h\", \"w\"]:\n"
        "    b, c, i, j = gs.index()\n"
        "    v = x[b, c, i, j]\n"
        "    mode = gs.i32(f[o])\n"
        "    if mode == 1:\n"
        "        return v * f[o + 1] + x[p[pr, b], c, i, j] * f[o + 2]\n"
        "    if mode == 2:\n"
        "        if i >= gs.i32(f[o + 3]) and i < gs.i32(f[o + 4]) and j >= gs.i32(f[o + 5]) and j < gs.i32(f[o + 6]):\n"
        "            return x[p[pr, b], c, i, j]\n"
        "    return v\n", "mix")


def _mix_draw(labels, num_classes, n, h, w, rng, mixup_alpha, cutmix_alpha, switch_prob, prob, label_smoothing):
    """(parameters f32 (8,) for `_mix_kernel`, pairing int32 (n,), soft targets f32 (n, num_classes))."""
    labels = np.asarray(labels).astype(np.int64)
    off = label_smoothing / num_classes
    onehot = np.full((n, num_classes), off, np.float32)
    onehot[np.arange(n), labels] = 1.0 - label_smoothing + off
    q = np.zeros(8, np.float32)
    if rng.random() >= prob or (mixup_alpha <= 0 and cutmix_alpha <= 0):
        return q, np.arange(n, dtype=np.int32), onehot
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
        q[:] = (2, lam, 1.0 - lam, y0, y1, x0, x1, 0)
    else:
        lam = float(rng.beta(mixup_alpha, mixup_alpha))
        q[:] = (1, lam, 1.0 - lam, 0, 0, 0, 0, 0)
    target = (lam * onehot + (1.0 - lam) * onehot[perm]).astype(np.float32)
    return q, perm, target


def mixup_cutmix(x, labels, num_classes: int, generator: Generator, *, mixup_alpha: float = 0.8,
                 cutmix_alpha: float = 1.0, switch_prob: float = 0.5, prob: float = 1.0,
                 label_smoothing: float = 0.0):
    """MixUp or CutMix on the batch (one λ and one pairing per batch, as timm's `Mixup(mode="batch")`).
    Returns (images, soft targets (N, num_classes) in f32) for `gs.autograd.cross_entropy`."""
    x = _images(x)
    n, _, h, w = x.shape
    q, perm, target = _mix_draw(labels, num_classes, n, h, w, _numpy_rng(generator), mixup_alpha, cutmix_alpha,
                                switch_prob, prob, label_smoothing)
    if q[0] == 0:
        return x, target
    return _mix_kernel()(x, perm.reshape(1, n), 0, q, 0), target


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
    """Inverse map per image: source (x, y) = M · (j, i, 1), nearest pixel, 0 outside; M = f[o + 8b : o + 8b + 6]."""
    return _kern(
        "def aa_affine(x: gs.f32[\"n\", \"c\", \"h\", \"w\"], f: gs.f32[\"q\"], o: gs.i32) -> gs.f32[\"n\", \"c\", \"h\", \"w\"]:\n"
        "    b, c, i, j = gs.index()\n"
        "    m = o + 8 * b\n"
        "    fx = f[m] * j + f[m + 1] * i + f[m + 2]\n"
        "    fy = f[m + 3] * j + f[m + 4] * i + f[m + 5]\n"
        "    sx = gs.i32(gs.floor(fx + 0.5))\n"
        "    sy = gs.i32(gs.floor(fy + 0.5))\n"
        "    if sx < 0 or sx >= x.shape[3] or sy < 0 or sy >= x.shape[2]:\n"
        "        return 0.0\n"
        "    return x[b, c, sy, sx]\n", "aa_affine")


@functools.cache
def _color_kernel():
    """Per image: kind 0 copy, 1 brightness, 2 color, 3 contrast, 4 sharpness, 5 posterize, 6 solarize,
    7 invert, 8 autocontrast, 9 equalize (through a LUT); kind and factor in p[o + 8b + 6], p[o + 8b + 7]."""
    return _kern(
        "def aa_color(x: gs.f32[\"n\", \"c\", \"h\", \"w\"], p: gs.f32[\"q\"], o: gs.i32, mean: gs.f32[\"n\"],\n"
        "             lo: gs.f32[\"n\", \"c\"], hi: gs.f32[\"n\", \"c\"], lut: gs.f32[\"n\", \"c\", \"bins\"]) -> gs.f32[\"n\", \"c\", \"h\", \"w\"]:\n"
        "    b, c, i, j = gs.index()\n"
        "    v = x[b, c, i, j]\n"
        "    k = gs.i32(p[o + 8 * b + 6])\n"
        "    fb = p[o + 8 * b + 7]\n"
        "    if k == 0:\n        return v\n"
        "    r = v\n"
        "    if k == 1:\n        r = v * fb\n"
        "    if k == 2:\n"
        "        g = 0.299 * x[b, 0, i, j] + 0.587 * x[b, 1, i, j] + 0.114 * x[b, 2, i, j]\n"
        "        r = g + fb * (v - g)\n"
        "    if k == 3:\n        r = mean[b] + fb * (v - mean[b])\n"
        "    if k == 4:\n"
        "        if i > 0 and j > 0 and i < x.shape[2] - 1 and j < x.shape[3] - 1:\n"
        "            s = 4.0 * v\n"
        "            for di in range(-1, 2):\n"
        "                for dj in range(-1, 2):\n"
        "                    s += x[b, c, i + di, j + dj]\n"
        "            blur = s / 13.0\n"
        "            r = blur + fb * (v - blur)\n"
        "    if k == 5:\n"
        "        q = gs.u32(gs.floor(gs.min(gs.max(v, 0.0), 1.0) * 255.0 + 0.5))\n"
        "        bits = gs.u32(fb)\n"
        "        mask = (255 << (8 - bits)) & 255\n"
        "        r = gs.f32(q & mask) / 255.0\n"
        "    if k == 6:\n        r = 1.0 - v if v >= fb else v\n"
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


def _aa_draw(n, h, w, rng, policy, per_batch=False):
    """f32 (2, n, 8) per stage and image: inverse affine map (identity if none), colour kind and factor;
    `per_batch`: one draw for the whole batch."""
    if per_batch:
        return np.repeat(_aa_draw(1, h, w, rng, policy), n, axis=1)
    choice = rng.integers(len(policy), size=n)
    apply = rng.random((n, 2))
    signs = np.where(rng.random((n, 2)) < 0.5, -1.0, 1.0)
    out = np.zeros((2, n, 8), np.float32)
    out[:, :, 0] = out[:, :, 4] = 1.0
    for stage in range(2):
        for b in range(n):
            op, prob, bin_ = policy[choice[b]][stage]
            if not apply[b, stage] < prob:
                continue
            mag = _magnitude(op, bin_, h, w)
            if op in _GEOMETRIC:
                out[stage, b, :6] = _affine_matrix(op, mag * signs[b, stage], h, w)
            elif op in _KIND:
                out[stage, b, 6] = _KIND[op]
                if op in ("Brightness", "Color", "Contrast", "Sharpness"):
                    out[stage, b, 7] = 1.0 + mag * signs[b, stage]
                elif op == "Posterize":
                    out[stage, b, 7] = mag
                elif op == "Solarize":
                    out[stage, b, 7] = mag / 255.0
    return out


def _aa_stage(x, f, o, kinds=None):
    """One AutoAugment stage from the parameters f[o : o + 8n]. `kinds` (host): the kernels not needed are
    skipped; None (parameters on the device, e.g. in a captured graph): the full fixed sequence."""
    n = x.shape[0]
    if kinds is None or kinds[1]:
        x = _affine_kernel()(x, f, o)
    if kinds is not None and not kinds[0].any():
        return x
    kind = kinds[0] if kinds is not None else None
    need = (lambda k: True) if kind is None else (lambda k: bool((kind == k).any()))  # noqa: E731
    gray = x[:, 0] * 0.299 + x[:, 1] * 0.587 + x[:, 2] * 0.114
    mean = gray.mean(axis=(1, 2)) if need(3) else np.zeros(n, np.float32)
    lo = x.min(axis=(2, 3)) if need(8) else np.zeros((n, 3), np.float32)
    hi = x.max(axis=(2, 3)) if need(8) else np.zeros((n, 3), np.float32)
    lut = _equalize_lut(x) if need(9) else np.zeros((n, 3, 256), np.float32)
    return _color_kernel()(x, f, o, mean, lo, hi, lut)


def autoaugment(x, generator: Generator, policy=None) -> Array:
    """AutoAugment (CIFAR-10 policy by default) on a batch of RGB images (N, 3, H, W) in [0, 1]: each image
    draws one sub-policy, each of its two operations is applied with its probability and a random sign."""
    x = _images(x)
    n, ch, h, w = x.shape
    if ch != 3:
        raise ValueError("autoaugment: RGB images (N, 3, H, W) expected")
    aa = _aa_draw(n, h, w, _numpy_rng(generator), policy or CIFAR10_POLICY)
    f = aa.reshape(-1)
    for stage in range(2):
        geo = bool((aa[stage, :, :6] != np.array([1, 0, 0, 0, 1, 0], np.float32)).any())
        x = _aa_stage(x, f, stage * n * 8, (aa[stage, :, 6].astype(np.int32), geo))
    return x


# ───────────────────────────── the three in a captured graph ─────────────────────────────


class Pipeline:
    """Crop and mirror, AutoAugment, MixUp / CutMix of a training batch, drawn on the host and applied on the
    device by a fixed sequence of kernels: the augmentation of a `gs.compile` training step.

        pipe = gs.augment.Pipeline(100, gs.Generator(1), gs.Generator(2), size=(32, 32), mean=MEAN, std=STD)
        p, f, y = pipe.draw(idx, labels[idx])        # host: int32 (6, n), f32 (16 n + 8,), targets (n, 100)
        x = pipe.apply(dataset, p, f)                 # device, inside the compiled step: images of dataset[idx]

    `apply` reads every random value from `p` and `f`: pass them as arguments of the compiled function (NumPy
    arrays are written straight into the graph's inputs). The draws consume `generator` as `random_crop_flip`
    then `autoaugment` would, and `mix_generator` (default: `generator`) as `mixup_cutmix`: same images.
    `mean`, `std` (broadcast against (n, C, H, W)): normalization at the end, `(x − mean) / std`.

    `per_batch=True`: one crop, one mirror and one AutoAugment sub-policy for the whole batch, and AutoAugment
    before the crop, as torchvision.transforms.v2 (AutoAugment, RandomCrop, RandomHorizontalFlip) applied to a
    batch tensor. MixUp / CutMix are per batch in both modes.
    """

    def __init__(self, num_classes: int, generator: Generator, mix_generator: Generator | None = None, *,
                 size=(32, 32), padding: int = 4, flip: bool = True, mode: str = "reflect", autoaugment: bool = True,
                 policy=None, mixup_alpha: float = 0.8, cutmix_alpha: float = 1.0, switch_prob: float = 0.5,
                 prob: float = 1.0, label_smoothing: float = 0.0, mean=None, std=None, per_batch: bool = False):
        self.num_classes, self.gen, self.mix_gen = num_classes, generator, mix_generator
        self.per_batch = per_batch
        self.h, self.w = size
        self.padding, self.flip, self.mode = padding, flip, mode
        self.autoaugment, self.policy = autoaugment, policy or CIFAR10_POLICY
        self.mix = (mixup_alpha, cutmix_alpha, switch_prob, prob, label_smoothing)
        self.mean = None if mean is None else np.asarray(mean, np.float32)
        self.std = None if std is None else np.asarray(std, np.float32)

    def draw(self, idx, labels):
        """(p int32 (6, n): source index, dy, dx, mirror, pairing, 0…n−1; f f32 (16 n + 8,): AutoAugment
        parameters then MixUp / CutMix ones; soft targets f32 (n, num_classes))."""
        idx = np.asarray(idx)
        n = len(idx)
        p = np.empty((6, n), np.int32)
        p[0] = idx
        p[5] = np.arange(n)
        if not self.per_batch:
            p[1:4] = _crop_draw(n, self.gen, self.padding, self.flip)
        if self.autoaugment:
            aa = _aa_draw(n, self.h, self.w, _numpy_rng(self.gen), self.policy, self.per_batch)
        else:
            aa = np.zeros((2, n, 8), np.float32)
            aa[:, :, 0] = aa[:, :, 4] = 1.0
        if self.per_batch:                       # torchvision order: AutoAugment, then crop and mirror
            p[1:4] = _crop_draw(n, self.gen, self.padding, self.flip, per_batch=True)
        q, p[4], target = _mix_draw(labels, self.num_classes, n, self.h, self.w,
                                    _numpy_rng(self.mix_gen or self.gen), *self.mix)
        return p, np.concatenate([aa.reshape(-1), q]), target

    def apply(self, images, p, f) -> Array:
        """The augmented batch of `images[p[0]]` (images: (N, C, H, W) f32 in [0, 1], on the device)."""
        n = p.shape[1]
        crop = _crop_flip_kernel(self.mode)
        if self.per_batch:                       # gather, AutoAugment, then crop and mirror
            x = crop(images, p, 0, 1, self.padding, 0)
        else:                                    # gather with crop and mirror, then AutoAugment
            x = crop(images, p, 0, 1, self.padding, 1)
        if self.autoaugment:
            for stage in range(2):
                x = _aa_stage(x, f, stage * n * 8)
        if self.per_batch:
            x = crop(x, p, 5, 1, self.padding, 1)
        x = _mix_kernel()(x, p, 4, f, 16 * n)
        if self.mean is not None:
            x = (x - self.mean) / self.std
        return x
