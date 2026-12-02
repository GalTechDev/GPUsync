"""gs.augment: crop and mirror, MixUp / CutMix, each AutoAugment operation against a NumPy reference,
reproducibility."""

import math

import numpy as np
import pytest

import gpusync as gs

AUG = gs.augment
GPUS = [d.id for d in gs.devices() if d.id != "cpu:0"]
DEVICES = GPUS + ["cpu:0"]
WG = [d.id for d in gs.devices() if d.backend in ("metal", "vulkan", "dx12")]


def images(n=6, h=8, w=10, seed=0):
    return gs.Generator(seed).random((n, 3, h, w))


def clone(gen):
    return gs.Generator(gen.seed, gen.offset)


@pytest.mark.parametrize("dev", DEVICES)
def test_random_crop_flip(dev):
    x = images()
    gen = gs.Generator(5)
    r = clone(gen).random_u32((6, 3))
    with gs.device(dev):
        y = np.asarray(AUG.random_crop_flip(x, gen, padding=3))
    p = np.pad(x, ((0, 0), (0, 0), (3, 3), (3, 3)), "reflect")
    for b in range(6):
        dy, dx, fl = r[b, 0] % 7, r[b, 1] % 7, r[b, 2] & 1
        ref = p[b, :, dy:dy + 8, dx:dx + 10]
        np.testing.assert_array_equal(y[b], ref[..., ::-1] if fl else ref)
    assert gen.offset == 1
    z = np.asarray(AUG.random_crop_flip(x, gs.Generator(5), padding=3, mode="constant"))
    assert (z == 0).any()


def single(op, bin_):
    return [((op, 1.0, bin_), ("Invert", 0.0, None))]


def color_ref(op, x, mag, sign):
    """NumPy reference of a colour operation on one image (3, H, W)."""
    gray = 0.299 * x[0] + 0.587 * x[1] + 0.114 * x[2]
    f = 1 + mag * sign
    if op == "Brightness":
        r = x * f
    elif op == "Color":
        r = gray + f * (x - gray)
    elif op == "Contrast":
        r = gray.mean() + f * (x - gray.mean())
    elif op == "Sharpness":
        r = x.copy()
        k = np.ones((3, 3)) / 13
        k[1, 1] = 5 / 13
        for c in range(3):
            for i in range(1, x.shape[1] - 1):
                for j in range(1, x.shape[2] - 1):
                    blur = (x[c, i - 1:i + 2, j - 1:j + 2] * k).sum()
                    r[c, i, j] = blur + f * (x[c, i, j] - blur)
    elif op == "Posterize":
        q = np.floor(x * 255 + 0.5).astype(np.uint32)
        r = (q & ((255 << (8 - int(mag))) & 255)) / 255
    elif op == "Solarize":
        r = np.where(x >= mag / 255, 1 - x, x)
    elif op == "Invert":
        r = 1 - x
    elif op == "AutoContrast":
        lo, hi = x.min(axis=(1, 2), keepdims=True), x.max(axis=(1, 2), keepdims=True)
        r = (x - lo) / (hi - lo)
    elif op == "Equalize":
        r = np.empty_like(x)
        for c in range(3):
            q = np.floor(x[c] * 255 + 0.5).astype(int)
            hist = np.bincount(q.ravel(), minlength=256)
            last = hist[np.nonzero(hist)[0][-1]]
            step = (hist.sum() - last) // 255
            if step == 0:
                r[c] = q / 255
                continue
            lut = np.minimum((np.concatenate([[0], np.cumsum(hist)[:-1]]) + step // 2) // step, 255)
            r[c] = lut[q] / 255
    return np.clip(r, 0, 1)


@pytest.mark.parametrize("dev", GPUS)
@pytest.mark.parametrize("op, bin_", [("Brightness", 7), ("Color", 5), ("Contrast", 6), ("Sharpness", 9),
                                      ("Posterize", 7), ("Solarize", 4), ("Invert", None), ("AutoContrast", None),
                                      ("Equalize", None)])
def test_colour_operations(dev, op, bin_):
    x = images(4, 12, 9, seed=1) * 0.8 + 0.1
    with gs.device(dev):
        y = np.asarray(AUG.autoaugment(x, gs.Generator(2), policy=single(op, bin_)))
    mag = AUG._magnitude(op, bin_, 12, 9) if bin_ is not None else 0.0
    for b in range(4):
        refs = [color_ref(op, x[b].astype(np.float64), mag, s) for s in (1, -1)]
        assert min(np.abs(y[b] - r).max() for r in refs) < 2e-5 + (1 / 255 if op == "Equalize" else 0), op


@pytest.mark.parametrize("dev", GPUS)
def test_geometric_operations(dev):
    x = images(4, 9, 11, seed=3)
    with gs.device(dev):
        y = np.asarray(AUG.autoaugment(x, gs.Generator(4), policy=single("TranslateX", 9)))
    t = int(AUG._magnitude("TranslateX", 9, 9, 11))
    for b in range(4):
        shifted = [np.zeros_like(x[b]) for _ in range(2)]
        shifted[0][..., t:] = x[b][..., :-t]
        shifted[1][..., :-t] = x[b][..., t:]
        assert any(np.array_equal(y[b], s) for s in shifted)
    with gs.device(dev):
        same = np.asarray(AUG.autoaugment(x, gs.Generator(4), policy=single("Rotate", 0)))
        rot = np.asarray(AUG.autoaugment(x, gs.Generator(4), policy=single("Rotate", 9)))
        shear = np.asarray(AUG.autoaugment(x, gs.Generator(4), policy=single("ShearY", 9)))
    np.testing.assert_array_equal(same, x)  # magnitude 0: identity
    assert (rot == 0).any() and not np.array_equal(rot, x)  # corners filled with 0
    np.testing.assert_array_equal(shear[:, :, 0, 0], x[:, :, 0, 0])  # shear about the origin


@pytest.mark.parametrize("dev", GPUS)
def test_full_policy_reproducible(dev):
    x = images(32, 16, 16, seed=7)
    with gs.device(dev):
        a = np.asarray(AUG.autoaugment(x, gs.Generator(11)))
        b = np.asarray(AUG.autoaugment(x, gs.Generator(11)))
        c = np.asarray(AUG.autoaugment(x, gs.Generator(12)))
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c) and a.min() >= 0 and a.max() <= 1
    assert len(AUG.CIFAR10_POLICY) == 25


@pytest.mark.parametrize("dev", DEVICES)
def test_mixup(dev):
    x = images(8, 6, 6, seed=9)
    with gs.device(dev):
        y, t = AUG.mixup_cutmix(x, np.arange(8), 10, gs.Generator(1), cutmix_alpha=0.0, label_smoothing=0.0)
    y = np.asarray(y)
    np.testing.assert_allclose(t.sum(1), 1, rtol=1e-6)
    for i in range(8):
        lam = t[i, i]
        j = int(np.argmax(np.where(np.arange(10) == i, -1, t[i]))) if lam < 1 else i
        np.testing.assert_allclose(y[i], lam * x[i] + (1 - lam) * x[j], rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("dev", DEVICES)
def test_cutmix_and_smoothing(dev):
    x = images(8, 16, 16, seed=10)
    with gs.device(dev):
        y, t = AUG.mixup_cutmix(x, np.arange(8), 10, gs.Generator(3), mixup_alpha=0.0, label_smoothing=0.1)
    y = np.asarray(y)
    np.testing.assert_allclose(t.sum(1), 1, rtol=1e-6)
    lam = (t[0, 0] - 0.01) / 0.9  # undo the smoothing
    replaced = np.mean(np.any(y[0] != x[0], axis=0))
    assert abs((1 - lam) - replaced) < 0.08  # the area of the box (pixels equal by chance aside)
    for i in range(8):
        diff = np.any(y[i] != x[i], axis=0)
        others = [k for k in range(8) if k != i]
        assert diff.sum() == 0 or any(np.array_equal(y[i][:, diff], x[k][:, diff]) for k in others)


def eager_recipe(data, idx, labels, gen, mix_gen, mean, std):
    x = gs.take(data, idx.astype(np.int32), axis=0)
    x = AUG.autoaugment(AUG.random_crop_flip(x, gen, padding=4), gen)
    x, y = AUG.mixup_cutmix(x, labels, 10, mix_gen)
    return (x - mean) / std, y


@pytest.mark.parametrize("dev", GPUS)
def test_pipeline_matches_the_three_functions(dev):
    """Same draws, same images as random_crop_flip → autoaugment → mixup_cutmix; also inside gs.compile,
    replayed with new draws passed as NumPy arrays."""
    rng = np.random.default_rng(0)
    mean = np.array([0.5, 0.4, 0.3], np.float32).reshape(1, 3, 1, 1)
    std = np.array([0.2, 0.25, 0.3], np.float32).reshape(1, 3, 1, 1)
    with gs.device(dev):
        data = gs.nn.to_device(rng.random((40, 3, 16, 16), dtype=np.float32))
        labels = rng.integers(0, 10, 40)
        g1, g2 = gs.Generator(7), gs.Generator(8)
        pipe = AUG.Pipeline(10, clone(g1), clone(g2), size=(16, 16), mean=mean, std=std)
        step = gs.compile(lambda p, f: pipe.apply(data, p, f)) if dev in WG else None
        for k in range(6):
            idx = rng.integers(0, 40, 12)
            ref, yref = eager_recipe(data, idx, labels[idx], g1, g2, mean, std)
            p, f, y = pipe.draw(idx, labels[idx])
            np.testing.assert_array_equal(y, yref)
            np.testing.assert_allclose(np.asarray(pipe.apply(data, p, f)), np.asarray(ref), rtol=1e-6, atol=1e-6)
            if step is not None:
                np.testing.assert_allclose(np.asarray(step(p, f)), np.asarray(ref), rtol=1e-6, atol=1e-6)
        assert (g1.offset, g2.offset) == (pipe.gen.offset, pipe.mix_gen.offset)


@pytest.mark.parametrize("dev", WG)
def test_compile_writes_numpy_inputs(dev):
    with gs.device(dev):
        f = gs.compile(lambda a, b: a * 2.0 + b)
        b = gs.nn.to_device(np.ones(5, np.float32))
        for k in range(3):
            a = np.arange(5, dtype=np.float64) + k          # f64 → f32, as gs.nn.to_device
            np.testing.assert_array_equal(np.asarray(f(a, b)), 2 * a + 1)
        assert len(f.graphs) == 1


@pytest.mark.parametrize("dev", GPUS)
def test_pipeline_per_batch_as_torchvision_on_a_batch_tensor(dev):
    """per_batch=True: the same sub-policy, crop and mirror for every image, AutoAugment before the crop."""
    rng = np.random.default_rng(1)
    with gs.device(dev):
        data = gs.nn.to_device(rng.random((30, 3, 16, 16), dtype=np.float32))
        pipe = AUG.Pipeline(10, gs.Generator(3), size=(16, 16), per_batch=True, prob=0.0)
        idx = rng.integers(0, 30, 8)
        p, f, y = pipe.draw(idx, rng.integers(0, 10, 30)[idx])
        assert (p[1:4] == p[1:4, :1]).all()
        aa = f[:16 * 8].reshape(2, 8, 8)
        assert (aa == aa[:, :1]).all()
        x = np.asarray(pipe.apply(data, p, f))
        # reference: the same operations on each image, in torchvision's order
        g = np.asarray(data)[idx]
        ref = g
        fd = gs.nn.to_device(f)
        for stage in range(2):
            ref = np.asarray(AUG._aa_stage(gs.nn.to_device(ref), fd, stage * 8 * 8))
        dy, dx, fl = p[1:4, 0]
        padded = np.pad(ref, ((0, 0), (0, 0), (4, 4), (4, 4)), "reflect")[:, :, dy:dy + 16, dx:dx + 16]
        np.testing.assert_allclose(x, padded[..., ::-1] if fl else padded, rtol=1e-6, atol=1e-6)
