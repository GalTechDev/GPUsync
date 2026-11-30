"""gs.nn: layers against NumPy references, gradients against finite differences, initializations,
DropPath, RoPE-2D, Newton-Schulz, state dicts and .npz files."""

import math

import numpy as np
import pytest

import gpusync as gs
from test_autograd import check_grads

nn, A = gs.nn, gs.autograd
DEVICES = [d.id for d in gs.devices()]
RNG = np.random.default_rng(8)
ERF = np.vectorize(math.erf)


def f32(*shape):
    return RNG.standard_normal(shape).astype(np.float32)


def close(t, ref, rtol=1e-4, atol=1e-5):
    np.testing.assert_allclose(np.asarray(t.data if isinstance(t, A.Tensor) else t, np.float64), ref, rtol=rtol, atol=atol)


def w(p):
    return np.asarray(p.data).astype(np.float64)


@pytest.mark.parametrize("dev", DEVICES)
def test_layers_forward(dev):
    gen = gs.Generator(3)
    with gs.device(dev):
        x = f32(2, 5, 8)
        lin = nn.Linear(8, 6, generator=gen)
        close(lin(x), x @ w(lin.weight).T + w(lin.bias))
        ln, rms = nn.LayerNorm(8), nn.RMSNorm(8)
        xd = x.astype(np.float64)
        close(ln(x), (xd - xd.mean(-1, keepdims=True)) / np.sqrt(xd.var(-1, keepdims=True) + 1e-5))
        close(rms(x), xd / np.sqrt((xd**2).mean(-1, keepdims=True) + 1e-6))
        img = f32(2, 6, 4, 4)
        gn = nn.GroupNorm(3, 6)
        g = img.astype(np.float64).reshape(2, 3, -1)
        ref = ((g - g.mean(2, keepdims=True)) / np.sqrt(g.var(2, keepdims=True) + 1e-5)).reshape(img.shape)
        close(gn(img), ref)
        ffn = nn.SwiGLU(8, 12, generator=gen)
        h1, h2 = xd @ w(ffn.w1.weight).T, xd @ w(ffn.w2.weight).T
        close(ffn(x), (h1 / (1 + np.exp(-h1)) * h2) @ w(ffn.w3.weight).T)
        conv = nn.Conv2d(6, 4, 3, padding=1, generator=gen)
        assert conv(img).shape == (2, 4, 4, 4)
        close(nn.GELU()(x), 0.5 * xd * (1 + ERF(xd / math.sqrt(2))))


@pytest.mark.parametrize("dev", DEVICES)
def test_attention_matches_numpy(dev):
    gen = gs.Generator(4)
    with gs.device(dev):
        att = nn.MultiHeadAttention(8, 2, generator=gen)
        x = f32(2, 5, 8)
        coords = np.array([[0, 0], [0, 1], [1, 0], [1, 1], [2, 0]])
        got = att(x, coords)
    xd = x.astype(np.float64)
    qkv = (xd @ w(att.qkv.weight).T).reshape(2, 5, 3, 2, 4).transpose(2, 0, 3, 1, 4)

    def rope(v):
        q = 1
        freq = 100.0 ** (-np.arange(q) / q)
        ang = np.concatenate([coords[:, :1] * freq, coords[:, 1:] * freq], 1)
        c, s = np.cos(ang), np.sin(ang)
        a, b = v[..., :2], v[..., 2:]
        return np.concatenate([a * c - b * s, a * s + b * c], -1)

    q, k, v = rope(qkv[0]), rope(qkv[1]), qkv[2]
    s = q @ np.swapaxes(k, -1, -2) / 2.0
    p = np.exp(s - s.max(-1, keepdims=True))
    p /= p.sum(-1, keepdims=True)
    ref = (p @ v).transpose(0, 2, 1, 3).reshape(2, 5, 8) @ w(att.proj.weight).T
    close(got, ref, rtol=2e-4, atol=1e-5)


@pytest.mark.parametrize("dev", DEVICES)
def test_rope_rotates(dev):
    with gs.device(dev):
        x = f32(3, 6, 8)
        coords = RNG.integers(0, 10, (6, 2))
        y = nn.rope_2d(x, coords)
    yh = np.asarray(y.data)
    # A rotation per pair of features: norms are kept; position (0, 0) is unchanged.
    np.testing.assert_allclose(np.linalg.norm(yh, axis=-1), np.linalg.norm(x, axis=-1), rtol=1e-5)
    z = nn.rope_2d(x, np.zeros((6, 2)))
    np.testing.assert_allclose(np.asarray(z.data), x, rtol=1e-6)


@pytest.mark.parametrize("dev", DEVICES)
def test_layer_gradients(dev):
    gen = gs.Generator(5)
    with gs.device(dev):
        gn = nn.GroupNorm(2, 4)
        lin = nn.Linear(4, 3, generator=gen)
    wl, bl = w(lin.weight), w(lin.bias)

    def ref(x, g_w, g_b):
        g = x.reshape(2, 2, -1)
        y = ((g - g.mean(2, keepdims=True)) / np.sqrt(g.var(2, keepdims=True) + 1e-5)).reshape(x.shape)
        y = y * g_w.reshape(1, 4, 1) + g_b.reshape(1, 4, 1)
        return np.sum(np.tanh(np.swapaxes(y, 1, 2) @ wl.T + bl))

    def build(x, g_w, g_b):
        gn.weight, gn.bias = g_w, g_b
        return A.sum(A.tanh(lin(A.transpose(gn(x), (0, 2, 1)))))

    check_grads(build, ref, [f32(2, 4, 3), 1 + 0.1 * f32(4), 0.1 * f32(4)], dev, rtol=3e-4, atol=1e-4)


@pytest.mark.parametrize("dev", DEVICES)
def test_newton_schulz(dev):
    with gs.device(dev):
        g = f32(3, 6, 10)
        x = np.asarray(nn.newton_schulz(g).data)
        tall = np.asarray(nn.newton_schulz(f32(10, 6)).data)
    sv = np.linalg.svd(x, compute_uv=False)
    assert x.shape == (3, 6, 10) and tall.shape == (10, 6)
    assert sv.min() > 0.55 and sv.max() < 1.25  # the quintic iteration brings singular values near 1
    # Same singular vectors as G: X ≈ U Vᵀ.
    u, _, vt = np.linalg.svd(g.astype(np.float64), full_matrices=False)
    assert np.mean(np.abs(np.sign(x) == np.sign(u @ vt))) > 0.9


def test_drop_path():
    gen = gs.Generator(9)
    dp = nn.DropPath(0.25, gen)
    x = A.Tensor(np.ones((4000, 3), np.float32))
    y = np.asarray(dp(x).data)
    kept = y[:, 0] > 0
    assert 0.72 < kept.mean() < 0.78
    np.testing.assert_allclose(y[kept], 1 / 0.75, rtol=1e-6)
    assert (y == y[:, :1]).all()  # one draw per sample
    assert not np.array_equal(np.asarray(dp(x).data), y)  # a new draw each step
    dp.eval()
    assert dp(x) is x


def test_initializations():
    gen = gs.Generator(11)
    t = nn.trunc_normal((200, 300), std=0.02, generator=gen)
    assert np.abs(t).max() <= 0.04 and 0.016 < t.std() < 0.019  # truncated at ±2σ
    k = nn.kaiming_uniform((64, 32, 3, 3), generator=gen)
    assert np.abs(k).max() <= 1 / math.sqrt(32 * 9) + 1e-7
    kn = nn.kaiming_normal((512, 256), generator=gen)
    assert abs(kn.std() - math.sqrt(2 / 256)) < 0.003
    for shape in [(16, 64), (64, 16), (8, 4, 3, 3)]:
        q = nn.orthogonal(shape, generator=gen).reshape(shape[0], -1).astype(np.float64)
        gram = q @ q.T if q.shape[0] <= q.shape[1] else q.T @ q
        np.testing.assert_allclose(gram, np.eye(len(gram)), atol=1e-5)
    np.testing.assert_array_equal(nn.trunc_normal((5,), generator=gs.Generator(1)),
                                  nn.trunc_normal((5,), generator=gs.Generator(1)))


@pytest.mark.parametrize("dev", DEVICES)
def test_state_dict_and_files(dev, tmp_path):
    gen = gs.Generator(12)
    with gs.device(dev):
        net = nn.Sequential(nn.Linear(4, 8, generator=gen), nn.GELU(), nn.Linear(8, 2, generator=gen))
        names = [n for n, _ in net.named_parameters()]
        assert names == ["layers.0.weight", "layers.0.bias", "layers.2.weight", "layers.2.bias"]
        x = f32(3, 4)
        y0 = np.asarray(net(x).data)
        nn.save(net, tmp_path / "w.npz")
        other = nn.Sequential(nn.Linear(4, 8), nn.GELU(), nn.Linear(8, 2))
        nn.load(tmp_path / "w.npz", other)
        np.testing.assert_array_equal(np.asarray(other(x).data), y0)
        # bf16 weights survive the file.
        half = nn.Linear(4, 2, generator=gen).to(dtype=gs.bf16)
        assert half.weight.dtype == gs.bf16.np
        nn.save(half, tmp_path / "h.npz")
        back = nn.load(tmp_path / "h.npz")
        assert back["weight"].dtype == gs.bf16.np
        np.testing.assert_array_equal(back["weight"].view(np.uint16), np.asarray(half.weight.data).view(np.uint16))
        with pytest.raises(KeyError):
            other.load_state_dict({"layers.0.weight": back["weight"]})


@pytest.mark.parametrize("dev", DEVICES)
def test_accuracy_and_evaluate(dev):
    logits = np.array([[0.1, 0.9, 0.0], [0.8, 0.1, 0.3], [0.2, 0.3, 0.5]], np.float32)
    assert nn.accuracy(logits, [1, 2, 0], topk=(1, 2)) == pytest.approx((1 / 3, 2 / 3))

    class Probe(nn.Module):
        """Logits = mean of the left half and of the right half of each image: a mirror swaps them."""

        def __init__(self):
            super().__init__()
            self.calls = 0

        def forward(self, x):
            self.calls += 1
            assert not self.training
            x = A.Tensor(x) if not isinstance(x, A.Tensor) else x
            w = x.shape[-1]
            return A.cat([A.mean(x[..., : w // 2], axis=(1, 2, 3), keepdims=False).reshape(-1, 1),
                          A.mean(x[..., w // 2:], axis=(1, 2, 3), keepdims=False).reshape(-1, 1)], axis=1)

    x = np.zeros((5, 1, 2, 4), np.float32)
    x[:3, ..., :2] = 1.0  # left brighter: class 0
    x[3:, ..., 2:] = 1.0  # right brighter: class 1
    y = np.array([0, 0, 0, 1, 1])
    m = Probe()
    with gs.device(dev):
        assert nn.evaluate(m, x, y, batch_size=2, topk=(1,)) == (1.0,)
        assert m.training and m.calls == 3
        # Mirror TTA: both halves averaged, a tie → the first class wins for every image.
        assert nn.evaluate(m, x, y, batch_size=5, topk=(1,), flip_tta=True) == pytest.approx((0.6,))
