"""gs.optim: AdamW against a NumPy reference (groups, fused clipping), clip_grad_norm, EMA, schedules,
and a checkpoint that resumes a training bit for bit."""

import numpy as np
import pytest

import gpusync as gs

nn, A, O = gs.nn, gs.autograd, gs.optim
DEVICES = [d.id for d in gs.devices()]


@pytest.mark.parametrize("dev", DEVICES)
def test_adamw_matches_numpy(dev):
    gen = gs.Generator(0)
    w0, b0 = gen.randn((3, 4)), gen.randn(3)
    x, y = gen.randn((8, 4)), np.arange(8) % 3
    with gs.device(dev):
        lin = nn.Linear(4, 3)
        lin.load_state_dict({"weight": w0, "bias": b0})
        opt = O.AdamW(O.param_groups(lin, 0.1), lr=0.01, betas=(0.8, 0.99), eps=1e-6)
        ref = {"w": [w0.astype(float), np.zeros((3, 4)), np.zeros((3, 4)), 0.1],
               "b": [b0.astype(float), np.zeros(3), np.zeros(3), 0.0]}
        for step in range(1, 5):
            opt.lr = 0.01 * step  # a schedule
            loss = A.cross_entropy(lin(x), y)
            opt.zero_grad()
            loss.backward()
            grads = {"w": np.asarray(lin.weight.grad, float), "b": np.asarray(lin.bias.grad, float)}
            norm = opt.step(max_grad_norm=0.5)
            total = np.sqrt(sum((g**2).sum() for g in grads.values()))
            assert float(norm) == pytest.approx(total, rel=1e-5)
            f = min(1.0, 0.5 / (total + 1e-6))
            for k, (p, m, v, wd) in ref.items():
                g = grads[k] * f
                m[:] = 0.8 * m + 0.2 * g
                v[:] = 0.99 * v + 0.01 * g * g
                p *= 1 - 0.01 * step * wd
                p -= 0.01 * step * (m / (1 - 0.8**step)) / (np.sqrt(v / (1 - 0.99**step)) + 1e-6)
        np.testing.assert_allclose(np.asarray(lin.weight.data), ref["w"][0], rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(np.asarray(lin.bias.data), ref["b"][0], rtol=1e-5, atol=1e-6)


def test_param_groups_and_bf16_weights():
    net = nn.Sequential(nn.Linear(4, 8), nn.RMSNorm(8), nn.Linear(8, 2)).to(dtype=gs.bf16)
    groups = O.param_groups(net, 0.05)
    assert [len(g["params"]) for g in groups] == [2, 3]  # weights / biases and norm weights
    opt = O.AdamW(groups, lr=1e-2)
    loss = A.cross_entropy(A.matmul(net(np.ones((4, 4), np.float32)), np.eye(2, dtype=np.float32)), np.zeros(4, np.int32))
    loss.backward()
    before = np.asarray(net.layers[0].weight.data).astype(np.float32)
    opt.step()
    after = net.layers[0].weight.data
    assert after.dtype == gs.bf16.np and not np.array_equal(np.asarray(after).astype(np.float32), before)


def test_clip_grad_norm():
    p1, p2 = A.Tensor(np.zeros(3, np.float32), True), A.Tensor(np.zeros((2, 2), np.float32), True)
    p1.grad, p2.grad = np.array([3, 0, 0], np.float32), np.array([[0, 4], [0, 0]], np.float32)
    norm = O.clip_grad_norm([p1, p2], 1.0)
    assert float(norm) == pytest.approx(5.0)
    np.testing.assert_allclose(np.asarray(p1.grad), [0.6, 0, 0], rtol=1e-5)
    np.testing.assert_allclose(np.asarray(p2.grad), [[0, 0.8], [0, 0]], rtol=1e-5)
    p1.grad = np.array([0.1, 0, 0], np.float32)
    p2.grad = np.zeros((2, 2), np.float32)
    O.clip_grad_norm([p1, p2], 1.0)  # below the limit: unchanged
    np.testing.assert_allclose(np.asarray(p1.grad), [0.1, 0, 0], rtol=1e-6)


def test_ema():
    lin = nn.Linear(2, 2)
    lin.load_state_dict({"weight": np.zeros((2, 2), np.float32), "bias": np.zeros(2, np.float32)})
    ema = O.EMA(lin, decay=0.9, warmup=False)
    for k in range(1, 4):
        lin.load_state_dict({"weight": np.full((2, 2), k, np.float32), "bias": np.zeros(2, np.float32)})
        ema.update()
    want = ((0 * 0.9 + 0.1 * 1) * 0.9 + 0.1 * 2) * 0.9 + 0.1 * 3
    with ema.applied() as m:
        np.testing.assert_allclose(np.asarray(m.weight.data), want, rtol=1e-6)
    np.testing.assert_array_equal(np.asarray(lin.weight.data), 3)  # restored
    warm = O.EMA(lin, decay=0.999)
    assert warm.current_decay() == pytest.approx(0.1)


def test_cosine_schedule():
    lrs = [O.cosine(s, 100, 1.0, warmup=10, min_lr=0.1) for s in range(101)]
    assert lrs[0] == pytest.approx(0.1) and lrs[9] == pytest.approx(1.0)
    assert lrs[10] == pytest.approx(1.0) and lrs[100] == pytest.approx(0.1)
    assert all(a >= b for a, b in zip(lrs[10:], lrs[11:]))


class Small(nn.Module):
    def __init__(self, gen):
        super().__init__()
        self.conv = nn.Conv2d(3, 8, 3, stride=2, padding=1, generator=gen)
        self.norm = nn.GroupNorm(2, 8)
        self.drop = nn.DropPath(0.2, gen)
        self.head = nn.Linear(8, 4, generator=gen)

    def forward(self, x):
        h = A.gelu(self.norm(self.conv(x)))
        h = h + self.drop(h)
        return self.head(A.mean(h, axis=(2, 3)))


def run(dev, steps, ckpt=None, resume=None):
    gen = gs.Generator(7)
    data = gs.Generator(99)
    with gs.device(dev):
        model = Small(gen)
        opt = O.AdamW(O.param_groups(model, 0.05), lr=3e-3)
        ema = O.EMA(model, 0.9)
        start = 0
        if resume:
            start = O.load_checkpoint(resume, model=model, ema=ema, optimizer=opt, generators={"g": gen, "d": data})["step"]
        losses = []
        for step in range(start, steps):
            opt.lr = O.cosine(step, steps, 3e-3, warmup=2)
            x = data.random((16, 3, 8, 8))
            y = (np.asarray(x).mean(axis=(1, 2, 3)) * 8).astype(np.int32) % 4
            loss = A.cross_entropy(model(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step(max_grad_norm=1.0)
            ema.update()
            losses.append(loss.item())
            if ckpt and step + 1 == ckpt[0]:
                O.save_checkpoint(ckpt[1], step=step + 1, model=model, ema=ema, optimizer=opt,
                                  generators={"g": gen, "d": data}, extra={"note": "half"})
        return model, ema, losses


@pytest.mark.parametrize("dev", [d for d in DEVICES if d != "cpu:0"])
def test_checkpoint_resumes_bit_for_bit(dev, tmp_path):
    path = tmp_path / "ckpt.npz"
    full, full_ema, losses = run(dev, 12, ckpt=(6, path))
    assert losses[-1] < losses[0]
    resumed, resumed_ema, _ = run(dev, 12, resume=path)
    for (n, a), (_, b) in zip(full.named_parameters(), resumed.named_parameters()):
        np.testing.assert_array_equal(np.asarray(a.data), np.asarray(b.data), err_msg=n)
    for n in full_ema.shadow:
        np.testing.assert_array_equal(np.asarray(full_ema.shadow[n]), np.asarray(resumed_ema.shadow[n]))
    meta = O.load_checkpoint(path)
    assert meta == {"step": 6, "extra": {"note": "half"}}
