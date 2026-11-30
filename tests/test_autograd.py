"""gs.autograd: every operation's gradient checked against central finite differences of a float64 NumPy
reference, on every device; custom Function, no_grad, accumulation, a small network trained."""

import math

import numpy as np
import pytest

import gpusync as gs

A = gs.autograd
DEVICES = [d.id for d in gs.devices()]
RNG = np.random.default_rng(3)
ERF = np.vectorize(math.erf)


def numeric_grad(f, x, eps=1e-6):
    """Central differences of the scalar function f (float64) at x."""
    x = x.astype(np.float64)
    g = np.zeros_like(x)
    for i in range(x.size):
        d = np.zeros(x.size)
        d[i] = eps
        d = d.reshape(x.shape)
        g.flat[i] = (f(x + d) - f(x - d)) / (2 * eps)
    return g


def check_grads(build, ref, inputs, dev, rtol=1e-4, atol=1e-5):
    """build(*tensors) → scalar Tensor (GPUsync); ref(*arrays) → float (NumPy, float64)."""
    with gs.device(dev):
        ts = [A.Tensor(x, requires_grad=True) for x in inputs]
        loss = build(*ts)
        assert loss.shape == ()
        np.testing.assert_allclose(loss.item(), ref(*[x.astype(np.float64) for x in inputs]), rtol=1e-5, atol=1e-6)
        loss.backward()
    for k, (t, x) in enumerate(zip(ts, inputs)):
        others = [v.astype(np.float64) for v in inputs]

        def f(v, k=k, others=others):
            args = list(others)
            args[k] = v
            return ref(*args)

        got = np.asarray(t.grad)
        assert got.dtype == np.float32 and got.shape == x.shape
        np.testing.assert_allclose(got, numeric_grad(f, x), rtol=rtol, atol=atol, err_msg=f"input {k}")


def gelu_np(z):
    return 0.5 * z * (1 + ERF(z / math.sqrt(2)))


def lse(z):
    m = z.max(axis=1, keepdims=True)
    return (m + np.log(np.exp(z - m).sum(axis=1, keepdims=True)))[:, 0]


def f32(*shape, scale=1.0):
    return (RNG.standard_normal(shape) * scale).astype(np.float32)


@pytest.mark.parametrize("dev", DEVICES)
def test_linear_gelu_cross_entropy(dev):
    y = np.array([0, 3, 1, 2, 2, 0])
    check_grads(
        lambda x, w, b: A.cross_entropy(A.gelu(x @ w + b), y),
        lambda x, w, b: np.mean(lse(gelu_np(x @ w + b)) - gelu_np(x @ w + b)[np.arange(6), y]),
        [f32(6, 5), f32(5, 4, scale=0.5), f32(4)], dev)


@pytest.mark.parametrize("dev", DEVICES)
def test_soft_targets(dev):
    t = RNG.dirichlet(np.ones(4), 5).astype(np.float32)  # MixUp-like targets
    check_grads(lambda z: A.cross_entropy(z, t),
                lambda z: np.mean((t * (lse(z)[:, None] - z)).sum(axis=1)), [f32(5, 4)], dev)


@pytest.mark.parametrize("dev", DEVICES)
def test_batched_matmul_shared_weight_and_transposes(dev):
    # (B, T, C) @ Wᵀ with W (D, C) shared by the batch: the gradient of W sums over the batch.
    check_grads(lambda x, w: A.sum(A.silu(A.matmul(x, w, transpose_b=True))),
                lambda x, w: np.sum((x @ w.T) / (1 + np.exp(-(x @ w.T)))), [f32(3, 4, 5), f32(6, 5)], dev)
    # Attention-like q kᵀ per batch, both operands batched; and aᵀ b.
    check_grads(lambda q, k: A.mean(A.matmul(q, k, transpose_b=True) * A.matmul(q, k, transpose_b=True)),
                lambda q, k: np.mean((q @ np.swapaxes(k, 1, 2)) ** 2), [f32(2, 3, 4), f32(2, 5, 4)], dev)
    check_grads(lambda a, b: A.sum(A.relu(A.matmul(a, b, transpose_a=True))),
                lambda a, b: np.sum(np.maximum(a.T @ b, 0)), [f32(4, 3), f32(4, 2)], dev)


@pytest.mark.parametrize("dev", DEVICES)
def test_conv2d(dev):
    def ref(x, w, b, stride=2, pad=1):
        n, c, h, wd = x.shape
        o, _, kh, kw = w.shape
        xp = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
        ho, wo = (h + 2 * pad - kh) // stride + 1, (wd + 2 * pad - kw) // stride + 1
        y = np.zeros((n, o, ho, wo))
        for i in range(kh):
            for j in range(kw):
                y += np.einsum("nchw,oc->nohw", xp[:, :, i:i + stride * ho:stride, j:j + stride * wo:stride], w[:, :, i, j])
        return y + b[None, :, None, None]

    check_grads(lambda x, w, b: A.mean(A.gelu(A.conv2d(x, w, b, stride=2, padding=1))),
                lambda x, w, b: np.mean(gelu_np(ref(x, w, b))), [f32(2, 3, 7, 6), f32(4, 3, 3, 3, scale=0.5), f32(4)],
                dev)


@pytest.mark.parametrize("dev", DEVICES)
def test_elementwise_and_reshape(dev):
    check_grads(lambda a, b, c: A.sum((a * b - c) * 0.5 + A.reshape(a, (6, 2)).reshape(3, 4) * 3.0),
                lambda a, b, c: np.sum((a * b - c) * 0.5 + a * 3.0), [f32(3, 4), f32(3, 4), f32(4)], dev)
    # A tensor used twice: the gradients add up.
    check_grads(lambda x: A.sum(x * x + x), lambda x: np.sum(x * x + x), [f32(10)], dev)


@pytest.mark.parametrize("dev", DEVICES)
def test_bf16_parameters_f32_gradients(dev):
    xb = gs.bf16.encode(RNG.standard_normal((8, 16)))
    wb = gs.bf16.encode(RNG.standard_normal((16, 4)) * 0.3)
    with gs.device(dev):
        w = A.Tensor(wb, requires_grad=True)
        loss = A.cross_entropy(A.matmul(A.Tensor(xb), w, out_dtype=gs.f32), np.arange(8) % 4)
        loss.backward()
    g = np.asarray(w.grad)
    assert g.dtype == np.float32
    x64, w64 = gs.bf16.decode(xb).astype(float), gs.bf16.decode(wb).astype(float)
    labels = np.arange(8) % 4

    def f(wv):
        z = x64 @ wv
        return np.mean(lse(z) - z[np.arange(8), labels])

    np.testing.assert_allclose(g, numeric_grad(f, w64), rtol=1e-3, atol=1e-5)


@gs.kernel
def cube(x: gs.f32[:]) -> gs.f32[:]:
    return x * x * x


@gs.kernel
def cube_grad(x: gs.f32[:], g: gs.f32[:]) -> gs.f32[:]:
    return 3.0 * x * x * g


class Cube(A.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return cube(x)

    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.saved
        return cube_grad(x, g)


@pytest.mark.parametrize("dev", DEVICES)
def test_custom_function(dev):
    check_grads(lambda x: A.mean(Cube.apply(x)), lambda x: np.mean(x**3), [f32(7)], dev)


def test_no_grad_and_accumulation():
    w = A.Tensor(f32(3), requires_grad=True)
    with A.no_grad():
        y = w * 2.0
    assert y._node is None and not y.requires_grad
    A.sum(w * 2.0).backward()
    A.sum(w * 3.0).backward()  # accumulates
    np.testing.assert_allclose(np.asarray(w.grad), np.full(3, 5.0))
    w.grad = None
    A.sum(w).backward()
    np.testing.assert_allclose(np.asarray(w.grad), np.ones(3))


@gs.kernel
def sgd(w: gs.f32[:], g: gs.f32[:], lr: gs.f32) -> gs.f32[:]:
    return w - lr * g


@pytest.mark.parametrize("dev", [d for d in DEVICES if d != "cpu:0"])
def test_train_tiny_mlp(dev):
    """Two layers on a separable toy problem: the loss falls, parameters stay on the device."""
    n = 256
    x = RNG.standard_normal((n, 2)).astype(np.float32)
    labels = ((x[:, 0] * x[:, 1]) > 0).astype(np.int32)  # XOR-like: needs the hidden layer
    gen = gs.Generator(0)
    params = [A.Tensor(gen.randn((2, 32)) * 0.8, True), A.Tensor(np.zeros(32, np.float32), True),
              A.Tensor(gen.randn((32, 2)) * 0.3, True), A.Tensor(np.zeros(2, np.float32), True)]
    losses = []
    with gs.device(dev):
        for step in range(150):
            w1, b1, w2, b2 = params
            loss = A.cross_entropy(A.gelu(A.Tensor(x) @ w1 + b1) @ w2 + b2, labels)
            for p in params:
                p.grad = None
            loss.backward()
            with A.no_grad():
                for p in params:
                    p.data = sgd(p.data, p.grad, 0.5)
            losses.append(loss.item())
    assert losses[-1] < 0.35 < losses[0], losses[::30]
    assert isinstance(params[0].data, gs.Array) and params[0].data.device == dev


def test_errors():
    with pytest.raises(ValueError, match="shapes"):
        A.Tensor(f32(3, 4)) + A.Tensor(f32(3))
    with pytest.raises(ValueError, match="logits"):
        A.cross_entropy(A.Tensor(f32(3)), np.zeros(3, np.int32))
