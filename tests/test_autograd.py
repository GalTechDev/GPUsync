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


@gs.kernel
def square_and_cube(x: gs.f32[:]) -> (gs.f32[:], gs.f32[:]):
    return x * x, x * x * x


class SquareCube(A.Function):
    """Two outputs: backward(ctx, g_square, g_cube), called once, None for an unused output."""

    calls = 0

    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return square_and_cube(x)

    @staticmethod
    def backward(ctx, g2, g3):
        SquareCube.calls += 1
        (x,) = ctx.saved
        dx = None
        if g2 is not None:
            dx = 2.0 * x * g2
        if g3 is not None:
            d3 = cube_grad(x, g3)
            dx = d3 if dx is None else dx + d3
        return dx


@pytest.mark.parametrize("dev", DEVICES)
def test_function_with_several_outputs(dev):
    check_grads(lambda x: A.mean(SquareCube.apply(x)[0] * 2.0 + SquareCube.apply(x)[1]),
                lambda x: np.mean(2 * x**2 + x**3), [f32(7)], dev)
    x = A.Tensor(gs.nn.to_device(f32(5), dev), requires_grad=True)
    sq, cu = SquareCube.apply(x)
    SquareCube.calls = 0
    (A.sum(sq) + A.sum(cu * 3.0) + A.sum(sq)).backward()       # both outputs, one used twice
    assert SquareCube.calls == 1
    xv = np.asarray(x.data)
    np.testing.assert_allclose(np.asarray(x.grad), 4 * xv + 9 * xv**2, rtol=1e-5)
    x.grad = None
    _, cu = SquareCube.apply(x)
    A.sum(cu).backward()                                         # only the second output
    np.testing.assert_allclose(np.asarray(x.grad), 3 * xv**2, rtol=1e-5)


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
    with pytest.raises(ValueError):
        A.Tensor(f32(3, 4)) + A.Tensor(f32(3))  # not broadcastable
    with pytest.raises(ValueError, match="logits"):
        A.cross_entropy(A.Tensor(f32(3)), np.zeros(3, np.int32))


# ───────────────────────────── tensor layer (section 2) ─────────────────────────────


def sigmoid_np(z):
    return 1 / (1 + np.exp(-z))


@pytest.mark.parametrize("dev", DEVICES)
def test_broadcasting_binary(dev):
    check_grads(lambda a, b, c: A.sum((a * b - c / (b * b + 1.0)) * 0.5 + A.maximum(a, c) - 2.0 * A.minimum(b, 0.3)),
                lambda a, b, c: np.sum((a * b - c / (b * b + 1)) * 0.5 + np.maximum(a, c) - 2 * np.minimum(b, 0.3)),
                [f32(3, 4), f32(1, 4), f32(3, 1)], dev)
    # A number on the left, a scalar-shaped tensor.
    check_grads(lambda a, s: A.mean(1.0 - a / (s * s + 2.0)), lambda a, s: np.mean(1 - a / (s * s + 2)),
                [f32(2, 3, 4), f32(1, 1, 1)], dev)


@pytest.mark.parametrize("dev", DEVICES)
def test_unary_functions(dev):
    check_grads(lambda x: A.sum(A.exp(x * 0.3) + A.tanh(x) + A.sigmoid(x) + A.softplus(x) + A.square(x) * 0.1
                                + A.pow(A.abs(x) + 1.0, 1.5) + A.log1p(A.abs(x)) + A.expm1(x * 0.2)),
                lambda x: np.sum(np.exp(x * 0.3) + np.tanh(x) + sigmoid_np(x) + np.logaddexp(0, x) + 0.1 * x * x
                                 + (np.abs(x) + 1) ** 1.5 + np.log1p(np.abs(x)) + np.expm1(0.2 * x)),
                [f32(17)], dev)
    check_grads(lambda x: A.sum(A.log(A.square(x) + 1.0) * A.sqrt(A.square(x) + 1.0) + A.rsqrt(A.square(x) + 1.0)),
                lambda x: np.sum(np.log(x * x + 1) * np.sqrt(x * x + 1) + 1 / np.sqrt(x * x + 1)), [f32(9)], dev)


@pytest.mark.parametrize("dev", DEVICES)
def test_reductions_along_axes(dev):
    x0 = f32(3, 4, 5)
    check_grads(lambda x: A.sum(A.square(A.sum(x, axis=1))) + A.sum(A.mean(x, axis=(0, 2), keepdims=True) * 3.0),
                lambda x: np.sum(x.sum(axis=1) ** 2) + np.sum(x.mean(axis=(0, 2), keepdims=True) * 3), [x0], dev)
    check_grads(lambda x: A.sum(A.max(x, axis=-1)) - A.sum(A.min(x, axis=0)),
                lambda x: np.sum(x.max(axis=-1)) - np.sum(x.min(axis=0)), [x0], dev)
    # RMSNorm, GroupNorm-like statistics.
    check_grads(lambda x, w: A.sum(A.tanh(x * A.rsqrt(A.mean(A.square(x), axis=-1, keepdims=True) + 1e-5) * w)),
                lambda x, w: np.sum(np.tanh(x / np.sqrt((x * x).mean(axis=-1, keepdims=True) + 1e-5) * w)),
                [f32(4, 6), f32(6)], dev, rtol=2e-4)
    check_grads(lambda x: A.sum(A.var(x, axis=0) * A.var(x, axis=0)),
                lambda x: np.sum(x.var(axis=0) ** 2), [f32(5, 3)], dev)


@pytest.mark.parametrize("dev", DEVICES)
def test_softmax(dev):
    w = f32(4, 7)
    check_grads(lambda x: A.sum(A.softmax(x, axis=-1) * w), lambda x: np.sum(np.exp(x - x.max(-1, keepdims=True))
                / np.exp(x - x.max(-1, keepdims=True)).sum(-1, keepdims=True) * w), [f32(4, 7) * 3], dev)
    check_grads(lambda x: A.sum(A.log_softmax(x, axis=0) * w), lambda x: np.sum((x - x.max(0) - np.log(
        np.exp(x - x.max(0)).sum(0))) * w), [f32(4, 7)], dev)


@pytest.mark.parametrize("dev", DEVICES)
def test_views_and_assembly(dev):
    check_grads(lambda x: A.sum(A.square(x[1:, ::2]) * 2.0) + A.sum(x[0].reshape(1, 5) * x[:, -1:]),
                lambda x: np.sum(2 * x[1:, ::2] ** 2) + np.sum(x[0].reshape(1, 5) * x[:, -1:]), [f32(4, 5)], dev)
    check_grads(lambda x, y: A.sum(A.tanh(A.transpose(x, (1, 0, 2)) @ y)),
                lambda x, y: np.sum(np.tanh(np.transpose(x, (1, 0, 2)) @ y)), [f32(3, 2, 4), f32(4, 2)], dev)
    check_grads(lambda a, b: A.sum(A.square(A.cat([a, b * 2.0, a], axis=1))) + A.sum(A.stack([a, a * a], axis=0)),
                lambda a, b: np.sum(np.concatenate([a, 2 * b, a], axis=1) ** 2) + np.sum(np.stack([a, a * a])),
                [f32(2, 3), f32(2, 1)], dev)
    check_grads(lambda b: A.sum(A.square(A.broadcast_to(b, (3, 4)))), lambda b: np.sum(np.broadcast_to(b, (3, 4)) ** 2),
                [f32(4)], dev)
    cond = (RNG.random((3, 4)) > 0.5).astype(np.int32)
    check_grads(lambda a, b: A.sum(A.where(cond, a * 3.0, b) * A.where(cond, 1.0, a)),
                lambda a, b: np.sum(np.where(cond, 3 * a, b) * np.where(cond, 1, a)), [f32(3, 4), f32(3, 4)], dev)


@pytest.mark.parametrize("dev", DEVICES)
def test_attention_block(dev):
    """softmax(q kᵀ / √d) v with heads, on the tensor layer."""
    def ref(q, k, v):
        s = q @ np.swapaxes(k, -1, -2) / 2.0
        p = np.exp(s - s.max(-1, keepdims=True))
        p /= p.sum(-1, keepdims=True)
        return np.sum(np.tanh(p @ v))

    check_grads(lambda q, k, v: A.sum(A.tanh(A.softmax(A.matmul(q, k, transpose_b=True) / 2.0, axis=-1) @ v)),
                ref, [f32(2, 3, 4), f32(2, 5, 4), f32(2, 5, 4)], dev, rtol=2e-4)
