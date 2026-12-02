# Automatic differentiation

`gs.autograd` computes gradients by reverse mode, on a **tape**: each operation on a `gs.autograd.Tensor` is
recorded with its inputs, and `loss.backward()` walks the graph back, calling the backward kernel of each
operation. Gradients land in `.grad`, always in f32 (even for f16 or bf16 data), as `gs.Array` kept on the device.

```python
import numpy as np
import gpusync as gs

A = gs.autograd
gen = gs.Generator(0)
w = A.Tensor(gen.randn((16, 4)) * 0.3, requires_grad=True)   # parameters
b = A.Tensor(np.zeros(4, np.float32), requires_grad=True)

x = gen.randn((32, 16))
labels = np.arange(32) % 4
loss = A.cross_entropy(A.gelu(x @ w + b), labels)            # x is a plain array: no gradient for it
loss.backward()
assert w.grad.shape == (16, 4) and w.grad.dtype == np.float32
```

## Operations

| | |
|---|---|
| `a + b`, `a - b`, `a * b`, `a / b`, `-a`, `a ** p`, `A.maximum`, `A.minimum` | NumPy broadcasting (a Python number allowed); the gradient is summed back over broadcast axes |
| `A.exp`, `log`, `sqrt`, `rsqrt`, `tanh`, `sigmoid`, `abs`, `square`, `log1p`, `expm1`, `softplus` | element-wise functions |
| `a @ b`, `A.matmul(a, b, transpose_a=, transpose_b=, out_dtype=)` | `gs.matmul`: batches, transposes, weights shared by the batch (their gradient sums over it) |
| `A.conv2d(x, w, bias, stride=, padding=)` | `gs.conv2d` (NCHW) |
| `A.gelu`, `A.silu`, `A.relu` | activations (exact GELU, with erf) |
| `A.sum`, `A.mean`, `A.max`, `A.min`, `A.var` (`axis=`, `keepdims=`) | reductions (all axes by default: an f32 scalar) |
| `A.softmax(x, axis)`, `A.log_softmax(x, axis)` | stable (max subtracted) |
| `x[1:, ::2]`, `x.T`, `A.transpose`, `A.broadcast_to`, `A.cat`, `A.stack`, `A.where(cond, a, b)` | views and assembly of [the tensor layer](tensors.md) |
| `A.cross_entropy(logits, target)` | mean over the rows of (N, C) logits; integer labels (N,) or soft targets (N, C) (MixUp, CutMix); stable log-softmax inside |
| `A.reshape(x, shape)`, `x.reshape(...)` | another shape, no copy |

`with A.no_grad():` records nothing (evaluation, parameter updates). Gradients accumulate over several
`backward()` calls: reset them with `p.grad = None`.

The gradients of several slices of one tensor (`z[:, :P]` and `z[:, P:]`, the halves of a weight…) are kept
pending and assembled once: a single concatenation when the slices tile the tensor along one axis, instead of a
zero-filled tensor per slice and their sums.

## Your own kernels: `A.Function`

The fastest models are written as a few large fused kernels, forward and backward. `A.Function` makes such a
kernel a differentiable operation: `forward` receives the data (NumPy arrays or `gs.Array`) and returns the
result, `backward` receives the f32 gradient of the result and returns one gradient per input (`None` for an
input without gradient).

```python
@gs.kernel
def swish_beta(x: gs.f32[:], beta: gs.f32) -> gs.f32[:]:
    return x / (1.0 + gs.exp(-beta * x))

@gs.kernel
def swish_beta_grad(x: gs.f32[:], g: gs.f32[:], beta: gs.f32) -> gs.f32[:]:
    s = 1.0 / (1.0 + gs.exp(-beta * x))
    return g * (s + beta * x * s * (1.0 - s))

class SwishBeta(A.Function):
    @staticmethod
    def forward(ctx, x, beta):
        ctx.save_for_backward(x)
        ctx.beta = beta
        return swish_beta(x, beta)

    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.saved
        return swish_beta_grad(x, g, ctx.beta), None      # no gradient for beta (a number)

h = A.Tensor(np.linspace(-3, 3, 7, dtype=np.float32), requires_grad=True)
A.sum(SwishBeta.apply(h, 1.5)).backward()
assert np.all(np.isfinite(np.asarray(h.grad)))
```

`forward` may return a tuple of arrays (a kernel with several outputs): `apply` then returns a tuple of
tensors, and `backward(ctx, g_0, g_1, …)` is called once with the gradient of each output, `None` for an output
that received none. Two normalizations of the same input, for example, share one backward pass:

```python
@gs.kernel
def two_scales(x: gs.f32[:], a: gs.f32, b: gs.f32) -> (gs.f32[:], gs.f32[:]):
    return x * a, x * b

class TwoScales(A.Function):
    @staticmethod
    def forward(ctx, x, a, b):
        ctx.ab = (a, b)
        return two_scales(x, a, b)

    @staticmethod
    def backward(ctx, ga, gb):                    # one call for both outputs
        a, b = ctx.ab
        dx = None
        for g, s in ((ga, a), (gb, b)):
            if g is not None:
                dx = g * s if dx is None else dx + g * s
        return dx, None, None

h = A.Tensor(np.ones(4, np.float32), requires_grad=True)
u, v = TwoScales.apply(h, 2.0, 3.0)
A.sum(u + v).backward()
assert np.allclose(np.asarray(h.grad), 5.0)
```

## A training step

Parameters are tensors whose `data` is replaced by the update, computed by a kernel without recording:

```python
@gs.kernel
def sgd(p: gs.f32[:], g: gs.f32[:], lr: gs.f32) -> gs.f32[:]:
    return p - lr * g

for step in range(3):
    loss = A.cross_entropy(A.gelu(x @ w + b), labels)
    w.grad = b.grad = None
    loss.backward()
    with A.no_grad():
        for p in (w, b):
            p.data = sgd(p.data, p.grad, 0.1)
```

Not available yet: fused optimizers (AdamW, with parameter groups), gradient clipping by the global norm, EMA of
the weights.
