"""Neural-network building blocks on `gs.autograd`: modules, parameters, initializations, layers, attention.

The parameters live on the device (`gs.Array`); the layers are written with the differentiable operations of
`gs.autograd`, so every gradient comes for free. A `Module` behaves like PyTorch's: its `Parameter` and
sub-module attributes are found by `named_parameters()`, `state_dict()` / `load_state_dict()` save and restore
the weights (`gs.nn.save` / `gs.nn.load` to a `.npz` file), `train()` / `eval()` switch DropPath.
"""

import json
import math

import numpy as np

from . import autograd as A
from ._array import Array
from ._random import Generator
from ._types import BY_NUMPY, DType, f32

__all__ = [
    "Parameter", "Module", "Sequential", "ModuleList", "to_device",
    "Linear", "Conv2d", "GroupNorm", "LayerNorm", "RMSNorm", "GELU", "SiLU", "ReLU", "SwiGLU", "DropPath",
    "MultiHeadAttention", "rope_2d", "newton_schulz",
    "trunc_normal", "kaiming_normal", "kaiming_uniform", "orthogonal", "save", "load", "accuracy", "evaluate",
]


# ───────────────────────────── parameters ─────────────────────────────


def to_device(a, device=None, dtype=None) -> Array:
    """A copy of `a` kept on the device (`gs.Array`), optionally converted to `dtype` (gs.f32, gs.bf16…)."""
    from . import _tensor
    from ._device import resolve

    if isinstance(a, A.Tensor):
        a = a.data
    dev = resolve(device if device is not None else (a.device if isinstance(a, Array) and not a._ready else None))
    to = dtype if isinstance(dtype, DType) else (BY_NUMPY[np.dtype(dtype)] if dtype is not None else None)
    if not isinstance(a, Array):
        a = np.asarray(a)
        if a.dtype == np.float64:
            a = a.astype(np.float32)
    src = _tensor.operand(a).dtype
    to = to or src
    if dev == "cpu:0":
        host = np.asarray(a)
        return Array(None, np.array(to.encode(host) if to.name == "bf16" and host.dtype != to.np else host.astype(
            to.np) if host.dtype != to.np else host, copy=True), "cpu:0")
    return _tensor.astype(a, to) if to != src else _tensor.elementwise("a0", [a], to, device=dev)


class Parameter(A.Tensor):
    """A trainable tensor (gradient required), kept on the device."""

    __slots__ = ()

    def __init__(self, data, device=None, dtype=None) -> None:
        super().__init__(to_device(data, device, dtype), requires_grad=True)

    def __repr__(self) -> str:
        return f"gs.nn.Parameter(shape={self.shape}, dtype={self.dtype})"


# ───────────────────────────── initializations (host, reproducible) ─────────────────────────────


def _gen(generator):
    return generator if generator is not None else Generator(0)


def trunc_normal(shape, std: float = 0.02, a: float = -2.0, b: float = 2.0, generator=None) -> np.ndarray:
    """Normal values N(0, std²) kept in [a·std, b·std] (redrawn outside, as `nn.init.trunc_normal_`)."""
    gen = _gen(generator)
    x = gen.randn(shape).astype(np.float64)
    bad = (x < a) | (x > b)
    while bad.any():
        x[bad] = gen.randn(int(bad.sum()))
        bad = (x < a) | (x > b)
    return (x * std).astype(np.float32)


def _fans(shape):
    receptive = int(np.prod(shape[2:])) if len(shape) > 2 else 1
    return shape[1] * receptive, shape[0] * receptive  # (fan_in, fan_out) of (out, in, …)


def kaiming_normal(shape, gain: float = math.sqrt(2.0), mode: str = "fan_in", generator=None) -> np.ndarray:
    """N(0, gain² / fan) (He initialization; gain √2 for ReLU-like activations)."""
    fan_in, fan_out = _fans(shape)
    std = gain / math.sqrt(fan_in if mode == "fan_in" else fan_out)
    return (_gen(generator).randn(shape) * std).astype(np.float32)


def kaiming_uniform(shape, a: float = math.sqrt(5.0), generator=None) -> np.ndarray:
    """PyTorch's default for Linear and Conv2d weights: U(−1/√fan_in, 1/√fan_in) for a = √5."""
    fan_in, _ = _fans(shape)
    bound = math.sqrt(6.0 / ((1 + a * a) * fan_in))
    return ((_gen(generator).random(shape) * 2 - 1) * bound).astype(np.float32)


def orthogonal(shape, gain: float = 1.0, generator=None) -> np.ndarray:
    """Orthogonal rows or columns (QR decomposition of a normal matrix, on the host, once)."""
    rows = shape[0]
    cols = int(np.prod(shape[1:]))
    m = _gen(generator).randn((max(rows, cols), min(rows, cols))).astype(np.float64)
    q, r = np.linalg.qr(m)
    q *= np.sign(np.diag(r))
    if rows < cols:
        q = q.T
    return (gain * q[:rows, :cols]).reshape(shape).astype(np.float32)


# ───────────────────────────── modules ─────────────────────────────


class Module:
    """Base of the layers: attributes that are `Parameter`, `Module` or lists of modules are its children."""

    def __init__(self) -> None:
        self.training = True

    def forward(self, *args, **kwargs):
        raise NotImplementedError

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    def _children(self):
        for name, v in vars(self).items():
            if isinstance(v, (Parameter, Module)):
                yield name, v
            elif isinstance(v, (list, tuple)) and v and all(isinstance(m, Module) for m in v):
                for k, m in enumerate(v):
                    yield f"{name}.{k}", m

    def named_parameters(self, prefix: str = ""):
        """(dotted name, Parameter) of the module and its sub-modules, in definition order."""
        seen = set()
        for name, v in self._children():
            full = f"{prefix}{name}"
            if isinstance(v, Parameter):
                if id(v) not in seen:
                    seen.add(id(v))
                    yield full, v
            else:
                for n, p in v.named_parameters(full + "."):
                    if id(p) not in seen:
                        seen.add(id(p))
                        yield n, p

    def parameters(self):
        return [p for _, p in self.named_parameters()]

    def modules(self):
        yield self
        for _, v in self._children():
            if isinstance(v, Module):
                yield from v.modules()

    def train(self, mode: bool = True) -> "Module":
        for m in self.modules():
            m.training = mode
        return self

    def eval(self) -> "Module":
        return self.train(False)

    def zero_grad(self) -> None:
        for p in self.parameters():
            p.grad = None

    def to(self, device=None, dtype=None) -> "Module":
        """Moves (and converts) every parameter."""
        for p in self.parameters():
            p.data = to_device(p.data, device, dtype)
        return self

    def num_parameters(self) -> int:
        return sum(int(np.prod(p.shape)) for p in self.parameters())

    def state_dict(self) -> dict:
        """{name: NumPy array} of the parameters (read from the device)."""
        return {n: np.array(p.data) for n, p in self.named_parameters()}

    def load_state_dict(self, state: dict, strict: bool = True) -> None:
        params = dict(self.named_parameters())
        missing = [n for n in params if n not in state]
        extra = [n for n in state if n not in params]
        if strict and (missing or extra):
            raise KeyError(f"load_state_dict: missing {missing}, unexpected {extra}")
        for n, p in params.items():
            if n in state:
                v = np.asarray(state[n])
                if tuple(v.shape) != p.shape:
                    raise ValueError(f"load_state_dict: '{n}' has shape {v.shape}, {p.shape} expected")
                dev = p.data.device if isinstance(p.data, Array) else None
                p.data = to_device(v, dev, BY_NUMPY[np.dtype(p.dtype)])
                p.grad = None

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.num_parameters()} parameters)"


class Sequential(Module):
    def __init__(self, *layers) -> None:
        super().__init__()
        self.layers = list(layers)

    def forward(self, x):
        for m in self.layers:
            x = m(x)
        return x


class ModuleList(Module):
    def __init__(self, modules=()) -> None:
        super().__init__()
        self.items = list(modules)

    def __iter__(self):
        return iter(self.items)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, k):
        return self.items[k]

    def append(self, m) -> None:
        self.items.append(m)


# ───────────────────────────── layers ─────────────────────────────


def _bshape(c, ndim, axis=1):
    return tuple(c if d == axis else 1 for d in range(ndim))


class Linear(Module):
    """y = x Wᵀ + b, W of shape (out, in) (PyTorch layout); any leading axes."""

    def __init__(self, in_features: int, out_features: int, bias: bool = True, *, generator=None, device=None,
                 dtype=None) -> None:
        super().__init__()
        self.weight = Parameter(kaiming_uniform((out_features, in_features), generator=generator), device, dtype)
        bound = 1 / math.sqrt(in_features)
        self.bias = Parameter(((_gen(generator).random(out_features) * 2 - 1) * bound).astype(np.float32),
                              device, dtype) if bias else None

    def forward(self, x):
        y = A.matmul(x, self.weight, transpose_b=True)
        return y + self.bias if self.bias is not None else y


class Conv2d(Module):
    """2-D convolution, NCHW, weights (out, in, k, k)."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0,
                 bias: bool = True, *, generator=None, device=None, dtype=None) -> None:
        super().__init__()
        k = kernel_size
        self.stride, self.padding = stride, padding
        self.weight = Parameter(kaiming_uniform((out_channels, in_channels, k, k), generator=generator), device, dtype)
        bound = 1 / math.sqrt(in_channels * k * k)
        self.bias = Parameter(((_gen(generator).random(out_channels) * 2 - 1) * bound).astype(np.float32),
                              device, dtype) if bias else None

    def forward(self, x):
        return A.conv2d(x, self.weight, self.bias, stride=self.stride, padding=self.padding)


class GroupNorm(Module):
    """Normalization over groups of channels (and the spatial axes), NC… layout, affine per channel."""

    def __init__(self, num_groups: int, num_channels: int, eps: float = 1e-5, affine: bool = True, *, device=None,
                 dtype=None) -> None:
        super().__init__()
        if num_channels % num_groups:
            raise ValueError("GroupNorm: num_channels must be a multiple of num_groups")
        self.groups, self.channels, self.eps = num_groups, num_channels, eps
        self.weight = Parameter(np.ones(num_channels, np.float32), device, dtype) if affine else None
        self.bias = Parameter(np.zeros(num_channels, np.float32), device, dtype) if affine else None

    def forward(self, x):
        x = A.Tensor(x) if not isinstance(x, A.Tensor) else x
        n = x.shape[0]
        g = A.reshape(x, (n, self.groups, -1))
        m = A.mean(g, axis=2, keepdims=True)
        d = g - m
        y = d * A.rsqrt(A.mean(d * d, axis=2, keepdims=True) + self.eps)
        y = A.reshape(y, x.shape)
        if self.weight is not None:
            s = _bshape(self.channels, len(x.shape))
            y = y * A.reshape(self.weight, s) + A.reshape(self.bias, s)
        return y


class LayerNorm(Module):
    """Normalization over the last axis."""

    def __init__(self, dim: int, eps: float = 1e-5, *, device=None, dtype=None) -> None:
        super().__init__()
        self.eps = eps
        self.weight = Parameter(np.ones(dim, np.float32), device, dtype)
        self.bias = Parameter(np.zeros(dim, np.float32), device, dtype)

    def forward(self, x):
        m = A.mean(x, axis=-1, keepdims=True)
        d = A.sub(x, m)
        return d * A.rsqrt(A.mean(d * d, axis=-1, keepdims=True) + self.eps) * self.weight + self.bias


class RMSNorm(Module):
    """x / √(mean(x²) + eps) · w over the last axis."""

    def __init__(self, dim: int, eps: float = 1e-6, *, device=None, dtype=None) -> None:
        super().__init__()
        self.eps = eps
        self.weight = Parameter(np.ones(dim, np.float32), device, dtype)

    def forward(self, x):
        x = A.Tensor(x) if not isinstance(x, A.Tensor) else x
        return x * A.rsqrt(A.mean(x * x, axis=-1, keepdims=True) + self.eps) * self.weight


class GELU(Module):
    def forward(self, x):
        return A.gelu(x)


class SiLU(Module):
    def forward(self, x):
        return A.silu(x)


class ReLU(Module):
    def forward(self, x):
        return A.relu(x)


class SwiGLU(Module):
    """(SiLU(x W₁ᵀ) ⊙ x W₂ᵀ) W₃ᵀ (the gated FFN of LLaMA-type models), without biases."""

    def __init__(self, dim: int, hidden: int, *, generator=None, device=None, dtype=None) -> None:
        super().__init__()
        kw = dict(bias=False, generator=generator, device=device, dtype=dtype)
        self.w1, self.w2, self.w3 = Linear(dim, hidden, **kw), Linear(dim, hidden, **kw), Linear(hidden, dim, **kw)

    def forward(self, x):
        return self.w3(A.silu(self.w1(x)) * self.w2(x))


class DropPath(Module):
    """Stochastic depth: in training, each sample of the batch keeps its residual branch with probability
    1 − p (rescaled by 1 / (1 − p)), drawn with a `gs.Generator` (Philox, reproducible); identity in eval."""

    def __init__(self, p: float = 0.0, generator=None) -> None:
        super().__init__()
        self.p = float(p)
        self.generator = generator if generator is not None else Generator(0)

    def forward(self, x):
        if not self.training or self.p == 0.0:
            return x
        n = x.shape[0]
        keep = 1.0 - self.p
        mask = _drop_mask()(np.zeros(1, np.int32), self.generator.seed & 0xFFFFFFFF, self.generator.next(), keep,
                            device=x.data.device if isinstance(getattr(x, "data", None), Array) else None,
                            dims={"n": n})
        return x * A.reshape(A.Tensor(mask), (n,) + (1,) * (len(x.shape) - 1))


_DROP = []


def _drop_mask():
    if not _DROP:
        from . import _tensor

        _DROP.append(_tensor._jit(
            "def drop_mask(unused: gs.i32[\"one\"], seed: gs.u32, j: gs.i32, keep: gs.f32) -> gs.f32[\"n\"]:\n"
            "    i = gs.index()\n"
            "    return 1.0 / keep if gs.random(seed, i, j) < keep else 0.0\n", "drop_mask", dims=("n",)))
    return _DROP[0]


# ───────────────────────────── attention ─────────────────────────────


def rope_2d(x, coords, base: float = 100.0):
    """2-D rotary position embedding of `x` (…, T, D), D a multiple of 4: the first half of the features turns
    with the row of each token, the second half with its column. `coords`: (T, 2) positions (row, column)."""
    d = x.shape[-1]
    if d % 4:
        raise ValueError("rope_2d: the feature size must be a multiple of 4")
    q = d // 4
    freq = base ** (-np.arange(q, dtype=np.float64) / q)
    c = np.asarray(coords, np.float64)
    ang = np.concatenate([c[:, :1] * freq, c[:, 1:2] * freq], axis=1)  # (T, D/2)
    cos, sin = np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)
    x = A.Tensor(x) if not isinstance(x, A.Tensor) else x
    x1, x2 = x[..., : d // 2], x[..., d // 2:]
    return A.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], axis=-1)


def newton_schulz(g, steps: int = 5, eps: float = 1e-7):
    """Approximate orthogonalization of each matrix of `g` (…, m, n) (Muon's quintic Newton-Schulz iteration:
    singular values brought near 1), differentiable."""
    a, b, c = 3.4445, -4.7750, 2.0315
    g = A.Tensor(g) if not isinstance(g, A.Tensor) else g
    tall = g.shape[-2] > g.shape[-1]
    x = A.transpose(g, tuple(range(len(g.shape) - 2)) + (len(g.shape) - 1, len(g.shape) - 2)) if tall else g
    x = x / (A.sqrt(A.sum(x * x, axis=(-2, -1), keepdims=True)) + eps)
    for _ in range(steps):
        m = A.matmul(x, x, transpose_b=True)
        x = a * x + A.matmul(b * m + c * A.matmul(m, m), x)
    if tall:
        x = A.transpose(x, tuple(range(len(x.shape) - 2)) + (len(x.shape) - 1, len(x.shape) - 2))
    return x


class MultiHeadAttention(Module):
    """Self-attention with `heads` heads on (B, T, D): softmax(q kᵀ / √d) v, optional 2-D RoPE on q and k."""

    def __init__(self, dim: int, heads: int, *, bias: bool = False, generator=None, device=None, dtype=None) -> None:
        super().__init__()
        if dim % heads:
            raise ValueError("MultiHeadAttention: dim must be a multiple of heads")
        self.heads, self.dim = heads, dim
        self.qkv = Linear(dim, 3 * dim, bias=bias, generator=generator, device=device, dtype=dtype)
        self.proj = Linear(dim, dim, bias=bias, generator=generator, device=device, dtype=dtype)

    def forward(self, x, coords=None):
        b, t, d = x.shape
        h, dh = self.heads, self.dim // self.heads
        qkv = A.transpose(A.reshape(self.qkv(x), (b, t, 3, h, dh)), (2, 0, 3, 1, 4))  # (3, B, H, T, dh)
        q, k, v = qkv[0], qkv[1], qkv[2]
        if coords is not None:
            q, k = rope_2d(q, coords), rope_2d(k, coords)
        att = A.softmax(A.matmul(q, k, transpose_b=True) * (1.0 / math.sqrt(dh)), axis=-1)
        y = A.reshape(A.transpose(A.matmul(att, v), (0, 2, 1, 3)), (b, t, d))
        return self.proj(y)


# ───────────────────────────── evaluation ─────────────────────────────


def accuracy(logits, labels, topk=(1,)) -> tuple:
    """Fraction of rows whose label is among the k best logits, for each k of `topk` (top-1, top-5…)."""
    from . import _tensor

    data = logits.data if isinstance(logits, A.Tensor) else logits
    kmax = max(topk)
    _, idx = _tensor.topk(data, kmax)
    hit = np.asarray(idx) == np.asarray(labels).reshape(-1, 1)
    return tuple(float(hit[:, :k].any(axis=1).mean()) for k in topk)


def evaluate(model: Module, images, labels, *, batch_size: int = 256, topk=(1, 5), flip_tta: bool = False) -> tuple:
    """Accuracies of `model` (eval mode, no gradient) on (images, labels) by batches; with `flip_tta`, the
    logits are averaged with those of the horizontally mirrored images. Restores the previous mode."""
    was = model.training
    model.eval()
    labels = np.asarray(labels)
    hits = np.zeros(len(topk))
    try:
        with A.no_grad():
            for s in range(0, len(labels), batch_size):
                xb = images[s:s + batch_size]
                z = model(xb).data
                if flip_tta:
                    z = (z + model(xb[..., ::-1]).data) * 0.5
                acc = accuracy(z, labels[s:s + batch_size], topk)
                hits += np.array(acc) * len(labels[s:s + batch_size])
    finally:
        model.train(was)
    return tuple(float(h / len(labels)) for h in hits)


# ───────────────────────────── saving ─────────────────────────────


def _pack(state: dict) -> dict:
    """Arrays for np.savez (16-bit floats stored as their bits, their type recorded)."""
    out, types = {}, {}
    for k, v in state.items():
        v = np.asarray(v)
        dt = BY_NUMPY.get(v.dtype)
        if dt is not None and dt.name in ("bf16", "f16"):
            types[k] = dt.name
            v = v.view(np.uint16)
        out[k] = v
    out["__types__"] = np.array(json.dumps(types))
    return out


def _unpack(z) -> dict:
    from . import _types

    types = json.loads(str(z["__types__"])) if "__types__" in z.files else {}
    out = {}
    for k in z.files:
        if k == "__types__":
            continue
        v = z[k]
        if k in types:
            v = v.view(_types.DTYPES[types[k]].np)
        out[k] = v
    return out


def save(module_or_state, path) -> None:
    """Writes the weights (a Module, or a state dict) to a `.npz` file."""
    state = module_or_state.state_dict() if isinstance(module_or_state, Module) else module_or_state
    np.savez(path, **_pack(state))


def load(path, module: Module | None = None) -> dict:
    """Reads a `.npz` file written by `save`; loads it into `module` if given. Returns the state dict."""
    with np.load(path) as z:
        state = _unpack(z)
    if module is not None:
        module.load_state_dict(state)
    return state
