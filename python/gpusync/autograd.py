"""Reverse-mode automatic differentiation on a tape (a dynamic graph), with hand-written backward kernels.

`Tensor` wraps an array (NumPy on the host, or a `gs.Array` kept on the device) and records the operations
applied to it; `loss.backward()` walks the graph back and leaves the gradients in `.grad` (always f32, whatever
the type of the data: f32, f16 or bf16).

Built-in differentiable operations: `+`, `-`, `*` (same shapes; `+` / `-` also with a bias over the last axis;
`*` also with a Python number), `@` / `matmul` (batched, transposed, weights shared by the batch), `conv2d`,
`gelu`, `silu`, `relu`, `sum`, `mean`, `cross_entropy` (soft targets or integer labels), `reshape`.

Your own fused kernels become differentiable with `Function`: write `forward` and `backward` (with GPUsync
kernels), as with `torch.autograd.Function`::

    class Scale(gs.autograd.Function):
        @staticmethod
        def forward(ctx, x, s):
            ctx.s = s
            return times(x, s)            # a GPUsync kernel
        @staticmethod
        def backward(ctx, g):
            return times(g, ctx.s), None  # one gradient per input (None: not differentiable)

    y = Scale.apply(x, 2.0)
"""

import contextlib
import functools
import threading

import numpy as np

from . import _linalg
from ._array import Array
from ._types import BY_NUMPY, f32

__all__ = [
    "Tensor", "Function", "no_grad", "tensor",
    "add", "sub", "mul", "matmul", "conv2d", "gelu", "silu", "relu", "sum", "mean", "cross_entropy", "reshape",
]

_state = threading.local()


def _grad_enabled() -> bool:
    return getattr(_state, "enabled", True)


@contextlib.contextmanager
def no_grad():
    """Operations inside are not recorded (evaluation, optimizer updates)."""
    prev = _grad_enabled()
    _state.enabled = False
    try:
        yield
    finally:
        _state.enabled = prev


def _gs_type(a):
    dt = BY_NUMPY.get(np.dtype(a.dtype))
    if dt is None:
        raise TypeError(f"gs.autograd: unsupported type {a.dtype}")
    return dt


def _device_of(*xs):
    return next((x.device for x in xs if isinstance(x, Array)), None)


class Tensor:
    """Array with a gradient. `data`: NumPy array or `gs.Array`; `grad`: f32 `gs.Array` (or None)."""

    __slots__ = ("data", "requires_grad", "grad", "_node", "__weakref__")
    __array_ufunc__ = None  # `array @ tensor`, `array + tensor`: NumPy hands over to the Tensor operators

    def __init__(self, data, requires_grad: bool = False) -> None:
        if isinstance(data, Tensor):
            data = data.data
        if not isinstance(data, Array):
            data = np.asarray(data)
            if data.dtype == np.float64:
                data = data.astype(np.float32)
        self.data = data
        self.requires_grad = bool(requires_grad)
        self.grad = None
        self._node = None  # (Function context, input tensors) of the operation that produced it

    shape = property(lambda self: tuple(self.data.shape))
    dtype = property(lambda self: self.data.dtype)
    ndim = property(lambda self: len(self.data.shape))

    def numpy(self) -> np.ndarray:
        return np.asarray(self.data)

    def item(self) -> float:
        return float(np.asarray(self.data).reshape(-1)[0])

    def detach(self) -> "Tensor":
        return Tensor(self.data)

    def __repr__(self) -> str:
        g = ", requires_grad=True" if self.requires_grad else ""
        return f"gs.autograd.Tensor(shape={self.shape}, dtype={self.dtype}{g})"

    # Operators
    def __add__(self, o):
        return add(self, o)

    def __radd__(self, o):
        return add(o, self)

    def __sub__(self, o):
        return sub(self, o)

    def __rsub__(self, o):
        return sub(o, self)

    def __mul__(self, o):
        return mul(self, o)

    def __rmul__(self, o):
        return mul(o, self)

    def __truediv__(self, o):
        if isinstance(o, (int, float)):
            return mul(self, 1.0 / o)
        return NotImplemented

    def __neg__(self):
        return mul(self, -1.0)

    def __matmul__(self, o):
        return matmul(self, o)

    def __rmatmul__(self, o):
        return matmul(o, self)

    def sum(self):
        return sum(self)

    def mean(self):
        return mean(self)

    def reshape(self, *shape):
        return reshape(self, shape[0] if len(shape) == 1 and isinstance(shape[0], tuple) else shape)

    def backward(self, grad=None) -> None:
        """Accumulates d(self)/d(leaf) into `.grad` of every tensor with `requires_grad` reached from here.
        `grad`: gradient of self (default: ones, for a scalar loss)."""
        if grad is None:
            grad = np.ones(self.shape, np.float32)
        grad = grad.data if isinstance(grad, Tensor) else grad
        order, seen = [], set()

        def visit(t):  # topological order (iterative: deep graphs)
            stack = [(t, False)]
            while stack:
                node, done = stack.pop()
                if done:
                    order.append(node)
                    continue
                if id(node) in seen:
                    continue
                seen.add(id(node))
                stack.append((node, True))
                if node._node is not None:
                    for p in node._node[1]:
                        if isinstance(p, Tensor) and id(p) not in seen:
                            stack.append((p, False))

        visit(self)
        grads = {id(self): grad}
        for t in reversed(order):
            g = grads.pop(id(t), None)
            if g is None:
                continue
            if t._node is None:
                if t.requires_grad:
                    t.grad = g if t.grad is None else _add_grads(t.grad, g)
                continue
            ctx, inputs = t._node
            if t.requires_grad and ctx.retain:
                t.grad = g if t.grad is None else _add_grads(t.grad, g)
            outs = ctx.backward(ctx, g)
            outs = outs if isinstance(outs, tuple) else (outs,)
            for p, gp in zip(inputs, outs):
                if gp is None or not isinstance(p, Tensor) or not p.requires_grad:
                    continue
                gp = _as_f32(gp)
                if tuple(gp.shape) != p.shape:
                    raise ValueError(f"gs.autograd: {type(ctx).__name__}.backward gave a gradient of shape "
                                     f"{tuple(gp.shape)} for an input of shape {p.shape}")
                grads[id(p)] = gp if id(p) not in grads else _add_grads(grads[id(p)], gp)


def tensor(data, requires_grad: bool = False) -> Tensor:
    return Tensor(data, requires_grad)


class _Ctx:
    """Context of an operation: what `forward` keeps for `backward`."""

    def __init__(self, fn, needs):
        self.backward = fn.backward
        self.needs_input_grad = needs
        self.saved = ()
        self.retain = False

    def save_for_backward(self, *xs):
        self.saved = xs


class Function:
    """Differentiable operation: subclass with `forward(ctx, *inputs)` and `backward(ctx, grad)`.

    `forward` receives the raw data (NumPy arrays or `gs.Array`) of the `Tensor` inputs (other arguments as
    given) and returns one array; `backward` receives the f32 gradient of that output and returns one gradient
    per positional input (None for the non-differentiable ones). Call it with `MyOp.apply(...)`."""

    @staticmethod
    def forward(ctx, *args, **kwargs):
        raise NotImplementedError

    @staticmethod
    def backward(ctx, grad):
        raise NotImplementedError

    @classmethod
    def apply(cls, *args, **kwargs) -> Tensor:
        needs = tuple(isinstance(a, Tensor) and (a.requires_grad or a._node is not None) for a in args)
        raw = [a.data if isinstance(a, Tensor) else a for a in args]
        ctx = _Ctx(cls, needs)
        out = Tensor(cls.forward(ctx, *raw, **kwargs))
        if _grad_enabled() and any(needs):
            out.requires_grad = True
            out._node = (ctx, args)
        return out


# ───────────────────────────── kernels ─────────────────────────────


def _kernel():
    from ._kernel import kernel
    import gpusync as gs

    return kernel, gs


@functools.cache
def _k_add(ta, tb, to, sign):
    kernel, gs = _kernel()
    if sign > 0:
        @kernel
        def ad_add(a: ta[:], b: tb[:]) -> to[:]:
            return a + b
        return ad_add

    @kernel
    def ad_sub(a: ta[:], b: tb[:]) -> to[:]:
        return a - b
    return ad_sub


@functools.cache
def _k_add_bias(ta, tb, to, sign):
    kernel, gs = _kernel()

    @kernel
    def ad_add_bias(a: ta["r", "c"], b: tb["c"], s: gs.f32) -> to["r", "c"]:
        i, j = gs.index()
        return a[i, j] + s * b[j]
    return ad_add_bias


@functools.cache
def _k_mul(ta, tb, to):
    kernel, gs = _kernel()

    @kernel
    def ad_mul(a: ta[:], b: tb[:]) -> to[:]:
        return a * b
    return ad_mul


@functools.cache
def _k_scale(t, to):
    kernel, gs = _kernel()

    @kernel
    def ad_scale(a: t[:], s: gs.f32) -> to[:]:
        return a * s
    return ad_scale


@functools.cache
def _k_act(t, which):
    kernel, gs = _kernel()
    if which == "gelu":
        @kernel
        def ad_gelu(x: t[:]) -> t[:]:
            return 0.5 * x * (1.0 + gs.erf(x * 0.70710678))

        @kernel
        def ad_gelu_grad(x: t[:], g: gs.f32[:]) -> gs.f32[:]:
            cdf = 0.5 * (1.0 + gs.erf(x * 0.70710678))
            return g * (cdf + x * gs.exp(-0.5 * x * x) * 0.39894228)
        return ad_gelu, ad_gelu_grad
    if which == "silu":
        @kernel
        def ad_silu(x: t[:]) -> t[:]:
            return x / (1.0 + gs.exp(-x))

        @kernel
        def ad_silu_grad(x: t[:], g: gs.f32[:]) -> gs.f32[:]:
            s = 1.0 / (1.0 + gs.exp(-x))
            return g * s * (1.0 + x * (1.0 - s))
        return ad_silu, ad_silu_grad

    @kernel
    def ad_relu(x: t[:]) -> t[:]:
        return gs.max(x, 0.0)

    @kernel
    def ad_relu_grad(x: t[:], g: gs.f32[:]) -> gs.f32[:]:
        return g if x > 0.0 else 0.0
    return ad_relu, ad_relu_grad


@functools.cache
def _k_colsum(t):
    """Partial column sums: out[p, c] = Σ x[r, c] over r ≡ p (mod P), coalesced reads."""
    kernel, gs = _kernel()

    @kernel
    def ad_colsum(x: t["r", "c"], parts: gs.i32["p"]) -> gs.f32["p", "c"]:
        p, c = gs.index()
        s = 0.0
        for r in range(p, x.shape[0], parts.shape[0]):
            s += x[r, c]
        return s
    return ad_colsum


@functools.cache
def _k_fill(t):
    kernel, gs = _kernel()

    @kernel
    def ad_fill(like: t["n"], g: gs.f32["one"], s: gs.f32) -> gs.f32["n"]:
        i = gs.index()
        return g[0] * s
    return ad_fill


@functools.cache
def _k_ce(t, labels, ty):
    kernel, gs = _kernel()
    if labels:
        @kernel
        def ad_ce_labels(z: t["n", "c"], y: gs.i32["n"]) -> (gs.f32["n"], gs.f32["n"]):
            i = gs.index()
            m = -gs.inf
            for c in range(z.shape[1]):
                m = gs.max(m, z[i, c])
            s = 0.0
            for c in range(z.shape[1]):
                s += gs.exp(z[i, c] - m)
            lse = m + gs.log(s)
            return lse - z[i, y[i]], lse

        @kernel
        def ad_ce_labels_grad(z: t["n", "c"], y: gs.i32["n"], lse: gs.f32["n"], g: gs.f32["one"],
                              scale: gs.f32) -> gs.f32["n", "c"]:
            i, c = gs.index()
            hit = 1.0 if c == y[i] else 0.0
            return g[0] * scale * (gs.exp(z[i, c] - lse[i]) - hit)
        return ad_ce_labels, ad_ce_labels_grad

    @kernel
    def ad_ce_soft(z: t["n", "c"], y: ty["n", "c"]) -> (gs.f32["n"], gs.f32["n"], gs.f32["n"]):
        i = gs.index()
        m = -gs.inf
        for c in range(z.shape[1]):
            m = gs.max(m, z[i, c])
        s = 0.0
        for c in range(z.shape[1]):
            s += gs.exp(z[i, c] - m)
        lse = m + gs.log(s)
        loss = 0.0
        ys = 0.0
        for c in range(z.shape[1]):
            loss += y[i, c] * (lse - z[i, c])
            ys += y[i, c]
        return loss, lse, ys

    @kernel
    def ad_ce_soft_grad(z: t["n", "c"], y: ty["n", "c"], lse: gs.f32["n"], ys: gs.f32["n"], g: gs.f32["one"],
                        scale: gs.f32) -> gs.f32["n", "c"]:
        i, c = gs.index()
        return g[0] * scale * (ys[i] * gs.exp(z[i, c] - lse[i]) - y[i, c])
    return ad_ce_soft, ad_ce_soft_grad


@functools.cache
def _k_col2im(tx):
    """Gradient of im2col: dx[n, c, i, j] = Σ over the kernel positions that read (i, j); `x` (the input of
    the convolution) only gives its shape."""
    kernel, gs = _kernel()

    @kernel
    def ad_col2im(cols: gs.f32["n", "r", "p"], x: tx["n", "c", "h", "w"], kh: gs.i32, kw: gs.i32,
                  stride: gs.i32, pad: gs.i32, ho: gs.i32, wo: gs.i32) -> gs.f32["n", "c", "h", "w"]:
        b, c, i, j = gs.index()
        s = 0.0
        for ki in range(kh):
            ti = i + pad - ki
            if ti >= 0 and ti % stride == 0 and ti // stride < ho:
                for kj in range(kw):
                    tj = j + pad - kj
                    if tj >= 0 and tj % stride == 0 and tj // stride < wo:
                        s += cols[b, (c * kh + ki) * kw + kj, (ti // stride) * wo + tj // stride]
        return s
    return ad_col2im


# ───────────────────────────── helpers ─────────────────────────────


def _carrier(*shape):
    return _linalg._shape_carrier(*shape)


def _as_f32(g):
    if isinstance(g, Tensor):
        g = g.data
    if not isinstance(g, Array):
        g = np.asarray(g)
    if np.dtype(g.dtype) != np.float32:
        g = _k_scale(_gs_type(g), f32)(g, 1.0)
    return g


def _add_grads(a, b):
    return _k_add(f32, f32, f32, 1)(a, b)


def _flat(x, shape):
    return _linalg._as_shape(x, shape)


def _colsum(x2d):
    """Σ over the rows of an (R, C) array → f32 (C,), in two passes of partial sums."""
    r, c = x2d.shape
    t = _gs_type(x2d)
    parts = max(1, min(r, 65536 // max(c, 1)))
    p = _k_colsum(t)(x2d, _carrier(parts), device=_device_of(x2d))
    if parts > 1:
        p = _k_colsum(f32)(p, _carrier(1))
    return _flat(p, (c,))


def _sum_to(g, shape):
    """Reduces a gradient computed with batch axes to `shape` (operands shared by the batch)."""
    if tuple(g.shape) == tuple(shape):
        return g
    lead = len(g.shape) - len(shape)
    rows = int(np.prod(g.shape[:lead], dtype=np.int64))
    return _flat(_colsum(_flat(g, (rows, int(np.prod(shape, dtype=np.int64))))), shape)


def _out_type(a, b):
    ta, tb = _gs_type(a), _gs_type(b)
    return ta if ta == tb else f32


def _data(x):
    return x.data if isinstance(x, Tensor) else x


# ───────────────────────────── operations ─────────────────────────────


class _Add(Function):
    @staticmethod
    def forward(ctx, a, b, sign=1):
        ctx.sign, ctx.shapes = sign, (tuple(a.shape), tuple(b.shape))
        to = _out_type(a, b)
        if tuple(a.shape) == tuple(b.shape):
            return _k_add(_gs_type(a), _gs_type(b), to, sign)(a, b, device=_device_of(a, b))
        c = b.shape[0]
        rows = int(np.prod(a.shape[:-1], dtype=np.int64))
        y = _k_add_bias(_gs_type(a), _gs_type(b), to, 1)(_flat(a, (rows, c)), b, float(sign), device=_device_of(a, b))
        return _flat(y, a.shape)

    @staticmethod
    def backward(ctx, g):
        sa, sb = ctx.shapes
        ga = g if ctx.needs_input_grad[0] else None
        gb = None
        if ctx.needs_input_grad[1]:
            gb = g if sa == sb else _colsum(_flat(g, (int(np.prod(sa[:-1])), sb[0])))
            if ctx.sign < 0:
                gb = _k_scale(f32, f32)(gb, -1.0)
        return ga, gb


def _bias_ok(a, b):
    return len(b.shape) == 1 and len(a.shape) >= 1 and a.shape[-1] == b.shape[0]


def add(a, b) -> Tensor:
    """a + b: same shapes, or `b` a bias (C,) added along the last axis of `a`."""
    return _binary(a, b, 1)


def sub(a, b) -> Tensor:
    """a − b: same shapes, or `b` a bias (C,) subtracted along the last axis of `a`."""
    return _binary(a, b, -1)


def _binary(a, b, sign):
    if isinstance(b, (int, float)) or isinstance(a, (int, float)):
        raise TypeError("gs.autograd: adding a Python number is not supported yet (use a bias tensor)")
    a, b = _tensor(a), _tensor(b)
    if a.shape != b.shape and not _bias_ok(a, b):
        if sign > 0 and _bias_ok(b, a):
            return _Add.apply(b, a, 1)
        raise ValueError(f"gs.autograd: shapes {a.shape} and {b.shape}: equal shapes, or a bias over the last axis")
    return _Add.apply(a, b, sign)


def _tensor(x):
    return x if isinstance(x, Tensor) else Tensor(x)


class _Mul(Function):
    @staticmethod
    def forward(ctx, a, b):
        ctx.save_for_backward(a, b)
        return _k_mul(_gs_type(a), _gs_type(b), _out_type(a, b))(a, b, device=_device_of(a, b))

    @staticmethod
    def backward(ctx, g):
        a, b = ctx.saved
        ga = _k_mul(f32, _gs_type(b), f32)(g, b) if ctx.needs_input_grad[0] else None
        gb = _k_mul(f32, _gs_type(a), f32)(g, a) if ctx.needs_input_grad[1] else None
        return ga, gb


class _Scale(Function):
    @staticmethod
    def forward(ctx, a, s):
        ctx.s = float(s)
        return _k_scale(_gs_type(a), _gs_type(a))(a, ctx.s, device=_device_of(a))

    @staticmethod
    def backward(ctx, g):
        return _k_scale(f32, f32)(g, ctx.s), None


def mul(a, b) -> Tensor:
    """a * b: element by element (same shapes), or by a Python number."""
    if isinstance(b, (int, float)):
        return _Scale.apply(_tensor(a), b)
    if isinstance(a, (int, float)):
        return _Scale.apply(_tensor(b), a)
    a, b = _tensor(a), _tensor(b)
    if a.shape != b.shape:
        raise ValueError(f"gs.autograd.mul: shapes {a.shape} and {b.shape} differ")
    return _Mul.apply(a, b)


class _MatMul(Function):
    @staticmethod
    def forward(ctx, a, b, transpose_a=False, transpose_b=False, out_dtype=None):
        ctx.save_for_backward(a, b)
        ctx.ta, ctx.tb = transpose_a, transpose_b
        return _linalg.matmul(a, b, transpose_a=transpose_a, transpose_b=transpose_b, out_dtype=out_dtype)

    @staticmethod
    def backward(ctx, g):
        a, b = ctx.saved
        ta, tb = ctx.ta, ctx.tb
        mm = functools.partial(_linalg.matmul, out_dtype=f32)
        ga = gb = None
        if ctx.needs_input_grad[0]:
            ga = mm(g, b, transpose_b=not tb) if not ta else mm(b, g, transpose_a=tb, transpose_b=True)
            ga = _sum_to(ga, a.shape)
        if ctx.needs_input_grad[1]:
            gb = mm(a, g, transpose_a=not ta) if not tb else mm(g, a, transpose_a=True, transpose_b=ta)
            gb = _sum_to(gb, b.shape)
        return ga, gb


def matmul(a, b, *, transpose_a: bool = False, transpose_b: bool = False, out_dtype=None) -> Tensor:
    """Differentiable `gs.matmul` (batches, transposes, an operand shared by the batch)."""
    return _MatMul.apply(_tensor(a), _tensor(b), transpose_a, transpose_b, out_dtype)


class _Conv2d(Function):
    @staticmethod
    def forward(ctx, x, w, bias=None, stride=1, padding=0):
        n, c, h, wd, o, kh, kw, ho, wo = _linalg._conv_geometry(x.shape, w.shape, stride, padding)
        dev = _device_of(x, w, bias)
        cols = _linalg._im2col(_gs_type(x))(x, _carrier(c * kh * kw), _carrier(ho * wo), kh, kw, stride, padding,
                                            wo, device=dev)
        w2 = _flat(w, (o, c * kh * kw))
        ctx.save_for_backward(cols, w2, x)
        ctx.geo = (n, c, h, wd, o, kh, kw, ho, wo, stride, padding, tuple(w.shape))
        y = _linalg.matmul(w2, cols, device=dev)
        if bias is not None:
            y = _linalg._add_bias(BY_NUMPY[np.dtype(y.dtype)], _gs_type(bias))(y, bias, device=dev)
        return _flat(y, (n, o, ho, wo))

    @staticmethod
    def backward(ctx, g):
        cols, w2, x = ctx.saved
        n, c, h, wd, o, kh, kw, ho, wo, stride, padding, wshape = ctx.geo
        g3 = _flat(g, (n, o, ho * wo))
        gx = gw = gb = None
        if ctx.needs_input_grad[0]:
            dcols = _linalg.matmul(w2, g3, transpose_a=True, out_dtype=f32)  # (N, CK, P)
            gx = _k_col2im(_gs_type(x))(dcols, x, kh, kw, stride, padding, ho, wo)
        if ctx.needs_input_grad[1]:
            gw = _linalg.matmul(g3, cols, transpose_b=True, out_dtype=f32)  # (N, O, CK)
            gw = _flat(_sum_to(gw, (o, c * kh * kw)), wshape)
        if len(ctx.needs_input_grad) > 2 and ctx.needs_input_grad[2]:
            per_image = _colsum(_flat(_k_transpose_last(g3), (n * ho * wo, o)))
            gb = per_image
        return gx, gw, gb


@functools.cache
def _k_transpose_t():
    kernel, gs = _kernel()

    @kernel
    def ad_transpose(x: gs.f32["n", "o", "p"]) -> gs.f32["n", "p", "o"]:
        b, p, o = gs.index()
        return x[b, o, p]
    return ad_transpose


def _k_transpose_last(g3):
    return _k_transpose_t()(_as_f32(g3))


def conv2d(x, w, bias=None, *, stride: int = 1, padding: int = 0) -> Tensor:
    """Differentiable `gs.conv2d` (NCHW)."""
    args = (_tensor(x), _tensor(w)) + ((_tensor(bias),) if bias is not None else (None,))
    return _Conv2d.apply(*args, stride=stride, padding=padding)


class _Act(Function):
    @staticmethod
    def forward(ctx, x, which):
        ctx.save_for_backward(x)
        ctx.which = which
        return _k_act(_gs_type(x), which)[0](x, device=_device_of(x))

    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.saved
        return _k_act(_gs_type(x), ctx.which)[1](x, g), None


def gelu(x) -> Tensor:
    """Exact GELU: x · Φ(x) (with erf)."""
    return _Act.apply(_tensor(x), "gelu")


def silu(x) -> Tensor:
    """SiLU (swish): x · σ(x)."""
    return _Act.apply(_tensor(x), "silu")


def relu(x) -> Tensor:
    return _Act.apply(_tensor(x), "relu")


class _Sum(Function):
    @staticmethod
    def forward(ctx, x, scale):
        ctx.shape, ctx.scale = tuple(x.shape), float(scale)
        ctx.save_for_backward(x)  # gives its shape to the gradient kernel
        n = int(np.prod(x.shape, dtype=np.int64))
        s = _colsum(_flat(x, (n, 1)))
        if scale != 1.0:
            s = _k_scale(f32, f32)(s, scale)
        return _flat(s, ())

    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.saved
        n = int(np.prod(ctx.shape, dtype=np.int64))
        return _flat(_k_fill(_gs_type(x))(_flat(x, (n,)), _flat(_as_f32(g), (1,)), ctx.scale), ctx.shape), None


def sum(x) -> Tensor:
    """Sum of every element (f32 scalar)."""
    return _Sum.apply(_tensor(x), 1.0)


def mean(x) -> Tensor:
    """Mean of every element (f32 scalar)."""
    x = _tensor(x)
    return _Sum.apply(x, 1.0 / max(1, int(np.prod(x.shape, dtype=np.int64))))


class _CrossEntropy(Function):
    @staticmethod
    def forward(ctx, z, y):
        n, c = z.shape
        labels = np.dtype(y.dtype).kind in "iu"
        if labels:
            y = np.asarray(y, np.int32) if not isinstance(y, Array) else y
            loss, lse = _k_ce(_gs_type(z), True, None)[0](z, y, device=_device_of(z))
            ctx.save_for_backward(z, y, lse)
        else:
            loss, lse, ys = _k_ce(_gs_type(z), False, _gs_type(y))[0](z, y, device=_device_of(z, y))
            ctx.save_for_backward(z, y, lse, ys)
        ctx.labels, ctx.n = labels, n
        s = _colsum(_flat(loss, (n, 1)))
        return _flat(_k_scale(f32, f32)(s, 1.0 / n), ())

    @staticmethod
    def backward(ctx, g):
        g1 = _flat(_as_f32(g), (1,))
        if ctx.labels:
            z, y, lse = ctx.saved
            return _k_ce(_gs_type(z), True, None)[1](z, y, lse, g1, 1.0 / ctx.n), None
        z, y, lse, ys = ctx.saved
        return _k_ce(_gs_type(z), False, _gs_type(y))[1](z, y, lse, ys, g1, 1.0 / ctx.n), None


def cross_entropy(logits, target) -> Tensor:
    """Mean cross-entropy of `logits` (N, C) with `target`: integer labels (N,) or soft targets (N, C)
    (MixUp / CutMix), log-softmax computed stably inside (no gradient for the target)."""
    z = _tensor(logits)
    t = target.data if isinstance(target, Tensor) else target
    if len(z.shape) != 2:
        raise ValueError(f"gs.autograd.cross_entropy: logits (N, C) expected, got {z.shape}")
    return _CrossEntropy.apply(z, t)


class _Reshape(Function):
    @staticmethod
    def forward(ctx, x, shape):
        ctx.shape = tuple(x.shape)
        shape = tuple(shape)
        if -1 in shape:
            known = int(np.prod([s for s in shape if s != -1], dtype=np.int64))
            shape = tuple(int(np.prod(x.shape, dtype=np.int64)) // known if s == -1 else s for s in shape)
        return _flat(x, shape)

    @staticmethod
    def backward(ctx, g):
        return _flat(g, ctx.shape), None


def reshape(x, shape) -> Tensor:
    """Same data, another shape (no copy)."""
    return _Reshape.apply(_tensor(x), tuple(shape))
