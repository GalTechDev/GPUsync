"""Reverse-mode automatic differentiation on a tape (a dynamic graph), with hand-written backward kernels.

`Tensor` wraps an array (NumPy on the host, or a `gs.Array` kept on the device) and records the operations
applied to it; `loss.backward()` walks the graph back and leaves the gradients in `.grad` (always f32, whatever
the type of the data: f32, f16 or bf16).

Built-in differentiable operations: arithmetic with broadcasting (`+ - * / **`, maximum, minimum), element-wise
functions (exp, log, sqrt, rsqrt, tanh, sigmoid, abs, softplus…), `@` / `matmul` (batched, transposed, weights
shared by the batch), `conv2d`, `gelu`, `silu`, `relu`, reductions along axes (`sum`, `mean`, `max`, `min`,
`var`), `softmax`, `log_softmax`, `cross_entropy` (soft targets or integer labels), views (`x[...]`, `transpose`,
`reshape`, `broadcast_to`), `cat`, `stack`, `where`.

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

import builtins
import contextlib
import functools
import threading

import numpy as np

from . import _linalg
from ._array import Array
from ._types import BY_NUMPY, f32

__all__ = [
    "Tensor", "Function", "no_grad", "tensor",
    "add", "sub", "mul", "div", "maximum", "minimum", "pow", "exp", "log", "sqrt", "rsqrt", "tanh", "sigmoid",
    "square", "log1p", "expm1", "softplus", "abs", "matmul", "conv2d", "gelu", "silu", "relu", "sum", "mean", "max", "min",
    "var", "softmax", "log_softmax", "cross_entropy", "reshape", "transpose", "broadcast_to", "cat", "stack", "where",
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
        return div(self, o)

    def __rtruediv__(self, o):
        return div(o, self)

    def __pow__(self, p):
        return pow(self, p)

    def __neg__(self):
        return mul(self, -1.0)

    def __getitem__(self, key):
        return _GetItem.apply(self, key)

    @property
    def T(self):
        return transpose(self)

    def transpose(self, *axes):
        return transpose(self, axes[0] if len(axes) == 1 and isinstance(axes[0], (tuple, list)) else (axes or None))

    permute = transpose

    def exp(self):
        return exp(self)

    def log(self):
        return log(self)

    def sqrt(self):
        return sqrt(self)

    def tanh(self):
        return tanh(self)

    def sigmoid(self):
        return sigmoid(self)

    def abs(self):
        return abs_(self)

    def max(self, axis=None, keepdims=False):
        return max(self, axis, keepdims)

    def min(self, axis=None, keepdims=False):
        return min(self, axis, keepdims)

    def var(self, axis=None, keepdims=False):
        return var(self, axis, keepdims)

    def softmax(self, axis=-1):
        return softmax(self, axis)

    def log_softmax(self, axis=-1):
        return log_softmax(self, axis)

    def __matmul__(self, o):
        return matmul(self, o)

    def __rmatmul__(self, o):
        return matmul(o, self)

    def sum(self, axis=None, keepdims=False):
        return sum(self, axis, keepdims)

    def mean(self, axis=None, keepdims=False):
        return mean(self, axis, keepdims)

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
            if isinstance(g, _SliceGrads):
                g = g.materialize()
            if t._node is None:
                if t.requires_grad:
                    t.grad = g if t.grad is None else _add_grads(t.grad, g)
                continue
            ctx, inputs = t._node
            if t.requires_grad and ctx.retain:
                t.grad = g if t.grad is None else _add_grads(t.grad, g)
            # several outputs: backward(ctx, g_0, g_1, …), None for an output that received no gradient
            outs = ctx.backward(ctx, *g.grads) if isinstance(g, _OutGrads) else ctx.backward(ctx, g)
            outs = outs if isinstance(outs, tuple) else (outs,)
            for p, gp in zip(inputs, outs):
                if gp is None or not isinstance(p, Tensor) or not p.requires_grad:
                    continue
                if isinstance(gp, _OutGrads):
                    grads[id(p)] = gp if id(p) not in grads else grads[id(p)].merge(gp)
                    continue
                if isinstance(gp, _SliceGrads):
                    gp.pieces = [(k, _as_f32(v)) for k, v in gp.pieces]
                else:
                    gp = _as_f32(gp)
                if tuple(gp.shape) != p.shape:
                    raise ValueError(f"gs.autograd: {type(ctx).__name__}.backward gave a gradient of shape "
                                     f"{tuple(gp.shape)} for an input of shape {p.shape}")
                grads[id(p)] = gp if id(p) not in grads else _accumulate(grads[id(p)], gp)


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
    per positional input (None for the non-differentiable ones). Call it with `MyOp.apply(...)`.

    `forward` may return a tuple of arrays: `apply` then returns a tuple of tensors, and `backward(ctx, g_0, g_1,
    …)` receives one gradient per output (None for an output that received none), once."""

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
        res = cls.forward(ctx, *raw, **kwargs)
        if isinstance(res, tuple):
            outs = tuple(Tensor(r) for r in res)
            if _grad_enabled() and any(needs):
                # a hidden node runs backward once with the gradients of all the outputs (each output passes
                # its own to it, at its position)
                hub = Tensor(res[0], requires_grad=True)
                hub._node = (ctx, args)
                for k, o in enumerate(outs):
                    o.requires_grad = True
                    o._node = (_PickCtx(k, len(outs)), (hub,))
            return outs
        out = Tensor(res)
        if _grad_enabled() and any(needs):
            out.requires_grad = True
            out._node = (ctx, args)
        return out


class _OutGrads:
    """Gradients of the outputs of a Function with several outputs, by position (None: none received)."""

    __slots__ = ("grads",)

    def __init__(self, n, k=None, g=None):
        self.grads = [None] * n
        if k is not None:
            self.grads[k] = g

    def merge(self, other):
        for i, g in enumerate(other.grads):
            if g is not None:
                self.grads[i] = g if self.grads[i] is None else _accumulate(self.grads[i], g)
        return self


class _PickCtx:
    """Output k of a Function with several outputs: hands its gradient to the shared node."""

    retain = False

    def __init__(self, k, n):
        self.k, self.n = k, n

    @staticmethod
    def backward(ctx, g):
        return _OutGrads(ctx.n, ctx.k, g)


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

    @kernel(dims=("p",))
    def ad_colsum(x: t["r", "c"], parts: gs.i32) -> gs.f32["p", "c"]:
        p, c = gs.index()
        s = 0.0
        for r in range(p, x.shape[0], parts):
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


def _as_f32(g):
    if isinstance(g, Tensor):
        g = g.data
    if not isinstance(g, Array):
        g = np.asarray(g)
    if np.dtype(g.dtype) != np.float32:
        g = _k_scale(_gs_type(g), f32)(g, 1.0)
    return g


class _SliceGrads:
    """Gradient of a tensor made of slices (`x[key]` backward), kept pending: several slices of the same tensor
    are assembled at once when it is needed (a single concatenation when they tile it along one axis), instead of
    a zero-filled tensor per slice and their sums."""

    def __init__(self, shape, key, g):
        self.shape = tuple(shape)
        self.pieces = [(key, g)]

    def materialize(self):
        T = _tensor_ops()
        cat = self._tiling()
        if cat is not None:
            axis, ordered = cat
            return T.cat([T.contiguous(g) if isinstance(g, Array) else g for g in ordered], axis)
        dev = _device_of(self.pieces[0][1])
        (k0, g0), rest = self.pieces[0], self.pieces[1:]
        out = T.slice_into_zeros(self.shape, k0, g0, dev)
        for k, g in rest:                     # overlapping or scattered slices: add each in place
            cur = out[k]
            out[k] = T.elementwise("a0 + a1", [cur, g], f32)
        return out

    def _tiling(self):
        """(axis, gradients in order) if the slices are basic, step 1, and tile the tensor along one axis."""
        nd = len(self.shape)
        spans = []
        for key, g in self.pieces:
            keyt = key if isinstance(key, tuple) else (key,)
            if any(k is Ellipsis or k is None or not isinstance(k, slice) for k in keyt) or len(keyt) > nd:
                return None
            keyt = keyt + (slice(None),) * (nd - len(keyt))
            ranges = [k.indices(n) for k, n in zip(keyt, self.shape)]
            if any(r[2] != 1 for r in ranges):
                return None
            spans.append((ranges, g))
        partial = [d for d in range(nd) if any(r[d][:2] != (0, self.shape[d]) for r, _ in spans)]
        if len(partial) != 1:
            return None
        axis = partial[0]
        spans.sort(key=lambda t: t[0][axis][0])
        pos = 0
        for r, _ in spans:
            if r[axis][0] != pos:
                return None
            pos = r[axis][1]
        return (axis, [g for _, g in spans]) if pos == self.shape[axis] else None


def _accumulate(a, b):
    """Sum of two gradients (pending slice gradients are merged without computing)."""
    if isinstance(a, _SliceGrads) and isinstance(b, _SliceGrads):
        a.pieces.extend(b.pieces)
        return a
    if isinstance(a, _SliceGrads):
        a = a.materialize()
    if isinstance(b, _SliceGrads):
        b = b.materialize()
    return _add_grads(a, b)


def _add_grads(a, b):
    T = _tensor_ops()
    if T._FUSION.active or T._FUSION.tracing:   # gs.compile(fuse=True): the sum joins neighbouring kernels
        return T.elementwise("a0 + a1", [a, b], f32)
    return _k_add(f32, f32, f32, 1)(a, b)


def _flat(x, shape):
    return _linalg._as_shape(x, shape)


def _colsum(x2d):
    """Σ over the rows of an (R, C) array → f32 (C,), in two passes of partial sums."""
    r, c = x2d.shape
    t = _gs_type(x2d)
    parts = builtins.max(1, builtins.min(r, 65536 // builtins.max(c, 1)))
    p = _k_colsum(t)(x2d, parts, device=_device_of(x2d), dims={"p": parts})
    if parts > 1:
        p = _k_colsum(f32)(p, 1, dims={"p": 1})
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


def _tensor_ops():
    from . import _tensor

    return _tensor


def _result_dtype(*xs):
    """Type of an element-wise result (NumPy's rules, float64 only from a float64 operand)."""
    T = _tensor_ops()
    arrays = [x for x in xs if not isinstance(x, (int, float))]
    out = T._result_type(arrays) if arrays else f32
    if any(isinstance(x, float) for x in xs) and out.name not in ("f32", "f64", "f16", "bf16"):
        out = f32
    return out


def _reduce_to(g, shape):
    """Sum of a broadcast gradient back to `shape` (the leading axes and the length-1 axes)."""
    shape = tuple(shape)
    if tuple(g.shape) == shape:
        return g
    T = _tensor_ops()
    lead = len(g.shape) - len(shape)
    axes = tuple(range(lead)) + tuple(lead + d for d, n in enumerate(shape) if n == 1 and g.shape[lead + d] != 1)
    r = T.reduce(g, "sum", axes, keepdims=True) if axes else g
    return T.reshape(r, shape)


def _zeros_like_f32(shape, device):
    T = _tensor_ops()
    z = T.broadcast_to(Array(None, np.zeros(1, np.float32), "cpu:0"), tuple(shape)) if shape else np.zeros((), np.float32)
    return T.elementwise("a0", [z], f32, device=device)


_BIN = {"add": "a0 + a1", "sub": "a0 - a1", "mul": "a0 * a1", "div": "a0 / a1",
        "maximum": "gs.max(a0, a1)", "minimum": "gs.min(a0, a1)"}


class _Binary(Function):
    """a (op) b with broadcasting; either side may be a Python number."""

    @staticmethod
    def forward(ctx, a, b, op):
        T = _tensor_ops()
        ctx.op = op
        ctx.save_for_backward(a, b)
        ctx.shapes = tuple(np.shape(x) if isinstance(x, (int, float)) else tuple(x.shape) for x in (a, b))
        return T.elementwise(_BIN[op], [a, b], _result_dtype(a, b), device=_device_of(a, b))

    @staticmethod
    def backward(ctx, g):
        T = _tensor_ops()
        a, b = ctx.saved
        op = ctx.op
        sa, sb = ctx.shapes
        exprs = {
            "add": ("a2", "a2"), "sub": ("a2", "-a2"), "mul": ("a2 * a1", "a2 * a0"),
            "div": ("a2 / a1", "-a2 * a0 / (a1 * a1)"),
            "maximum": ("a2 if a0 >= a1 else 0.0", "a2 if a1 > a0 else 0.0"),
            "minimum": ("a2 if a0 <= a1 else 0.0", "a2 if a1 < a0 else 0.0"),
        }[op]
        out = []
        for k, (shape, expr) in enumerate(zip((sa, sb), exprs)):
            if not ctx.needs_input_grad[k]:
                out.append(None)
                continue
            if expr == "a2":
                gk = g
            else:
                gk = T.elementwise(expr, [a, b, g], f32)
            out.append(_reduce_to(gk, shape))
        return out[0], out[1], None


def _binary(a, b, op):
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        raise TypeError("gs.autograd: at least one operand must be a tensor")
    a = a if isinstance(a, (int, float)) else _tensor(a)
    b = b if isinstance(b, (int, float)) else _tensor(b)
    return _Binary.apply(a, b, op)


def add(a, b) -> Tensor:
    """a + b (broadcasting; a Python number allowed)."""
    return _binary(a, b, "add")


def sub(a, b) -> Tensor:
    """a − b (broadcasting)."""
    return _binary(a, b, "sub")


def mul(a, b) -> Tensor:
    """a × b (broadcasting)."""
    return _binary(a, b, "mul")


def div(a, b) -> Tensor:
    """a / b (broadcasting)."""
    return _binary(a, b, "div")


def maximum(a, b) -> Tensor:
    """Element-wise maximum (the gradient goes to `a` on ties)."""
    return _binary(a, b, "maximum")


def minimum(a, b) -> Tensor:
    return _binary(a, b, "minimum")


def _tensor(x):
    return x if isinstance(x, Tensor) else Tensor(x)


# y = f(x): forward expression of a0 = x; backward of a0 = x, a1 = y, a2 = g.
_UN = {
    "exp": ("gs.exp(a0)", "a2 * a1"),
    "log": ("gs.log(a0)", "a2 / a0"),
    "sqrt": ("gs.sqrt(a0)", "a2 * 0.5 / a1"),
    "rsqrt": ("gs.rsqrt(a0)", "-0.5 * a2 * a1 * a1 * a1"),
    "tanh": ("gs.tanh(a0)", "a2 * (1.0 - a1 * a1)"),
    "sigmoid": ("1.0 / (1.0 + gs.exp(-a0))", "a2 * a1 * (1.0 - a1)"),
    "abs": ("abs(a0)", "a2 if a0 > 0.0 else (-a2 if a0 < 0.0 else 0.0)"),
    "square": ("a0 * a0", "2.0 * a2 * a0"),
    "log1p": ("gs.log1p(a0)", "a2 / (1.0 + a0)"),
    "expm1": ("gs.expm1(a0)", "a2 * (a1 + 1.0)"),
    "softplus": ("gs.log1p(gs.exp(-abs(a0))) + gs.max(a0, 0.0)", "a2 / (1.0 + gs.exp(-a0))"),
}


class _Unary(Function):
    @staticmethod
    def forward(ctx, x, name, p=None):
        T = _tensor_ops()
        ctx.name, ctx.p = name, p
        out = _gs_type(x) if _gs_type(x).name in ("f32", "f64", "f16", "bf16") else f32
        if name == "pow":
            y = T.elementwise("a0 ** a1", [x, float(p)], out, device=_device_of(x))
        else:
            y = T.elementwise(_UN[name][0], [x], out, device=_device_of(x), float_inputs=True)
        ctx.save_for_backward(x, y)
        return y

    @staticmethod
    def backward(ctx, g):
        T = _tensor_ops()
        x, y = ctx.saved
        if ctx.name == "pow":
            return T.elementwise("a2 * a1 * a0 ** (a1 - 1.0)", [x, float(ctx.p), g], f32), None, None
        return T.elementwise(_UN[ctx.name][1], [x, y, g], f32, float_inputs=True), None, None


def _unary(name):
    def f(x) -> Tensor:
        return _Unary.apply(_tensor(x), name)

    f.__name__ = name
    f.__doc__ = f"Element-wise {name}, differentiable."
    return f


exp, log, sqrt, rsqrt, tanh, sigmoid, abs_, square, log1p, expm1, softplus = (
    _unary(n) for n in ("exp", "log", "sqrt", "rsqrt", "tanh", "sigmoid", "abs", "square", "log1p", "expm1",
                        "softplus"))


def pow(x, p: float) -> Tensor:
    """x ** p (p a number)."""
    return _Unary.apply(_tensor(x), "pow", float(p))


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
        cols = _linalg._im2col(_gs_type(x))(x, kh, kw, stride, padding, wo, device=dev,
                                            dims={"r": c * kh * kw, "p": ho * wo})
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


class _Reduce(Function):
    @staticmethod
    def forward(ctx, x, op, axis, keepdims):
        T = _tensor_ops()
        ctx.op, ctx.shape = op, tuple(x.shape)
        ctx.axes = T._axes(axis, len(x.shape))
        y = T.reduce(x, op, axis, keepdims)
        if op == "max" or op == "min":
            ctx.save_for_backward(x, T.reshape(y, tuple(1 if d in ctx.axes else n for d, n in enumerate(x.shape))))
        if np.dtype(y.dtype) != np.float32 and op in ("sum", "mean"):
            y = T.astype(y, f32)
        return y

    @staticmethod
    def backward(ctx, g):
        T = _tensor_ops()
        kshape = tuple(1 if d in ctx.axes else n for d, n in enumerate(ctx.shape))
        gk = T.reshape(_as_f32(g), kshape)
        if ctx.op in ("sum", "mean"):
            n = int(np.prod([ctx.shape[d] for d in ctx.axes], dtype=np.int64))
            scale = 1.0 if ctx.op == "sum" else 1.0 / builtins.max(n, 1)
            r = T.elementwise("a0 * a1", [T.broadcast_to(gk, ctx.shape), scale], f32)
        else:  # max / min: to the positions of the extreme (every one on ties)
            x, m = ctx.saved
            r = T.elementwise("a2 if a0 == a1 else 0.0", [x, m, gk], f32)
        return r, None, None, None


def sum(x, axis=None, keepdims: bool = False) -> Tensor:
    """Sum along `axis` (None: of every element, an f32 scalar)."""
    return _Reduce.apply(_tensor(x), "sum", axis, keepdims)


def mean(x, axis=None, keepdims: bool = False) -> Tensor:
    """Mean along `axis` (None: of every element)."""
    return _Reduce.apply(_tensor(x), "mean", axis, keepdims)


def max(x, axis=None, keepdims: bool = False) -> Tensor:
    """Maximum along `axis` (the gradient goes to every position of the maximum)."""
    return _Reduce.apply(_tensor(x), "max", axis, keepdims)


def min(x, axis=None, keepdims: bool = False) -> Tensor:
    return _Reduce.apply(_tensor(x), "min", axis, keepdims)


def var(x, axis=None, keepdims: bool = False) -> Tensor:
    """Variance (biased, as `np.var`)."""
    m = mean(x, axis, keepdims=True)
    d = sub(x, m)
    return mean(mul(d, d), axis, keepdims)


class _Softmax(Function):
    """Fused kernels (one group of threads per row) for the forward and backward passes."""

    @staticmethod
    def forward(ctx, x, axis, log):
        T = _tensor_ops()
        x = x if isinstance(x, Array) else Array(None, np.asarray(x), "cpu:0")
        nd = len(x.shape)
        ctx.axis, ctx.log = axis % nd, log
        y = T.softmax(x, ctx.axis, log)
        ctx.save_for_backward(y)
        return y

    @staticmethod
    def backward(ctx, g):
        T = _tensor_ops()
        (y,) = ctx.saved
        y = y if isinstance(y, Array) else _as_f32(y)  # f32 or bf16: softmax_grad reads both
        nd = len(y.shape)
        if ctx.axis != nd - 1:
            perm = [d for d in range(nd) if d != ctx.axis] + [ctx.axis]
            inv = list(np.argsort(perm))
            r = T.softmax_grad(T.transpose(y, perm), T.transpose(_as_f32(g), perm), ctx.log)
            return T.transpose(r, inv), None, None
        return T.softmax_grad(y, _as_f32(g), ctx.log), None, None


def softmax(x, axis: int = -1) -> Tensor:
    """Softmax along `axis` (stable: max subtracted)."""
    return _Softmax.apply(_tensor(x), axis, False)


def log_softmax(x, axis: int = -1) -> Tensor:
    """log(softmax) along `axis`, computed stably."""
    return _Softmax.apply(_tensor(x), axis, True)


class _GetItem(Function):
    @staticmethod
    def forward(ctx, x, key):
        T = _tensor_ops()
        ctx.key, ctx.shape = key, tuple(x.shape)
        x = x if isinstance(x, Array) else Array(None, np.asarray(x), "cpu:0")
        r = x[key]
        return r if isinstance(r, Array) else Array(None, np.asarray(r), x.device)

    @staticmethod
    def backward(ctx, g):
        dev = _device_of(g)
        if dev != "cpu:0" and isinstance(g, Array) and not _has_advanced(ctx.key):
            return _SliceGrads(ctx.shape, ctx.key, g), None     # assembled when needed (one pass)
        z = _zeros_like_f32(ctx.shape, dev)
        z[ctx.key] = g
        return z, None


def _has_advanced(key) -> bool:
    keyt = key if isinstance(key, tuple) else (key,)
    return any(isinstance(k, (list, np.ndarray, Array, bool)) for k in keyt)


class _Transpose(Function):
    @staticmethod
    def forward(ctx, x, axes):
        T = _tensor_ops()
        nd = len(x.shape)
        axes = tuple(range(nd))[::-1] if axes is None else tuple(a % nd for a in axes)
        ctx.inv = tuple(np.argsort(axes))
        return T.transpose(x if isinstance(x, Array) else Array(None, np.asarray(x), "cpu:0"), axes)

    @staticmethod
    def backward(ctx, g):
        return _tensor_ops().transpose(g, ctx.inv), None


def transpose(x, axes=None) -> Tensor:
    """Permuted axes (reversed by default): a view."""
    return _Transpose.apply(_tensor(x), axes)


class _BroadcastTo(Function):
    @staticmethod
    def forward(ctx, x, shape):
        ctx.shape = tuple(x.shape)
        return _tensor_ops().broadcast_to(x if isinstance(x, Array) else Array(None, np.asarray(x), "cpu:0"), shape)

    @staticmethod
    def backward(ctx, g):
        return _reduce_to(g, ctx.shape), None


def broadcast_to(x, shape) -> Tensor:
    return _BroadcastTo.apply(_tensor(x), tuple(shape))


class _Cat(Function):
    @staticmethod
    def forward(ctx, axis, *xs):
        T = _tensor_ops()
        nd = len(xs[0].shape)
        ctx.axis = axis % nd
        ctx.sizes = [x.shape[ctx.axis] for x in xs]
        return T.cat(list(xs), ctx.axis)

    @staticmethod
    def backward(ctx, g):
        out, start = [None], 0
        for n in ctx.sizes:
            key = (slice(None),) * ctx.axis + (slice(start, start + n),)
            out.append(_tensor_ops().contiguous(g[key]) if isinstance(g, Array) else np.asarray(g)[key])
            start += n
        return tuple(out)


def cat(tensors, axis: int = 0) -> Tensor:
    """Concatenation along `axis`, differentiable."""
    return _Cat.apply(axis, *[_tensor(t) for t in tensors])


def stack(tensors, axis: int = 0) -> Tensor:
    tensors = [_tensor(t) for t in tensors]
    nd = len(tensors[0].shape) + 1
    axis %= nd
    return cat([reshape(t, t.shape[:axis] + (1,) + t.shape[axis:]) for t in tensors], axis)


class _Where(Function):
    @staticmethod
    def forward(ctx, a, b, cond):
        ctx.save_for_backward(cond)
        ctx.shapes = tuple(np.shape(x) if isinstance(x, (int, float)) else tuple(x.shape) for x in (a, b))
        return _tensor_ops().where(cond, a, b)

    @staticmethod
    def backward(ctx, g):
        T = _tensor_ops()
        (cond,) = ctx.saved
        ga = _reduce_to(T.elementwise("a1 if a0 != 0 else 0.0", [cond, g], f32), ctx.shapes[0])
        gb = _reduce_to(T.elementwise("0.0 if a0 != 0 else a1", [cond, g], f32), ctx.shapes[1])
        return ga, gb, None


def where(cond, a, b) -> Tensor:
    """`a` where `cond` (an array, no gradient) is non-zero, `b` elsewhere."""
    c = cond.data if isinstance(cond, Tensor) else cond
    a = a if isinstance(a, (int, float)) else _tensor(a)
    b = b if isinstance(b, (int, float)) else _tensor(b)
    return _Where.apply(a, b, c)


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


abs = abs_  # noqa: A001  (gs.autograd.abs; the module uses builtins.* for Python's own)
