"""Training: fused AdamW with parameter groups, gradient clipping by the global norm, EMA of the weights,
learning-rate schedules, full checkpoints (weights, EMA, optimizer, random generators).

Everything stays on the device: the global norm is reduced on the GPU and its clipping factor is passed to the
update kernels as a one-element array, without reading anything back on the host.
"""

import functools
import json
import math

import numpy as np

from . import autograd as A
from . import nn
from ._array import Array
from ._random import Generator
from ._types import BY_NUMPY, f32

__all__ = ["AdamW", "param_groups", "clip_grad_norm", "global_norm", "EMA", "cosine", "save_checkpoint",
           "load_checkpoint"]


def _T():
    from . import _tensor

    return _tensor


def _dtype(a):
    return BY_NUMPY[np.dtype(a.dtype)]


def _flat(a):
    return _T().reshape(a, (-1,))


# ───────────────────────────── kernels ─────────────────────────────


@functools.cache
def _adamw_kernel(t):
    from ._kernel import kernel
    import gpusync as gs

    @kernel
    def adamw_step(p: t["n"], g: gs.f32["n"], m: gs.f32["n"], v: gs.f32["n"], sc: gs.f32["one"], lr: gs.f32,
                   b1: gs.f32, b2: gs.f32, eps: gs.f32, wd: gs.f32, bc1: gs.f32,
                   bc2: gs.f32) -> (t["n"], gs.f32["n"], gs.f32["n"]):
        i = gs.index()
        gi = g[i] * sc[0]
        mi = b1 * m[i] + (1.0 - b1) * gi
        vi = b2 * v[i] + (1.0 - b2) * gi * gi
        w = p[i] * (1.0 - lr * wd)  # decoupled weight decay
        return w - lr * (mi / bc1) / (gs.sqrt(vi / bc2) + eps), mi, vi

    return adamw_step


@functools.cache
def _ema_kernel(t):
    from ._kernel import kernel
    import gpusync as gs

    @kernel
    def ema_step(e: gs.f32["n"], p: t["n"], d: gs.f32) -> gs.f32["n"]:
        i = gs.index()
        return d * e[i] + (1.0 - d) * p[i]

    return ema_step


@functools.cache
def _scale_kernel():
    from ._kernel import kernel
    import gpusync as gs

    @kernel
    def grad_scale(g: gs.f32["n"], sc: gs.f32["one"]) -> gs.f32["n"]:
        i = gs.index()
        return g[i] * sc[0]

    return grad_scale


# ───────────────────────────── gradient norm ─────────────────────────────


def global_norm(arrays) -> Array:
    """√(Σ ‖a‖²) over several arrays, computed on the device (a 0-d gs.Array, read only if asked)."""
    T = _T()
    norms = [T.reshape(T.reduce(a, "norm"), (1,)) for a in arrays]
    if not norms:
        return Array(None, np.zeros((), np.float32), "cpu:0")
    return T.reduce(T.cat(norms) if len(norms) > 1 else norms[0], "norm")


def _clip_factor(grads, max_norm):
    T = _T()
    norm = global_norm(grads)
    factor = T.elementwise("gs.min(1.0, a1 / (a0 + 1e-6))", [norm, float(max_norm)], f32)
    return norm, T.reshape(factor, (1,))


def clip_grad_norm(params, max_norm: float) -> Array:
    """Scales the gradients so that their global norm is at most `max_norm` (in place, on the device); returns
    the norm before clipping (a 0-d gs.Array). `AdamW.step(max_grad_norm=…)` does the same inside the update."""
    params = [p for p in params if p.grad is not None]
    norm, factor = _clip_factor([p.grad for p in params], max_norm)
    for p in params:
        p.grad = _T().reshape(_scale_kernel()(_flat(p.grad), factor), p.shape)
    return norm


# ───────────────────────────── AdamW ─────────────────────────────


def param_groups(model, weight_decay: float, no_decay=None) -> list:
    """Two groups: with weight decay, and without for biases and normalization weights (by default the
    parameters with fewer than 2 dimensions; `no_decay(name, p)` to choose)."""
    no_decay = no_decay or (lambda name, p: len(p.shape) < 2)
    decay, plain = [], []
    for name, p in model.named_parameters():
        (plain if no_decay(name, p) else decay).append(p)
    return [{"params": decay, "weight_decay": weight_decay}, {"params": plain, "weight_decay": 0.0}]


class AdamW:
    """AdamW (decoupled weight decay), one fused kernel per parameter: weights, first and second moments
    (moments in f32, also for f16 / bf16 weights).

    `params`: a list of parameters, or of groups `{"params": [...], "lr": …, "weight_decay": …}` (missing keys
    take the defaults). `opt.lr = x` sets the learning rate of every group (scaled by its `lr_scale`, 1 by
    default), for a schedule computed on the host.
    """

    def __init__(self, params, lr: float = 1e-3, betas=(0.9, 0.999), eps: float = 1e-8,
                 weight_decay: float = 0.01) -> None:
        params = list(params)
        groups = params if params and isinstance(params[0], dict) else [{"params": params}]
        self.defaults = {"lr": lr, "betas": tuple(betas), "eps": eps, "weight_decay": weight_decay, "lr_scale": 1.0}
        self.groups = []
        for g in groups:
            full = dict(self.defaults)
            full.update(g)
            full["params"] = list(g["params"])
            self.groups.append(full)
        self.state = {}  # id(param) -> {"m": Array, "v": Array}
        self.steps = 0

    @property
    def params(self):
        return [p for g in self.groups for p in g["params"]]

    @property
    def lr(self) -> float:
        return self.groups[0]["lr"] / self.groups[0]["lr_scale"]

    @lr.setter
    def lr(self, value: float) -> None:
        for g in self.groups:
            g["lr"] = float(value) * g["lr_scale"]

    def zero_grad(self) -> None:
        for p in self.params:
            p.grad = None

    def step(self, max_grad_norm: float | None = None):
        """One update of every parameter that has a gradient. With `max_grad_norm`, the gradients are first
        scaled so that their global norm is at most that (fused into the update); returns that norm (a 0-d
        gs.Array) or None."""
        self.steps += 1
        params = [p for p in self.params if p.grad is not None]
        norm = None
        if max_grad_norm is not None:
            norm, factor = _clip_factor([p.grad for p in params], max_grad_norm)
        else:
            factor = np.ones(1, np.float32)
        for g in self.groups:
            b1, b2 = g["betas"]
            bc1, bc2 = 1 - b1**self.steps, 1 - b2**self.steps
            for p in g["params"]:
                if p.grad is None:
                    continue
                st = self.state.get(id(p))
                if st is None:
                    zeros = nn.to_device(np.zeros(int(np.prod(p.shape)), np.float32),
                                         p.data.device if isinstance(p.data, Array) else None)
                    st = self.state[id(p)] = {"m": zeros, "v": nn.to_device(zeros)}
                k = _adamw_kernel(_dtype(p.data))
                new_p, st["m"], st["v"] = k(_flat(p.data), _flat(p.grad), st["m"], st["v"], factor, g["lr"], b1, b2,
                                            g["eps"], g["weight_decay"], bc1, bc2)
                p.data = _T().reshape(new_p, p.shape)
        return norm

    # Checkpoints: moments as NumPy arrays, by position of the parameter.
    def state_dict(self) -> dict:
        out = {"steps": self.steps, "groups": [], "moments": {}}
        k = 0
        for g in self.groups:
            out["groups"].append({key: (list(v) if key == "betas" else v) for key, v in g.items() if key != "params"})
            for p in g["params"]:
                st = self.state.get(id(p))
                if st is not None:
                    out["moments"][f"{k}/m"] = np.array(st["m"])
                    out["moments"][f"{k}/v"] = np.array(st["v"])
                k += 1
        return out

    def load_state_dict(self, state: dict) -> None:
        self.steps = int(state["steps"])
        k = 0
        for g, saved in zip(self.groups, state["groups"]):
            g.update({key: (tuple(v) if key == "betas" else v) for key, v in saved.items()})
            for p in g["params"]:
                if f"{k}/m" in state["moments"]:
                    dev = p.data.device if isinstance(p.data, Array) else None
                    self.state[id(p)] = {"m": nn.to_device(state["moments"][f"{k}/m"], dev),
                                         "v": nn.to_device(state["moments"][f"{k}/v"], dev)}
                k += 1


# ───────────────────────────── EMA ─────────────────────────────


class EMA:
    """Exponential moving average of the weights (in f32, on the device): `ema.update()` after each step;
    `with ema.applied(model):` evaluates with the averaged weights. With `warmup`, the decay grows as
    min(decay, (1 + n) / (10 + n)) over the first updates."""

    def __init__(self, model, decay: float = 0.999, warmup: bool = True) -> None:
        self.model, self.decay, self.warmup, self.updates = model, float(decay), warmup, 0
        self.shadow = {n: nn.to_device(p.data, dtype=f32) for n, p in model.named_parameters()}

    def current_decay(self) -> float:
        if not self.warmup:
            return self.decay
        return min(self.decay, (1 + self.updates) / (10 + self.updates))

    def update(self) -> None:
        d = self.current_decay()
        self.updates += 1
        for n, p in self.model.named_parameters():
            e = self.shadow[n]
            r = _ema_kernel(_dtype(p.data))(_flat(e), _flat(p.data), d)
            self.shadow[n] = _T().reshape(r, p.shape)

    def applied(self, model=None):
        """Context manager: the model's weights are replaced by the averages, then restored."""
        import contextlib

        model = model or self.model

        @contextlib.contextmanager
        def swap():
            saved = {n: p.data for n, p in model.named_parameters()}
            try:
                for n, p in model.named_parameters():
                    p.data = nn.to_device(self.shadow[n], dtype=_dtype(saved[n]))
                yield model
            finally:
                for n, p in model.named_parameters():
                    p.data = saved[n]

        return swap()

    def state_dict(self) -> dict:
        return {"updates": self.updates, "decay": self.decay, "weights": {n: np.array(a) for n, a in self.shadow.items()}}

    def load_state_dict(self, state: dict) -> None:
        self.updates, self.decay = int(state["updates"]), float(state["decay"])
        self.shadow = {n: nn.to_device(a) for n, a in state["weights"].items()}


# ───────────────────────────── schedules ─────────────────────────────


def cosine(step: int, total: int, base: float, warmup: int = 0, min_lr: float = 0.0) -> float:
    """Linear warmup over `warmup` steps, then a cosine decay from `base` to `min_lr` at step `total`."""
    if warmup and step < warmup:
        return base * (step + 1) / warmup
    t = min(1.0, (step - warmup) / max(1, total - warmup))
    return min_lr + 0.5 * (base - min_lr) * (1 + math.cos(math.pi * t))


# ───────────────────────────── checkpoints ─────────────────────────────


def save_checkpoint(path, *, step: int = 0, model=None, ema=None, optimizer=None, generators=None,
                    extra=None) -> None:
    """Everything needed to resume a training in one `.npz` file: weights, EMA, optimizer moments and
    hyper-parameters, random generators' states (`{name: gs.Generator}`), step, `extra` (JSON-serializable)."""
    arrays, meta = {}, {"step": int(step), "extra": extra or {}}
    if model is not None:
        arrays.update({f"model/{k}": v for k, v in model.state_dict().items()})
    if ema is not None:
        s = ema.state_dict()
        arrays.update({f"ema/{k}": v for k, v in s["weights"].items()})
        meta["ema"] = {"updates": s["updates"], "decay": s["decay"]}
    if optimizer is not None:
        s = optimizer.state_dict()
        arrays.update({f"opt/{k}": v for k, v in s["moments"].items()})
        meta["optimizer"] = {"steps": s["steps"], "groups": s["groups"]}
    if generators:
        meta["generators"] = {name: g.state for name, g in generators.items()}
    packed = nn._pack(arrays)
    packed["__meta__"] = np.array(json.dumps(meta))
    np.savez(path, **packed)


def load_checkpoint(path, *, model=None, ema=None, optimizer=None, generators=None) -> dict:
    """Restores what `save_checkpoint` wrote into the given objects; returns `{"step": …, "extra": …}`."""
    with np.load(path) as z:
        meta = json.loads(str(z["__meta__"]))
        arrays = nn._unpack(z)
    arrays.pop("__meta__", None)

    def part(prefix):
        return {k[len(prefix):]: v for k, v in arrays.items() if k.startswith(prefix)}

    if model is not None:
        model.load_state_dict(part("model/"))
    if ema is not None and "ema" in meta:
        ema.load_state_dict({**meta["ema"], "weights": part("ema/")})
    if optimizer is not None and "optimizer" in meta:
        optimizer.load_state_dict({**meta["optimizer"], "moments": part("opt/")})
    for name, g in (generators or {}).items():
        g.state = meta["generators"][name]
    return {"step": meta["step"], "extra": meta["extra"]}
