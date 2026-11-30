"""Benchmark cases: one computation, several implementations (one per library), a float64 reference.

Each case is a class with:
- `suite`, `name`, `sizes` (full) and `quick` (a smaller list for `--quick`);
- `work(size)`: (amount, unit) for the throughput column ("GB" moved or "GFLOP" computed);
- `data(size, rng)`: the inputs as NumPy arrays (generated once, outside the timing);
- `ref(data)`: the expected result (NumPy, float64 when it matters);
- one method per library: `numpy`, `pandas`, `torch` and `gpusync`. Each one receives the inputs already placed on
  its device (host for numpy/pandas, a device tensor or `gs.Array` for the GPU libraries) and returns a function
  running one iteration and returning its result. A missing method: the library has no counterpart (n/a).

`tol` (relative tolerance against the reference) and `exact` mark how results are checked.
"""

import math

import numpy as np

CASES = []


def case(cls):
    CASES.append(cls())
    return cls


class Case:
    suite = ""
    name = ""
    sizes = ()
    quick = ()
    tol = 1e-4
    dtype = "f32"

    def label(self, size) -> str:
        return str(size)

    def work(self, size):
        return None, ""


def _gs():
    import gpusync as gs

    return gs


def _bf16(x):
    gs = _gs()
    return gs.bf16.encode(x)


# ───────────────────────────── element-wise (memory bound) ─────────────────────────────


@case
class Axpy(Case):
    suite, name = "elementwise", "y = a·x + b (f32)"
    sizes, quick = (1 << 20, 1 << 24, 1 << 26), (1 << 20, 1 << 22)
    tol = 1e-6

    def label(self, n):
        return f"{n >> 20}M"

    def work(self, n):
        return 3 * 4 * n / 1e9, "GB"

    def data(self, n, rng):
        return {"x": rng.standard_normal(n, dtype=np.float32), "b": rng.standard_normal(n, dtype=np.float32)}

    def ref(self, d):
        return 2.5 * d["x"].astype(np.float64) + d["b"]

    def numpy(self, d):
        return lambda: 2.5 * d["x"] + d["b"]

    def torch(self, d):
        return lambda: 2.5 * d["x"] + d["b"]

    def gpusync(self, d):
        """Tensor layer: two kernels (×, then +), as written."""
        return lambda: d["x"] * 2.5 + d["b"]

    def gpusync_kernel(self, d):
        """The same in one hand-written kernel (fused)."""
        gs = _gs()

        @gs.kernel
        def axpy(x: gs.f32[:], b: gs.f32[:], a: gs.f32) -> gs.f32[:]:
            return a * x + b

        return lambda: axpy(d["x"], d["b"], 2.5)


@case
class GeluChain(Case):
    suite, name = "elementwise", "gelu(x·w + b) (f32, 4 operations)"
    sizes, quick = (1 << 22, 1 << 25), (1 << 20,)
    tol = 1e-5

    def label(self, n):
        return f"{n >> 20}M"

    def work(self, n):
        return 3 * 4 * n / 1e9, "GB"

    def data(self, n, rng):
        return {"x": rng.standard_normal(n, dtype=np.float32), "w": rng.standard_normal(n, dtype=np.float32),
                "b": rng.standard_normal(n, dtype=np.float32)}

    def ref(self, d):
        z = d["x"].astype(np.float64) * d["w"] + d["b"]
        return 0.5 * z * (1 + np.vectorize(math.erf)(z / math.sqrt(2))) if z.size < (1 << 21) else None

    def numpy(self, d):
        if d["x"].size > (1 << 21):
            return None  # NumPy has no vectorized erf (math.erf per element): not meaningful beyond
        erf = np.frompyfunc(math.erf, 1, 1)

        def run():
            z = d["x"] * d["w"] + d["b"]
            return 0.5 * z * (1 + erf(z * np.float32(0.70710678)).astype(np.float32))

        return run

    def torch(self, d):
        import torch

        return lambda: torch.nn.functional.gelu(d["x"] * d["w"] + d["b"])

    def gpusync_kernel(self, d):
        gs = _gs()

        @gs.kernel
        def gelu_fma(x: gs.f32[:], w: gs.f32[:], b: gs.f32[:]) -> gs.f32[:]:
            z = x * w + b
            return 0.5 * z * (1.0 + gs.erf(z * 0.70710678))

        return lambda: gelu_fma(d["x"], d["w"], d["b"])

    def gpusync(self, d):
        """Tensor layer: ×, +, then the GELU kernel (3 kernels, intermediates in memory)."""
        gs = _gs()
        return lambda: gs.autograd.gelu(d["x"] * d["w"] + d["b"]).data


# ───────────────────────────── reductions ─────────────────────────────


@case
class SumAll(Case):
    suite, name = "reduction", "sum of every element (f32)"
    sizes, quick = (1 << 20, 1 << 24, 1 << 26), (1 << 20,)
    tol = 1e-4

    def label(self, n):
        return f"{n >> 20}M"

    def work(self, n):
        return 4 * n / 1e9, "GB"

    def data(self, n, rng):
        return {"x": rng.random(n, dtype=np.float32)}

    def ref(self, d):
        return np.array(d["x"].astype(np.float64).sum())

    def numpy(self, d):
        return lambda: d["x"].sum()

    def torch(self, d):
        return lambda: d["x"].sum()

    def gpusync(self, d):
        return lambda: d["x"].sum()


@case
class Softmax(Case):
    suite, name = "reduction", "softmax over rows (rows × 1024, f32)"
    sizes, quick = (1024, 8192, 32768), (1024,)
    tol = 1e-4

    def label(self, rows):
        return f"{rows}×1024"

    def work(self, rows):
        return 2 * 4 * rows * 1024 / 1e9, "GB"

    def data(self, rows, rng):
        return {"x": rng.standard_normal((rows, 1024), dtype=np.float32) * 3}

    def ref(self, d):
        z = d["x"].astype(np.float64)
        e = np.exp(z - z.max(1, keepdims=True))
        return e / e.sum(1, keepdims=True)

    def numpy(self, d):
        def run():
            e = np.exp(d["x"] - d["x"].max(1, keepdims=True))
            return e / e.sum(1, keepdims=True)

        return run

    def torch(self, d):
        import torch

        return lambda: torch.softmax(d["x"], dim=1)

    def gpusync(self, d):
        gs = _gs()
        return lambda: gs.autograd.softmax(d["x"], axis=1).data


@case
class ArgmaxTop5(Case):
    suite, name = "reduction", "top-5 of logits (rows × 1000, f32)"
    sizes, quick = (1024, 16384), (1024,)
    exact = True

    def label(self, rows):
        return f"{rows}×1000"

    def work(self, rows):
        return 4 * rows * 1000 / 1e9, "GB"

    def data(self, rows, rng):
        return {"x": rng.standard_normal((rows, 1000), dtype=np.float32)}

    def ref(self, d):
        return np.argsort(-d["x"], axis=1, kind="stable")[:, :5]

    def numpy(self, d):
        return lambda: np.argsort(-d["x"], axis=1, kind="stable")[:, :5]

    def torch(self, d):
        return lambda: d["x"].topk(5, dim=1).indices

    def gpusync(self, d):
        gs = _gs()
        return lambda: gs.topk(d["x"], 5)[1]


# ───────────────────────────── matrix products ─────────────────────────────


@case
class MatMul(Case):
    suite, name = "matmul", "square matmul (f32)"
    sizes, quick = (512, 1024, 2048, 4096), (512, 1024)
    tol = 1e-4

    def label(self, n):
        return f"{n}²"

    def work(self, n):
        return 2 * n**3 / 1e9, "GFLOP"

    def data(self, n, rng):
        return {"a": rng.standard_normal((n, n), dtype=np.float32), "b": rng.standard_normal((n, n), dtype=np.float32)}

    def ref(self, d):
        return d["a"].astype(np.float64) @ d["b"] if d["a"].shape[0] <= 2048 else None

    def numpy(self, d):
        return lambda: d["a"] @ d["b"]

    def torch(self, d):
        return lambda: d["a"] @ d["b"]

    def gpusync(self, d):
        gs = _gs()
        return lambda: gs.matmul(d["a"], d["b"])


@case
class MatMulBF16(Case):
    suite, name = "matmul", "square matmul (bf16, f32 accumulation)"
    sizes, quick = (1024, 2048, 4096), (1024,)
    dtype, tol = "bf16", 2e-2

    def label(self, n):
        return f"{n}²"

    def work(self, n):
        return 2 * n**3 / 1e9, "GFLOP"

    def data(self, n, rng):
        return {"a": rng.standard_normal((n, n), dtype=np.float32), "b": rng.standard_normal((n, n), dtype=np.float32)}

    def ref(self, d):
        gs = _gs()
        if d["a"].shape[0] > 2048:
            return None
        a, b = (gs.bf16.decode(gs.bf16.encode(v)).astype(np.float64) for v in (d["a"], d["b"]))
        return a @ b

    def torch(self, d):
        if d["a"].device.type == "cpu" and d["a"].shape[0] > 1024:
            return None  # PyTorch's CPU bf16 product: ~2 min per call at 4096², not meaningful beyond
        return lambda: d["a"] @ d["b"]

    def gpusync(self, d):
        gs = _gs()
        return lambda: gs.matmul(d["a"], d["b"])


@case
class Attention(Case):
    suite, name = "matmul", "attention softmax(q kᵀ/√d) v (64 heads × T, d = 64, f32)"
    sizes, quick = (256, 1024), (128,)
    tol = 1e-3

    def label(self, t):
        return f"T={t}"

    def work(self, t):
        return 2 * 2 * 64 * t * t * 64 / 1e9, "GFLOP"

    def data(self, t, rng):
        return {k: rng.standard_normal((64, t, 64), dtype=np.float32) for k in "qkv"}

    def ref(self, d):
        q, k, v = (d[c].astype(np.float64) for c in "qkv")
        s = q @ np.swapaxes(k, 1, 2) / 8.0
        p = np.exp(s - s.max(-1, keepdims=True))
        return (p / p.sum(-1, keepdims=True)) @ v

    def numpy(self, d):
        def run():
            s = d["q"] @ np.swapaxes(d["k"], 1, 2) / np.float32(8.0)
            p = np.exp(s - s.max(-1, keepdims=True))
            return (p / p.sum(-1, keepdims=True)) @ d["v"]

        return run

    def torch(self, d):
        import torch

        return lambda: torch.nn.functional.scaled_dot_product_attention(d["q"], d["k"], d["v"])

    def gpusync(self, d):
        gs = _gs()
        A = gs.autograd

        def run():
            s = gs.matmul(d["q"], d["k"], transpose_b=True)
            p = A.softmax(s * 0.125, axis=-1).data
            return gs.matmul(p, d["v"])

        return run


@case
class Conv(Case):
    suite, name = "conv", "conv2d 3×3 (batch 128, f32)"
    sizes = ("stem 3→64, 32², stride 2", "64→64, 16², stride 1")
    quick = ("stem 3→64, 32², stride 2",)
    tol = 1e-4

    def _geo(self, s):
        return (3, 32, 2) if s.startswith("stem") else (64, 16, 1)

    def work(self, s):
        c, hw, st = self._geo(s)
        ho = hw // st
        return 2 * 128 * 64 * ho * ho * c * 9 / 1e9, "GFLOP"

    def data(self, s, rng):
        c, hw, st = self._geo(s)
        return {"x": rng.standard_normal((128, c, hw, hw), dtype=np.float32),
                "w": rng.standard_normal((64, c, 3, 3), dtype=np.float32) * 0.2, "stride": st}

    def ref(self, d):
        import torch

        return torch.nn.functional.conv2d(torch.from_numpy(d["x"]).double(), torch.from_numpy(d["w"]).double(),
                                          stride=d["stride"], padding=1).numpy()

    def torch(self, d):
        import torch

        return lambda: torch.nn.functional.conv2d(d["x"], d["w"], stride=d["stride"], padding=1)

    def gpusync(self, d):
        gs = _gs()
        return lambda: gs.conv2d(d["x"], d["w"], stride=d["stride"], padding=1)


# ───────────────────────────── training ─────────────────────────────


@case
class TrainMLP(Case):
    suite, name = "training", "MLP step: forward + backward + AdamW (batch 256, 784→1024→1024→10)"
    sizes, quick = ("f32",), ("f32",)
    tol = None  # compared by the loss trajectory, not one output

    def work(self, s):
        flops = 2 * 256 * (784 * 1024 + 1024 * 1024 + 1024 * 10) * 3
        return flops / 1e9, "GFLOP"

    def data(self, s, rng):
        return {"x": rng.standard_normal((256, 784), dtype=np.float32),
                "y": rng.integers(0, 10, 256).astype(np.int64),
                "w": [rng.standard_normal(s, dtype=np.float32) * (1 / math.sqrt(s[1]))
                      for s in ((1024, 784), (1024, 1024), (10, 1024))]}

    def ref(self, d):
        return None

    def torch(self, d):
        import torch

        dev = d["x"].device
        ws = [torch.nn.Parameter(w.clone()) for w in d["w"]]
        bs = [torch.nn.Parameter(torch.zeros(w.shape[0], device=dev)) for w in d["w"]]
        opt = torch.optim.AdamW(ws + bs, lr=1e-3)

        def run():
            h = d["x"]
            for k, (w, b) in enumerate(zip(ws, bs)):
                h = h @ w.T + b
                if k < 2:
                    h = torch.nn.functional.gelu(h)
            loss = torch.nn.functional.cross_entropy(h, d["y"])
            opt.zero_grad()
            loss.backward()
            opt.step()
            return loss.detach()

        return run

    def gpusync(self, d):
        gs = _gs()
        A, O = gs.autograd, gs.optim
        dev = d["x"].device
        ws = [gs.nn.Parameter(w, dev) for w in d["w"]]
        bs = [gs.nn.Parameter(np.zeros(w.shape[0], np.float32), dev) for w in d["w"]]
        opt = O.AdamW(ws + bs, lr=1e-3)
        y = np.asarray(d["y"]).astype(np.int32)

        def run():
            h = A.Tensor(d["x"])
            for k, (w, b) in enumerate(zip(ws, bs)):
                h = A.matmul(h, w, transpose_b=True) + b
                if k < 2:
                    h = A.gelu(h)
            loss = A.cross_entropy(h, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            return loss.data

        return run


@case
class LaunchOverhead(Case):
    suite, name = "overhead", "one small operation (1,000 elements): cost per call"
    sizes, quick = (1000,), (1000,)
    tol = 1e-6

    def label(self, n):
        return "x + 1"

    def data(self, n, rng):
        return {"x": rng.random(n, dtype=np.float32)}

    def ref(self, d):
        return d["x"].astype(np.float64) + 1

    def numpy(self, d):
        return lambda: d["x"] + 1

    def torch(self, d):
        return lambda: d["x"] + 1

    def gpusync(self, d):
        return lambda: d["x"] + 1


# ───────────────────────────── dataframe (pandas-style) ─────────────────────────────


def _frame(n, rng):
    return {"a": rng.standard_normal(n, dtype=np.float32), "b": rng.standard_normal(n, dtype=np.float32),
            "key": rng.integers(0, 1000, n).astype(np.int32)}


class FrameCase(Case):
    suite = "dataframe"
    sizes, quick = (1_000_000, 10_000_000), (1_000_000,)

    def label(self, n):
        return f"{n // 1_000_000}M rows"

    def data(self, n, rng):
        return _frame(n, rng)


@case
class ColumnArith(FrameCase):
    name = "column arithmetic: c = a·2 + b"
    tol = 1e-6

    def work(self, n):
        return 3 * 4 * n / 1e9, "GB"

    def ref(self, d):
        return d["a"].astype(np.float64) * 2 + d["b"]

    def numpy(self, d):
        return lambda: d["a"] * 2 + d["b"]

    def pandas(self, d):
        df = d["df"]
        return lambda: (df["a"] * 2 + df["b"]).to_numpy()

    def torch(self, d):
        return lambda: d["a"] * 2 + d["b"]

    def gpusync(self, d):
        return lambda: d["a"] * 2 + d["b"]


@case
class FilterSum(FrameCase):
    name = "filtered sum: Σ a where b > 0"
    tol = 1e-4

    def work(self, n):
        return 2 * 4 * n / 1e9, "GB"

    def ref(self, d):
        return np.array(d["a"].astype(np.float64)[d["b"] > 0].sum())

    def numpy(self, d):
        return lambda: d["a"][d["b"] > 0].sum()

    def pandas(self, d):
        df = d["df"]
        return lambda: df.loc[df["b"] > 0, "a"].sum()

    def torch(self, d):
        import torch

        return lambda: torch.where(d["b"] > 0, d["a"], 0).sum()

    def gpusync_kernel(self, d):
        gs = _gs()

        @gs.kernel
        def keep(a: gs.f32[:], b: gs.f32[:]) -> gs.f32[:]:
            return a if b > 0.0 else 0.0

        return lambda: keep(d["a"], d["b"]).sum()


@case
class GroupBySum(FrameCase):
    name = "group-by sum: Σ a per key (1,000 keys)"
    tol = 1e-3

    def work(self, n):
        return 2 * 4 * n / 1e9, "GB"

    def ref(self, d):
        return np.bincount(d["key"], weights=d["a"].astype(np.float64), minlength=1000)

    def numpy(self, d):
        return lambda: np.bincount(d["key"], weights=d["a"], minlength=1000)

    def pandas(self, d):
        df = d["df"]
        return lambda: df.groupby("key")["a"].sum().reindex(range(1000), fill_value=0).to_numpy()

    def torch(self, d):
        import torch

        def run():
            out = torch.zeros(1000, dtype=d["a"].dtype, device=d["a"].device)
            return out.index_add_(0, d["key"].long(), d["a"])

        return run

    def gpusync(self, d):
        gs = _gs()
        zeros = np.zeros((1, 1000), np.float32)
        key, a = d["key"].reshape(1, -1), d["a"].reshape(1, -1)
        return lambda: gs.scatter_add(zeros, 1, key, a).reshape(1000)


@case
class Describe(FrameCase):
    name = "column statistics: mean and std of a, b"
    tol = 1e-4

    def work(self, n):
        return 2 * 2 * 4 * n / 1e9, "GB"

    def ref(self, d):
        m = np.stack([d["a"], d["b"]]).astype(np.float64)
        return np.concatenate([m.mean(1), m.std(1)])

    def numpy(self, d):
        m = np.stack([d["a"], d["b"]])
        return lambda: np.concatenate([m.mean(1), m.std(1)])

    def pandas(self, d):
        df = d["df"][["a", "b"]]
        return lambda: np.concatenate([df.mean().to_numpy(), df.std(ddof=0).to_numpy()])

    def torch(self, d):
        import torch

        m = torch.stack([d["a"], d["b"]])
        return lambda: torch.cat([m.mean(1), m.std(1, correction=0)])

    def gpusync(self, d):
        gs = _gs()
        m = gs.stack([d["a"], d["b"]])
        return lambda: gs.cat([m.mean(axis=1), m.std(axis=1)])
