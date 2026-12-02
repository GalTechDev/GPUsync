# Writing a kernel

A kernel is a Python function decorated with `@gs.kernel`. You do not write a loop over the data: you write how
**one cell of the result** is computed, and the GPU runs it for every cell at once, each on its own thread.

There are three kinds of kernel:

| Kind | You write | For |
|---|---|---|
| element-wise | a formula over arrays of the same shape | point-wise transformations |
| indexed (`gs.index()`) | how cell `(i, j…)` of the output is computed, reading anywhere in the inputs | distances, convolutions, per-row reductions, everything else |
| explicit (`grid=`) | what one thread per **input** does, with atomic writes | histograms, scattering: see [Explicit mode](atomics.md) |

A kernel must be defined in a `.py` file or a notebook cell: GPUsync reads its source code when it is decorated.
Defined in `python -c` or in the interactive console, it is rejected with a message that says so.

## Element-wise

```python
import numpy as np
import gpusync as gs

@gs.kernel
def blend(a: gs.f32[:], b: gs.f32[:], t: gs.f32) -> gs.f32[:]:
    return a * (1.0 - t) + b * t

a = np.zeros((480, 640), np.float32)
b = np.ones((480, 640), np.float32)
c = blend(a, b, 0.25)
assert c.shape == (480, 640) and np.allclose(c, 0.25)
```

- `gs.f32[:]` accepts an array of **any shape**; all arrays of a call must have the same shape, which is the shape
  of the output. There is no NumPy-style broadcasting: a value shared by every cell is passed as a scalar
  (`t: gs.f32`).
- The return type is required (`-> gs.f32[:]`).
- In the body, an array stands for **its value in the current cell**: `a * (1.0 - t)` multiplies two numbers.

You can use variables, conditions and loops:

```python
@gs.kernel
def clamp_or_log(x: gs.f32[:], limit: gs.f32) -> gs.f32[:]:
    if x > limit:
        return limit
    y = 0.0
    for k in range(3):
        y += gs.log(1.0 + x * (k + 1))
    return y

r = clamp_or_log(np.array([0.5, 2.0, 50.0], np.float32), 10.0)
assert np.allclose(r[2], 10.0)
```

## Indexed

`gs.index()` gives the coordinates of the output cell being computed. Array dimensions have names; the output
shape is written with these names, and GPUsync works out its size:

```python
@gs.kernel
def pairwise_dist(x: gs.f32["n", "d"]) -> gs.f32["n", "n"]:
    i, j = gs.index()                      # cell (i, j) of the output
    acc = 0.0
    for k in range(x.shape[1]):
        diff = x[i, k] - x[j, k]
        acc += diff * diff
    return gs.sqrt(acc)

pts = np.random.rand(500, 3).astype(np.float32)
dist = pairwise_dist(pts)                  # (500, 3) → (500, 500)
ref = np.sqrt(((pts[:, None] - pts[None]) ** 2).sum(-1))
assert np.allclose(dist, ref, atol=1e-5)
```

Dimension rules:

| Written | Meaning |
|---|---|
| `gs.f32["n", "t"]` | two named dimensions; a name means the same size everywhere it appears |
| `gs.f32[:, :]` | two unnamed dimensions, any size, readable through `x.shape[k]` |
| `gs.f32["n", 3]` | fixed size: the call is rejected if the axis does not have 3 elements |
| `-> gs.f32["n"]` | the output: only input dimension names or integer sizes |

A mismatch (`'a' → 3, 'b' → 4` for the same dimension `n`) raises `gs.ShapeMismatch` before anything runs.

In the body you index with integers (`x[i, k]`), and read `x.shape[k]` and `len(x)` (the first dimension). No
slices (`x[i, :]`): write the loop.

```python
@gs.kernel
def row_mean(x: gs.f32["n", "t"]) -> gs.f32["n"]:
    i = gs.index()
    s = 0.0
    for k in range(x.shape[1]):
        s += x[i, k]
    return s / x.shape[1]

m = np.arange(12, dtype=np.float32).reshape(3, 4)
assert np.allclose(row_mean(m), m.mean(axis=1))
```

An output dimension that no input carries is declared with `dims=` and sized at the call:

```python
@gs.kernel(dims=("h", "w"))
def gradient(scale: gs.f32["k"]) -> gs.f32["h", "w"]:
    i, j = gs.index()
    return scale[0] * (i + j)

img = gradient(np.array([0.5], np.float32), dims={"h": 4, "w": 6})
assert img.shape == (4, 6) and np.asarray(img)[3, 5] == 4.0
```

### Several outputs

A tuple of types as the return type, a tuple of values in `return`; the call returns a tuple of results:

```python
@gs.kernel
def stats(x: gs.f32["n", "t"]) -> (gs.f32["n"], gs.f32["n"]):
    i = gs.index()
    t = x.shape[1]
    s = 0.0
    for k in range(t):
        s += x[i, k]
    mean = s / t
    v = 0.0
    for k in range(t):
        d = x[i, k] - mean
        v += d * d
    return mean, gs.sqrt(v / t)

series = np.random.rand(100, 365).astype(np.float32)
mean, std = stats(series)
assert np.allclose(std, series.std(axis=1), atol=1e-5)
```

All outputs have the same shape. A native kernel can write results of other shapes into arrays passed to it:
see [`native_writes=`](#results-of-other-shapes-native_writes).

### Local arrays

`gs.local(type, size)` creates an array private to each cell, zero-filled, of constant size:

```python
@gs.kernel
def histogram_per_row(x: gs.f32["n", "t"]) -> gs.i32["n"]:
    i = gs.index()
    bins = gs.local(gs.i32, 10)
    for k in range(x.shape[1]):
        b = gs.min(int(x[i, k] * 10.0), 9)
        bins[b] += 1
    best = 0
    for b in range(10):
        if bins[b] > bins[best]:
            best = b
    return best                            # the most populated bin of the row

data = np.random.rand(4, 1000).astype(np.float32)
assert histogram_per_row(data).shape == (4,)
```

A local array lives in the thread's private memory: a few tens to a few hundred elements at most; beyond that it
gets slow.

## Types

| Type | NumPy | Notes |
|---|---|---|
| `gs.f32` | `float32` | the usual GPU compute type |
| `gs.f64` | `float64` | missing on Metal and on many consumer GPUs: see [Devices](devices.md) |
| `gs.i32`, `gs.u32` | `int32`, `uint32` | |
| `gs.i64`, `gs.u64` | `int64`, `uint64` | 64-bit division and remainder are slow on Metal (prefer OpenCL on a Mac for these) |
| `gs.f16` | `float16` | storage only (arrays): see below |
| `gs.bf16` | `ml_dtypes.bfloat16`, or the raw bits in `uint16` | storage only (arrays): see below |

Arrays must have **exactly** the declared type. A `float64` array passed to a `gs.f32[:]` parameter is rejected
(`gs.TypeMismatch`, with the fix to apply); `@gs.kernel(cast="auto")` allows the conversion, which costs a copy.

```python
@gs.kernel(cast="auto")
def twice(x: gs.f32[:]) -> gs.f32[:]:
    return x * 2.0

assert twice(np.arange(3)).dtype == np.float32      # 64-bit integers converted to float32
```

### 16-bit floats: `gs.f16`, `gs.bf16`

`gs.f16` (IEEE half) and `gs.bf16` (bfloat16) halve the memory and the traffic of large arrays. They are **storage
types**, for array parameters and outputs (`x: gs.f16[:]`, `-> gs.bf16["n"]`):

- an element read from an f16 / bf16 array is an f32 (exactly); every computation, sums and accumulations included,
  is done in f32;
- a value written to an f16 / bf16 output is rounded to nearest even (as NumPy's `astype(np.float16)` and
  `ml_dtypes`): too large becomes ±inf, NaN stays NaN;
- scalars, local variables, `gs.local` / `gs.shared` arrays and `gs.Out` outputs stay in f32 (or another 32/64-bit
  type); `gs.f16(v)` inside a kernel is rejected for the same reason.

The results are the same bit for bit on every device. Metal (and Vulkan or DX12 with `shader-f16`) stores f16
natively; elsewhere, and always for bf16, the arrays are 16-bit words converted in software (`Device.f16` says which).

On the host, `gs.f16` is `numpy.float16`. `gs.bf16` is `ml_dtypes.bfloat16` when the `ml_dtypes` package is installed
(`pip install ml_dtypes`); otherwise bf16 arrays hold the raw bits as `numpy.uint16`. Either way,
`gs.bf16.encode(x)` converts numbers to bf16 and `gs.bf16.decode(a)` gives them back as float32.

```python
@gs.kernel
def axpy_bf16(x: gs.bf16[:], y: gs.bf16[:], a: gs.f32) -> gs.bf16[:]:
    return a * x + y            # x and y read as f32, the result rounded once to bf16

x = gs.bf16.encode([1.0, 2.0, 3.0])
y = gs.bf16.encode([0.5, 0.25, 1e-3])
r = axpy_bf16(x, y, 2.0)
assert list(gs.bf16.decode(r)) == [2.5, 4.25, 6.0]  # 6.001 rounded: bf16 keeps 8 significant bits

@gs.kernel
def mean_rows(x: gs.f16["n", "k"]) -> gs.f32["n"]:
    i = gs.index()
    s = 0.0                     # accumulated in f32
    for j in range(x.shape[1]):
        s += x[i, j]
    return s / x.shape[1]

assert np.allclose(mean_rows(np.full((2, 1000), 0.1, np.float16)), 0.1, rtol=1e-3)
```

Inside a kernel:

- **literals take the type of their context**: `0.0` in an f32 computation is an f32 (it never forces f64);
- mixed operations follow `integer op float → float`, never to f64 unless asked; between integers, lossless
  widening is implicit (i32 → i64, u32 → i64, u32 → u64), the rest is converted by hand;
- conversions: `float(v)`, `int(v)` (truncation toward zero, as in Python), `gs.f32(v)`, `gs.i32(v)`, `gs.u32(v)`,
  `gs.i64(v)`…;
- `//` and `%` behave as in Python, negatives included (`-7 // 3 == -3`, `-7 % 3 == 2`);
- variables are typed at their first assignment; giving one name values of different types (an integer counter,
  then a float) is rejected or causes errors: use two names.

```python
@gs.kernel
def divmod_like_python(x: gs.i32[:]) -> gs.i32[:]:
    return x // 3 * 100 + x % 3

assert list(divmod_like_python(np.array([-7, 7], np.int32))) == [-298, 201]
```

## What you can write in a kernel

| Allowed | Rejected |
|---|---|
| arithmetic, comparisons, `and` / `or` / `not` | lists, tuples (except `gs.index()` and `return`), dicts, strings |
| bitwise `&` `\|` `^` `~` `<<` `>>` on integers; `&` `\|` `^` on booleans | calls to Python functions (including your own) |
| `a if c else b`, `if` / `elif` / `else` | recursion, `lambda`, generators |
| `for k in range(...)`, `while`, `break`, `continue` | `try`, `with` |
| scalar local variables, `gs.local` | slices `x[a:b]`, variable-size allocation |
| numeric global constants of the module | objects, attributes other than `x.shape` |
| the `gs.*` and `math.*` functions listed below | |

A rejected construct raises `gs.KernelSyntaxError` at decoration time, with the file, the line and the reason.

Math functions (`gs.name` or `math.name`):

| | |
|---|---|
| roots, exponentials | `sqrt`, `exp`, `exp2`, `log`, `log2`, `pow`; `rsqrt` (1 / sqrt); `log1p`, `expm1` (accurate near 0) |
| special | `erf` (error function, e.g. the exact GELU) |
| trigonometry | `sin`, `cos`, `tan`, `tanh`, `atan2` |
| rounding | `floor`, `ceil`, `abs` |
| extremes | `gs.min(a, b, …)`, `gs.max(a, b, …)` (2 values or more) |
| integers | `gs.mulhi(a, b)`: high half of the full product (e.g. `(a * b) >> 32` without overflow, for u32) |
| bits | `gs.popcount(x)`: bits set; `gs.clz(x)` / `gs.ctz(x)`: leading / trailing zero bits (the width of the type for 0); same type as `x` |
| reinterpretation | `gs.bitcast(x, gs.u32)`: the same bits read as another type of the same size (f32 / i32 / u32, f64 / i64 / u64; not f64 through wgpu) |
| constants | `gs.pi`, `gs.e`, `gs.tau`, `gs.inf`, `gs.nan` (and `math.pi`…) |

```python
import math

GAIN = 3.0                                  # global constant: read at decoration time

@gs.kernel
def gained(x: gs.f32[:]) -> gs.f32[:]:
    return math.sqrt(x) * GAIN + gs.max(x, 0.0, -1.0)

assert np.allclose(gained(np.array([4.0], np.float32)), 10.0)
```

A global constant is frozen when the kernel is decorated: changing it afterwards does not change the kernel.

## Random numbers

`gs.random(seed, i, j)` (uniform f32 in [0, 1)), `gs.randn(seed, i, j)` (standard normal f32) and
`gs.random_u32(seed, i, j)` are counter-based (Philox4x32-10): pure functions of their integer arguments, without
state, the same value on every device for the same `(seed, i, j)` (`j` may be left out: 0). The usual pattern:
`i` the element, `j` the step or the draw. Seed and counters may be 64-bit (`gs.u64`).

On the host, `gs.Generator(seed)` keeps the stream's state, two integers easy to checkpoint: `gen.next()` reserves a
new `j`, `gen.state` / `gen.state = saved` save and restore it, and `gen.random(shape)` / `gen.randn(shape)` draw on
the host with the same stream (element `i` of the flattened array is `gs.random(seed, i, j)`).

```python
@gs.kernel
def noisy(x: gs.f32["n"], seed: gs.u32, j: gs.i32) -> gs.f32["n"]:
    i = gs.index()
    return x[i] + 0.1 * gs.randn(seed, i, j)

gen = gs.Generator(seed=7)
x = np.zeros(100_000, np.float32)
y = np.asarray(noisy(x, gen.seed, gen.next()))
assert abs(y.std() - 0.1) < 0.002
saved = gen.state                       # {"seed": 7, "offset": 1}
assert np.array_equal(gs.random(7, np.arange(5), 0), gs.Generator(7).random(5))
```

## Matrix product: `gs.matmul`

`gs.matmul(a, b)` multiplies float matrices on the GPU (it is a library function, called from Python, not inside a
kernel):

- types f32, f16, bf16, mixed if needed; accumulation in f32, one rounding (to nearest even) to the result type:
  that of the operands when they agree, f32 otherwise, or `out_dtype=`;
- batches: `a` (..., M, K), `b` (..., K, N); an operand without batch axes is shared by the whole batch
  (a `Linear` on (B, T, C));
- `transpose_a=True` / `transpose_b=True`, or directly a transposed or strided NumPy view (`w.T`, `x[:, ::2]`): read
  in place through its strides, without a copy;
- the result is a `gs.Array` that stays on the device: it feeds the next product or kernel without a round trip.

On a GPU, 64 × 64 tiles in shared memory; on devices with matrix units (`gs.Device.matrix_units`), the matrix
accelerators: on Metal, simdgroup matrices and the Metal 4 tensor operations (see
[Native Metal kernels](#native-metal-kernels-native-msl)); Tensor Cores (CUDA) are not used yet. On `cpu:0`, the
interpreter, one thread per cell. Measurements against PyTorch: [`bench/`](../../bench/README.md).

```python
x = gs.bf16.encode(np.random.rand(8, 128, 64))      # (batch, tokens, features)
w = gs.bf16.encode(np.random.rand(96, 64))          # nn.Linear layout: (out, in)
y = gs.matmul(x, w, transpose_b=True)               # (8, 128, 96), bf16, x @ wᵀ for each batch element
assert y.shape == (8, 128, 96) and y.dtype == gs.bf16.np
ref = gs.bf16.decode(x) @ gs.bf16.decode(w).T
assert np.allclose(gs.bf16.decode(y), ref, rtol=2**-7, atol=1e-3)
```

`gs.conv2d(x, w, bias=None, stride=1, padding=0)` is a 2-D convolution (NCHW, as `torch.nn.functional.conv2d`),
built the same way: a kernel lays out the image patches (im2col), then `gs.matmul` multiplies them by the weights.

```python
x = gs.bf16.encode(np.random.rand(4, 3, 32, 32))        # CIFAR images
w = gs.bf16.encode(np.random.randn(32, 3, 3, 3) * 0.2)
y = gs.conv2d(x, w, stride=2, padding=1)                 # the stem: (4, 32, 16, 16)
assert y.shape == (4, 32, 16, 16)
```

## The Python function stays usable

Outside a kernel, `gs.sqrt`, `gs.exp`… are the matching NumPy functions, and `kernel.py_func` is the original
function: an element-wise kernel written with `gs.*` functions also runs in plain NumPy, which is handy to
compare.

```python
assert np.allclose(blend.py_func(a, b, 0.25), blend(a, b, 0.25))
```

This does not hold with `math.*` (which does not accept arrays), nor for indexed kernels: `gs.index()` has no
meaning outside the GPU.

## Compilation

A kernel is translated once when it is decorated (type checking, internal representation), then compiled for a
device on the first call that runs it there. Later calls reuse the compiled code. `kernel.source(target)` shows
the generated code (`"cuda"`, `"opencl"`, `"wgsl"` or `"ir"`):

```python
print(blend.source("opencl"))
```

## Native Metal kernels: `native_msl=`

On Metal, a kernel can carry a hand-written Metal Shading Language version that replaces the generated code;
the Python body stays the definition everywhere else (Vulkan, DX12, OpenCL, CUDA, `cpu:0`). The MSL source is
compiled by Metal as is (no translation, no bounds checks added), and runs like any kernel: `gs.batch`,
`gs.compile`, zero-copy inputs.

```python
SCALE_MSL = """#include <metal_stdlib>
using namespace metal;
kernel void gs_main(device const float* x [[buffer(0)]], device float* out [[buffer(1)]],
                    device const uint* P [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < P[0]) { out[i] = x[i] * 3.0f; }
}
"""

@gs.kernel(native_msl=SCALE_MSL)
def triple(x: gs.f32[:]) -> gs.f32[:]:
    return x * 3.0

assert np.asarray(triple(np.ones(10, np.float32)))[0] == 3.0
```

- The source starts with `#include <metal_stdlib>`; the entry point is `gs_main` (`main` is reserved in MSL).
- Buffers are `[[buffer(i)]]` in order: the input arrays, the outputs, then `gs_params` (one 32-bit word per
  scalar argument, then the hidden sizes: `n` for an element-wise kernel), then the f64 scalars if any.
- Threadgroups have `group=` threads (256 by default); the grid covers the output, as for the generated code
  (beyond 65,535 groups it is 2-D: group number `wid.x + wid.y * nwg.x`).
- This gives access to what WGSL lacks: simdgroup matrices in half and bfloat, and Metal 4 tensor operations
  (`MetalPerformancePrimitives`, `mpp::tensor_ops::matmul2d`), which use the matrix accelerators of recent
  Apple GPUs.
- `gs.matmul` uses them on Metal: Metal 4 `matmul2d` when the device compiles it (macOS 26) and the operands
  have a unit stride on one axis (f32 and bf16 operands, f32 result, or bf16 × bf16 → bf16); otherwise a
  simdgroup-matrix MSL kernel. `GPUSYNC_MPP=0` skips `matmul2d`, `GPUSYNC_MSL=0` goes back to the WGSL kernel,
  `GPUSYNC_MATMUL_RELAXED=1` lets `matmul2d` trade precision for speed (f32 products lose bits).

### Results of other shapes: `native_writes=`

All outputs of a kernel have the shape of its grid. Native code can also write, in place, array parameters
named in `native_writes=`: the caller passes arrays kept on the device (`gs.empty(shape, dtype)` allocates one
without filling it), and the call returns them after the outputs, with their own shapes. A fused kernel can so
produce a large result and a small one together (a row of attention probabilities and its product with the
values, a row of normalized values and the partial sums of a weight gradient) without a second pass over its
inputs.

```python
ROWSUM_T_MSL = """#include <metal_stdlib>
using namespace metal;
// bindings: x, t (written), y (output), gs_params = [n, m, row0, inrow, obase, threads]
kernel void gs_main(device const float* x [[buffer(0)]], device float* t [[buffer(1)]],
                    device float* y [[buffer(2)]], device const uint* P [[buffer(3)]],
                    uint i [[thread_position_in_grid]]) {
    if (i >= P[5]) { return; }
    const int n = int(P[0]), m = int(P[1]), r = int(i) + int(P[2]);
    device const float* row = x + (r - int(P[3])) * m;
    float s = 0.0f;
    for (int j = 0; j < m; j++) { s += row[j]; t[j * n + r] = row[j]; }
    y[i + P[4]] = s;
}
"""

@gs.kernel(group=32, native_msl=ROWSUM_T_MSL, native_writes=("t",))
def rowsum_t(x: gs.f32["n", "m"], t: gs.f32["m", "n"]) -> gs.f32["n"]:
    i = gs.index()            # the definition of the output; t is written by the native code only
    s = 0.0
    for j in range(x.shape[1]):
        s += x[i, j]
    return s

if gs.default_device().backend == "metal":
    x = np.random.rand(64, 5).astype(np.float32)
    y, t = rowsum_t(gs.nn.to_device(x), gs.empty((5, 64)))
    assert t.shape == (5, 64) and np.allclose(t, x.T) and np.allclose(y, x.sum(1), atol=1e-5)
```

- Only an indexed kernel (`gs.index()`, no `grid=`) with native code; elsewhere the call is refused, since the
  Python body cannot write these arrays. Their bindings take their place among the inputs, writable.
- The array passed is written in place when no other argument shares its memory (otherwise a copy is
  written); the result shares that memory.
- The native code indexes them whole: the engine may launch the grid in blocks of rows (`row0`), and the
  writes of each block go to their final place.
- In `gs.compile`, `gs.empty` takes its memory from the graph like any intermediate result, and the
  concurrent replay orders the kernels that read the written arrays after the one that writes them.
