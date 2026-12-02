# Tensors on the GPU

A `gs.Array` that is still on the device can be sliced, reshaped, combined and reduced **without leaving the
GPU**: every operation below is a GPUsync kernel (generated for the rank and the types of the call, compiled once)
and returns a new `gs.Array`. Read the result with `np.asarray(r)` or `r.numpy()` when needed.

```python
import numpy as np
import gpusync as gs

@gs.kernel
def scale(x: gs.f32[:], k: gs.f32) -> gs.f32[:]:
    return x * k

x = scale(np.random.rand(8, 32, 32).astype(np.float32), 2.0)   # a result on the device
y = (x - x.mean(axis=0)) / (x.std(axis=0) + 1e-5)              # broadcasting, reductions: on the GPU
assert isinstance(y, gs.Array) and y.shape == (8, 32, 32)
```

## Views

Basic indexing gives a **view**: the same memory, read through an offset and strides — no copy. `y.T`,
`y.transpose(…)`, `y.reshape(…)` (when the memory allows it) and `y.broadcast_to(shape)` are views too. A view can
be passed to a kernel (it is then copied once into its own memory) or to `gs.matmul`.

```python
crop = x[:, 4:28, 4:28]        # view
flip = x[..., ::-1]            # horizontal mirror, view
rows = x.reshape(8, -1)        # view (contiguous memory)
assert crop.shape == (8, 24, 24) and rows.shape == (8, 1024)
assert x[2, 3, 4] == np.asarray(x)[2, 3, 4]      # a full integer index reads one value
```

## Element-wise operations, broadcasting

`+ - * / // % **`, `-y`, `abs(y)`, and the ufuncs `np.exp`, `exp2`, `log`, `log2`, `log1p`, `expm1`, `sqrt`,
`square`, `reciprocal`, `sin`, `cos`, `tan`, `tanh`, `floor`, `ceil`, `maximum`, `minimum`, `arctan2` run on the
device, with NumPy's broadcasting and type rules — except that float64 appears only if an operand is float64
(`int32 / int32` gives f32). With 16-bit types, the computation is in f32 and the result is rounded to the type.
`gs.where(cond, a, b)` selects; `y.astype(gs.bf16)` converts. Operations on bf16 arrays need `ml_dtypes`
(`pip install gpusync[bf16]`): without it a bf16 array is a plain `uint16` array and is computed as integers. Comparisons (`y > 0`) are computed on the host
(NumPy booleans: there are no booleans in kernels).

## Reductions

`y.sum`, `mean`, `max`, `min`, `argmax`, `argmin`, `norm` (L2), `std` take `axis=` (an axis, a tuple, or `None` for
all) and `keepdims=`. One thread per output value; with few outputs and many values, a first pass of coalesced
partial results, then a second one. `argmax` / `argmin` return int32 (flattened index with `axis=None`), the first
index on ties. `gs.topk(y, k, axis=-1, largest=True)` gives the k best values and their indices (top-5).

```python
logits = scale(np.random.randn(64, 100).astype(np.float32), 1.0)
pred = logits.argmax(axis=1)                  # top-1
_, top5 = gs.topk(logits, 5)                  # top-5, best first
assert pred.shape == (64,) and top5.shape == (64, 5)
assert np.array_equal(np.asarray(top5)[:, 0], np.asarray(pred))
```

## Assembly and indexing

| | |
|---|---|
| `gs.cat(arrays, axis)`, `gs.stack(arrays, axis)` | concatenation, stacking |
| `gs.pad(y, widths, mode="constant", value=0)` | modes `"constant"`, `"reflect"` (mirror, as NumPy), `"edge"` |
| `gs.take(y, indices, axis=0)` | rows (or slices) by index: embeddings, `y[labels]` |
| `gs.gather(y, axis, index)` | `torch.gather` / `np.take_along_axis` (out-of-range index: 0) |
| `gs.scatter_add(y, axis, index, src)`, `gs.scatter(...)` | a copy of `y` with `src` added (atomically) / written at the indices |
| `gs.one_hot(labels, n)` | (…, n) array of 0 and 1 |
| `gs.broadcast_to(y, shape)`, `gs.where`, `gs.norm` | |
| `gs.empty(shape, dtype=gs.f32)` | an array on the device, not filled: the destination of a kernel's [`native_writes=`](kernels.md#results-of-other-shapes-native_writes) |

```python
img = scale(np.random.rand(4, 3, 32, 32).astype(np.float32), 1.0)
padded = gs.pad(img, ((0, 0), (0, 0), (4, 4), (4, 4)), "reflect")   # CIFAR augmentation
crops = padded[:, :, 2:34, 5:37]                                     # random crop: a view
assert crops.shape == (4, 3, 32, 32)
onehot = gs.one_hot(np.array([3, 0, 9, 1]), 10)
assert np.asarray(onehot).sum() == 4
```

## Writing into an array

`y[key] = value` writes on the device, in place, with basic indexing (integers, slices, `...`); `value` (a number,
an array or a `gs.Array`) is broadcast to the region. The array gets a new buffer holding the old content outside
the region: its views see the change. With advanced indexing (arrays as indices), the write is done on the host.
Write through the base array, not into a view (`y[1:, 0] = v`, not `y[1:][:, 0] = v`).

```python
y = scale(np.zeros((4, 6), np.float32), 1.0)
y[1:3, ::2] = 5.0
y[0] = np.arange(6, dtype=np.float32)
assert np.asarray(y)[2, 4] == 5.0 and np.asarray(y)[0, 5] == 5.0
```

Cost to keep in mind: a write rewrites the whole array (one pass), and every operation is a kernel launch (a few
tens of µs): fuse long chains into one kernel of your own when it matters.
