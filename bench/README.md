# Benchmark: GPUsync against NumPy, pandas and PyTorch (CPU and GPU)

The same computations, written idiomatically in each library, timed on the same machine and checked against a
float64 reference. Latest report: [`results/apple-m5-pro/REPORT.md`](results/apple-m5-pro/REPORT.md).

```bash
.venv/bin/python bench/run.py            # every case, every library available (~5 minutes)
.venv/bin/python bench/run.py --quick    # small sizes (smoke test, < 1 minute)
.venv/bin/python bench/run.py --suites matmul,training --backends torch:mps,gpusync:metal:0
.venv/bin/python bench/run.py --interpreter   # also gpusync's CPU interpreter (cpu:0, very slow)
```

Needs `torch` and `pandas` (`pip install torch pandas matplotlib`); a library that is missing is skipped.

## Results on an Apple M5 Pro (2026-11-30)

GPUsync on Metal against PyTorch 2.15 on MPS, inputs on the GPU (full tables and charts in the report):

| | GPUsync vs PyTorch MPS |
|---|---|
| fused element-wise chains (`a·x + b`, `gelu(x·w + b)` as one `@gs.kernel`) | **×1.6 to ×2.1 faster** |
| top-5 of 16,384 × 1,000 logits | **×2.5 faster** |
| filtered sum, column arithmetic (10M rows) | on par |
| sums (16M+), softmax | ×1.2 to ×1.6 slower |
| f32 matmul (simdgroup matrices) | ×1.5 to ×2.1 slower |
| MLP training step (forward, backward, AdamW) | ×1.7 slower |
| attention | ×2.9 to ×4.3 slower (no fused attention yet) |
| bf16 matmul, 3 × 3 convolutions | ×3 to ×7 slower (wgpu's matrix units: f32 only) |
| group-by sum (f32 atomics: compare-and-swap loops on Metal) | ×7.7 slower |
| fixed cost of one small operation (36 µs vs 3.5 µs) | ×10 slower |

Against the CPU libraries, GPUsync on the GPU is faster everywhere above a few hundred thousand elements (and
pandas-style operations run 2 to 5 × faster than pandas on 10M rows), except for the fixed cost of tiny calls.

## Libraries

| Name | Device |
|---|---|
| `numpy`, `pandas` | CPU |
| `torch:cpu`, `torch:mps` (`torch:cuda` on NVIDIA) | CPU, GPU |
| `gpusync:<device>`: `metal:0`, `opencl:0`, `vulkan:0`, `cuda:0`… | every GPUsync device of the machine |

Each library runs in its own process (`worker.py`): no interference between PyTorch's MPS and GPUsync's Metal
queues, and each import cost stays out of the measurements.

## Suites

| Suite | Cases |
|---|---|
| `elementwise` | `a·x + b` (memory bandwidth), `gelu(x·w + b)` (a chain of operations) |
| `reduction` | sum of every element, softmax over rows, top-5 of logits |
| `matmul` | square products in f32 and bf16, attention `softmax(q kᵀ/√d) v` |
| `conv` | 3 × 3 convolutions of a CIFAR network (stem with stride 2, 64 → 64) |
| `training` | one MLP step: forward, backward, AdamW |
| `overhead` | one tiny operation: the fixed cost of a call |
| `dataframe` | column arithmetic, filtered sum, group-by sum, column statistics (pandas-style) |

For GPUsync, `default` is the computation written with the tensor layer (`x * 2.5 + b`, `gs.matmul`,
`gs.autograd`…) and `kernel` the same computation as one hand-written `@gs.kernel`, when that is the natural way
to write it (a fused chain, a filter).

## Method

- Inputs are generated once (NumPy), then placed on the device of the library: transfers are **not** timed
  (GPUsync's transfer engine has its own benchmarks in `tools/`).
- Two warm-up calls (compilation, caches), then batches of calls closed by a device synchronization
  (`torch.mps.synchronize()`, `gs.sync()`): the median time of one call over ≥ 5 batches and ≥ 0.4 s.
  Asynchronous GPUs are measured on their queue, not on the Python call.
- Every result is compared with a float64 NumPy reference (`check` column of `results.json`; ⚠ in the report
  if it differs beyond the case's tolerance). The 4096² products and the training step are not checked.
- `results.json` keeps every row (time, throughput, check, error); `report.py` rebuilds `REPORT.md` and the
  charts from it.

## Adding a case

A class in `cases.py` decorated with `@case`: `suite`, `name`, `sizes`, `data(size, rng)`, `ref(data)`, and one
method per library (`numpy`, `pandas`, `torch`, `gpusync`, `gpusync_kernel`) returning a function that runs one
iteration on inputs already placed on the device. A missing method means "no counterpart" in that library.
