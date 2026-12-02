# Training a network

`gs.nn` (layers), `gs.optim` (AdamW, clipping, EMA, schedules, checkpoints) and `gs.augment` (augmentation on the
GPU) are built on [`gs.autograd`](autograd.md) and [the tensor layer](tensors.md): a whole training loop runs on
the GPU, the data being sent once.

```python
import numpy as np
import gpusync as gs

nn, A, O, aug = gs.nn, gs.autograd, gs.optim, gs.augment
gen = gs.Generator(seed=0)          # initialization, DropPath
data_gen = gs.Generator(seed=1)     # augmentation

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(3, 32, 3, stride=2, padding=1, generator=gen)   # 32×32 → 16×16
        self.norm = nn.GroupNorm(8, 32)
        self.drop = nn.DropPath(0.1, gen)
        self.mix = nn.Conv2d(32, 32, 3, padding=1, generator=gen)
        self.head = nn.Linear(32, 10, generator=gen)

    def forward(self, x):
        h = A.gelu(self.norm(self.stem(x)))
        h = h + self.drop(A.gelu(self.mix(h)))
        return self.head(A.mean(h, axis=(2, 3)))

model = Net()
opt = O.AdamW(O.param_groups(model, weight_decay=0.05), lr=2e-3)    # no decay for biases and norms
ema = O.EMA(model, decay=0.99)

images = np.random.default_rng(0).random((64, 3, 32, 32), dtype=np.float32)
labels = np.arange(64) % 10
steps = 4
for step in range(steps):
    opt.lr = O.cosine(step, steps, 2e-3, warmup=1)                     # schedule computed on the host
    x = aug.random_crop_flip(images, data_gen, padding=4)              # reflect pad, crop, mirror
    x = aug.autoaugment(x, data_gen)                                   # CIFAR-10 policy
    x, target = aug.mixup_cutmix(x, labels, 10, data_gen)              # soft targets
    loss = A.cross_entropy(model(x), target)
    opt.zero_grad()
    loss.backward()
    opt.step(max_grad_norm=1.0)                                        # clipping fused into the update
    ema.update()

O.save_checkpoint("ckpt.npz", step=steps, model=model, ema=ema, optimizer=opt,
                  generators={"model": gen, "data": data_gen})
with ema.applied():
    top1, top5 = nn.evaluate(model, images, labels, batch_size=32, flip_tta=True)
assert 0.0 <= top1 <= top5 <= 1.0
```

## Layers and blocks (`gs.nn`)

| | |
|---|---|
| `Module`, `Parameter`, `Sequential`, `ModuleList` | `named_parameters()`, `train()` / `eval()`, `to(device, dtype)`, `state_dict()` / `load_state_dict()` |
| `Linear`, `Conv2d` | PyTorch layouts and default initializations |
| `GroupNorm`, `LayerNorm`, `RMSNorm` | |
| `GELU`, `SiLU`, `ReLU`, `SwiGLU` | `SwiGLU`: (SiLU(x W₁ᵀ) ⊙ x W₂ᵀ) W₃ᵀ |
| `DropPath(p, generator)` | stochastic depth, one Philox draw per sample and step |
| `MultiHeadAttention(dim, heads)`, `rope_2d(x, coords)` | self-attention, 2-D rotary positions (rows on half of the features, columns on the other) |
| `newton_schulz(g, steps=5)` | orthogonalization of each matrix (Muon's quintic iteration), differentiable |
| `trunc_normal`, `kaiming_normal`, `kaiming_uniform`, `orthogonal` | initializations on the host, reproducible with a `gs.Generator` (orthogonal: QR by NumPy, once) |
| `save(module, path)`, `load(path, module)` | weights in a `.npz` file (16-bit weights kept as such) |
| `accuracy(logits, labels, topk)`, `evaluate(model, x, y, flip_tta=)` | top-1 / top-5, mirror test-time augmentation |

## Optimization (`gs.optim`)

- `AdamW(params_or_groups, lr, betas, eps, weight_decay)`: one fused kernel per parameter (weights, m, v; moments
  in f32). `param_groups(model, wd)` puts biases and normalization weights (fewer than 2 dimensions) without decay.
  `opt.lr = …` for a schedule; `step(max_grad_norm=…)` clips by the global norm inside the update.
- `clip_grad_norm(params, max)`, `global_norm(arrays)`: the norm is reduced on the GPU, never read back unless asked.
- `EMA(model, decay)`: `update()` after each step, `with ema.applied():` to evaluate with the averages.
- `cosine(step, total, base, warmup, min_lr)`.
- `gs.compile(fn)` on forward + loss + backward (weights and masks as arguments, the optimizer outside) replays
  the step without its Python cost: see [Results](results.md#capture-once-replay-gs-compile).
- `save_checkpoint(path, step=, model=, ema=, optimizer=, generators=, extra=)` / `load_checkpoint(...)`: everything
  to resume a training — resuming gives bit-for-bit the same weights as an uninterrupted run.

## Augmentation (`gs.augment`)

On batches (N, C, H, W) in [0, 1], every draw from a `gs.Generator`:

- `random_crop_flip(x, gen, padding=4, mode="reflect")`: crop after padding, horizontal mirror, one kernel;
- `autoaugment(x, gen)`: the AutoAugment CIFAR-10 policy (25 sub-policies; rotate, shear, translate with nearest
  interpolation; posterize, solarize, equalize, auto-contrast, brightness, contrast, sharpness, color, invert) — the
  same distribution as torchvision, not bit for bit;
- `mixup_cutmix(x, labels, classes, gen, mixup_alpha=0.8, cutmix_alpha=1.0, switch_prob=0.5, label_smoothing=0)`:
  timm's batch mode, soft targets for `cross_entropy`.
- `Pipeline(classes, gen, mix_gen, size=(H, W), mean=…, std=…)`: the three above in a captured training step.
  `draw(idx, labels[idx])` makes every random choice on the host (two small arrays and the soft targets),
  `apply(images, p, f)` runs a fixed sequence of kernels on the device (gather of `images[idx]`, crop and mirror,
  both AutoAugment stages, MixUp / CutMix, normalization). Inside `gs.compile`, pass `p` and `f` as arguments:
  each replay augments with new draws. Same draws, same images as the three functions with the same generators.
  `per_batch=True`: one crop, mirror and AutoAugment sub-policy for the whole batch, AutoAugment first, as
  torchvision.transforms.v2 applied to a batch tensor.

```python
pipe = aug.Pipeline(10, gs.Generator(1), gs.Generator(2), size=(32, 32))
dataset = gs.nn.to_device(images)                              # the training set, kept on the device
if gs.default_device().backend in ("metal", "vulkan", "dx12"):
    batch = gs.compile(lambda p, f: pipe.apply(dataset, p, f))
    for _ in range(3):
        idx = np.random.default_rng().integers(0, len(images), 16)
        p, f, target = pipe.draw(idx, labels[idx])             # host: draws and soft targets
        x = batch(p, f)                                        # device: replay with these draws
    assert x.shape == (16, 3, 32, 32) and target.shape == (16, 10)
```
