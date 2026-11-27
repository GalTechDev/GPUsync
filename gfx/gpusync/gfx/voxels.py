"""Micro-voxel world (voxels of a few centimetres), generated, edited and ray traced on the GPU.

The world is cut into bricks of 8³ voxels (`kernels/kvoxel.py`): an empty brick or a brick of a single material
costs one integer; only the mixed bricks store their 512 voxels. Editing a few voxels changes the arrays in place on
the GPU (`gs.write`, `gs.atomic_*` with `out=`), without copying the world. The image comes from one ray per pixel
through the bricks, lit by the sun and the sky of a `SkyRenderer`."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

import gpusync as gs

from .kernels.k3d import upload_f32
from .kernels.kvoxel import (
    vox_classify,
    vox_edit_alloc,
    vox_edit_fill,
    vox_edit_sphere,
    vox_fill,
    vox_probe,
    vox_render,
)
from .procedural import sky_light

MATERIALS = ("air", "grass", "dirt", "stone", "sand", "snow", "wood", "leaves", "brick")
# Albedo of each material (linear RGB), index = material number
PALETTE = np.array(
    [
        (0.0, 0.0, 0.0),
        (0.20, 0.34, 0.09),
        (0.28, 0.19, 0.11),
        (0.36, 0.36, 0.38),
        (0.66, 0.58, 0.42),
        (0.86, 0.88, 0.92),
        (0.33, 0.21, 0.11),
        (0.10, 0.26, 0.07),
        (0.50, 0.19, 0.14),
    ]
)


@dataclass
class VoxelConfig:
    """Size in voxels (multiples of 8), voxel size and relief, in metres."""

    nx: int = 1024
    ny: int = 1024
    nz: int = 256
    voxel: float = 0.1
    seed: int = 1
    base_height: float = 10.0
    relief: float = 8.0
    scale: float = 40.0  # horizontal size of the largest hills
    dirt_depth: float = 0.6
    snow_height: float = 17.0
    headroom: float = 0.5  # extra stored bricks for edits, as a share of the generated ones


class VoxelWorld:
    """A voxel world on the GPU: `generate`, `edit_sphere`, `probe`, `render`."""

    def __init__(self, config: VoxelConfig | None = None, *, device: str | None = None) -> None:
        self.config = cfg = config or VoxelConfig()
        if cfg.nx % 8 or cfg.ny % 8 or cfg.nz % 8:
            raise ValueError("VoxelWorld: nx, ny and nz must be multiples of 8")
        if cfg.nx > 2048 or cfg.ny > 2048 or cfg.nz > 512:
            raise ValueError("VoxelWorld: at most 2048 × 2048 × 512 voxels (packed coordinates of the picked voxel)")
        self.device = device
        self.dims = np.array([cfg.nx // 8, cfg.ny // 8, cfg.nz // 8], dtype=np.int32)
        self.bricks = int(self.dims.prod())
        self._palette = upload_f32(_palette16(), device=device)
        self.generate()

    # ── Generation ──

    def _gen_params(self) -> np.ndarray:
        cfg, vs = self.config, self.config.voxel
        prm = np.zeros(16, dtype=np.float32)
        prm[0:3] = self.dims
        prm[3:9] = (cfg.seed, cfg.base_height / vs, cfg.relief / vs, cfg.scale / vs, cfg.dirt_depth / vs, cfg.snow_height / vs)
        return prm

    def generate(self) -> None:
        """Builds the world from the relief: brick classification, slot allocation, then the stored bricks."""
        dev, prm = self.device, self._gen_params()
        bricks = np.zeros(self.bricks, dtype=np.int32)
        self.index, counter, owner = vox_classify(bricks, prm, out=(np.full(self.bricks, -1, np.int32), np.zeros(1, np.int32), np.zeros(self.bricks, np.int32)), device=dev)
        self.stored = int(counter.numpy()[0])
        self.capacity = min(self.bricks, int(self.stored * (1.0 + self.config.headroom)) + 1024)
        self._counter = counter
        self.mat = vox_fill(owner, self.stored, prm, out=np.zeros(self.capacity * 128, np.uint32), device=dev)

    @property
    def size(self) -> np.ndarray:
        """Size of the world (m)."""
        return np.array([self.config.nx, self.config.ny, self.config.nz]) * self.config.voxel

    @property
    def memory(self) -> int:
        """Bytes used on the GPU by the world."""
        return self.bricks * 4 + self.capacity * 512

    def height(self, x: float, y: float) -> float:
        """Height of the ground (m) at `(x, y)`: the highest solid voxel of the column, read on the GPU."""
        vs = self.config.voxel
        i, j = int(x / vs), int(y / vs)
        col = self.probe((i, j, 0), (self.config.nz, 1, 1))[:, 0, 0]
        solid = np.flatnonzero(col)
        return float((solid[-1] + 1) * vs) if len(solid) else 0.0

    # ── Editing ──

    def edit_sphere(self, centre, radius: float, material: int) -> int:
        """Sets the voxels within `radius` (m) of `centre` (m) to `material` (0: removes them). Returns the number of
        bricks stored for the edit. The arrays change in place on the GPU."""
        vs, dev = self.config.voxel, self.device
        c = np.asarray(centre, dtype=np.float64) / vs
        r = radius / vs
        lo = np.floor((c - r) / 8.0).astype(np.int32)
        hi = np.floor((c + r) / 8.0).astype(np.int32)
        lo, hi = np.maximum(lo, 0), np.minimum(hi, self.dims - 1)
        span = (hi - lo + 1).astype(np.int32)
        if (span <= 0).any():
            return 0
        n = int(span.prod())
        before = self.stored
        self.index, self._counter, fresh = vox_edit_alloc(
            np.zeros(n, np.int32), lo, span, self.dims, int(material != 0),
            out=(self.index, self._counter, np.zeros(2 * n, np.int32)), device=dev,
        )  # fmt: skip
        self.stored = int(self._counter.numpy()[0])
        if self.stored > self.capacity:
            raise MemoryError(f"VoxelWorld: no room left for the edit ({self.stored} bricks for {self.capacity} slots)")
        if self.stored > before:
            self.mat = vox_edit_fill(fresh, self.capacity, out=self.mat, device=dev)
        words = int(span[0] * 8 * span[1] * 8 * span[2] * 2)
        centre4 = np.array([*c, r], dtype=np.float32)
        self.mat = vox_edit_sphere(np.zeros(words, np.int32), self.index, lo, span, self.dims, centre4, int(material), out=self.mat, device=dev)
        return self.stored - before

    # ── Queries ──

    def probe(self, origin, shape) -> np.ndarray:
        """Materials of a block of voxels `(z, y, x)` of `shape` starting at voxel `origin` (x, y, z)."""
        tpl = np.zeros(shape, dtype=np.int32)
        return vox_probe(tpl, self.index, self.mat, np.asarray(origin, np.int32), self.dims, device=self.device).numpy()

    # ── Rendering ──

    def render(self, sky, cam: np.ndarray, width: int, height: int, *, haze: float = 3000.0, light: dict | None = None) -> tuple:
        """`(r, g, b, cell, distance)`: radiance planes, to tone-map with `sky.tonemap`, the voxel seen by each pixel
        (`x | y << 11 | z << 22`, -1 for the sky) and its distance (m). `sky`: a `SkyRenderer` (sun, sky light);
        `light`: the light of a `DayCycle` (night, moon), otherwise the sun of `sky` by day."""
        if light is None:
            sun, e_sun, down, _ = sky_light(sky)
            light = {"dir": sun, "irradiance": e_sun, "down": down, "sky_scale": 1.0, "night_sky": np.zeros(3),
                     "night": 0.0, "sun_dir": sun, "sun_irradiance": e_sun, "moon_dir": -sun}  # fmt: skip
            light["ground"] = None
        # Light sent back by the terrain around (mean albedo ≈ 0.25), not by the dark ground of the sky model
        ground = 0.25 * (light["irradiance"] * max(light["dir"][2], 0.0) + math.pi * light["down"]) / math.pi
        prm = np.zeros(32, dtype=np.float32)
        prm[0:3] = self.dims
        prm[3] = self.config.voxel
        prm[4:7], prm[7:10], prm[10:13], prm[13:16] = light["dir"], light["irradiance"], light["down"], ground
        prm[16], prm[17], prm[18] = haze, 3000.0, light["sky_scale"]
        prm[19:22], prm[22] = light["night_sky"], light["night"]
        prm[23:26], prm[26:29], prm[29:32] = light["sun_dir"], light["sun_irradiance"], light["moon_dir"]
        tpl = getattr(self, "_tpl", None)
        if tpl is None or tpl.shape != (height, width):
            self._tpl = tpl = np.zeros((height, width), np.float32)
        return vox_render(
            tpl, self.index, self.mat, self._palette, sky._sky, upload_f32(np.asarray(cam, np.float32), device=self.device),
            upload_f32(prm, device=self.device), device=self.device,
        )  # fmt: skip


def _palette16() -> np.ndarray:
    p = np.zeros((16, 4), dtype=np.float32)
    p[: len(PALETTE), :3] = PALETTE
    return p


def picked(cell: int) -> tuple[int, int, int] | None:
    """Voxel coordinates packed by `VoxelWorld.render` (None for the sky)."""
    if cell < 0:
        return None
    return cell & 2047, (cell >> 11) & 2047, (cell >> 22) & 511
