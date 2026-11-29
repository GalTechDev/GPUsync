"""Light volume of a voxel world: glow of lamps, lava and fire on what surrounds them, and the sky light that does not
reach caves and the floor of a forest (`kernels/kvoxlight.py`).

    light = VoxelLight(world)          # the world's `render` then reads it
    light.update(camera_position)      # each frame: the window follows the camera"""

from __future__ import annotations

import numpy as np

from .kernels.k3d import upload_f32
from .kernels.kvoxlight import vl_gather, vl_spread


class VoxelLight:
    """A window of `size` × `size` cells of 4 voxels (0.4 m at 10 cm; by default 51 m wide) around the camera, over the
    whole height of the world."""

    def __init__(self, world, *, size: int | None = None, height: int | None = None, steps: int = 2, regather: int = 12) -> None:
        # 51 m of window whatever the voxel size, 38 m high around the camera (the light far above or below does not
        # reach what it sees: beyond, neutral light)
        size = size or int(round(128 * 0.1 / world.config.voxel / 8)) * 8
        height = min(height or int(round(96 * 0.1 / world.config.voxel / 8)) * 8, int(world.dims[2]) * 2)
        self.world, self.device = world, world.device
        self.size, self.steps, self.regather = size, steps, regather
        self._gathered, self._key = None, None
        self.shape = (height, size, size)
        self.origin = None
        self.planes = None
        self.decay, self.sky_side, self.gain = 0.72, 0.75, 1.0
        # How the volume enters the image: gain of the glow, weight of the sky light on the ambient light
        self.lantern, self.lantern_power = None, 1.5  # a carried light: its position (m), or None; its brightness
        self.lantern_in_volume = False
        self.glow, self.occlusion = 3.0, 0.95  # (closed caves keep 5 % of the sky: their glowing walls light them)
        self._tpl = np.zeros(self.shape, np.float32)
        world.light = self

    def shift(self, dx: int, dy: int, dz: int = 0) -> None:
        """The world moved by (dx, dy, dz) voxels (whole windows of 8 cells): the volume is where it was in the land."""
        if self.origin is not None:
            self.origin = self.origin - np.array([dx // 4, dy // 4, dz // 4], np.int32)
        self._gathered = None

    def update(self, position) -> None:
        """Gathers the emission and the blocking (again only when the world changed, the window moved, or every
        `regather` frames: fire), then propagates `steps` times (the values settle over a few frames)."""
        w, dev = self.world, self.device
        vs = w.config.voxel
        c = (np.asarray(position[:3]) / vs / 4).astype(int)
        top = int(w.dims[2]) * 2 - self.shape[0]
        # Vertically: the camera at 5/12 of the window (a position without height: from the bottom of the world)
        oz = min(max((c[2] - self.shape[0] * 5 // 12) // 8 * 8, 0), top) if len(c) > 2 else 0
        origin = np.array([(c[0] - self.size // 2) // 8 * 8, (c[1] - self.size // 2) // 8 * 8, oz], np.int32)
        if self.planes is None:
            sky = np.ones(self.shape, np.float32)
            zero = np.zeros(self.shape, np.float32)
            self.planes = tuple(upload_f32(a, device=dev) for a in (zero, zero, zero, sky))
            shift = np.zeros(3, np.int32)
        else:
            shift = (origin - self.origin).astype(np.int32)
        self.origin = origin
        self._frames = getattr(self, "_frames", 0) + 1
        key = (tuple(origin), w.version)
        moved = self._gathered is None or key != self._key
        self._still = 0 if moved or shift.any() else getattr(self, "_still", 0) + 1
        if moved or self._frames % self.regather == 0:
            self._gathered = vl_gather(self._tpl, w.index, w.mat, w._palette, w.dims, origin, device=dev)
            self._key = key
            self._roof = self._roof_map(origin)
        # (once settled, with nothing changed: spread one frame in three, enough for the flicker of the flames)
        if self._still > 30 and self._frames % 3 != 0 and self.lantern is None:
            return
        prm = np.array([self.decay, self.sky_side, self.gain, 0.0, 0, 0, 0, 0], np.float32)
        if self.lantern is not None and self.lantern_in_volume:
            # (the lantern as a light of the volume, spread like the glow of a lamp; by default it is a point light of
            # the rendering instead, `voxels.render`)
            cell = (np.asarray(self.lantern[:3]) / vs / 4).astype(int) - origin
            if (cell >= 0).all() and (cell < np.array([self.size, self.size, self.shape[0]])).all():
                prm[3], prm[4:7] = self.lantern_power, cell
        for k in range(self.steps):
            self.planes = vl_spread(*self._gathered, *self.planes, self._roof, shift if k == 0 else np.zeros(3, np.int32), prm, device=dev)

    def _roof_map(self, origin) -> np.ndarray:
        """Whether the sky comes down into each column of the window from above it: not where the ground rises
        above the window's top (deep in a cave, a mine), from the world's height map (1: open, 0: covered)."""
        w = self.world
        n = self.size
        hm = getattr(w, "heightmap", None)
        if hm is None:
            return np.ones((n, n), np.float32)
        vs = w.config.voxel
        top = (origin[2] + self.shape[0]) * 4 * vs
        x0, y0 = origin[0] * 4, origin[1] * 4
        ys = np.clip(np.arange(y0, y0 + n * 4), 0, hm.shape[0] - 1)
        xs = np.clip(np.arange(x0, x0 + n * 4), 0, hm.shape[1] - 1)
        cell = hm[np.ix_(ys, xs)].reshape(n, 4, n, 4).max((1, 3))
        return (cell <= top).astype(np.float32)

    def render_params(self, prm: np.ndarray) -> None:
        prm[34:37] = self.origin
        prm[37], prm[38] = self.glow, self.occlusion
