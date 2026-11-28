"""Free voxel objects: blocks of voxels with their own position and rotation, not tied to the grid of the world.

Near the camera, each tuft of grass, flowers or ferns (a stack of plant voxels in a column) leaves the grid and
becomes such a block: it tilts in the wind as a rigid whole around its foot, its cubes staying square and passing
over into the cells next to it, and its shadow tilts with it. Beyond the window the plants of the grid stand still
(the tilt fades out with the distance).

    objects = VoxelObjects(world)          # made by `VoxelWorld` when its plants sway
    objects.update(camera_position)        # each frame, before rendering: the pose of every tuft
    world.render(...)                      # traces them (`objects.buffer`)

The tufts are read back from the grid when the window moves, when the world is edited, and every second (fire,
falling sand)."""

from __future__ import annotations

import numpy as np

from .kernels.k3d import upload_f32, upload_i32

from .kernels.kvoxobj import HEADER, RECORD, SLOTS, obj_clear, obj_extract, obj_tufts


class VoxelObjects:
    """The window of free tufts around the camera: `size` columns on a side (28.8 m at 10 cm; the tilt fades out by
    12 m, beyond which the plants of the grid, standing still, look the same)."""

    def __init__(self, world, size: int = 288, refresh: float = 1.0) -> None:
        self.world = world
        self.size = size - size % 4
        self.cells = self.size // 4
        self.refresh = refresh
        self.origin = None  # corner of the window (voxels)
        self.dirty = True
        self._last = -1e9
        n_cells = self.cells * self.cells
        self.cell_base = HEADER
        self.object_base = HEADER + n_cells * (3 + SLOTS)
        dev = world.device
        self.buffer = upload_i32(np.zeros(self.object_base + self.size * self.size * RECORD, np.int32), device=dev)
        self._cols = np.zeros(self.size * self.size, np.int32)
        self._cells = np.zeros(n_cells, np.int32)
        self._tufts = None
        # Tilt and rate of each tuft (a damped spring), carried from frame to frame
        self.state = upload_f32(np.zeros(self.size * self.size * 2, np.float32), device=dev)
        self._spare = upload_f32(np.zeros(self.size * self.size * 2, np.float32), device=dev)
        self._state_ok = False
        self._shift = np.zeros(2, np.int32)
        self._time = None

    def shift(self, dx: int, dy: int, dz: int = 0) -> None:
        """The world moved by (dx, dy) voxels through the land: the window is where it was in the land (the tufts keep
        their swing), read again (the strip that came in)."""
        if self.origin is not None:
            self.origin = (self.origin - np.array([dx, dy])).astype(np.int32)
        self.dirty = True

    def _header(self) -> np.ndarray:
        return np.array([self.size, self.cells, SLOTS, self.origin[0], self.origin[1], self.cell_base, self.object_base, RECORD], np.int32)

    def update(self, eye) -> None:
        """Moves the window under the camera (in steps of 1.6 m), reads the tufts again if needed, poses them."""
        w = self.world
        vs = w.config.voxel
        step = 16
        centre = np.floor(np.asarray(eye[:2], float) / vs / step).astype(int) * step
        origin = centre - self.size // 2
        if self.origin is None or (np.asarray(origin) != self.origin).any():
            if self.origin is not None:
                self._shift += (origin - self.origin).astype(np.int32)
            self.origin = origin.astype(np.int32)
            self.dirty = True
        if w.time - self._last > self.refresh or w.time < self._last:
            self.dirty = True
        hdr = self._header()
        if self.dirty or self._tufts is None:
            self._tufts = obj_extract(self._cols, w.index, w.mat, w.dims, hdr, device=w.device)
            self.dirty = False
            self._last = w.time
        self.buffer = obj_clear(self._cells, hdr, out=self.buffer, device=w.device)
        prm = np.zeros(16, np.float32)
        prm[0] = w.time
        prm[1:3] = w.wind
        prm[3] = vs
        # The camera stays within a step of the middle: the tilt is gone a little before the nearest edge
        prm[4:6] = np.asarray(eye[:2], float)
        prm[6] = (self.size // 2 - step - 4) * vs
        # Time step of the springs (none when time stands still or goes back: a reload, a jump)
        dt = 0.0 if self._time is None else w.time - self._time
        if dt < 0.0 or dt > 1.0:
            self._state_ok = False
        prm[7] = max(dt, 0.0)
        prm[8:10] = self._shift
        prm[10] = 1.0 if self._state_ok else 0.0
        old = self.state
        self.buffer, self.state = obj_tufts(*self._tufts, old, hdr, prm, out=(self.buffer, self._spare), device=w.device)
        self._spare = old  # two buffers, one read and one written, swapped each frame
        self._time, self._state_ok = w.time, True
        self._shift[:] = 0

    def count(self) -> int:
        """Tufts in the window (read back: for tests)."""
        foot = self._tufts[0].numpy()
        return int(((foot >> 16) > 0).sum())
