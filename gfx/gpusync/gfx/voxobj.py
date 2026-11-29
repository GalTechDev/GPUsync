"""Free voxel objects: blocks of voxels with their own position and rotation, not tied to the grid of the world.

Near the camera, each tuft of grass, flowers or ferns (a stack of plant voxels in a column) leaves the grid and
becomes such a block: it tilts in the wind as a rigid whole around its foot, its cubes staying square and passing
over into the cells next to it, and its shadow tilts with it. Beyond the window the plants of the grid stand still
(the tilt fades out with the distance).

    objects = VoxelObjects(world)          # made by `VoxelWorld` when its plants sway
    objects.update(camera_position)        # each frame, before rendering: the pose of every tuft
    world.render(...)                      # traces them (`objects.buffer`)

The tufts are read back from the grid when the window moves, when the world is edited, and every second (fire,
falling sand).

Models: blocks of voxels made once (`add_model`) and placed anywhere each frame with any rotation (`placed`): the
parts of the animals (`voxanimals.py`). They are listed in a grid of their own, wider and coarser than the tufts'
window (154 m around the camera, cells of 1.6 m)."""

from __future__ import annotations

import numpy as np

from .kernels.k3d import upload_f32, upload_i32

from .kernels.kvoxobj import HEADER, RECORD, SLOTS, obj_clear, obj_extract, obj_models, obj_put_words, obj_tufts


class VoxelObjects:
    """The window of free tufts around the camera: `size` columns on a side (28.8 m at 10 cm; the tilt fades out by
    12 m, beyond which the plants of the grid, standing still, look the same)."""

    def __init__(self, world, size: int = 128, refresh: float = 1.0) -> None:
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
        # After the tufts: up to MODELS models placed (animals' bodies and legs, …), the cells of their own wider grid
        # (MODEL_CELLS² cells of MODEL_CELL voxels around the camera), then their voxels
        self.model_cell_base = self.object_base + (self.size * self.size + self.MODELS) * RECORD
        self.model_base = self.model_cell_base + self.MODEL_CELLS**2 * (3 + self.MODEL_SLOTS)
        self.model_origin = np.zeros(2, np.int32)
        self._model_box = [0, 0, 0, 0, 0, 0]  # x0 y0 x1 y1 z0 z1 of all the models placed (voxels)
        dev = world.device
        self.buffer = upload_i32(np.zeros(self.model_base + self.MODEL_WORDS, np.int32), device=dev)
        self.models: list = []  # (first word, size x y z) of each model
        self._model_top = 0
        self.placed: list = []  # this frame: (model, corner (voxels), rotation 3 × 3[, size of its voxels: 1 or finer])
        self.bodies: list = []  # the same, for the falling pieces (`voxsim.py`)
        self._cols = np.zeros(self.size * self.size, np.int32)
        self._cells = np.zeros(n_cells + self.MODEL_CELLS**2, np.int32)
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

    MODELS = 512  # models placed at once
    MODEL_CELLS = 96  # the models' grid: cells on a side (154 m at 10 cm)
    MODEL_CELL = 16  # voxels on a side of a cell
    MODEL_SLOTS = 24  # models listed in a cell
    MODEL_WORDS = 1 << 20  # their voxels (four to a word): kept ones from the start, passing ones from the end

    def add_model(self, voxels: np.ndarray, *, passing: bool = False) -> int:
        """A block of voxels (materials, `(z, y, x)`, 0 air) to place as a free object (`placed`): its number.
        `passing`: for a while only (a falling piece): its room is taken back by `clear_passing`. None: no room."""
        v = np.ascontiguousarray(voxels, np.uint8)
        flat = v.reshape(-1)
        flat = np.concatenate([flat, np.zeros((-len(flat)) % 4, np.uint8)])
        words = flat.view(np.uint32).astype(np.int64).astype(np.int32) if flat.size else np.zeros(1, np.int32)
        bottom = getattr(self, "_passing_bottom", self.MODEL_WORDS)
        if self._model_top + len(words) > bottom:
            if passing:
                return None
            raise ValueError("VoxelObjects: no room left for models")
        at = bottom - len(words) if passing else self._model_top
        self.buffer = obj_put_words(words, int(self.model_base + at), out=self.buffer, device=self.world.device)
        self.models.append((at, (v.shape[2], v.shape[1], v.shape[0])))
        if passing:
            self._passing_bottom = at
        else:
            self._model_top += len(words)
        return len(self.models) - 1

    def clear_passing(self) -> None:
        """The room of the passing models back (when none is placed any more)."""
        self._passing_bottom = self.MODEL_WORDS

    def _header(self) -> np.ndarray:
        return np.array([self.size, self.cells, SLOTS, self.origin[0], self.origin[1], self.cell_base, self.object_base, RECORD,
                         self.model_base, len(self.placed) + len(self.bodies), self.model_origin[0], self.model_origin[1], self.MODEL_CELLS,
                         self.model_cell_base, self.MODEL_CELL, self.MODEL_SLOTS, *self._model_box, 0, 0], np.int32)  # fmt: skip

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
        placed = list(self.placed) + list(self.bodies)
        # The box holding every model placed (voxels): rays that miss it skip the models' grid
        if placed:
            pts = []
            for entry in placed[: self.MODELS]:
                model, corner, rot = entry[:3]
                size = np.array(self.models[model][1], float) * (entry[3] if len(entry) > 3 else 1.0)
                cc = np.array([[a, b, c] for a in (0, size[0]) for b in (0, size[1]) for c in (0, size[2])])
                pts.append(np.asarray(corner, float) + cc @ np.asarray(rot, float).T)
            pts = np.concatenate(pts)
            lo, hi = np.floor(pts.min(0)) - 1, np.ceil(pts.max(0)) + 1
            box = [int(lo[0]), int(lo[1]), int(hi[0]), int(hi[1]), int(lo[2]), int(hi[2])]
        else:
            box = [0, 0, 0, 0, 0, 0]
        self._model_box = box
        mc = self.MODEL_CELL
        self.model_origin = (np.floor(np.asarray(eye[:2], float) / vs / mc).astype(int) - self.MODEL_CELLS // 2) * mc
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
        # The models placed this frame (and a record of size 0 where one was last frame and is not now)
        placed = list(self.placed) + list(self.bodies)
        n = max(len(placed), getattr(self, "_placed_last", 0))
        if n:
            prm = np.zeros((min(n, self.MODELS), 20), np.float32)
            for k, entry in enumerate(placed[: self.MODELS]):
                model, corner, rot = entry[:3]
                word, size = self.models[model]
                prm[k, 0:3] = corner
                prm[k, 3:12] = np.asarray(rot, np.float32).reshape(-1)
                prm[k, 12:15] = size
                prm[k, 15] = word
                prm[k, 16] = entry[3] if len(entry) > 3 else 1.0
            self.buffer = obj_models(prm, hdr, out=self.buffer, device=w.device)
        self._placed_last = len(placed)

    def count(self) -> int:
        """Tufts in the window (read back: for tests)."""
        foot = self._tufts[0].numpy()
        return int(((foot >> 16) > 0).sum())
