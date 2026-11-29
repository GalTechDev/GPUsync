"""Half-resolution rendering of a voxel world, rebuilt at full resolution over time (`kernels/kupscale.py`).

    up = TemporalUpscaler()
    r, g, b, cell, dist = up.render(world, sky, cam, width, height, light=light)   # as `world.render`"""

from __future__ import annotations

import numpy as np

from .kernels.k3d import upload_f32
from .kernels.kupscale import tu_resolve

# Where the sample sits in its 2 × 2 block, frame after frame (each pixel once every four frames)
PATTERN = ((0, 0), (1, 1), (1, 0), (0, 1))


class TemporalUpscaler:
    """A quarter of the rays per frame; the image of a still camera is whole again after four frames."""

    def __init__(self, *, device: str | None = None) -> None:
        self.device = device
        self.frame = 0
        self.history = None
        self.prev = None

    def reset(self) -> None:
        """Forget the past images (a cut: teleport, new world)."""
        self.history = None

    def render(self, world, sky, cam, width: int, height: int, **kw) -> tuple:
        jx, jy = PATTERN[self.frame % 4]
        hw, hh = width // 2, height // 2
        # A world with a coarse ring around it renders both
        src = world.landscape if getattr(world, "landscape", None) is not None else world
        r, g, b, cell, dist = src.render(sky, cam, hw, hh, jitter=(0.25 + 0.5 * jx, 0.25 + 0.5 * jy), **kw)
        if self.history is None or self.history[0].shape != (height, width):
            zero = np.zeros((height, width), np.float32)
            self.history = (zero, zero, zero, np.full((height, width), 1e30, np.float32))
            valid = 0.0
        else:
            valid = 1.0
        tpl = getattr(self, "_tpl", None)
        if tpl is None or tpl.shape != (height, width):
            self._tpl = tpl = np.zeros((height, width), np.float32)
        cam32 = np.asarray(cam, np.float32)
        prev = self.prev if self.prev is not None else cam32
        still = float(np.array_equal(prev, cam32))
        self.still_frames = (getattr(self, "still_frames", 0) + 1) if still > 0.5 and valid > 0.5 else 0
        out = tu_resolve(tpl, r, g, b, dist, cell, *self.history, upload_f32(cam32, device=self.device),
                         upload_f32(prev, device=self.device), np.array([jx, jy, valid, still, self.still_frames, 0, 0, 0], np.float32),
                         device=self.device)  # fmt: skip
        self.history = out[:4]
        self.prev = cam32
        self.frame += 1
        return out[0], out[1], out[2], out[4], out[3]
