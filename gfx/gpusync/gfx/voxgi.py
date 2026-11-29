"""Bounced light of a voxel world: one diffuse ray per pixel and frame from what the camera sees, denoised over
time and space (`kernels/kgi.py`).

    world.gi = VoxelGI(world)      # `world.render` then traces and denoises it

The ray carries the light of what it meets (sun with its shadow, a share of the sky) or of the sky itself: the
shadows of the sun are filled by the light of the lit ground and walls around (colour bleeding), the sky reaches what
is open to it (no more flat ambient light), and the sun's shadows get soft edges."""

from __future__ import annotations

import numpy as np

from .kernels.k3d import upload_f32
from .kernels.kgi import gi_compose, gi_filter, gi_temporal, gi_visible


class VoxelGI:
    """Settings and history of the bounced light. `frames`: most frames averaged; `passes`: spatial passes."""

    def __init__(self, world, *, frames: int = 24, passes: int = 2, sun_radius: float = 0.5, reach: int = 96) -> None:
        self.world, self.device = world, world.device
        self.frames, self.passes = frames, passes
        self.sun_radius = np.radians(sun_radius)  # soft shadows: the angular radius of the sun disc (degrees)
        self.reach = reach  # steps of the bounce ray (bricks crossed or voxels)
        self.tolerance, self.settle = 0.03, 6.0
        self.clamp = 3.0
        self.sparse = True  # a bounce ray in one pixel of four per frame (4 × cheaper; slower to settle)
        self.apart = True  # those rays traced by a kernel of their own (`kernels/kbounce.py`): no idle SIMD lanes
        self.frame = 0
        self.history = None
        self.prev = None
        self.prev_offset = (0.5, 0.5)
        world.gi = self

    def reset(self) -> None:
        self.history = None

    def shift(self, dx: int, dy: int, dz: int = 0) -> None:
        """The world moved by (dx, dy, dz) voxels through the land: the history is kept, the previous camera moved
        with it (the faces are matched by their direction and distance: they are the same faces). Wiping it would
        bring the raw noise of the bounced light back over the whole image at every move."""
        if self.prev is not None:
            vs = self.world.config.voxel
            self.prev = self.prev.copy()
            self.prev[0:3] -= np.array([dx, dy, dz], np.float32) * vs

    def params(self, prm: np.ndarray) -> None:
        self.sun = prm[7:10].copy()
        prm[48], prm[49], prm[50], prm[51] = 1.0, float(self.frame % 65536), self.sun_radius, float(self.reach)
        prm[52] = (2.0 if self.apart else 1.0) if self.sparse else 0.0
        # Brightest sample: a little above the sky light from above (scaled with the light of the hour)
        down = float(np.dot(prm[10:13], [0.2126, 0.7152, 0.0722]))
        sun = float(np.dot(prm[7:10], [0.2126, 0.7152, 0.0722]))
        prm[53] = max(self.clamp * (down + 0.05 * sun), 1e-4)

    def resolve(self, out, cam, offset) -> tuple:
        """`out`: the outputs of `vox_render`; returns `(r, g, b)` with the denoised bounced light added."""
        dev = self.device
        r, g, b, cell, dist, gr, gg, gb, mr, mg, mb, face, sunk = out
        vis = gi_visible(sunk, device=dev)
        hh, ww = dist.shape
        cam32 = np.asarray(cam, np.float32)
        if self.history is None or self.history[0].shape != (hh, ww):
            z = np.zeros((hh, ww), np.float32)
            self.history = (z, z, z, np.full((hh, ww), 1e30, np.float32), np.full((hh, ww), -1, np.int32), z, z)
            valid = 0.0
        else:
            valid = 1.0
        prev = self.prev if self.prev is not None else cam32
        tpl = getattr(self, "_tpl", None)
        if tpl is None or tpl.shape != (hh, ww):
            self._tpl = tpl = np.zeros((hh, ww), np.float32)
        prm = np.array([offset[0], offset[1], self.prev_offset[0], self.prev_offset[1], valid, self.frames, 0, 0], np.float32)
        ar, ag, ab, count, av = gi_temporal(tpl, gr, gg, gb, vis, dist, face, *self.history, upload_f32(cam32, device=dev),
                                            upload_f32(prev, device=dev), prm, device=dev)  # fmt: skip
        self.history = (ar, ag, ab, dist, face, count, av)
        self.prev, self.prev_offset = cam32, tuple(offset)
        fr, fg, fb, fv = ar, ag, ab, av
        fprm = np.array([self.tolerance, self.settle, 0, 0], np.float32)
        for k in range(self.passes):
            fr, fg, fb, fv = gi_filter(fr, fg, fb, fv, dist, face, count, 1 << k, fprm, device=dev)
        self.frame += 1
        return gi_compose(r, g, b, mr, mg, mb, fr, fg, fb, sunk, fv, np.array([*self.sun, 0.0], np.float32), device=dev)
