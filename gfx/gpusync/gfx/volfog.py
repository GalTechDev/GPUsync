"""Volumetric light in the air of a voxel world: shafts of sunlight through the crowns and into caves, the shadow of
the land in the haze, a misty morning that glows toward the sun (`kernels/kvolfog.py`).

    fog = VolumetricFog(world)
    rgb = fog.apply(rgb, dist, cam, light)     # after the water and the clouds, instead of `HeightFog`"""

from __future__ import annotations

import math

import numpy as np

from .kernels.k3d import upload_f32
from .kernels.kvolfog import vf_compose, vf_depth, vf_march, vf_shadow


class VolumetricFog:
    """Exponential fog in height (`density` 1/m at `base` m, thinning by e every `height` m) lit by the sun through
    a shadow map of the voxels (`size` × `size` texels of `texel` m, redone every `refresh` frames)."""

    def __init__(self, world, *, density: float = 0.004, base: float | None = None, height: float = 10.0, size: int = 256,
                 texel: float = 0.25, refresh: int = 4, steps: int = 24, anisotropy: float = 0.7, far: float = 70.0) -> None:  # fmt: skip
        self.world, self.device = world, world.device
        self.density, self.height = density, height
        self.base = base  # None: at the sea (in the world's frame, whatever its floor)
        self.size, self.texel, self.refresh, self.steps = size, texel, refresh, steps
        self.anisotropy, self.far = anisotropy, far
        self.banks = 0.0  # 0: even fog; up to 1: banks of mist with clear air between (set from the weather)
        self.frame = 0
        self.shadow = None
        self._prm = None
        self._tpl = np.zeros((size, size), np.float32)
        self._q = None

    def _update_shadow(self, cam: np.ndarray, sun: np.ndarray) -> None:
        w = self.world
        vs = w.config.voxel
        top = w.size[2] + 5.0
        sun = sun / np.linalg.norm(sun)
        # Two axes across the sun direction
        a = np.cross(sun, [0.0, 0.0, 1.0])
        if np.linalg.norm(a) < 1e-3:
            a = np.array([1.0, 0.0, 0.0])
        a /= np.linalg.norm(a)
        b = np.cross(sun, a)
        # Centred on the camera's ground, the plane above the world along the sun
        centre = np.array([cam[0], cam[1], 0.0]) + sun * (top / max(sun[2], 0.15))
        prm = np.zeros(16, np.float32)
        prm[0:3], prm[3:6], prm[6:9], prm[9:12] = centre, a * self.texel, b * self.texel, sun
        prm[12], prm[13] = vs, top / max(sun[2], 0.15) + 40.0
        self.shadow = vf_shadow(self._tpl, w.index, w.mat, w._palette, w.dims, prm, device=self.device)
        self._prm = prm

    def apply(self, rgb, dist, cam, light: dict):
        if self.density <= 0.0:
            return rgb
        sun = np.asarray(light["dir"], np.float64)
        if self.shadow is None or self.frame % self.refresh == 0:
            self._update_shadow(np.asarray(cam), sun)
        self.frame += 1
        hh, ww = dist.shape
        qh, qw = hh // 2, ww // 2
        if self._q is None or self._q.shape != (qh, qw):
            self._q = np.zeros((qh, qw), np.float32)
        prm = np.zeros(40, np.float32)
        prm[0:16] = self._prm
        prm[16], prm[17], prm[18] = self.density, self.world.sea_local if self.base is None else self.base, self.height
        prm[19:22] = np.asarray(light["irradiance"]) * max(float(sun[2]), 0.0) ** 0.15
        prm[22:25] = np.asarray(light["down"]) * 0.9 + np.asarray(light.get("night_sky", np.zeros(3))) * 0.5
        prm[25], prm[26], prm[27], prm[28], prm[29] = self.anisotropy, self.steps, self.frame % 1024, self.far, self.world.config.voxel * 2
        # Banks of mist, drifting with the wind in the coordinates of the land
        w = self.world
        wind = np.asarray(getattr(w, "wind", (0.0, 0.0)), float)
        self.drift = getattr(self, "drift", np.zeros(2)) + wind * 0.5 * float(getattr(self, "dt", 1.0 / 60.0))
        prm[30] = self.banks
        prm[31:33] = np.asarray(w.config.origin, float) - self.drift
        cam_gpu = upload_f32(np.asarray(cam, np.float32), device=self.device)
        sr, sg, sb, st = vf_march(self._q, dist, self.shadow, cam_gpu, prm, device=self.device)
        qd = vf_depth(self._q, dist, device=self.device)
        r, g, b = rgb
        return vf_compose(r, g, b, dist, sr, sg, sb, st, qd, device=self.device)
