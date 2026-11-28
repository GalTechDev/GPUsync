"""Height fog: morning mist in the valleys, haze over a lake (`kernels/kfog.py`).

    fog = HeightFog(density=0.02, base=7.0, height=6.0)
    rgb = fog.apply(rgb, dist, cam, light)       # after the clouds, before the glare"""

from __future__ import annotations

import math

import numpy as np

from .kernels.k3d import upload_f32
from .kernels.kfog import fog_apply


class HeightFog:
    """Exponential fog: `density` (1/m) at height `base` (m), thinning by e every `height` m."""

    def __init__(self, density: float = 0.0, base: float = 0.0, height: float = 8.0, *, anisotropy: float = 0.6,
                 far: float = 4000.0, device: str | None = None) -> None:  # fmt: skip
        self.density, self.base, self.height = density, base, height
        self.anisotropy, self.far, self.device = anisotropy, far, device

    def apply(self, rgb, dist, cam, light: dict):
        """The image seen through the fog (unchanged when the density is 0)."""
        if self.density <= 0.0:
            return rgb
        prm = np.zeros(16, np.float32)
        prm[0:3] = self.density, self.base, self.height
        # Light of the fog: the sky all around (radiance of a white diffuser under it) and the sun, scattered forward
        prm[3:6] = np.asarray(light["down"]) * 1.0 + np.asarray(light.get("night_sky", np.zeros(3))) * 0.5
        prm[6:9] = np.asarray(light["irradiance"]) * max(float(light["dir"][2]), 0.0) ** 0.25
        prm[9:12] = light["dir"]
        prm[12], prm[13] = self.anisotropy, self.far
        r, g, b = rgb
        return fog_apply(r, g, b, dist, upload_f32(np.asarray(cam, np.float32), device=self.device), prm, device=self.device)

    @staticmethod
    def morning(hour: float, humidity: float = 0.7) -> float:
        """A typical density for the hour: mist that forms at night over humid ground and burns off by mid-morning."""
        if humidity < 0.5:
            return 0.0
        night = 0.5 + 0.5 * math.cos((hour - 5.0) / 24.0 * 2.0 * math.pi)
        return 0.04 * (humidity - 0.5) * 2.0 * night**3
