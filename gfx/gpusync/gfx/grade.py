"""Colour grading to display (`kernels/kgrade.py`): a livelier image than the plain filmic curve.

    grader = Grade()
    img = grader.apply(rgb, exposure)"""

from __future__ import annotations

import numpy as np

from .kernels.kgrade import grade


class Grade:
    def __init__(self, *, saturation: float = 1.2, contrast: float = 0.88, warmth: float = 0.04, vignette: float = 0.18,
                 device: str | None = None) -> None:  # fmt: skip
        self.saturation, self.contrast, self.warmth, self.vignette, self.device = saturation, contrast, warmth, vignette, device

    def apply(self, rgb, exposure: float = 1.0):
        r, g, b = rgb
        w = self.warmth
        prm = np.array([exposure * 0.75, self.saturation, self.contrast, 1.0 + w, 1.0, 1.0 - w * 1.5, self.vignette, 0.0], np.float32)
        return grade(r, g, b, prm, device=self.device)
