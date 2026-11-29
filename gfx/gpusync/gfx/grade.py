"""Colour grading to display (`kernels/kgrade.py`): a livelier image than the plain filmic curve.

    grader = Grade()
    img = grader.apply(rgb, exposure)"""

from __future__ import annotations

import numpy as np

from .kernels.kgrade import grade


class Grade:
    def __init__(self, *, saturation: float = 1.22, contrast: float = 0.95, warmth: float = 0.05, vignette: float = 0.2,
                 vibrance: float = 0.55, split: float = 0.22, device: str | None = None) -> None:  # fmt: skip
        self.saturation, self.contrast, self.warmth, self.vignette, self.device = saturation, contrast, warmth, vignette, device
        self.vibrance, self.split = vibrance, split

    def apply(self, rgb, exposure: float = 1.0):
        r, g, b = rgb
        w = self.warmth
        prm = np.zeros(16, np.float32)
        prm[0:9] = (exposure * 0.75, self.saturation, self.contrast, 1.0 + w, 1.0, 1.0 - w * 1.5, self.vignette, self.vibrance, self.split)
        return grade(r, g, b, prm, device=self.device)
