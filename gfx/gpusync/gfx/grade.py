"""Colour grading to display (`kernels/kgrade.py`): a filmic image, natural colours, deep but open shadows.

    grader = Grade()
    img = grader.apply(rgb, exposure)"""

from __future__ import annotations

import numpy as np

from .kernels.kgrade import grade


def lottes(a: float, d: float, hdr_max: float, mid_in: float, mid_out: float) -> tuple[float, float, float, float]:
    """The constants of Lottes' curve `x^a / (x^ad · b + c)`: `a` its contrast (the toe), `d` its shoulder, white at
    `hdr_max`, and middle grey `mid_in` mapped to `mid_out`. Returns (a, a·d, b, c)."""
    ad = a * d
    den = (hdr_max**ad - mid_in**ad) * mid_out
    b = (-(mid_in**a) + hdr_max**a * mid_out) / den
    c = (hdr_max**ad * mid_in**a - hdr_max**a * mid_in**ad * mid_out) / den
    return a, ad, b, c


class Grade:
    def __init__(self, *, saturation: float = 1.0, contrast: float = 1.0, warmth: float = 0.08, vignette: float = 0.1,
                 toe: float = 1.6, shoulder: float = 0.975, white: float = 10.0, mid: float = 0.267, hue: float = 0.0,
                 gain: float = 1.0, cool: float = 0.0, device: str | None = None) -> None:  # fmt: skip
        self.saturation, self.contrast, self.warmth, self.vignette, self.device = saturation, contrast, warmth, vignette, device
        self.toe, self.shoulder, self.white, self.mid = toe, shoulder, white, mid
        self.hue, self.gain, self.cool = hue, gain, cool

    def apply(self, rgb, exposure: float = 1.0):
        r, g, b = rgb
        w = self.warmth
        prm = np.zeros(16, np.float32)
        prm[0:7] = (exposure * 0.75, self.saturation, self.contrast, 1.0 + w, 1.0, 1.0 - w * 1.5, self.vignette)
        prm[7:11] = lottes(self.toe, self.shoulder, self.white, 0.18, self.mid)
        prm[11], prm[13], prm[14] = self.hue, self.gain, self.cool
        return grade(r, g, b, prm, device=self.device)
