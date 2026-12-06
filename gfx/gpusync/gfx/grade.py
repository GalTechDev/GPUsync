"""Colour grading to display (`kernels/kgrade.py`): a filmic image, natural colours, deep but open shadows.

    grader = Grade()
    img = grader.apply(rgb, exposure)

`AutoExposure`: the eye adapting to what it looks at (a little: bright skies darken the land, a shaded wood opens),
around the exposure a scene is given."""

from __future__ import annotations

import math
import time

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


class AutoExposure:
    """Eye adaptation. Meters the image (a small copy of it: `Glare.meter`) by the mean of the log of its luminance,
    weighted to the centre (the clouds of the sky's top and the corners count less), and moves the exposure toward
    `key` / that mean, only part of the way (`strength`: the eye does not make every scene middle grey), eased into
    at most `darker` / `brighter` stops off the `base` exposure the scene is given (a soft knee: small differences
    followed nearly whole, the bound only neared; the day's curve and the weather stay).
    It follows in `up` seconds when the light grows, `down` when it falls (slower: the dark takes longer to see in).
    The first frame is met at once (a still image is adapted). The meter of a frame is read at the next one (no
    wait for the GPU): its image, not this one's, sets the exposure."""

    def __init__(self, *, key: float = 0.135, strength: float = 0.5, darker: float = 1.5, brighter: float = 1.5,
                 up: float = 0.6, down: float = 2.0) -> None:  # fmt: skip
        self.key, self.strength, self.darker, self.brighter, self.up, self.down = key, strength, darker, brighter, up, down
        self.ev = None  # current adaptation (stops)
        self._pending = None
        self._t = None
        self._w = None

    def _weights(self, h: int, w: int) -> np.ndarray:
        if self._w is None or self._w.shape != (h, w):
            y, x = np.mgrid[0:h, 0:w]
            dx = (x + 0.5) / w - 0.5
            dy = (y + 0.5) / h - 0.55
            self._w = np.exp(-(dx * dx + dy * dy) / (2 * 0.3 * 0.3)).astype(np.float32)
            self._w /= self._w.sum()
        return self._w

    def mean_log(self, meter) -> float:
        """Weighted mean of log2 of the luminance of `meter` (three planes)."""
        r, g, b = (np.asarray(c.numpy(), np.float32) for c in meter)
        lum = np.clip(0.2126 * r + 0.7152 * g + 0.0722 * b, 1e-5, 1e4)
        return float((np.log2(lum) * self._weights(*lum.shape)).sum())

    def target(self, mean_log: float, base: float) -> float:
        """Adaptation (stops) for an image of that mean seen at the exposure `base`."""
        ev = self.strength * (math.log2(self.key) - (mean_log + math.log2(max(base, 1e-9))))
        bound = self.brighter if ev > 0.0 else self.darker
        return bound * math.tanh(ev / bound) if bound > 1e-6 else 0.0

    def update(self, meter, base: float, dt: float | None = None) -> float:
        """The exposure for this frame: `base` × the adaptation; `meter` is this frame's small image (read next
        frame). `dt` in seconds (None: the time since the last call)."""
        now = time.perf_counter()
        if dt is None:
            dt = 0.0 if self._t is None else min(now - self._t, 0.25)
        self._t = now
        if self.ev is None:
            # First frame: adapted at once
            self.ev = 0.0 if meter is None else self.target(self.mean_log(meter), base)
        elif self._pending is not None:
            goal = self.target(self.mean_log(self._pending), base)
            tau = self.up if goal < self.ev else self.down
            self.ev += (goal - self.ev) * (1.0 - math.exp(-dt / tau))
        self._pending = meter
        return base * 2.0**self.ev
