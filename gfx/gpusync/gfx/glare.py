"""Camera glare on an HDR image: the soft halo of bright light (bloom, three scales) and the star of the sun.

AAA games do not draw the sun as a clean disc: a small dazzling core, light spilling over the edges of what hides
it, spikes from the aperture. `Glare.apply` adds that to the radiance planes before tone mapping."""

from __future__ import annotations

import math

import numpy as np

from .kernels.k3d import upload_f32
from .kernels.kglare import glare_blur, glare_compose, glare_down, glare_shafts, glare_up


class Glare:
    """`threshold`: radiance above which light blooms (in the units of the sky); `strength` of the bloom; `shafts`:
    strength of the crepuscular rays (they come from what hides the sun and move with the scene); `star`: strength
    of the diffraction spikes, fixed to the screen like a real lens (0, the default: none); `spike_length` (share of
    the image height).

    `soft`: the bloom of a real lens instead: no threshold, everything spreads a little (`strength` of the whole
    image, some 4 %) over `octaves` scales (from 4 pixels to a third of the image), each `decay` times the one
    before (a long-tailed glow, strong only around what is very bright: the sun, its glints); each pixel at most
    `cap` (in soft mode, `soft_cap`: the sun's disc keeps most of its light). `meter` is then the image at 1/16 of
    its size, for the exposure (`grade.AutoExposure`)."""

    def __init__(self, *, threshold: float = 2.0, cap: float = 400.0, strength: float = 0.08, weights=(0.5, 0.3, 0.2),
                 shafts: float = 0.35, star: float = 0.0, spike_length: float = 0.12, soft: bool = False, octaves: int = 6,
                 decay: float = 0.7, soft_cap: float = 3000.0, device: str | None = None) -> None:
        self.threshold, self.cap, self.strength, self.weights = threshold, cap, strength, weights
        self.shafts, self.star, self.spike_length, self.device = shafts, star, spike_length, device
        self.soft, self.octaves, self.decay, self.soft_cap = soft, octaves, decay, soft_cap
        self.meter = None
        self._tpl: dict = {}

    def _template(self, h: int, w: int) -> np.ndarray:
        t = self._tpl.get((h, w))
        if t is None:
            t = self._tpl[(h, w)] = np.zeros((max(h, 2), max(w, 2)), dtype=np.float32)
        return t

    def apply(self, rgb: tuple, cam: np.ndarray, sun_dir=None, sun_irradiance=None, disc_factor: float = 3000.0, depth=None) -> tuple:
        """`rgb`: radiance planes; `cam`: the camera of the image (`SkyRenderer.camera`); the sun, if any, for the star
        (direction toward it and irradiance; its visibility is read on the image: hidden by the ground or a cloud, the
        star goes out); `depth`: distance of each pixel (1e30 for the sky), for the crepuscular rays."""
        dev = self.device
        h, w = rgb[0].shape
        levels = []
        cur = rgb
        prm = np.zeros(16, dtype=np.float32)
        if self.soft:
            # The pyramid (each octave blurred), then summed from the smallest up into the first
            for n in range(self.octaves):
                lh, lw = max(h >> (n + 1), 2), max(w >> (n + 1), 2)
                cur = glare_down(self._template(lh, lw), *cur, 1e-9 if n == 0 else 0.0, self.soft_cap, device=dev)
                cur = glare_blur(*cur, 0, device=dev)
                cur = glare_blur(*cur, 1, device=dev)
                levels.append(cur)
            self.meter = levels[min(3, len(levels) - 1)]
            acc = levels[-1]
            for lv in reversed(levels[:-1]):
                acc = glare_up(*lv, *acc, self.decay, device=dev)
            levels = [acc, levels[1], levels[2]]
            prm[0:3], prm[3] = (1.0 / sum(self.decay**n for n in range(self.octaves)), 0.0, 0.0), self.strength
        else:
            for n in range(3):
                lh, lw = max(h >> (n + 1), 2), max(w >> (n + 1), 2)
                cur = glare_down(self._template(lh, lw), *cur, self.threshold if n == 0 else 0.0, self.cap, device=dev)
                cur = glare_blur(*cur, 0, device=dev)
                cur = glare_blur(*cur, 1, device=dev)
                levels.append(cur)
            prm[0:3], prm[3] = self.weights, self.strength
        shafts = levels[0][0]
        if sun_dir is not None and depth is not None and self.shafts > 0.0:
            cam_ = np.asarray(cam, dtype=np.float64)
            d = np.asarray(sun_dir, dtype=np.float64)
            fwd = d @ cam_[3:6]
            if fwd > 0.0:
                x = (d @ cam_[6:9]) / fwd / (cam_[12] * w / h)
                y = (d @ cam_[9:12]) / fwd / cam_[12]
                sxy = ((x + 1.0) * 0.5 * w, (1.0 - y) * 0.5 * h)
                # Weaker as the sun leaves the screen (the rays then come from its edge)
                inside = max(0.0, 1.0 - max(abs(x), abs(y) - 0.0) / 1.6)
                e = np.asarray(sun_irradiance, dtype=np.float64)
                if inside > 0.0 and e.max() > 0.0:
                    sp = np.array([*sxy, 0.08 * float(e @ [0.2126, 0.7152, 0.0722]), 0.965, 0.9, 0, 0, 0], dtype=np.float32)
                    shafts = glare_shafts(self._template(*levels[0][0].shape), *rgb, depth, upload_f32(sp, device=dev), device=dev)
                    prm[12:15] = e * self.shafts * inside * 0.08
                    prm[4], prm[5], prm[15] = sxy[0], sxy[1], 0.3 * h
        if sun_dir is not None and self.star > 0.0:
            cam = np.asarray(cam, dtype=np.float64)
            d = np.asarray(sun_dir, dtype=np.float64)
            depth = d @ cam[3:6]
            if depth > 0.05:
                x = (d @ cam[6:9]) / depth / (cam[12] * w / h)
                y = (d @ cam[9:12]) / depth / cam[12]
                e = np.asarray(sun_irradiance, dtype=np.float64)
                prm[4], prm[5] = (x + 1.0) * 0.5 * w, (1.0 - y) * 0.5 * h
                # Visibility: radiance at the sun's pixel against that of the bare disc
                prm[6] = float(0.2126 * e[0] + 0.7152 * e[1] + 0.0722 * e[2]) * disc_factor * 0.5
                prm[7:10] = e * self.star * 0.02
                prm[10], prm[11] = self.spike_length * h, math.radians(15.0)
        return glare_compose(*rgb, *levels[0], *levels[1], *levels[2], shafts, upload_f32(prm, device=dev), device=dev)
