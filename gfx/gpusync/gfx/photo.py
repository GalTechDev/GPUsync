"""Photo mode: the blurs of a real camera on an HDR image, both off by default.

    lens = PhotoLens(dof=True, motion=True)
    rgb = lens.apply(rgb, dist, cam)          # before the bloom and the grade

Depth of field from a thin lens: its focal length from the field of view on a full-frame sensor (24 mm tall), its
`f_number`, focused on what the centre of the image shows (eased, as a lens pulling focus) or on `focus` metres. With
a wide view the blur is slight but for what is near; a flower a metre away against the mountains shows it. Motion
blur of the camera: each point seen from the previous frame's camera, the image averaged along its way over the
share of the frame the shutter stays open."""

from __future__ import annotations

import math
import time

import numpy as np

from .kernels.k3d import upload_f32
from .kernels.kphoto import photo_dof, photo_motion


class PhotoLens:
    """`dof`, `motion`: the two blurs (off by default); `fov`: the view a photo is framed with (degrees: a longer lens
    than the game's wide view, whose depth of field reaches nearly everything; None: the game's); `f_number` of the
    lens; `focus` (m, None: on the centre);
    `max_blur`: largest circle of confusion (radius, pixels); `shutter`: share of a frame (0.5: a 180° shutter);
    `max_streak` (pixels); `pull`: time to pull focus (s)."""

    SENSOR = 24.0  # mm, height of a full-frame sensor

    def __init__(self, *, dof: bool = False, motion: bool = False, fov: float | None = 40.0, f_number: float = 1.4,
                 focus: float | None = None, max_blur: float = 14.0, shutter: float = 0.5, max_streak: float = 32.0,
                 pull: float = 0.3, device: str | None = None) -> None:  # fmt: skip
        self.dof, self.motion, self.fov, self.f_number, self.focus = dof, motion, fov, f_number, focus
        self.max_blur, self.shutter, self.max_streak, self.pull, self.device = max_blur, shutter, max_streak, pull, device
        self.focused = None  # current focus distance (m)
        self._prev = None
        self._t = None
        self._n = 0

    def focal_mm(self, cam) -> float:
        """Focal length of the camera's view on the full-frame sensor (mm)."""
        return 0.5 * self.SENSOR / float(cam[12])

    def coc_infinity(self, cam, height: int, focus: float) -> float:
        """Radius (pixels) of the circle of confusion of what lies at infinity, focused at `focus` m."""
        f = self.focal_mm(cam)
        big_f = max(focus * 1000.0, f * 1.01)
        return 0.5 * f * f / (self.f_number * (big_f - f)) / self.SENSOR * height

    def _autofocus(self, dist, dt: float) -> float:
        d = np.asarray(dist.numpy())
        h, w = d.shape
        c = d[h // 2 - 3 : h // 2 + 4, w // 2 - 3 : w // 2 + 4]
        target = float(np.clip(np.median(c), 0.1, 1e5))
        if self.focused is None or dt <= 0.0:
            return target
        k = 1.0 - math.exp(-dt / self.pull)
        return math.exp(math.log(self.focused) + (math.log(target) - math.log(self.focused)) * k)

    def apply(self, rgb: tuple, dist, cam) -> tuple:
        """`rgb`: radiance planes; `dist`: distance of each pixel along its ray (1e30: the sky); `cam`: the camera of
        the image (`SkyRenderer.camera`)."""
        now = time.perf_counter()
        dt = 0.0 if self._t is None else min(now - self._t, 0.25)
        self._t = now
        self._n += 1
        cam = np.asarray(cam, np.float32).ravel()[:16].copy()
        dev = self.device
        out = rgb
        if self.motion:
            if self._prev is not None:
                prm = np.array([self.shutter, self.max_streak, (self._n * 0.618034) % 1.0, 0, 0, 0, 0, 0], np.float32)
                out = photo_motion(*out, dist, upload_f32(cam, device=dev), upload_f32(self._prev, device=dev),
                                   upload_f32(prm, device=dev), device=dev)  # fmt: skip
            self._prev = cam
        else:
            self._prev = None
        if self.dof:
            self.focused = float(self.focus) if self.focus is not None else self._autofocus(dist, dt)
            h = rgb[0].shape[0]
            c_inf = self.coc_infinity(cam, h, self.focused)
            if c_inf > 0.25:
                prm = np.array([self.focused, self.max_blur, c_inf, (self._n * 2.39996) % 6.2831853, 0, 0, 0, 0], np.float32)
                out = photo_dof(*out, dist, upload_f32(prm, device=dev), device=dev)
        return out
