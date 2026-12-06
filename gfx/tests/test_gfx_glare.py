"""Soft bloom (a lens' long-tailed glow) and the eye's adaptation."""

import numpy as np

from gpusync.gfx.glare import Glare
from gpusync.gfx.grade import AutoExposure
from gpusync.gfx.kernels.k3d import upload_f32


def _planes(img):
    return tuple(upload_f32(np.ascontiguousarray(img[..., c]), device=None) for c in range(3))


def test_soft_bloom_spreads_a_bright_point_and_spares_a_flat_image():
    h, w = 128, 192
    cam = np.zeros(16, np.float32)
    img = np.full((h, w, 3), 0.2, np.float32)
    img[64, 96] = 2000.0
    glare = Glare(soft=True, strength=0.04, shafts=0.0)
    out = np.stack([c.numpy() for c in glare.apply(_planes(img), cam)], -1)
    # Around the point: a glow falling off with the distance, still there far away
    near, mid, far = out[64, 100, 1], out[64, 112, 1], out[64, 150, 1]
    assert near > mid > far > 0.2 + 1e-4
    # A flat image only grows by the bloom's share (no threshold: everything spreads a little)
    flat = np.full((h, w, 3), 0.2, np.float32)
    out2 = np.stack([c.numpy() for c in glare.apply(_planes(flat), cam)], -1)
    assert np.allclose(out2[8:-8, 8:-8], 0.2 * 1.04, rtol=2e-3)
    assert glare.meter is not None and glare.meter[0].shape == (h // 16, w // 16)


def test_eye_adapts_to_bright_and_dark_scenes_within_bounds():
    ae = AutoExposure()
    base = 1.0
    key_log = np.log2(ae.key)
    assert abs(ae.target(key_log, base)) < 1e-6  # a scene at the key: as given
    assert -ae.darker <= ae.target(key_log + 4.0, base) < 0.0  # bright: darker, not past the bound
    assert 0.0 < ae.target(key_log - 4.0, base) <= ae.brighter  # dark: opened, within its bound
    # The first frame is met at once, later ones follow over time
    bright = _planes(np.full((8, 12, 3), 4.0, np.float32))
    e0 = ae.update(bright, base, dt=0.0)
    assert e0 < base
    dark = _planes(np.full((8, 12, 3), 0.01, np.float32))
    e1 = ae.update(dark, base, dt=0.1)  # still the bright meter's (read a frame late)
    e2 = ae.update(dark, base, dt=0.1)
    e3 = ae.update(dark, base, dt=5.0)
    assert e1 <= e2 < e3 <= base * 2.0**ae.brighter + 1e-6
