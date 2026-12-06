"""Photo mode: depth of field and motion blur of the camera."""

import numpy as np

from gpusync.gfx.kernels.k3d import upload_f32
from gpusync.gfx.photo import PhotoLens
from gpusync.gfx.sky import SkyRenderer


def _planes(img):
    return tuple(upload_f32(np.ascontiguousarray(img[..., c]), device=None) for c in range(3))


def _img(out):
    return np.stack([c.numpy() for c in out], -1)


def test_lens_is_off_by_default():
    lens = PhotoLens()
    img = np.random.default_rng(0).random((48, 64, 3)).astype(np.float32)
    dist = upload_f32(np.full((48, 64), 10.0, np.float32), device=None)
    cam = SkyRenderer.camera(np.zeros(3), 0.0, 0.0, 60.0)
    assert np.array_equal(_img(lens.apply(_planes(img), dist, cam)), img)


def test_depth_of_field_blurs_what_is_out_of_focus_only():
    h, w = 96, 128
    img = np.zeros((h, w, 3), np.float32)
    img[:, ::2] = 1.0  # fine stripes everywhere
    d = np.full((h, w), 3.0, np.float32)
    d[:, w // 2 :] = 1e30  # right half: the sky, far behind
    cam = SkyRenderer.camera(np.zeros(3), 0.0, 0.0, 15.0)
    lens = PhotoLens(dof=True, focus=3.0, f_number=1.4)
    assert lens.coc_infinity(cam, h, 3.0) > 4.0
    out = _img(lens.apply(_planes(img), upload_f32(d, device=None), cam))
    sharp = out[20:-20, 8 : w // 2 - 16, 0]
    blurred = out[20:-20, w // 2 + 16 : -8, 0]
    assert sharp.std() > 0.45  # in focus: the stripes kept
    assert blurred.std() < 0.15 and abs(blurred.mean() - 0.5) < 0.05  # behind: smoothed (one-pixel stripes: some noise), light kept


def test_motion_blur_smears_along_a_turn_of_the_camera():
    h, w = 64, 96
    img = np.zeros((h, w, 3), np.float32)
    img[:, w // 2] = 1.0  # a vertical line
    dist = upload_f32(np.full((h, w), 1e30, np.float32), device=None)
    lens = PhotoLens(motion=True, shutter=1.0)
    lens.apply(_planes(img), dist, SkyRenderer.camera(np.zeros(3), 0.0, 0.0, 60.0))
    # The camera turned right: the line smears sideways, its light kept
    out = _img(lens.apply(_planes(img), dist, SkyRenderer.camera(np.zeros(3), 4.0, 0.0, 60.0)))
    row = out[h // 2, :, 0]
    assert (row > 0.02).sum() >= 4
    assert abs(row.sum() - 1.0) < 0.25
    # Still camera: unchanged
    still = _img(lens.apply(_planes(img), dist, SkyRenderer.camera(np.zeros(3), 4.0, 0.0, 60.0)))
    assert np.allclose(still, img)
