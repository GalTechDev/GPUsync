"""Free voxel objects: tufts leave the grid near the camera and tilt as rigid blocks."""

import numpy as np

from gpusync.gfx.kernels.kvoxobj import RECORD, SLOTS
from gpusync.gfx.voxels import MATERIAL_INDEX as MI
from gpusync.gfx.voxels import VoxelConfig, VoxelWorld
from gpusync.gfx.voxobj import VoxelObjects


def _world():
    w = VoxelWorld(VoxelConfig(nx=64, ny=64, nz=64, trees=False, caves=0.0, sea_level=-10.0, base_height=2.0, hills=0.0,
                               mountains=0.0, erosion=0, rivers=0))  # fmt: skip
    gz = w.height(3.2, 3.2)
    w.edit((3.2, 3.2, gz + 1.0), (3.0, 3.0, 0.98), 0, shape="box")
    gz = w.height(3.2, 3.2)
    w.edit((3.25, 3.25, gz + 0.15), (0.04, 0.04, 0.14), MI["red flower"], shape="box")
    return w, gz


def test_tuft_extracted_and_tilted_downwind():
    w, gz = _world()
    w.wind = np.array([10.0, 0.0])
    o = VoxelObjects(w)
    o.update(np.array([3.25, 2.4, gz]))
    q = (32 - o.origin[1]) * o.size + (32 - o.origin[0])
    foot = o._tufts[0].numpy()[q]
    assert foot >> 16 == 3 and (o._tufts[1].numpy()[q] & 255) == MI["red flower"]
    b = o.buffer.numpy()
    r = o.object_base + q * RECORD
    rot = b[r + 3 : r + 12].reshape(3, 3) / 65536.0
    top = rot @ np.array([0.0, 0.0, 1.0])
    assert top[0] > 0.1 and abs(top[1]) < 1e-3  # leans downwind (+x)
    # Its top passes over into the next column, so it is listed in the cell it reaches
    corner = b[r : r + 3] / 256.0
    reach = corner + rot @ np.array([1.0, 0.5, 3.0])
    assert reach[0] > 33.0
    ci, cj = (32 - o.origin[0]) // 4, (32 - o.origin[1]) // 4
    cb = o.cell_base + (cj * o.cells + ci) * (3 + SLOTS)
    assert q in b[cb + 3 : cb + 3 + b[cb]]


def test_rendered_as_object_not_grid():
    import gpusync.gfx as gfx
    from gpusync.gfx.daycycle import DayCycle

    w, gz = _world()
    w.wind = np.array([10.0, 0.0])
    small = gfx.Atmosphere(gfx.AtmosphereConfig(nx=8, ny=8, nz=20, dx=1000.0, dy=1000.0, dz=150.0, rain=False))
    sky = gfx.CloudRenderer(small)
    light = DayCycle(sky, hour=13.0).light()
    cam = sky.camera(np.array([3.25, 2.4, gz + 0.15]), 0.0, 0.0, 30.0)
    seen = []
    for sway in (False, True):
        w.sway = sway
        _, _, _, cell, dist = w.render(sky, cam, 160, 90, light=light)
        c = cell.numpy()
        seen.append(((c >= 0) & ((c & 1023) == 32) & (((c >> 10) & 1023) == 32) & ((c >> 20) > int(gz / 0.1))).sum())
    assert seen[0] > 50 and seen[1] > 50
