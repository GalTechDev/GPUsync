"""The endless land streamed around the player: a world moved through it matches the land there, and keeps edits."""

from dataclasses import replace

import numpy as np

from gpusync.gfx.voxels import MATERIAL_INDEX as MI
from gpusync.gfx.voxels import VoxelConfig, VoxelWorld
from gpusync.gfx.voxstream import Streamer


def test_moved_world_is_the_land_there_and_edits_come_back():
    cfg = VoxelConfig(nx=256, ny=256, nz=384)
    w = VoxelWorld(cfg)
    home = w.config.origin
    gz = w.height(4.0, 4.0)
    w.edit((4.0, 4.0, gz + 0.5), (0.4, 0.4, 0.4), MI["brick"], shape="box")
    for _ in range(5):
        w.shift(8, 0)
    assert w.stash, "the edited chunk was kept when it left"
    fresh = VoxelWorld(replace(cfg, origin=w.config.origin))
    a, b = w.probe((0, 0, 0), (384, 256, 256)), fresh.probe((0, 0, 0), (384, 256, 256))
    assert (a == b).mean() > 0.9999
    for _ in range(5):
        w.shift(-8, 0)
    assert w.config.origin == home
    blk = w.probe((int(3.5 / 0.1), int(3.5 / 0.1), int(gz / 0.1)), (12, 12, 12))
    assert (blk == MI["brick"]).sum() == 8 * 8 * 8


def test_streamer_keeps_the_player_in_the_middle():
    w = VoxelWorld(VoxelConfig(nx=256, ny=256, nz=384, trees=False))
    st = Streamer(w)
    pos = np.array([12.8, 12.8, 0.0])
    start = np.array(w.config.origin) + pos[:2]
    for _ in range(600):
        pos[:2] += (0.1, -0.05)
        pos -= st.follow(pos)
    assert st.moves >= 8
    walked = np.array(w.config.origin) + pos[:2] - start
    assert np.allclose(walked, (60.0, -30.0), atol=1e-6)
    assert (abs(pos[:2] - 12.8) < 6.4 + 0.11).all()


def test_water_of_the_strips_that_come_in_lies_on_their_ground():
    """The sea and rivers of a strip that came in lie on its ground (not a wall of sea standing on 0 m)."""
    from gpusync.gfx.voxwater import VoxelWater

    cfg = VoxelConfig(nx=512, ny=512, nz=384, origin=(2064.0, -736.0))  # a shore
    w = VoxelWorld(cfg)
    VoxelWater(w)
    for _ in range(6):
        w.shift(8, 0)
    ref = VoxelWorld(replace(cfg, origin=w.config.origin))
    VoxelWater(ref)
    assert np.abs(w.water.h.numpy() - ref.water.h.numpy()).max() < 0.35


def test_world_moved_up_is_the_land_there():
    """Moved up a chunk, a world holds the land of its new floor; back down, the edits under it come back."""
    cfg = VoxelConfig(nx=256, ny=256, nz=256)
    w = VoxelWorld(cfg)
    gz = w.height(4.0, 4.0)
    w.edit((4.0, 4.0, gz + 0.5), (0.4, 0.4, 0.4), MI["brick"], shape="box")
    off = w.shift(0, 0, 8)
    assert np.allclose(off, (0.0, 0.0, 6.4))
    fresh = VoxelWorld(replace(cfg, origin=w.config.origin, floor=w.config.floor))
    a, b = w.probe((0, 0, 0), (256, 256, 256)), fresh.probe((0, 0, 0), (256, 256, 256))
    assert (a == b).mean() > 0.9999
    assert np.allclose(w.heightmap, fresh.heightmap, atol=1e-4)
    for _ in range(3):
        w.shift(0, 0, 8)
    w.shift(0, 0, -32)
    blk = w.probe((int(3.5 / 0.1), int(3.5 / 0.1), int(gz / 0.1)), (12, 12, 12))
    assert (blk == MI["brick"]).sum() == 8 * 8 * 8


def test_a_long_jump_is_caught_up_at_once():
    """A player far from the middle (a jump of 300 m): the world moves the whole way in one move per axis, and is the
    land there; an edit left behind is kept and comes back."""
    cfg = VoxelConfig(nx=256, ny=256, nz=384, trees=False)
    w = VoxelWorld(cfg)
    home = w.config.origin
    gz = w.height(4.0, 4.0)
    w.edit((4.0, 4.0, gz + 0.5), (0.4, 0.4, 0.4), MI["brick"], shape="box")
    st = Streamer(w)
    st.vertical = False
    pos = np.array([12.8 + 300.0, 12.8 - 120.0, 0.0])
    for _ in range(4):
        pos -= st.follow(pos, prefetch=False)
    assert st.moves == 2 and (abs(pos[:2] - 12.8) < 6.4).all()
    fresh = VoxelWorld(replace(cfg, origin=w.config.origin))
    assert (w.probe((0, 0, 0), (384, 256, 256)) == fresh.probe((0, 0, 0), (384, 256, 256))).mean() > 0.9999
    assert w.stash
    pos -= np.array([300.0, -120.0, 0.0])
    for _ in range(4):
        pos -= st.follow(pos, prefetch=False)
    # Back near home (within a chunk: the moves are whole chunks), the edit where it was in the land
    back = np.array(w.config.origin) - np.array(home)
    assert (abs(back) <= 6.4 + 1e-6).all()
    c = ((np.array([3.5, 3.5]) - back) / 0.1).round().astype(int)
    blk = w.probe((int(c[0]), int(c[1]), int(gz / 0.1)), (12, 12, 12))
    assert (blk == MI["brick"]).sum() == 8 * 8 * 8


def test_textures_stay_put_when_the_world_moves():
    """The shades and textures of the voxels are drawn in the land's coordinates: after a move of the world (and of
    the camera with it) the same view is drawn the same."""
    import gpusync.gfx as gfx

    w = VoxelWorld(VoxelConfig(nx=256, ny=256, nz=256, trees=True))
    small = gfx.Atmosphere(gfx.AtmosphereConfig(nx=8, ny=8, nz=20, dx=1000.0, dy=1000.0, dz=150.0, rain=False))
    sky = gfx.CloudRenderer(small)
    eye = np.array([14.0, 12.8, w.height(14.0, 12.8) + 1.7])
    o = w.render(sky, sky.camera(eye, 0.0, -20.0, 60.0), 96, 64)
    a, ca = o[0].numpy(), o[3].numpy()
    off = w.shift(8, 0)
    o = w.render(sky, sky.camera(eye - off, 0.0, -20.0, 60.0), 96, 64)
    b, cb = o[0].numpy(), o[3].numpy()
    # Where the same voxel is seen (64 voxels further in the moved world), the same colour
    same = (ca >= 0) & ((ca & 1023) - 64 == (cb & 1023)) & ((ca >> 10) == (cb >> 10))
    assert same.mean() > 0.2
    assert np.allclose(a[same], b[same], rtol=2e-3, atol=1e-4)


def test_edit_after_a_move_is_kept_and_slots_stay_unique():
    """An edit made after a move (bricks of its own, in the air) survives the next moves (the index read back
    again), and the bricks never share a slot (the free slots kept from one move to the next)."""
    cfg = VoxelConfig(nx=256, ny=256, nz=384)
    w = VoxelWorld(cfg)
    w.shift(8, 0)
    gz = w.height(12.0, 12.0) + 9.0  # (in the air: bricks of its own)
    w.edit((12.0, 12.0, gz + 0.5), (0.4, 0.4, 0.4), MI["brick"], shape="box")
    for s in ((8, 0), (0, 8), (-8, 0), (0, -8), (8, 0), (-8, 0)):
        w.shift(*s)
        idx = w.index_host()
        used = idx[idx >= 0]
        assert len(np.unique(used)) == len(used), "two bricks share a slot"
        free = np.setdiff1d(np.arange(w.stored), used)
        assert np.array_equal(np.sort(w._holes[1]), free)
    blk = w.probe((int(11.5 / 0.1), int(11.5 / 0.1), int(gz / 0.1)), (12, 12, 12))
    assert (blk == MI["brick"]).sum() == 8 * 8 * 8
