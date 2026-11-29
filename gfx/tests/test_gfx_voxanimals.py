"""Animals: free voxel models that walk on the ground, keep out of the water, flee the player and are drawn."""

import math

import numpy as np

import gpusync.gfx as gfx
from gpusync.gfx.voxanimals import SPECIES, Animals
from gpusync.gfx.voxels import MATERIAL_INDEX as MI
from gpusync.gfx.voxels import VoxelConfig, VoxelWorld


def _world():
    w = VoxelWorld(VoxelConfig(nx=256, ny=256, nz=64, trees=False, caves=0.0, sea_level=-10.0, base_height=2.0, hills=0.0,
                               mountains=0.0, erosion=0, rivers=0))  # fmt: skip
    return w, w.height(12.8, 12.8)


def test_every_species_stands_on_the_ground():
    w, gz = _world()
    herd = Animals(w, limit=0)
    for k, sp in enumerate(SPECIES):
        a = herd.add(sp.name, 2.0 + 1.6 * k, 6.0)
        assert a is not None and abs(a.pos[2] - gz) < 0.11, sp.name
    herd.update(0.05, np.array([12.8, 20.0, gz + 1.6]))
    # Six blocks each: body, head, four legs
    assert len(w.objects.placed) == 6 * len(SPECIES)


def test_walks_turns_away_from_a_wall_and_flees():
    w, gz = _world()
    # A wall of stone across the field (higher than a step)
    w.edit((12.8, 16.0, gz + 1.0), (12.0, 0.3, 1.0), MI["stone"], shape="box")
    herd = Animals(w, limit=0, seed=3)
    a = herd.add("cow", 12.8, 12.0)
    a.yaw = a.heading = math.pi / 2  # toward the wall
    a.state, a.timer = "walk", 100.0
    for _ in range(200):
        herd.update(0.05, np.array([1.0, 1.0, gz + 1.6]))
        a.timer = 100.0 if a.state == "walk" else a.timer
    # It walked, never through the wall, and its feet stayed on the ground
    assert a.pos[1] < 15.6 and abs(a.pos[2] - gz) < 0.15
    assert math.hypot(a.pos[0] - 12.8, a.pos[1] - 12.0) > 0.5
    # The player comes near a deer: it runs away
    a = herd.add("deer", 12.8, 10.0)
    start = a.pos.copy()
    eye = a.pos + np.array([3.0, 0.0, 1.6])
    for _ in range(20):
        herd.update(0.05, eye)
    assert a.state == "flee" and a.pos[0] < start[0] - 0.5


def test_keeps_out_of_the_sea():
    w = VoxelWorld(VoxelConfig(nx=128, ny=128, nz=64, trees=False, caves=0.0, sea_level=3.0, base_height=2.0, hills=0.0,
                               mountains=0.0, erosion=0, rivers=0))  # fmt: skip
    herd = Animals(w, limit=0)
    # The whole field lies under the sea: no animal there
    assert herd.add("sheep", 6.4, 6.4) is None


def test_drawn_and_moves_with_the_world():
    w, gz = _world()
    herd = Animals(w, limit=0)
    a = herd.add("cow", 12.8, 14.0)
    a.yaw = a.heading = 0.0
    herd.update(0.05, np.array([12.8, 8.0, gz + 1.6]))
    small = gfx.Atmosphere(gfx.AtmosphereConfig(nx=8, ny=8, nz=20, dx=1000.0, dy=1000.0, dz=150.0, rain=False))
    sky = gfx.CloudRenderer(small)
    cam = sky.camera(np.array([12.8, 8.0, gz + 1.2]), 0.0, -5.0, 60.0)
    _r, _g, _b, cell, _ = w.render(sky, cam, 160, 90)
    c = cell.numpy().reshape(90, 160)
    # Pixels on the cow: their cells are where the cow stands (within its length)
    hx, hy = c & 1023, (c >> 10) & 1023
    on = (np.abs(hx - 128) < 10) & (np.abs(hy - 140) < 10) & (((c >> 20) & 2047) * 0.1 > gz + 0.3)
    assert on.sum() > 100
    herd.shift(1.0, 2.0, 0.5)
    assert np.allclose(a.pos, [11.8, 12.0, gz - 0.5])


def test_pick_and_shear_a_sheep():
    w, gz = _world()
    herd = Animals(w, limit=0)
    a = herd.add("sheep", 12.8, 14.0)
    b = herd.add("cow", 16.0, 14.0)
    herd.update(0.05, np.array([12.8, 11.0, gz + 1.6]))
    eye = np.array([12.8, 11.5, gz + 0.8])
    assert herd.pick(eye, a.pos + np.array([0.0, 0.0, 0.5]) - eye) is a
    assert herd.pick(eye, np.array([-1.0, 0.0, 0.0])) is None
    assert herd.shear(b) == 0 and herd.shear(a) > 0 and herd.shear(a) == 0
    woolly = a.wool
    assert a.models != woolly
    herd.time_scale = 1000.0
    for _ in range(10):
        herd.update(0.05, np.array([12.8, 11.0, gz + 1.6]))
    assert a.shorn == 0.0 and a.models == woolly


def test_milk_and_eggs():
    w, gz = _world()
    herd = Animals(w, limit=0)
    cow, hen, fox = herd.add("cow", 10.0, 14.0), herd.add("chicken", 13.0, 14.0), herd.add("fox", 16.0, 14.0)
    assert herd.gather(cow) == ("milk", 6.0) and herd.gather(cow) == (None, 0.0)
    assert herd.gather(hen)[0] == "egg" and herd.gather(fox) == (None, 0.0)
    herd.time_scale = 100000.0  # (a step is at most 0.1 s)
    herd.update(0.2, np.array([1.0, 1.0, gz + 1.6]))
    assert herd.gather(cow)[0] == "milk"


def test_hunters_come_and_bite_at_night_only():
    w, gz = _world()
    herd = Animals(w, limit=0, seed=2)
    wolf = herd.add("wolf", 12.8, 18.0)
    eye = np.array([12.8, 10.0, gz + 1.6])
    for _ in range(20):
        herd.update(0.05, eye)
    assert wolf.pos[1] > 18.0 and herd.bites == 0.0  # by day it keeps away
    herd.night = True
    start = math.hypot(wolf.pos[0] - eye[0], wolf.pos[1] - eye[1])
    for _ in range(200):
        herd.update(0.05, eye)
    assert math.hypot(wolf.pos[0] - eye[0], wolf.pos[1] - eye[1]) < min(start, 2.0)
    assert 2.0 <= herd.bites <= 2.0 * 11  # a bite a second at most
