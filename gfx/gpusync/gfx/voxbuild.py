"""Structures built of voxels, to place in a world: a wood-and-stone chalet with its garden (the house the player starts
by), and the platform of earth that seats a structure on uneven ground.

    block, door = chalet()                       # materials (z, y, x) at 10 cm; `door`: where its door opens (voxels)
    place(world, block, centre_xy)               # on a levelled platform, the land around it untouched

Everything is drawn in voxels of 10 cm (sizes below are in voxels)."""

from __future__ import annotations

import numpy as np

from .voxels import MATERIAL_INDEX as MI


def _box(b: np.ndarray, x0, y0, z0, x1, y1, z1, m: int) -> None:
    """Fills the box [x0, x1) × [y0, y1) × [z0, z1) of `b` (z, y, x) with `m`, clipped."""
    Z, Y, X = b.shape
    b[max(z0, 0) : min(z1, Z), max(y0, 0) : min(y1, Y), max(x0, 0) : min(x1, X)] = m


def chalet(seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """A wood-and-stone chalet of 7 × 9 m on a stone base, log walls, gable roof of shingles, brick chimney, windows,
    a door onto a terrace, furnished inside (table, benches, bed, hearth, lamp), in a fenced garden with flowers and a
    gravel path; the earth of its platform under it. Returns the block (materials, `(z, y, x)`, 0 air) and the
    position of the door's threshold in it (x, y, z voxels). The door faces −y."""
    rng = np.random.default_rng(seed)
    G = 12  # earth under the platform (voxels)
    W, D = 70, 90  # the house: width along x, depth along y
    gx0, gy0 = 25, 45  # the house's corner in the garden
    GW, GD = W + 50, D + 80  # the garden
    H = G + 120  # up to the ridge and chimney
    b = np.zeros((H, GD, GW), np.int32)
    # Platform: earth, grass on top
    _box(b, 0, 0, 0, GW, GD, G - 1, MI["dirt"])
    _box(b, 0, 0, G - 1, GW, GD, G, MI["grass"])
    x0, y0, z0 = gx0, gy0, G
    x1, y1 = x0 + W, y0 + D
    # Stone base (1 m), cobblestones, its corners in larger stone
    base = 10
    _box(b, x0, y0, z0, x1, y1, z0 + base, MI["cobblestone"])
    for cx, cy in ((x0, y0), (x1 - 4, y0), (x0, y1 - 4), (x1 - 4, y1 - 4)):
        _box(b, cx, cy, z0, cx + 4, cy + 4, z0 + base, MI["stone"])
    # Inside: plank floor on the base
    floor = z0 + base
    _box(b, x0 + 3, y0 + 3, floor - 1, x1 - 3, y1 - 3, floor, MI["planks"])
    # Log walls: logs of 30 cm (bark in the middle of each, wood at its edges), their ends crossing at the corners
    wall_h = 26
    for k in range(wall_h):
        z = floor + k
        log = MI["pine bark"] if (k % 3) == 1 else MI["wood"]
        _box(b, x0, y0, z, x1, y0 + 3, z + 1, log)
        _box(b, x0, y1 - 3, z, x1, y1, z + 1, log)
        _box(b, x0, y0, z, x0 + 3, y1, z + 1, log)
        _box(b, x1 - 3, y0, z, x1, y1, z + 1, log)
        if (k // 3) % 2 == 0:
            _box(b, x0 - 2, y0 - 2, z, x0 + 3, y0 + 3, z + 1, log)
            _box(b, x1 - 3, y0 - 2, z, x1 + 2, y0 + 3, z + 1, log)
            _box(b, x0 - 2, y1 - 3, z, x0 + 3, y1 + 2, z + 1, log)
            _box(b, x1 - 3, y1 - 3, z, x1 + 2, y1 + 2, z + 1, log)
    top = floor + wall_h
    # Door (front, −y), windows (glass in plank frames)
    dx0 = x0 + W // 2 - 6
    _box(b, dx0, y0, floor, dx0 + 12, y0 + 3, floor + 21, 0)
    _box(b, dx0 - 1, y0, floor + 21, dx0 + 13, y0 + 3, floor + 22, MI["planks"])
    for wx in (x0 + 10, x1 - 24):
        _box(b, wx - 1, y0, floor + 8, wx + 15, y0 + 3, floor + 21, MI["planks"])
        _box(b, wx, y0, floor + 9, wx + 14, y0 + 3, floor + 20, MI["glass"])
    for wy in (y0 + 18, y0 + 55):
        for wx in (x0, x1 - 3):
            _box(b, wx, wy - 1, floor + 8, wx + 3, wy + 17, floor + 21, MI["planks"])
            _box(b, wx, wy, floor + 9, wx + 3, wy + 16, floor + 20, MI["glass"])
    _box(b, x0 + 25, y1 - 3, floor + 8, x0 + 45, y1, floor + 21, MI["planks"])
    _box(b, x0 + 26, y1 - 3, floor + 9, x0 + 44, y1, floor + 20, MI["glass"])
    # Gable roof along y: two slopes of shingles (dead wood and planks in rows), overhanging 6 voxels
    ridge = W // 2 + 6
    for i in range(-6, W + 6):
        dist = abs(i - (W - 1) / 2)
        h = int(round((ridge - dist) * 0.78))
        if h >= 0:
            for z_rel in range(max(h - 2, 0), h + 1):
                shingle = MI["dead wood"] if (z_rel // 2) % 2 == 0 else MI["planks"]
                _box(b, x0 + i, y0 - 6, top + z_rel, x0 + i + 1, y1 + 6, top + z_rel + 1, shingle)
    # Gables: planks up to the roof
    for i in range(0, W):
        dist = abs(i - (W - 1) / 2)
        h = int(round((ridge - dist) * 0.78))
        if h > 0:
            _box(b, x0 + i, y0, top, x0 + i + 1, y0 + 3, top + h, MI["planks"])
            _box(b, x0 + i, y1 - 3, top, x0 + i + 1, y1, top + h, MI["planks"])
    # Chimney (brick) through the right slope, the hearth inside under it
    cx = x1 - 18
    _box(b, cx, y0 + 60, floor, cx + 12, y0 + 72, top + 45, MI["brick"])
    _box(b, cx + 3, y0 + 59, floor, cx + 9, y0 + 62, floor + 9, 0)
    _box(b, cx + 3, y0 + 62, floor, cx + 9, y0 + 65, floor + 2, MI["lamp"])  # embers
    _box(b, cx + 4, y0 + 63, top + 44, cx + 8, y0 + 67, top + 45, 0)
    # Furniture: table and benches, bed, a lamp
    tx, ty = x0 + 15, y0 + 20
    _box(b, tx, ty, floor + 7, tx + 18, ty + 10, floor + 8, MI["planks"])
    for lx, ly in ((tx, ty), (tx + 16, ty), (tx, ty + 8), (tx + 16, ty + 8)):
        _box(b, lx, ly, floor, lx + 2, ly + 2, floor + 7, MI["wood"])
    _box(b, tx, ty - 6, floor + 4, tx + 18, ty - 3, floor + 5, MI["planks"])
    _box(b, tx, ty + 13, floor + 4, tx + 18, ty + 16, floor + 5, MI["planks"])
    bx_, by_ = x0 + 6, y1 - 26
    _box(b, bx_, by_, floor, bx_ + 20, by_ + 20, floor + 4, MI["planks"])
    _box(b, bx_, by_ + 2, floor + 4, bx_ + 20, by_ + 18, floor + 6, MI["red flower"])  # the blanket
    _box(b, bx_, by_ + 14, floor + 6, bx_ + 6, by_ + 18, floor + 7, MI["white flower"])  # the pillow
    _box(b, tx + 8, ty + 4, floor + 8, tx + 10, ty + 6, floor + 10, MI["lamp"])
    # Terrace in front: plank deck on posts, rail, steps down
    ty0 = y0 - 22
    _box(b, x0 - 2, ty0, floor - 1, x1 + 2, y0, floor, MI["planks"])
    for y in range(ty0 + 3, y0, 4):
        _box(b, x0 - 2, y, floor - 1, x1 + 2, y + 1, floor, MI["wood"])  # the joints between the boards
    for px in range(x0 - 2, x1 + 2, 12):
        _box(b, px, ty0, G, px + 2, ty0 + 2, floor - 1, MI["wood"])
        _box(b, px, ty0, floor, px + 2, ty0 + 2, floor + 9, MI["wood"])
    _box(b, x0 - 2, ty0, floor + 8, x1 + 2, ty0 + 2, floor + 9, MI["wood"])
    _box(b, dx0, ty0, floor, dx0 + 12, ty0 + 2, floor + 9, 0)
    for k in range(3):
        _box(b, dx0, ty0 - 3 * (k + 1), floor - 3 * (k + 1), dx0 + 12, ty0 - 3 * k, floor - 3 * k, MI["planks"])
    # Garden: a low fence of posts and rails (70 cm: jumped over), a gravel path to the gate, beds of flowers
    for gx in range(0, GW, 10):
        for gy in (0, GD - 2):
            _box(b, gx, gy, G, gx + 2, gy + 2, G + 7, MI["wood"])
    for gy in range(0, GD, 10):
        for gx in (0, GW - 2):
            _box(b, gx, gy, G, gx + 2, gy + 2, G + 7, MI["wood"])
    for z in (G + 3, G + 6):
        _box(b, 0, 0, z, GW, 1, z + 1, MI["wood"])
        _box(b, 0, GD - 1, z, GW, GD, z + 1, MI["wood"])
        _box(b, 0, 0, z, 1, GD, z + 1, MI["wood"])
        _box(b, GW - 1, 0, z, GW, GD, z + 1, MI["wood"])
    gate = dx0
    _box(b, gate, 0, G, gate + 12, 2, G + 8, 0)
    # Openings in the other three sides too: a garden one walks out of on any side
    _box(b, GW // 2 - 6, GD - 2, G, GW // 2 + 6, GD, G + 8, 0)
    _box(b, 0, GD // 2 - 6, G, 2, GD // 2 + 6, G + 8, 0)
    _box(b, GW - 2, GD // 2 - 6, G, GW, GD // 2 + 6, G + 8, 0)
    _box(b, gate, 0, G - 1, gate + 12, ty0 - 9, G, MI["gravel"])
    flowers = (MI["red flower"], MI["yellow flower"], MI["white flower"], MI["blue flower"])
    # Each bed in clumps of about a metre, one colour each, the flowers on stems among their leaves
    for bed_x0, bed_x1 in ((4, gx0 - 4), (x1 + 6, GW - 4)):
        clumps = rng.integers(0, 4, size=(GD // 9 + GW // 27 + 2, GW // 9 + 2))
        for y in range(6, GD - 6):
            for x in range(bed_x0, bed_x1):
                r = rng.random()
                if r < 0.18:
                    b[G, y, x] = MI["fern"]
                    b[G + 1, y, x] = flowers[int(clumps[(y + 3 * (x // 9)) // 9, x // 9])]
                elif r < 0.5:
                    b[G, y, x] = MI["clover"] if r < 0.38 else MI["tall grass"]
    door = np.array([dx0 + 6, ty0 - 12, G])
    return b, door


def place(world, block: np.ndarray, centre, *, sink: int = 12) -> np.ndarray:
    """Places `block` with the middle of its footprint at `centre` (x, y m), its platform's top (`sink` voxels up from
    its bottom) at the ground there (the median under it), the air of the block written (the trees there go), earth
    under the platform down to the land. Returns its lowest corner (m)."""
    vs = world.config.voxel
    Z, Y, X = block.shape
    cx, cy = (np.asarray(centre[:2]) / vs).astype(int)
    x0, y0 = cx - X // 2, cy - Y // 2
    hm = world.heightmap[max(y0, 0) : y0 + Y, max(x0, 0) : x0 + X]
    ground = float(np.median(hm)) if hm.size else world.height(*centre[:2])
    z0 = int(np.floor(ground / vs)) - sink + 1
    under = min(z0, 60)
    if under > 0:
        world.paste(np.full((under, Y, X), MI["dirt"], np.int32), np.array([x0, y0, z0 - under]) * vs, air=False)
    origin = np.array([x0, y0, z0]) * vs
    world.paste(block, origin, air=True)
    _grade(world, (x0, y0, X, Y), (z0 + sink) * vs, band=4.0)
    return origin


def _grade(world, rect, level: float, *, band: float = 4.0) -> None:
    """The ground around the footprint `rect` (x0, y0, width, depth voxels) eased from `level` (m) at its edge to the
    land `band` m away (earth filled or cut, grass on top): no bank to climb around a structure set on a slope."""
    vs = world.config.voxel
    x0, y0, X, Y = rect
    r = int(round(band / vs))
    bx0, by0 = max(x0 - r, 0), max(y0 - r, 0)
    bx1 = min(x0 + X + r, world.config.nx)
    by1 = min(y0 + Y + r, world.config.ny)
    nat = world.heightmap[by0:by1, bx0:bx1]
    lo_m = min(level, float(nat.min())) - 0.3
    hi_m = max(level, float(nat.max())) + 0.6
    z0, z1 = int(np.floor(lo_m / vs)), int(np.ceil(hi_m / vs))
    if z1 <= z0:
        return
    blk = world.probe((bx0, by0, z0), (z1 - z0, by1 - by0, bx1 - bx0))
    yy, xx = np.mgrid[by0:by1, bx0:bx1]
    ddx = np.maximum(np.maximum(x0 - xx, xx - (x0 + X - 1)), 0)
    ddy = np.maximum(np.maximum(y0 - yy, yy - (y0 + Y - 1)), 0)
    t = np.clip(np.hypot(ddx, ddy) * vs / band, 0.0, 1.0)
    t = t * t * (3.0 - 2.0 * t)
    target = level + (nat - level) * t
    inside = (ddx == 0) & (ddy == 0)
    zc = (z0 + np.arange(z1 - z0))[:, None, None] * vs
    below = zc < target[None]
    ground = np.isin(blk, [MI["dirt"], MI["grass"], MI["stone"], MI["sand"], MI["gravel"], MI["clover"], MI["tall grass"]])
    fill = below & ~(blk != 0) & ~inside[None]
    cut = ~below & (zc < nat[None] + 0.05) & ground & ~inside[None] & (t[None] < 1.0)
    out = blk.copy()
    out[fill] = MI["dirt"]
    out[cut] = 0
    # Grass on the new top of the eased ground (its highest earth), some clover and blades over it
    changed = (fill | cut).any(axis=0) & ~inside
    earth = np.isin(out, [MI["dirt"], MI["grass"]])
    nzb = out.shape[0]
    top = nzb - 1 - np.argmax(earth[::-1], axis=0)
    jj, ii = np.nonzero(changed & earth.any(axis=0))
    tk = top[jj, ii]
    out[tk, jj, ii] = MI["grass"]
    rng = np.random.default_rng(int(x0 * 7 + y0))
    r = rng.random(len(jj))
    up = tk + 1 < nzb
    sel = up & (r < 0.45) & (out[np.minimum(tk + 1, nzb - 1), jj, ii] == 0)
    out[tk[sel] + 1, jj[sel], ii[sel]] = np.where(r[sel] < 0.3, MI["clover"], MI["tall grass"])
    world.paste(out, np.array([bx0, by0, z0]) * vs, air=True)


def flat_spot(world, size, near, *, radius: float = 25.0, margin: float = 3.0) -> np.ndarray:
    """The middle (x, y m) of the flattest place for a footprint of `size` (x, y m, plus `margin` around) within
    `radius` of `near`: the least rise of the ground under it (a house set there needs no bank around its garden);
    among places nearly as flat, the nearest."""
    from numpy.lib.stride_tricks import sliding_window_view

    vs = world.config.voxel
    step = 4  # voxels between the samples
    hm = world.heightmap[::step, ::step]
    fx, fy = int(np.ceil((size[0] + 2 * margin) / vs / step)), int(np.ceil((size[1] + 2 * margin) / vs / step))
    if hm.shape[0] <= fy or hm.shape[1] <= fx:
        return np.asarray(near[:2], float)
    win = sliding_window_view(hm, (fy, fx))
    rise = win.max(axis=(2, 3)) - win.min(axis=(2, 3))
    jj, ii = np.mgrid[0 : rise.shape[0], 0 : rise.shape[1]]
    cx = (ii + fx / 2) * step * vs
    cy = (jj + fy / 2) * step * vs
    dist = np.hypot(cx - near[0], cy - near[1])
    score = np.where(dist <= radius, rise + 0.01 * dist, np.inf)
    k = np.unravel_index(np.argmin(score), score.shape)
    return np.array([cx[k], cy[k]])
