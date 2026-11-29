"""Terraforming: reshape the ground around a point (raise, lower, smooth, flatten), keeping its layers.

    terraform(world, centre, radius, "raise", strength=0.3)    # a mound (m at the middle, less toward the rim)
    terraform(world, centre, radius, "lower")                  # a hollow
    terraform(world, centre, radius, "smooth")                 # the bumps eased out
    terraform(world, centre, radius, "flatten", level=z)       # toward one height (default: the middle's ground)

Works on the columns within `radius` of `centre`: the ground's top in each (the highest voxel of natural ground in
a window around the centre's height: trees, buildings and plants are not ground), a new height from the tool
(full at the middle, easing to nothing at the rim), then each column rebuilt: raised ground is the column's own
under-layer (dirt under grass, sand under sand…) capped by its surface; lowered ground keeps its surface material
on the new top. Plants on a changed column go. One step of `undo` per call."""

from __future__ import annotations

import numpy as np

from .voxels import MATERIAL_INDEX, MATERIALS

# Natural ground (what the tools reshape): not trees, plants, buildings
_GROUND_NAMES = ("grass", "dirt", "stone", "sand", "snow", "gravel", "clay", "coal ore", "iron ore", "gold ore", "granite",
                 "basalt", "dry grass", "moss", "leaf litter", "ash")  # fmt: skip
GROUND = np.zeros(256, bool)
GROUND[[MATERIAL_INDEX[n] for n in _GROUND_NAMES]] = True
PLANT = np.zeros(256, bool)
PLANT[[i for i, m in enumerate(MATERIALS) if m.passable]] = True
# What lies under a surface material when the ground is raised (the rest: itself)
_UNDER = {"grass": "dirt", "dry grass": "dirt", "moss": "dirt", "leaf litter": "dirt", "snow": "dirt"}
UNDER = np.arange(256, dtype=np.int32)
for _a, _b in _UNDER.items():
    UNDER[MATERIAL_INDEX[_a]] = MATERIAL_INDEX[_b]

KINDS = ("raise", "lower", "smooth", "flatten")
_RNG = np.random.default_rng(7)


def _blur(h: np.ndarray, valid: np.ndarray, r: int) -> np.ndarray:
    """Mean of the valid heights within a square of half side `r` (a box filter, separable)."""
    w = valid.astype(np.float64)
    a = np.where(valid, h, 0.0)

    def box(x):
        p = np.pad(x, r, mode="edge")
        c = np.cumsum(np.cumsum(p, 0), 1)
        c = np.pad(c, ((1, 0), (1, 0)))
        k = 2 * r + 1
        return c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]

    return box(a) / np.maximum(box(w), 1e-9)


def terraform(world, centre, radius: float, kind: str, *, strength: float = 0.3, level: float | None = None,
              depth: float | None = None) -> int:  # fmt: skip
    """Reshapes the ground within `radius` (m) of `centre` (m). `strength`: metres at the middle (raise, lower), or
    how much of the way (smooth, flatten: 0 to 1). `level`: the height to flatten to (m; default the ground under
    the middle). `depth`: the window searched for the ground, above and below the centre (m; default the radius and
    two metres). Returns the number of voxels changed."""
    if kind not in KINDS:
        raise ValueError(f"terraform: kind {kind!r} (one of {KINDS})")
    vs = world.config.voxel
    c = np.asarray(centre, float) / vs
    r = max(radius / vs, 1.0)
    win = int(np.ceil((depth if depth is not None else radius + 2.0) / vs))
    lo = np.floor([c[0] - r, c[1] - r, c[2] - win]).astype(int)
    hi = np.floor([c[0] + r, c[1] + r, c[2] + win]).astype(int)
    lo = np.maximum(lo, 0)
    hi = np.minimum(hi, world.dims * 8 - 1)
    if (hi < lo).any():
        return 0
    shape = tuple((hi - lo + 1)[::-1])
    blk = world.probe(lo, shape).astype(np.int32)  # (z, y, x)
    nz, ny, nx = blk.shape
    g = GROUND[blk]
    has = g.any(0)
    # Top of the ground in each column: the voxel above its highest ground voxel (in the block)
    top = np.where(has, nz - np.argmax(g[::-1], 0), 0).astype(np.float64)
    yy, xx = np.mgrid[0:ny, 0:nx]
    d = np.hypot(xx + lo[0] + 0.5 - c[0], yy + lo[1] + 0.5 - c[1]) / r
    fall = np.clip(1.0 - d, 0.0, 1.0)
    fall = fall * fall * (3.0 - 2.0 * fall)  # smooth: full at the middle, nothing at the rim
    s = strength
    if kind == "raise":
        new = top + s / vs * fall
    elif kind == "lower":
        new = top - s / vs * fall
    elif kind == "smooth":
        new = top + (_blur(top, has, max(int(r / 3), 1)) - top) * fall * min(max(s, 0.0), 1.0) * 2.0
    else:
        mi, mj = int(np.clip(round(c[0] - lo[0] - 0.5), 0, nx - 1)), int(np.clip(round(c[1] - lo[1] - 0.5), 0, ny - 1))
        tgt = (level / vs - lo[2]) if level is not None else top[mj, mi]
        new = top + (tgt - top) * fall * min(max(s, 0.0), 1.0) * 2.0
    # Rounded by chance (dithered): many small steps add up to a smooth slope, not terraces
    new = np.clip(np.floor(new + _RNG.random(new.shape)), 1, nz - 1).astype(int)
    old = top.astype(int)
    change = has & (new != old)
    if not change.any():
        return 0
    out = blk.copy()
    z = np.arange(nz)[:, None, None]
    # Surface material and under-layer of each column (its top ground voxel)
    surf = np.take_along_axis(blk, np.clip(old - 1, 0, nz - 1)[None], 0)[0]
    under = UNDER[surf]
    # Plants standing on a changed column go
    out[(PLANT[blk]) & change[None]] = 0
    up = change & (new > old)
    down = change & (new < old)
    # Raised: the old top becomes under-layer, new under-layer up to the new top, capped by the surface
    fill = up[None] & (z >= old[None] - 1) & (z < new[None] - 1) & ((out == 0) | GROUND[out])
    out = np.where(fill, under[None], out)
    capz = (z == new[None] - 1) & up[None] & ((out == 0) | GROUND[out] | (z == old[None] - 1))
    out = np.where(capz, surf[None], out)
    # Lowered: ground above the new top goes (only natural ground), the surface laid on the new top
    cut = down[None] & (z >= new[None]) & GROUND[blk]
    out = np.where(cut, 0, out)
    out = np.where(down[None] & (z == new[None] - 1) & GROUND[out], surf[None], out)
    n = int((out != blk).sum())
    if n:
        world.paste(out, (lo + 0.5) * vs, air=True)
    return n
