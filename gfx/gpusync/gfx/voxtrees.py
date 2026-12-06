"""Procedural trees for a voxel world: a skeleton grown by recursive branching (trunk, limbs, branches, twigs, each
tapering, bending toward the light or drooping), tufts of leaves on the twigs, in several species.

A tree is a list of primitives, drawn into the voxels on the GPU (`kernels/kvoxgen.py`, `vox_stamp_*`):
- segments `(x0, y0, z0, x1, y1, z1, r0, r1, material)`: tapered capsules of bark;
- tufts `(x, y, z, r, flattening, density, material, seed)`: clumps of leaves or needles, with holes.
All in voxels of the world. Sizes below are in metres (the same tree at any voxel size)."""

from __future__ import annotations

import math
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Species:
    name: str
    bark: str
    leaves: str
    height: tuple  # trunk length range (m)
    radius: tuple  # trunk radius at the foot (m)
    split: float  # share of the trunk below the first limbs
    limbs: tuple  # number of limbs from the trunk (min, max)
    spread: float  # angle of limbs from the axis (degrees)
    depth: int  # levels of branching below the limbs
    children: tuple  # branches per branch (min, max)
    shrink: float  # length of a child / its parent
    thin: float  # radius of a child / its parent
    up: float  # bending toward the sky per segment (+) or drooping (-)
    tuft: tuple  # radius of a tuft of leaves (m)
    tufts: int  # tufts per twig end
    leader: bool  # the trunk goes on to the top (conifers, birch)
    whorls: bool = False  # branches in rings around the trunk (spruce)
    flatten: float = 1.0  # tufts squashed vertically (< 1)
    density: float = 0.78  # share of a tuft's voxels filled


SPECIES = {
    "oak": Species("oak", "wood", "leaves", (2.6, 4.0), (0.24, 0.38), 0.55, (3, 5), 52.0, 3, (2, 3), 0.72, 0.62, 0.08,
                   (0.55, 0.85), 3, False, flatten=0.8),
    "beech": Species("beech", "beech bark", "beech leaves", (4.0, 6.0), (0.2, 0.3), 0.45, (4, 6), 38.0, 3, (2, 3), 0.7, 0.6,
                     0.14, (0.5, 0.75), 3, False, flatten=0.75),
    "birch": Species("birch", "birch bark", "birch leaves", (6.0, 9.0), (0.11, 0.17), 0.35, (6, 9), 34.0, 2, (2, 3), 0.62,
                     0.55, -0.05, (0.35, 0.55), 2, True, flatten=0.85, density=0.62),
    "pine": Species("pine", "pine bark", "pine needles", (8.0, 12.0), (0.18, 0.28), 0.62, (9, 14), 58.0, 2, (2, 3), 0.55,
                    0.55, 0.22, (0.45, 0.65), 3, True, flatten=0.7, density=0.85),
    "spruce": Species("spruce", "pine bark", "spruce needles", (7.0, 11.0), (0.16, 0.24), 0.12, (5, 6), 82.0, 1, (2, 3), 0.45,
                      0.5, -0.12, (0.32, 0.45), 3, True, whorls=True, flatten=0.5, density=0.85),
    "poplar": Species("poplar", "beech bark", "poplar leaves", (8.0, 11.0), (0.17, 0.25), 0.18, (10, 14), 18.0, 1, (2, 2), 0.55,
                      0.55, 0.25, (0.45, 0.6), 2, True, flatten=1.0),
    "dead": Species("dead", "dead wood", "", (3.0, 6.0), (0.18, 0.3), 0.5, (2, 4), 48.0, 2, (1, 2), 0.65, 0.6, 0.05, (0.0, 0.0),
                    0, False),
}

# Mix of species per biome (0 plains, 1 forest, 2 dry, 3 shore, 4 mountain, 5 taiga)
MIX = {
    0: (("oak", 0.5), ("poplar", 0.2), ("birch", 0.2), ("beech", 0.1)),
    1: (("oak", 0.35), ("beech", 0.3), ("birch", 0.25), ("pine", 0.1)),
    2: (("pine", 0.6), ("dead", 0.25), ("oak", 0.15)),
    3: (("pine", 0.7), ("birch", 0.3)),
    4: (("spruce", 0.6), ("pine", 0.3), ("dead", 0.1)),
    5: (("spruce", 0.55), ("pine", 0.25), ("birch", 0.2)),
    8: (("spruce", 0.5), ("dead", 0.5)),
}


# (the mountains: a forest of conifers on their lower slopes, as in the Alps, thinning out toward the tree line, see
# `_site`)
CHANCE = {0: 0.10, 1: 0.55, 2: 0.08, 3: 0.04, 4: 0.5, 5: 0.45, 6: 0.0, 7: 0.0, 8: 0.03}
CONIFERS = (("spruce", 0.65), ("pine", 0.35))


def _site(rng, height_vox, biome, x: float, y: float, voxel: float, ground: float, tree_line: float, chance: dict,
          lo: int = 0) -> tuple:  # fmt: skip
    """The tree of a cell, if any: (species name, scale), or (None, 0) — the same draws whoever asks (the detailed
    world, the coarse ring). `ground`, `tree_line`: heights in one frame (m). Forests thin out over the last 260 m
    below the tree line, conifers take over and trees grow smaller toward it; none on slopes steeper than about 50°;
    the biome is read a few metres off the tree (a ragged edge where two meet, not a line)."""
    ny, nx = biome.shape
    jx, jy = rng.normal(0.0, 7.0 / voxel, 2)
    bi = min(max(math.floor(x + jx) + lo, 0), nx - 1)
    bj = min(max(math.floor(y + jy) + lo, 0), ny - 1)
    kind = int(biome[bj, bi])
    i = min(max(math.floor(x) + lo, 0), nx - 1)
    j = min(max(math.floor(y) + lo, 0), ny - 1)
    k = max(int(round(1.0 / voxel)), 1)
    i0, i1, j0, j1 = max(i - k, 0), min(i + k, nx - 1), max(j - k, 0), min(j + k, ny - 1)
    slope = max(abs(float(height_vox[j, i1]) - float(height_vox[j, i0])) / max(i1 - i0, 1),
                abs(float(height_vox[j1, i]) - float(height_vox[j0, i])) / max(j1 - j0, 1))  # fmt: skip
    alt = min(max((tree_line - ground) / 260.0, 0.0), 1.0)
    steep = min(max((1.2 - slope) / 0.45, 0.0), 1.0)
    p = chance.get(kind, 0.0) * alt**0.7 * steep
    u = rng.random()
    high = min(max((ground - (tree_line - 380.0)) / 250.0, 0.0), 1.0)
    v = rng.random()
    if u >= p:
        return None, 0.0, kind
    mix = CONIFERS if v < high else MIX.get(kind, MIX[0])
    names, weights = zip(*mix)
    name = str(rng.choice(names, p=np.array(weights) / sum(weights)))
    scale = rng.uniform(0.65, 1.15) * (1.0 - 0.45 * min(max((ground - (tree_line - 180.0)) / 180.0, 0.0), 1.0))
    return name, scale, kind


def _orthonormal(d) -> tuple:
    """Two unit vectors across `d` (plain floats: numpy is slow on vectors of three)."""
    dx, dy, dz = float(d[0]), float(d[1]), float(d[2])
    ax, ay = (1.0, 0.0) if abs(dx) < 0.9 else (0.0, 1.0)
    # u = d × a (a has no z)
    ux, uy, uz = -dz * ay, dz * ax, dx * ay - dy * ax
    n = math.sqrt(ux * ux + uy * uy + uz * uz)
    ux, uy, uz = ux / n, uy / n, uz / n
    return (ux, uy, uz), (dy * uz - dz * uy, dz * ux - dx * uz, dx * uy - dy * ux)


def _tilt(d, angle: float, around: float) -> np.ndarray:
    (ux, uy, uz), (vx, vy, vz) = _orthonormal(d)
    r = math.radians(angle)
    c, s_ = math.cos(r), math.sin(r)
    ca, sa = math.cos(around), math.sin(around)
    ox = float(d[0]) * c + (ux * ca + vx * sa) * s_
    oy = float(d[1]) * c + (uy * ca + vy * sa) * s_
    oz = float(d[2]) * c + (uz * ca + vz * sa) * s_
    n = math.sqrt(ox * ox + oy * oy + oz * oz)
    return np.array([ox / n, oy / n, oz / n])


def grow(species: Species, base: np.ndarray, rng: np.random.Generator, material: dict, scale: float = 1.0) -> tuple:
    """One tree at `base` (m): `(segments, tufts)` in metres, lists of tuples (material numbers from `material`)."""
    sp = species
    segs, tufts = [], []
    bark = material[sp.bark]
    leaf = material[sp.leaves] if sp.leaves else 0
    height = rng.uniform(*sp.height) * scale
    r0 = rng.uniform(*sp.radius) * scale

    def leaves_at(p: np.ndarray, d: np.ndarray, count: int, size: float) -> None:
        for _ in range(count):
            off = rng.normal(0.0, size * 0.55, 3)
            off[2] = abs(off[2]) * 0.4 + size * 0.15
            r = rng.uniform(*sp.tuft) * scale
            # The twig stays inside the solid core of its tuft (no tuft floats beside its branch)
            v = off + d * size * 0.3
            reach = math.sqrt(v[0] ** 2 + v[1] ** 2 + (v[2] / max(sp.flatten, 0.3)) ** 2)
            if reach > 0.4 * r:
                v = v * (0.4 * r / reach)
            tufts.append((*(p + v), r, sp.flatten, sp.density, leaf, int(rng.integers(0, 2**30))))

    def branch(p: np.ndarray, d: np.ndarray, length: float, radius: float, level: int) -> None:
        # A branch in 3 bending segments
        n = 3
        q = p.copy()
        rad = radius
        for k in range(n):
            d = d + np.array([0.0, 0.0, sp.up]) + rng.normal(0.0, 0.12, 3)
            d /= np.linalg.norm(d)
            nxt = q + d * length / n
            r_end = max(radius * (1.0 - 0.45 * (k + 1) / n), 0.03 * scale)
            segs.append((*q, *nxt, rad, r_end, bark))
            q, rad = nxt, r_end
            # Leaves along the outer part of thin branches (conifers: needles all along their branches)
            if leaf and ((sp.leader and sp.flatten < 0.8) or (level >= sp.depth - 1 and k >= 1 and rng.random() < 0.6)):
                leaves_at(q, d, 1, length * 0.35)
        if level >= sp.depth:
            if leaf:
                leaves_at(q, d, sp.tufts, length * 0.6)
            return
        for c in range(int(rng.integers(sp.children[0], sp.children[1] + 1))):
            around = rng.uniform(0, 2 * math.pi)
            cd = _tilt(d, rng.uniform(25.0, 45.0), around)
            branch(q, cd, length * sp.shrink * rng.uniform(0.8, 1.1), rad * sp.thin * 1.2, level + 1)

    # Trunk, with a gentle lean and kinks
    up = np.array([0.0, 0.0, 1.0])
    lean = _tilt(up, rng.uniform(0.0, 6.0), rng.uniform(0, 2 * math.pi))
    p = np.asarray(base, float) - np.array([0.0, 0.0, 0.15 * scale])
    n_trunk = 6
    d = lean
    top_len = height
    pts = [p.copy()]
    for k in range(n_trunk):
        d = d + rng.normal(0.0, 0.04, 3) + np.array([0.0, 0.0, 0.05])
        d /= np.linalg.norm(d)
        nxt = pts[-1] + d * top_len / n_trunk
        t0, t1 = k / n_trunk, (k + 1) / n_trunk
        # Flared foot, tapering to 35 % at the top for a leader, 65 % otherwise
        end = 0.35 if sp.leader else 0.65
        ra = r0 * (1.0 - (1.0 - end) * t0) * (1.0 + 0.6 * max(0.0, 1.0 - t0 * 8))
        rb = r0 * (1.0 - (1.0 - end) * t1)
        segs.append((*pts[-1], *nxt, ra, rb, bark))
        pts.append(nxt)
    # Roots at the foot: a few short buttresses into the ground
    for k in range(int(rng.integers(3, 6))):
        a = rng.uniform(0, 2 * math.pi) + k
        tip = pts[0] + np.array([math.cos(a), math.sin(a), -0.25]) * r0 * 3.5
        segs.append((*(pts[0] + np.array([0, 0, r0 * 0.8])), *tip, r0 * 0.5, r0 * 0.15, bark))
    # Limbs
    limbs = int(rng.integers(sp.limbs[0], sp.limbs[1] + 1))
    for k in range(limbs):
        if sp.whorls:
            # Spruce: rings of branches from the split up to the top, shorter higher up, drooping
            t = sp.split + (1.0 - sp.split) * (k + rng.uniform(0, 1)) / limbs
        elif sp.leader:
            t = sp.split + (0.95 - sp.split) * rng.uniform(0, 1)
        else:
            t = sp.split + rng.uniform(-0.05, 0.25)
        idx = min(int(t * n_trunk), n_trunk - 1)
        f = t * n_trunk - idx
        origin = pts[idx] + (pts[idx + 1] - pts[idx]) * f
        if sp.whorls:
            ring = int(rng.integers(4, 7))
            for j in range(ring):
                around = 2 * math.pi * j / ring + rng.uniform(-0.3, 0.3) + k
                cd = _tilt(up, sp.spread + rng.uniform(-8, 8), around)
                length = (1.0 - t) * height * 0.42 * rng.uniform(0.85, 1.1) + 0.3 * scale
                branch(origin, cd, length, r0 * 0.28, 1)
            continue
        around = rng.uniform(0, 2 * math.pi)
        cd = _tilt(lean, sp.spread + rng.uniform(-10, 10), around)
        length = height * (0.55 if not sp.leader else 0.38 * (1.2 - t)) * rng.uniform(0.8, 1.15)
        branch(origin, cd, length, r0 * (0.55 if not sp.leader else 0.32), 1)
    # The top of a tree without a leader is its limbs; with one, leaves around the top
    if leaf and sp.leader:
        leaves_at(pts[-1], lean, sp.tufts + 2, height * 0.08)
    return segs, tufts


def remains(base: np.ndarray, rng: np.random.Generator, material: dict) -> tuple:
    """A fallen log with moss, a stump, or a ring of mushrooms, at `base` (m)."""
    segs, tufts = [], []
    roll = rng.random()
    if roll < 0.4:
        # Fallen log: a long trunk on the ground, a few broken limbs, moss on top
        a = rng.uniform(0, 2 * math.pi)
        length = rng.uniform(2.5, 5.0)
        r = rng.uniform(0.15, 0.28)
        d = np.array([math.cos(a), math.sin(a), 0.0])
        p0 = base + np.array([0.0, 0.0, r * 0.7])
        p1 = p0 + d * length + np.array([0.0, 0.0, rng.uniform(-0.1, 0.15)])
        bark = material[str(rng.choice(["dead wood", "wood", "birch bark"]))]
        segs.append((*p0, *p1, r, r * 0.8, bark))
        for _ in range(int(rng.integers(1, 4))):
            t = rng.uniform(0.3, 0.9)
            q = p0 + (p1 - p0) * t
            e = q + _tilt(np.array([0.0, 0.0, 1.0]), rng.uniform(30, 70), rng.uniform(0, 2 * math.pi)) * rng.uniform(0.4, 0.9)
            segs.append((*q, *e, r * 0.35, r * 0.15, bark))
        n = max(int(length / 0.6), 1)
        for k in range(n):
            q = p0 + (p1 - p0) * (k + 0.5) / n + np.array([0.0, 0.0, r * 0.7])
            tufts.append((*q, r * rng.uniform(0.8, 1.3), 0.45, 0.8, material["moss"], int(rng.integers(0, 2**30))))
    elif roll < 0.7:
        # Stump with roots, moss on its cut
        r = rng.uniform(0.2, 0.35)
        h = rng.uniform(0.3, 0.7)
        bark = material[str(rng.choice(["wood", "dead wood", "pine bark"]))]
        segs.append((*(base - np.array([0, 0, 0.1])), *(base + np.array([0, 0, h])), r * 1.2, r, bark))
        for k in range(4):
            a = k * math.pi / 2 + rng.uniform(-0.4, 0.4)
            tip = base + np.array([math.cos(a), math.sin(a), -0.2]) * r * 3.0
            segs.append((*(base + np.array([0, 0, 0.1])), *tip, r * 0.5, r * 0.15, bark))
        tufts.append((*(base + np.array([0, 0, h])), r * 0.9, 0.3, 0.9, material["moss"], int(rng.integers(0, 2**30))))
    else:
        # Mushrooms: a small ring, red or brown caps on pale stems
        cap = material[str(rng.choice(["mushroom cap", "brown cap"]))]
        n = int(rng.integers(3, 8))
        a0 = rng.uniform(0, 2 * math.pi)
        for k in range(n):
            a = a0 + 2 * math.pi * k / n
            q = base + np.array([math.cos(a), math.sin(a), 0.0]) * rng.uniform(0.3, 0.8)
            h = rng.uniform(0.08, 0.2)
            segs.append((*q, *(q + np.array([0, 0, h])), 0.03, 0.025, material["mushroom stem"]))
            tufts.append((*(q + np.array([0, 0, h + 0.03])), rng.uniform(0.06, 0.12), 0.45, 1.0, cap, int(rng.integers(0, 2**30))))
    return segs, tufts


def finish(steps):
    """Runs a generator of steps (`forest_steps`, `VoxelWorld.generate_steps`…) to its end; returns what it returns."""
    while True:
        try:
            next(steps)
        except StopIteration as done:
            return done.value


_GROWN: "OrderedDict" = OrderedDict()  # trees grown per cell of the land (voxels of the land), most recent last


def cell_rng(seed: int, salt: int, i: int, j: int) -> np.random.Generator:
    """Random numbers of one cell of a grid over the endless land: the same whichever world draws them."""
    return np.random.default_rng([seed & 0xFFFFFFFF, salt, i & 0xFFFFFFFF, j & 0xFFFFFFFF])


def cells_over(origin: tuple, size: tuple, cell: float, margin: float = 0.0):
    """Cells `(i, j, ox, oy)` of a grid of `cell` voxels over the land that may hold a point within `margin` voxels
    of a world of `size` voxels whose corner is `origin` (voxels); `ox, oy`: that corner, to bring points home."""
    ox, oy = origin
    for gj in range(int(math.floor((oy - margin) / cell)), int(math.floor((oy + size[1] + margin) / cell)) + 1):
        for gi in range(int(math.floor((ox - margin) / cell)), int(math.floor((ox + size[0] + margin) / cell)) + 1):
            yield gi, gj, ox, oy


def forest(height_vox: np.ndarray, biome: np.ndarray, voxel: float, seed: int, **kw) -> tuple:
    """Trees over a map of the ground (voxels) by biome, on a jittered grid of `spacing` m over the endless land (each
    cell draws its own tree: the same whichever world grows it; `origin`: the map's corner, voxels): `(segments,
    tufts)` as float32 arrays in voxels, and the list of trunk positions."""
    return finish(forest_steps(height_vox, biome, voxel, seed, **kw))


def forest_steps(height_vox: np.ndarray, biome: np.ndarray, voxel: float, seed: int, *, spacing: float = 4.2,
                 chance: dict | None = None, material: dict, origin: tuple = (0, 0), sea: float = -1e9, floor: int = 0,
                 tree_line: float = 1e9):  # fmt: skip
    """`forest` as a generator that pauses after each tree it grows (those met before are kept: no pause), and
    returns what `forest` does."""
    chance = chance or CHANCE
    ny, nx = height_vox.shape
    cell = spacing / voxel
    segs, tufts, trunks = [], [], []
    to_vox = 1.0 / voxel
    for gi, gj, ox, oy in cells_over(origin, (nx, ny), cell):
        rng = cell_rng(seed, 7, gi, gj)
        x = (gi + rng.uniform(0.15, 0.85)) * cell - ox
        y = (gj + rng.uniform(0.15, 0.85)) * cell - oy
        if not (0 <= x < nx and 0 <= y < ny):
            continue
        i, j = int(x), int(y)
        # (in the land: the map's heights are above the world's floor, `floor` voxels up)
        ground = (math.floor(height_vox[j, i]) + 1 + floor) * voxel
        if ground < sea + 0.3 or ground > tree_line:
            continue  # no tree in the sea or on its edge, nor above the tree line
        name, scale, kind = _site(rng, height_vox, biome, x, y, voxel, ground, tree_line, chance)
        # Each cell's tree is grown once (in voxels of the land) and kept: a world moving through the land meets the
        # same cells again and again
        key = (seed, voxel, gi, gj, kind, name, int(math.floor(height_vox[j, i])) + floor, id(material))
        grown = _GROWN.get(key)
        if grown is None:
            s, t, trunk = [], [], None
            lx, ly = (x + ox) * voxel, (y + oy) * voxel
            if name is None:
                # No tree here: in a forest, sometimes what an old one left (a log, a stump) or mushrooms
                if kind in (1, 5) and rng.random() < 0.35:
                    s, t = remains(np.array([lx, ly, ground]), rng, material)
            else:
                s, t = grow(SPECIES[name], np.array([lx, ly, ground]), rng, material, scale)
                trunk = (lx, ly, name)
            S_ = np.array(s, np.float64).reshape(-1, 9)
            S_[:, :8] *= to_vox
            T_ = np.array(t, np.float64).reshape(-1, 8)
            T_[:, :4] *= to_vox
            grown = (S_, T_, trunk)
            _GROWN[key] = grown
            if len(_GROWN) > 6000:
                _GROWN.popitem(last=False)
            if name is not None:
                yield
        S_, T_, trunk = grown
        if len(S_):
            S_ = S_.copy()
            S_[:, [0, 3]] -= ox
            S_[:, [1, 4]] -= oy
            S_[:, [2, 5]] -= floor
            segs.append(S_)
        if len(T_):
            T_ = T_.copy()
            T_[:, 0] -= ox
            T_[:, 1] -= oy
            T_[:, 2] -= floor
            tufts.append(T_)
        if trunk is not None:
            trunks.append((trunk[0] - ox * voxel, trunk[1] - oy * voxel, trunk[2]))
    S = np.concatenate(segs).astype(np.float32) if segs else np.zeros((0, 9), np.float32)
    T = np.concatenate(tufts).astype(np.float32) if tufts else np.zeros((0, 8), np.float32)
    return S, T, trunks


# The same trees drawn simply (a trunk and masses of leaves, or a cone): for coarse worlds seen from afar. Per species:
# centre of the crown, its radius and its height (shares of the trunk's length), drawn as a cone (conifers)
SIMPLE = {
    "oak": (0.95, 0.85, 0.8, False), "beech": (1.0, 0.7, 0.8, False), "birch": (0.8, 0.28, 0.9, False),
    "pine": (0.9, 0.34, 0.45, False), "spruce": (0.55, 0.32, 1.0, True), "poplar": (0.7, 0.2, 1.0, False),
    "dead": (0.0, 0.0, 0.0, False),
}


def simple_forest(height_vox: np.ndarray, biome: np.ndarray, voxel: float, seed: int, **kw) -> list:
    """The trees `forest` grows, at the same places, of the same species and sizes, as rows for the fill kernel (x, y,
    base, trunk, radius, crown radius, crown height, kind + 4 (leaves + 256 bark)) in voxels of this map (`height_vox`,
    `biome` with a margin of `pad` voxels; `origin`: the corner of the map without it). Nothing is grown: cheap."""
    return finish(simple_forest_steps(height_vox, biome, voxel, seed, **kw))


def simple_forest_steps(height_vox: np.ndarray, biome: np.ndarray, voxel: float, seed: int, *, material: dict,
                        origin: tuple = (0, 0), pad: int = 0, spacing: float = 4.2, sea: float = -1e9, tree_line: float = 1e9):  # fmt: skip
    """`simple_forest` as a generator that pauses every 48 cells; returns its rows."""
    chance = CHANCE
    ny, nx = height_vox.shape[0] - 2 * pad, height_vox.shape[1] - 2 * pad
    cell = spacing / voxel
    to_vox = 1.0 / voxel
    rows = []
    for n_, (gi, gj, ox, oy) in enumerate(cells_over(origin, (nx, ny), cell, margin=pad)):
        if n_ % 48 == 47:
            yield
        rng = cell_rng(seed, 7, gi, gj)
        x = (gi + rng.uniform(0.15, 0.85)) * cell - ox
        y = (gj + rng.uniform(0.15, 0.85)) * cell - oy
        if not (-pad <= x < nx + pad and -pad <= y < ny + pad):
            continue
        i, j = int(math.floor(x)) + pad, int(math.floor(y)) + pad
        gz_ = (math.floor(height_vox[j, i]) + 1) * voxel
        if gz_ < sea + 0.3 or gz_ > tree_line:
            continue
        name, scale, kind = _site(rng, height_vox, biome, x, y, voxel, gz_, tree_line, chance, lo=pad)
        if name is None:
            continue
        sp = SPECIES[name]
        height = rng.uniform(*sp.height) * scale * to_vox
        r0 = rng.uniform(*sp.radius) * scale * to_vox
        centre, rad, ch, cone = SIMPLE[name]
        bark = material[sp.bark]
        leaf = material[sp.leaves] if sp.leaves else 0
        base = math.floor(height_vox[j, i]) + 1.0
        if cone:
            rows.append((x, y, base, height, r0, rad * height, 0.0, 1 + 4 * (leaf + 256 * bark)))
        elif leaf:
            crown_h = ch * height
            trunk = centre * height - 0.15 * crown_h
            rows.append((x, y, base, trunk, r0, rad * height, crown_h, 0 + 4 * (leaf + 256 * bark)))
        else:
            rows.append((x, y, base, height, r0, 0.01, 0.01, 0 + 4 * (0 + 256 * bark)))
    return rows
