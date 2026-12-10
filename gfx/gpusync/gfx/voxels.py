"""Micro-voxel world (voxels of a few centimetres), generated, edited and ray traced on the GPU.

The world is cut into bricks of 8³ voxels (`kernels/kvoxel.py`): an empty brick or a brick of a single material
costs one integer; only the mixed bricks store their 512 voxels. Editing a few voxels changes the arrays in place on
the GPU (`gs.write`, `gs.atomic_*` with `out=`), without copying the world. The image comes from one ray per pixel
through the bricks, lit by the sun and the sky of a `SkyRenderer`."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

import gpusync as gs

from .kernels.k3d import upload_f32
from .kernels.k3d import upload_i32, upload_u32
from .kernels.kvoxel import vox_coarse, vox_edit_alloc, vox_edit_fill, vox_edit_sphere, vox_gather, vox_probe, vox_render, vox_restore, vox_write, vox_write_mask
from .kernels.kvoxgen import ero_apply, ero_droplets, vox_classify_map, vox_columns, vox_fill_map, vox_stamp_segments, vox_stamp_tufts
from .procedural import sky_light


@dataclass(frozen=True)
class Material:
    """A material: linear albedo, light emitted (radiance relative to a white surface in full sun), physical properties
    for the simulations (`density` in kg/m³, `hardness` 0 = removed at once, `granular`: falls and slides like sand,
    `span`: how far it holds out sideways from a support, in voxels; `burns`: the material it becomes when it catches
    fire, `ashes`: what it leaves when burnt out, "" = air)."""

    name: str
    albedo: tuple[float, float, float]
    emission: float = 0.0
    texture: tuple[float, float] = (0.0, 0.0)  # size of its patches (m) and how much they vary (0: plain)
    density: float = 2000.0
    hardness: float = 1.0
    granular: bool = False
    transparent: bool = False
    span: int = 20
    burns: str = ""
    ashes: str = ""
    passable: bool = False  # walked through, water and particles pass (plants)

    @property
    def flammable(self) -> bool:
        return bool(self.burns)

    @property
    def burning(self) -> bool:
        return self.name.startswith("burning")


# Material number = index (0 is air); 256 at most (one byte per voxel)
MATERIALS: list[Material] = [
    Material("air", (0.0, 0.0, 0.0), density=1.2, hardness=0.0),
    Material("grass", (0.075, 0.13, 0.045), texture=(1.6, 0.5), density=1400.0, hardness=0.4, span=6),
    Material("dirt", (0.20, 0.14, 0.09), texture=(0.5, 0.3), density=1500.0, hardness=0.4, span=6),
    Material("stone", (0.36, 0.36, 0.38), texture=(0.8, 0.35), density=2600.0, hardness=1.5, span=30),
    Material("sand", (0.46, 0.40, 0.29), texture=(0.9, 0.25), density=1600.0, hardness=0.3, granular=True),
    Material("snow", (0.82, 0.85, 0.90), texture=(1.5, 0.06), density=300.0, hardness=0.1, granular=True),
    Material("wood", (0.13, 0.09, 0.06), texture=(0.15, 0.3), density=700.0, hardness=0.8, span=60, burns="burning wood", ashes="charcoal"),
    Material("leaves", (0.06, 0.14, 0.04), texture=(0.6, 0.45), density=200.0, hardness=0.1, span=45, burns="burning leaves"),
    Material("brick", (0.50, 0.19, 0.14), density=1900.0, hardness=1.2, span=30),
    Material("gravel", (0.42, 0.40, 0.37), texture=(0.12, 0.45), density=1800.0, hardness=0.4, granular=True),
    Material("clay", (0.52, 0.44, 0.38), texture=(0.7, 0.2), density=1800.0, hardness=0.5, span=8),
    Material("coal ore", (0.16, 0.16, 0.17), density=2200.0, hardness=1.6, span=30),
    Material("iron ore", (0.47, 0.36, 0.30), density=3500.0, hardness=1.8, span=30),
    Material("gold ore", (0.68, 0.55, 0.22), density=4000.0, hardness=1.8, span=30),
    Material("granite", (0.48, 0.42, 0.40), texture=(0.15, 0.4), density=2700.0, hardness=2.0, span=40),
    Material("basalt", (0.18, 0.18, 0.19), texture=(0.6, 0.3), density=2900.0, hardness=2.0, span=40),
    Material("glass", (0.70, 0.86, 0.84), density=2500.0, hardness=0.3, transparent=True, span=15),
    Material("lamp", (0.95, 0.85, 0.60), emission=0.8, density=2000.0, hardness=0.3, span=10),
    Material("lava", (0.80, 0.25, 0.05), emission=2.0, density=3100.0, hardness=0.0, span=4),
    Material("planks", (0.48, 0.34, 0.20), texture=(0.2, 0.25), density=600.0, hardness=0.6, span=40, burns="burning wood", ashes="charcoal"),
    Material("cobblestone", (0.33, 0.33, 0.34), texture=(0.25, 0.45), density=2400.0, hardness=1.3, span=30),
    Material("ice", (0.70, 0.80, 0.90), density=917.0, hardness=0.6, transparent=True, span=15),
    Material("pine needles", (0.04, 0.10, 0.05), texture=(0.5, 0.3), density=200.0, hardness=0.1, span=45, burns="burning leaves"),
    Material("dry grass", (0.26, 0.24, 0.10), texture=(1.0, 0.35), density=1400.0, hardness=0.4, span=6, burns="burning grass", ashes="ash"),
    Material("moss", (0.09, 0.17, 0.06), texture=(0.4, 0.4), density=1200.0, hardness=0.3, span=6),
    Material("ash", (0.20, 0.19, 0.18), density=500.0, hardness=0.05, granular=True),
    Material("charcoal", (0.035, 0.03, 0.03), density=400.0, hardness=0.3, span=15),
    Material("burning wood", (0.10, 0.03, 0.01), emission=1.6, density=600.0, hardness=0.3, span=40, ashes="charcoal"),
    Material("burning leaves", (0.12, 0.05, 0.01), emission=2.2, density=150.0, hardness=0.05, span=45),
    Material("burning grass", (0.12, 0.06, 0.02), emission=1.4, density=1200.0, hardness=0.3, span=6, ashes="ash"),
]
# Plants: walked through, let water and light through (a little), burn
MATERIALS += [
    Material("tall grass", (0.085, 0.15, 0.045), texture=(1.6, 0.5), density=300.0, hardness=0.05, span=4, burns="burning grass", passable=True),
    Material("dry tall grass", (0.30, 0.27, 0.12), texture=(1.2, 0.4), density=300.0, hardness=0.05, span=4, burns="burning grass", passable=True),
    Material("red flower", (0.55, 0.05, 0.04), density=200.0, hardness=0.05, span=4, burns="burning grass", passable=True),
    Material("yellow flower", (0.70, 0.55, 0.04), density=200.0, hardness=0.05, span=4, burns="burning grass", passable=True),
    Material("white flower", (0.75, 0.75, 0.72), density=200.0, hardness=0.05, span=4, burns="burning grass", passable=True),
    Material("blue flower", (0.15, 0.20, 0.60), density=200.0, hardness=0.05, span=4, burns="burning grass", passable=True),
    Material("fern", (0.05, 0.16, 0.04), texture=(0.4, 0.4), density=200.0, hardness=0.05, span=6, burns="burning leaves", passable=True),
    Material("bush leaves", (0.05, 0.12, 0.04), texture=(0.4, 0.45), density=200.0, hardness=0.1, span=10, burns="burning leaves"),
    # Trees (voxtrees.py): barks and foliage by species
    Material("beech bark", (0.30, 0.29, 0.27), texture=(0.3, 0.25), density=700.0, hardness=0.8, span=60, burns="burning wood", ashes="charcoal"),
    Material("birch bark", (0.66, 0.64, 0.60), texture=(0.35, 0.7), density=650.0, hardness=0.7, span=50, burns="burning wood", ashes="charcoal"),
    Material("pine bark", (0.20, 0.11, 0.07), texture=(0.2, 0.4), density=550.0, hardness=0.7, span=60, burns="burning wood", ashes="charcoal"),
    Material("dead wood", (0.24, 0.22, 0.20), texture=(0.25, 0.3), density=450.0, hardness=0.5, span=40, burns="burning wood", ashes="charcoal"),
    Material("beech leaves", (0.08, 0.17, 0.04), texture=(0.5, 0.4), density=200.0, hardness=0.1, span=45, burns="burning leaves"),
    Material("birch leaves", (0.13, 0.22, 0.05), texture=(0.4, 0.4), density=200.0, hardness=0.1, span=45, burns="burning leaves"),
    Material("poplar leaves", (0.09, 0.16, 0.05), texture=(0.4, 0.45), density=200.0, hardness=0.1, span=45, burns="burning leaves"),
    Material("spruce needles", (0.025, 0.07, 0.045), texture=(0.4, 0.35), density=200.0, hardness=0.1, span=45, burns="burning leaves"),
    # Ground cover
    Material("clover", (0.055, 0.12, 0.035), texture=(0.7, 0.45), density=200.0, hardness=0.05, span=4, burns="burning grass", passable=True),
    Material("leaf litter", (0.21, 0.12, 0.05), texture=(0.35, 0.5), density=600.0, hardness=0.2, span=6, burns="burning grass", ashes="ash"),
    Material("mushroom cap", (0.55, 0.06, 0.03), density=300.0, hardness=0.05, span=6, passable=True),
    Material("mushroom stem", (0.72, 0.68, 0.60), density=300.0, hardness=0.05, span=6, passable=True),
    Material("brown cap", (0.30, 0.18, 0.09), density=300.0, hardness=0.05, span=6, passable=True),
]
# Animals (voxanimals.py): their coats, drawn on free objects (not in the grid)
MATERIALS += [
    Material(name, albedo, texture=tex, density=1000.0, hardness=0.3, span=10)
    for name, albedo, tex in (
        ("wool", (0.56, 0.54, 0.49), (0.15, 0.25)),
        ("dark wool", (0.07, 0.06, 0.05), (0.0, 0.0)),
        ("cow hide", (0.52, 0.50, 0.46), (0.0, 0.0)),
        ("black hide", (0.035, 0.03, 0.028), (0.0, 0.0)),
        ("pig skin", (0.52, 0.28, 0.26), (0.0, 0.0)),
        ("horse coat", (0.09, 0.045, 0.022), (0.0, 0.0)),
        ("mane", (0.05, 0.035, 0.025), (0.0, 0.0)),
        ("deer coat", (0.17, 0.09, 0.04), (0.0, 0.0)),
        ("reindeer coat", (0.20, 0.16, 0.12), (0.0, 0.0)),
        ("pale fur", (0.45, 0.40, 0.33), (0.0, 0.0)),
        ("white fur", (0.66, 0.66, 0.64), (0.0, 0.0)),
        ("fox fur", (0.36, 0.11, 0.02), (0.0, 0.0)),
        ("rabbit fur", (0.19, 0.15, 0.11), (0.0, 0.0)),
        ("goat coat", (0.34, 0.31, 0.28), (0.0, 0.0)),
        ("camel coat", (0.33, 0.23, 0.13), (0.0, 0.0)),
        ("bear fur", (0.07, 0.04, 0.022), (0.0, 0.0)),
        ("feathers", (0.62, 0.60, 0.55), (0.0, 0.0)),
        ("comb", (0.60, 0.04, 0.03), (0.0, 0.0)),
        ("beak", (0.70, 0.45, 0.05), (0.0, 0.0)),
        ("horn", (0.48, 0.43, 0.36), (0.0, 0.0)),
        ("hoof", (0.06, 0.05, 0.045), (0.0, 0.0)),
        ("eye", (0.01, 0.01, 0.01), (0.0, 0.0)),
        ("snout", (0.42, 0.24, 0.24), (0.0, 0.0)),
    )
]
# The outline of the build tool where it will act (drawn as free objects, glowing)
MATERIALS += [Material("ghost", (0.40, 0.44, 0.50), emission=0.0, density=1.0, hardness=0.0)]
# Underground: on the walls of caves (`kernels/kvoxgen.py` has their numbers)
MATERIALS += [
    Material("glowshroom", (0.10, 0.45, 0.40), emission=0.5, density=300.0, hardness=0.05, span=6),
    Material("crystal", (0.45, 0.30, 0.75), emission=0.4, density=2600.0, hardness=1.2, span=20, transparent=False),
    # (animals added later: after the underground, whose numbers are fixed)
    Material("wolf fur", (0.10, 0.095, 0.09), density=1000.0, hardness=0.3, span=10),
    # The surface of a lake in a coarse world seen from afar (the detailed world has real water): the light the water
    # body sends back up, a few percent (what the eye sees of a lake is mostly the sky and the shores mirrored)
    Material("lake water", (0.016, 0.05, 0.055), density=1000.0, hardness=0.0, span=4),
]
MATERIAL_INDEX = {m.name: i for i, m in enumerate(MATERIALS)}
from .kernels.kvoxgen import CRYSTAL as _CRYSTAL, GLOWSHROOM as _GLOWSHROOM, LAKE as _LAKE  # noqa: E402

assert MATERIAL_INDEX["lake water"] == _LAKE, "kvoxgen: lake material"

assert (MATERIAL_INDEX["glowshroom"], MATERIAL_INDEX["crystal"]) == (_GLOWSHROOM, _CRYSTAL), "kvoxgen: underground materials"
# Voxels that stop a body (not air, not plants)
SOLID = np.array([i > 0 and not MATERIALS[i].passable for i in range(len(MATERIALS))] + [True] * (256 - len(MATERIALS)))


@dataclass
class VoxelConfig:
    """Size in voxels (multiples of 8), voxel size, and the landscape, in metres."""

    nx: int = 1024
    ny: int = 1024
    nz: int = 1024
    voxel: float = 0.1
    seed: int = 5
    sea_level: float = 10.0
    base_height: float = 12.0  # height of the land away from the coast
    hills: float = 6.0  # amplitude of the hills
    mountains: float = 4400.0  # extra height of the mountain ranges (great ranges: summits of 3 to 5 km)
    scale: float = 55.0  # horizontal size of the hills
    range_size: float = 20000.0  # size of the regions where mountains rise
    mountain_size: float = 20000.0  # size of the mountains (wide: slopes of some 35 degrees, cliffs where steeper)
    continents: float = 9000.0  # size of the land and the seas
    moisture_scale: float = 1500.0  # size of the forests and dry areas
    snow_line: float = 3000.0
    tree_line: float = 2000.0  # no tree above it
    climate: float = 4000.0  # size of the warm and cold regions (deserts, taiga, tundra)
    river_size: float = 2500.0  # size of the network of rivers (0: none)
    dirt_depth: float = 0.6
    caves: float = 0.012  # threshold of the cave noise (larger: more caves)
    cave_scale: float = 6.0
    cave_depth: float = 1.5  # no cave closer to the surface
    trees: bool = True
    old_trees: bool = False  # the former lollipop trees instead of the grown ones (voxtrees.py)
    erosion: int = 0  # batches of 4096 raindrops eroding the terrain (0: none; the noise is eroded already)
    rivers: int = 0  # streams traced from a spring down to the sea over this world's map (0: the rivers of the noise)
    origin: tuple | None = None  # where its corner sits in the endless land (m); None: on the nearest dry land
    floor: float = 0.0  # altitude of its bottom in the land (m): a world streamed up and down the mountains moves it
    ramp: tuple | None = None  # unused (the land has no slope across a world any more: it is endless)
    headroom: float = 0.5  # extra stored bricks for edits, as a share of the generated ones


def find_land(cfg: VoxelConfig, *, device: str | None = None) -> tuple:
    """Corner (m) of a world of `cfg`'s size on the land nearest to the middle of the endless land: inland (the ground
    of its whole footprint at the height of the land or above), plains or forest under it, no river, no desert."""
    vs = cfg.voxel
    step = 16.0  # m between the samples of the search (16 km around the middle of the land)
    n = 1024
    prm = np.zeros(32, dtype=np.float32)
    prm[3:12] = (cfg.seed, cfg.sea_level / vs, cfg.base_height / vs, cfg.hills / vs, cfg.mountains / vs, cfg.scale / vs,
                 cfg.continents / vs, cfg.moisture_scale / vs, cfg.snow_line / vs)  # fmt: skip
    prm[19] = 0.1 / vs
    prm[20], prm[21] = cfg.river_size / vs, cfg.climate / vs
    prm[23], prm[24] = cfg.range_size / vs, cfg.mountain_size / vs
    prm[16] = prm[17] = -n * step / 2 / vs
    prm[18] = step / vs
    h, b, _, _ = (a.numpy() for a in vox_columns(np.zeros((n, n), np.float32), prm, device=device))
    inland = cfg.sea_level + (cfg.base_height - cfg.sea_level) * 0.9
    good = (h * vs >= inland) & np.isin(b, (0, 1))
    # The whole footprint good: a box sum over the integral image
    # (with a margin of one sample around: the corner is then moved onto the grid of chunks)
    fx, fy = int(np.ceil(cfg.nx * vs / step)) + 2, int(np.ceil(cfg.ny * vs / step)) + 2
    c = np.pad(good.astype(np.int32).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    box = c[fy:, fx:] - c[:-fy, fx:] - c[fy:, :-fx] + c[:-fy, :-fx]
    jj, ii = np.nonzero(box == fx * fy)
    half = np.array([cfg.nx, cfg.ny]) * vs / 2
    if len(jj) == 0:
        return (-half[0], -half[1])
    # Corners of the footprints: the one nearest the middle
    k = int(np.argmin((ii + fx / 2 - n / 2) ** 2 + (jj + fy / 2 - n / 2) ** 2))
    x0, y0 = (ii[k] + 1 - n / 2) * step, (jj[k] + 1 - n / 2) * step
    # Whole chunks (8 bricks): the world's bricks and its chunks fall on those of the land (a chunk leaves a world
    # streamed through it whole, and is kept whole)
    snap = 64 * vs
    return (float(np.ceil(x0 / snap) * snap), float(np.ceil(y0 / snap) * snap))


EMISSION = 6.0  # radiance of an emission of 1: a white surface in the noon sun (irradiance ≈ 19)


class VoxelWorld:
    """A voxel world on the GPU: `generate`, `edit_sphere`, `probe`, `render`, `save` / `load`, `undo`."""

    def __init__(self, config: VoxelConfig | None = None, *, device: str | None = None, generate: bool = True) -> None:
        cfg = config or VoxelConfig()
        if cfg.origin is None:
            from dataclasses import replace

            cfg = replace(cfg, origin=find_land(cfg, device=device))
        self.config = cfg
        if cfg.nx % 8 or cfg.ny % 8 or cfg.nz % 8:
            raise ValueError("VoxelWorld: nx, ny and nz must be multiples of 8")
        if cfg.nx > 1024 or cfg.ny > 1024 or cfg.nz > 8192:
            raise ValueError("VoxelWorld: at most 1024 × 1024 × 8192 voxels")
        self.device = device
        self.dims = np.array([cfg.nx // 8, cfg.ny // 8, cfg.nz // 8], dtype=np.int32)
        self.bricks = int(self.dims.prod())
        self._palette = upload_f32(palette(), device=device)
        self.undo_stack: list = []
        self.redo_stack: list = []
        self.water = None  # a `VoxelWater` riding on this world (told of every edit)
        self.physics = None  # a `VoxelPhysics` (sand, collapses, fire), told of every edit
        self.light = None  # a `VoxelLight` (glow of lamps and fire, sky light), read by `render`
        self.weather = None  # a `VoxelWeather` (snow cover, wet ground, seasons), read by `render`
        self.gi = None  # a `VoxelGI` (bounced light traced and denoised), used by `render`
        self.far_enabled = True  # the far relief beyond the voxels (off when a `VoxelLandscape` ring takes over)
        self.tide = 0.0  # the sea is this much above its level now (m)
        self.wind = np.array([2.0, 1.0])  # over the land (m/s): set by the weather
        self.sway = True  # tufts of grass and flowers near the camera tilt in the gusts (free voxel objects)
        self.objects = None  # their `VoxelObjects`, made at the first render
        self.landscape = None
        self.time = 0.0  # seconds of play, for what flickers
        self.version = 0  # counts the changes of the voxels (caches compare it)
        self.edited: set = set()  # chunks of the land changed in this world (kept when the world moves away)
        self.stash: dict = {}  # chunks changed and left behind: their bricks, put back when the world comes back
        if generate:
            self.generate()

    # ── Generation ──

    def _gen_params(self) -> np.ndarray:
        cfg, vs = self.config, self.config.voxel
        prm = np.zeros(32, dtype=np.float32)
        prm[0:3] = self.dims
        prm[3:12] = (cfg.seed, cfg.sea_level / vs, cfg.base_height / vs, cfg.hills / vs, cfg.mountains / vs, cfg.scale / vs,
                     cfg.continents / vs, cfg.moisture_scale / vs, cfg.snow_line / vs)  # fmt: skip
        prm[12:16] = (cfg.caves, cfg.cave_scale / vs, cfg.cave_depth / vs, cfg.dirt_depth / vs)
        prm[19] = 0.1 / vs
        # Where this world sits (its corner, m): the noise is a function of the position in the endless land
        prm[16], prm[17] = cfg.origin[0] / vs, cfg.origin[1] / vs
        prm[20], prm[21] = cfg.river_size / vs, cfg.climate / vs
        # Heights relative to the world's floor: the levels of the land shifted by it (the shapes are the same), and
        # the floor itself for what depends on the altitude (caves, ores, strata)
        prm[4], prm[5], prm[11] = (cfg.sea_level - cfg.floor) / vs, (cfg.base_height - cfg.floor) / vs, (cfg.snow_line - cfg.floor) / vs
        prm[22] = round(cfg.floor / vs)
        prm[23], prm[24] = cfg.range_size / vs, cfg.mountain_size / vs
        return prm

    def _origin_vox(self) -> tuple:
        """The world's corner in the endless land (voxels, whole)."""
        vs = self.config.voxel
        return int(round(self.config.origin[0] / vs)), int(round(self.config.origin[1] / vs))

    def _trees(self, height: np.ndarray, biome: np.ndarray, pad: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        from .voxtrees import finish

        return finish(self._trees_steps(height, biome, pad))

    def _trees_steps(self, height: np.ndarray, biome: np.ndarray, pad: int = 0):
        """Props (`_trees` as a generator, pausing now and then; returns what `_trees` does): trees on a jittered grid
        of 5 m by biome (broadleaf in forests and plains, conifers in the taiga and the mountains), then boulders and
        bushes on a grid of 2.5 m. Returns the table and, per brick column, the props that reach it (8 at most) and the
        top of the tallest. `height`, `biome`: maps of the world with a margin of `pad` voxels around it (props standing
        just outside reach in)."""
        cfg, vs = self.config, self.config.voxel
        k = 0.1 / vs  # sizes below are given in voxels of 10 cm
        sea = (cfg.sea_level - cfg.floor) / vs  # (heights are above the world's floor)
        rows = []
        if cfg.trees and cfg.old_trees:
            # The trees of the land drawn simply (by the fill kernel: nothing is grown), for coarse worlds seen from
            # afar: the same places, species, sizes and colours as the grown ones
            from .voxtrees import simple_forest_steps

            forest = yield from simple_forest_steps(height, biome, vs, cfg.seed, material=MATERIAL_INDEX, origin=self._origin_vox(), pad=pad,
                                                    sea=cfg.sea_level - cfg.floor, tree_line=cfg.tree_line - cfg.floor)  # fmt: skip
            for row in forest:
                if row[2] + row[3] + row[6] < cfg.nz - 2:
                    rows.append(row)
            yield
        if cfg.trees:
            # Boulders (mountains, taiga, plains, shore, tundra) and bushes (forest edges, plains, dry land). Each cell
            # of the grid of the endless land draws its own (the same whichever world generates it)
            from .voxtrees import cell_rng, cells_over

            cell = 2.5 / vs
            boulder = {0: 0.03, 1: 0.02, 2: 0.06, 3: 0.04, 4: 0.25, 5: 0.08, 6: 0.15, 7: 0.02, 8: 0.08, 10: 0.0}
            bush = {0: 0.10, 1: 0.18, 2: 0.10, 3: 0.0, 4: 0.02, 5: 0.06, 6: 0.0, 7: 0.01, 8: 0.02, 10: 0.0}
            for n_, (gi, gj, ox_, oy_) in enumerate(cells_over(self._origin_vox(), (cfg.nx, cfg.ny), cell, margin=pad)):
                if n_ % 128 == 127:
                    yield
                crng = cell_rng(cfg.seed, 11, gi, gj)
                x = (gi + crng.uniform(0.15, 0.85)) * cell - ox_
                y = (gj + crng.uniform(0.15, 0.85)) * cell - oy_
                if not (-pad <= x < cfg.nx + pad and -pad <= y < cfg.ny + pad):
                    continue
                i, j = int(math.floor(x)) + pad, int(math.floor(y)) + pad
                kind = int(biome[j, i])
                rng = crng
                roll = rng.random()
                if roll < boulder[kind]:
                    r = rng.uniform(3.0, 9.0) * k * (1.6 if kind == 4 else 1.0)
                    h = r * rng.uniform(0.9, 1.6)
                    base = math.floor(height[j, i]) - 0.25 * h
                    rows.append((x, y, base, 0.0, 0.0, r, h, 2.0))
                elif roll < boulder[kind] + bush[kind] and height[j, i] > sea + 2.0 * k:
                    r = rng.uniform(3.0, 7.0) * k
                    h = r * rng.uniform(1.0, 1.5)
                    rows.append((x, y, math.floor(height[j, i]) + 0.5, 0.0, 0.0, r, h, 3.0))
        yield
        trees = np.array(rows, dtype=np.float32).reshape(-1, 8)
        bx, by = self.dims[0], self.dims[1]
        cells = np.full((by, bx, 8), -1, dtype=np.int32)
        fill = np.zeros((by, bx), dtype=np.int32)
        treetop = np.zeros((by, bx), dtype=np.float32)
        # Trees first (they matter most when a column is full)
        order = sorted(range(len(rows)), key=lambda t: int(rows[t][7]) % 4 > 1)
        for t in order:
            x, y, base, trunk, radius, crown, crown_h, kind = rows[t]
            kind = int(kind) % 4  # (packed with the materials of a tree)
            reach = max(crown * (1.15 if kind < 0.5 else 1.0), radius) + k
            if kind > 1.5:
                top = base + crown_h * 1.2 + k
            else:
                top = base + trunk + (crown_h * 0.65 if kind < 0.5 else 0.0) + 2.0 * k
            for j in range(max(int((y - reach) // 8), 0), min(int((y + reach) // 8), by - 1) + 1):
                for i in range(max(int((x - reach) // 8), 0), min(int((x + reach) // 8), bx - 1) + 1):
                    if fill[j, i] < 8:
                        cells[j, i, fill[j, i]] = t
                        fill[j, i] += 1
                        treetop[j, i] = max(treetop[j, i], top)
        if not rows:
            trees = np.zeros((1, 8), dtype=np.float32)
        return trees, cells, treetop

    def _erode(self, h: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Hydraulic erosion of the height field (voxels), on a grid of 40 cm: gullies, valleys, fans of sediment.
        Returns the eroded heights and the flow of water per column (high in the channels of streams). The change
        fades out near the edges of the world, where the far terrain (not eroded) takes over."""
        cfg, dev = self.config, self.device
        k = max(int(round(0.4 / cfg.voxel)), 1)
        gy, gx = cfg.ny // k, cfg.nx // k
        coarse = h[: gy * k, : gx * k].reshape(gy, k, gx, k).mean((1, 3)).astype(np.float32)
        cell = k  # voxels per cell: heights in cells
        start = coarse / cell
        cur = upload_f32(start, device=dev)
        flow_total = np.zeros((gy, gx), np.float32)
        n = 4096
        rng = np.random.default_rng(cfg.seed * 13 + 1)
        prm = np.array([0.3, 4.0, 0.05, 0.1, 0.02, 4.0, 0.01, 80, 0, 0, 0, 0, 0, 0, 0, 0], np.float32)
        for batch in range(int(cfg.erosion)):
            prm[8] = batch * 7919 + cfg.seed
            seeds = rng.integers(0, 2**31 - 1, n, dtype=np.int64).astype(np.int32)
            delta, flow = ero_droplets(seeds, cur, prm, device=dev)
            cur = ero_apply(cur, delta, device=dev)
            flow_total += flow.numpy()
        change = (cur.numpy() - start) * cell
        # The noise of single drops smoothed out (keep the gullies, not the speckle)
        for _ in range(2):
            p_ = np.pad(change, 1, mode="edge")
            change = (p_[:-2, 1:-1] + p_[2:, 1:-1] + p_[1:-1, :-2] + p_[1:-1, 2:] + 2 * p_[1:-1, 1:-1]) / 6.0
        # Fade to nothing over the last 6 m near the edges
        fade_y = np.clip(np.minimum(np.arange(gy), gy - 1 - np.arange(gy)) * k * cfg.voxel / 6.0, 0, 1)
        fade_x = np.clip(np.minimum(np.arange(gx), gx - 1 - np.arange(gx)) * k * cfg.voxel / 6.0, 0, 1)
        # The sediment carried off the map (and the clamp of each batch) lowers the land on average: given back
        # evenly, so that the coasts stay where the noise put them
        change -= change.mean()
        change *= fade_y[:, None] * fade_x[None, :]
        flow_total *= fade_y[:, None] * fade_x[None, :]
        # Back to the columns (bilinear)
        yy = (np.arange(cfg.ny) + 0.5) / k - 0.5
        xx = (np.arange(cfg.nx) + 0.5) / k - 0.5
        y0 = np.clip(np.floor(yy).astype(int), 0, gy - 2)
        x0 = np.clip(np.floor(xx).astype(int), 0, gx - 2)
        fy = np.clip(yy - y0, 0, 1)[:, None]
        fx = np.clip(xx - x0, 0, 1)[None, :]

        def up(a):
            return ((a[y0][:, x0] * (1 - fx) + a[y0][:, x0 + 1] * fx) * (1 - fy)
                    + (a[y0 + 1][:, x0] * (1 - fx) + a[y0 + 1][:, x0 + 1] * fx) * fy)  # fmt: skip

        return (h + up(change)).astype(np.float32), up(flow_total).astype(np.float32)

    def _rivers(self, h: np.ndarray, count: int) -> tuple[np.ndarray, np.ndarray, list]:
        """Streams carved from high ground down to the sea level: each follows the steepest descent of the smoothed
        relief (through pits, by their lowest outlet), its bed never climbing; banks sloped. Returns the new heights
        (voxels), the level of the water in the channels (m, 0 elsewhere) and the springs (x, y in m)."""
        cfg, vs = self.config, self.config.voxel
        k = max(int(round(0.4 / vs)), 1)
        gy, gx = cfg.ny // k, cfg.nx // k
        c = h[: gy * k, : gx * k].reshape(gy, k, gx, k).mean((1, 3)) * vs  # m, cells of 40 cm
        sm = c.copy()
        for _ in range(12):
            p_ = np.pad(sm, 1, mode="edge")
            sm = (p_[:-2, 1:-1] + p_[2:, 1:-1] + p_[1:-1, :-2] + p_[1:-1, 2:] + 2 * p_[1:-1, 1:-1]) / 6.0
        rng = np.random.default_rng(cfg.seed * 31 + 7)
        margin = int(8.0 / (k * vs))
        if gy <= 4 * margin or gx <= 4 * margin:
            # A small world: no room for streams
            return h, np.zeros_like(h), []
        inner = sm[margin:-margin, margin:-margin]
        level = np.zeros((gy, gx), np.float32)
        bed_map = np.full((gy, gx), np.inf, np.float32)
        springs = []
        tries = 0
        while len(springs) < count and tries < 200:
            tries += 1
            j, i = rng.integers(0, inner.shape[0]), rng.integers(0, inner.shape[1])
            j, i = j + margin, i + margin
            if sm[j, i] < np.percentile(inner, 70) or sm[j, i] > cfg.snow_line - 2.0:
                continue
            # Walk down
            path = [(j, i)]
            seen = {(j, i)}
            while c[path[-1]] > cfg.sea_level - 0.3 and len(path) < 4 * (gx + gy):
                y, x = path[-1]
                best, bv = None, np.inf
                for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
                    q = (y + dy, x + dx)
                    if 0 <= q[0] < gy and 0 <= q[1] < gx and q not in seen and sm[q] < bv:
                        best, bv = q, sm[q]
                if best is None or not (2 <= best[0] < gy - 2 and 2 <= best[1] < gx - 2):
                    break
                path.append(best)
                seen.add(best)
            if len(path) < 30 or c[path[-1]] > cfg.sea_level + 0.5:
                continue
            # Bed: under the smoothed relief, never climbing; depth and width growing downstream
            bed = np.inf
            for n, (y, x) in enumerate(path):
                f = n / len(path)
                depth, width = 0.35 + 0.5 * f, 0.8 + 1.4 * f  # m
                bed = min(bed, sm[y, x] - depth)
                r = int(np.ceil(width * 2.0 / (k * vs)))
                for yy in range(max(y - r, 0), min(y + r + 1, gy)):
                    for xx in range(max(x - r, 0), min(x + r + 1, gx)):
                        d = np.hypot(yy - y, xx - x) * k * vs
                        if d <= width * 2.0:
                            bank = bed + (max(d - width * 0.5, 0.0) / width) ** 2 * depth * 1.6
                            bed_map[yy, xx] = min(bed_map[yy, xx], bank)
                            if d <= width * 0.6:
                                level[yy, xx] = max(level[yy, xx], bed + depth * 0.75)
            y, x = path[0]
            springs.append(((x + 0.5) * k * vs, (y + 0.5) * k * vs))
        # Carve: the columns go down to the bed (only down), at the resolution of the columns
        yy = np.minimum(np.arange(cfg.ny) // k, gy - 1)
        xx = np.minimum(np.arange(cfg.nx) // k, gx - 1)
        bed_full = bed_map[yy][:, xx] / vs
        out = np.minimum(h, np.where(np.isfinite(bed_full), bed_full, h)).astype(np.float32)
        lvl = level[yy][:, xx].astype(np.float32)
        return out, lvl, springs

    def _stamp_trees(self, segs: np.ndarray, tufts: np.ndarray) -> None:
        """Grown trees drawn into the stored bricks: leaves first (into air), then bark over them, one material per
        call (two threads never mix bytes of different materials)."""
        dev = self.device
        k = 0.1 / self.config.voxel
        # Only what reaches into this world (trees of the land around stand mostly outside it)
        nx, ny = self.config.nx, self.config.ny
        if len(segs):
            r = np.maximum(segs[:, 6], segs[:, 7]) + 1.0
            lo_x, hi_x = np.minimum(segs[:, 0], segs[:, 3]) - r, np.maximum(segs[:, 0], segs[:, 3]) + r
            lo_y, hi_y = np.minimum(segs[:, 1], segs[:, 4]) - r, np.maximum(segs[:, 1], segs[:, 4]) + r
            segs = segs[(hi_x >= 0) & (lo_x < nx) & (hi_y >= 0) & (lo_y < ny)]
        if len(tufts):
            r = tufts[:, 3] + 1.0
            tufts = tufts[(tufts[:, 0] + r >= 0) & (tufts[:, 0] - r < nx) & (tufts[:, 1] + r >= 0) & (tufts[:, 1] - r < ny)]
        clump = np.array([max(round(2.0 * k), 1), 0, 0, 0], np.float32)
        self._parts = np.zeros(16, np.int32)  # threads sharing each tuft or branch
        for m in np.unique(tufts[:, 6]).astype(int) if len(tufts) else []:
            part = np.ascontiguousarray(tufts[tufts[:, 6] == m])
            self.mat = vox_stamp_tufts(part, self.index, self.dims, clump, self._parts, out=self.mat, device=dev)
        # In a coarse world, branches thinner than a third of a voxel are left out
        thin = np.array([0.0 if k >= 1.0 else 0.33, 0, 0, 0], np.float32)
        for m in np.unique(segs[:, 8]).astype(int) if len(segs) else []:
            part = np.ascontiguousarray(segs[segs[:, 8] == m])
            self.mat = vox_stamp_segments(part, self.index, self.dims, thin, self._parts, out=self.mat, device=dev)

    def generate(self) -> None:
        """Builds the world: map of the columns, trees, brick classification and slots, then the stored bricks."""
        from .voxtrees import finish

        finish(self.generate_steps())

    def generate_steps(self):
        """`generate` in steps, a generator: each `next` does a short part of the work (a launch, a read, a tree), so
        a world made ahead of need can be spread over frames. What it yields tells the next step: "gpu" (it launches
        or reads back from the GPU) or None (work of the CPU alone, which can run while the GPU draws a frame). The
        world is built once it is exhausted."""
        dev, prm, cfg = self.device, self._gen_params(), self.config
        # The map of the columns with the land around, 8 m wide: trees and boulders standing just outside reach in
        # (pieces of the endless land made apart join without a seam)
        pad = int(round(8.0 / cfg.voxel))
        pprm = prm.copy()
        pprm[16] -= pad
        pprm[17] -= pad
        maps = vox_columns(np.zeros((cfg.ny + 2 * pad, cfg.nx + 2 * pad), np.float32), pprm, device=dev)
        yield "gpu"  # (computed meanwhile: read without a wait)
        hp, bmp, wp = maps[0].numpy(), maps[1].numpy(), maps[3].numpy()
        yield
        if cfg.mountains > 0.0:
            # Mountain lakes (`voxlakes.py`): real water in a fine world, a water-coloured surface in a coarse one
            from .voxlakes import dig

            vs_ = cfg.voxel
            hm_ = hp.astype(np.float64) * vs_ + cfg.floor
            corner_ = (cfg.origin[0] - pad * vs_, cfg.origin[1] - pad * vs_) if cfg.origin is not None else (-pad * vs_, -pad * vs_)
            fine_ = vs_ <= 0.15
            wm_ = np.where(wp > 0, wp.astype(np.float64) * vs_ + cfg.floor, 0.0) if fine_ else None
            dig(cfg, hm_, corner_, vs_, bmp, wm_, flat=not fine_)
            hp = ((hm_ - cfg.floor) / vs_).astype(np.float32)
            if fine_:
                wp = np.where(wm_ > 0, (wm_ - cfg.floor) / vs_, 0.0).astype(np.float32)
        inner = (slice(pad, pad + cfg.ny), slice(pad, pad + cfg.nx))
        h, bm, water = hp[inner].copy(), bmp[inner].copy(), wp[inner]
        height, biome = upload_f32(h, device=dev), upload_i32(bm, device=dev)
        self.flow = np.zeros_like(h)
        if cfg.erosion > 0:
            h, self.flow = self._erode(h)
        # Rivers of the noise: the surface of their water (m; 0: none)
        self.river_level, self.springs = water * cfg.voxel, []
        if cfg.rivers > 0:
            h, self.river_level, self.springs = self._rivers(h, cfg.rivers)
        if cfg.erosion > 0 or cfg.rivers > 0:
            height = upload_f32(h, device=dev)
        if cfg.rivers > 0:
            # Biome 6: the bed of a stream (pebbles and sand, nothing grows)
            bm = np.where(self.river_level > 0, 6, bm).astype(np.int32)
            biome = upload_i32(bm, device=dev)
        self.heightmap, self.biome = h * cfg.voxel, bm
        hp[inner], bmp[inner] = h, bm
        yield
        trees, cells, treetop = yield from self._trees_steps(hp, bmp, pad)
        self.tree_count = int(((trees[:, 3] > 0) & (trees[:, 7].astype(np.int64) % 4 < 2)).sum())
        segs = tufts = None
        if cfg.trees and not cfg.old_trees:
            from .voxtrees import forest_steps

            yield
            ox_, oy_ = self._origin_vox()
            segs, tufts, trunks = yield from forest_steps(hp, bmp, cfg.voxel, cfg.seed, material=MATERIAL_INDEX, origin=(ox_ - pad, oy_ - pad), sea=cfg.sea_level,
                                                          floor=int(round(cfg.floor / cfg.voxel)), tree_line=cfg.tree_line)  # fmt: skip
            # Back into this world's frame (trees of the margin reach in; what falls outside is not drawn)
            segs[:, [0, 1, 3, 4]] -= pad
            tufts[:, [0, 1]] -= pad
            trunks = [(x - pad * cfg.voxel, y - pad * cfg.voxel, nm) for x, y, nm in trunks]
            self.tree_count = len(trunks)
            # Room for them: the top of the tallest primitive over each brick column it reaches
            bx_n, by_n = self.dims[0], self.dims[1]
            for arr, rcol in ((segs, (6, 7)), (tufts, (3, 3))):
                if len(arr) == 0:
                    continue
                r = np.maximum(arr[:, rcol[0]], arr[:, rcol[1]]) + 1.0
                xs = arr[:, [0, 3]] if arr.shape[1] == 9 else arr[:, [0, 0]]
                ys = arr[:, [1, 4]] if arr.shape[1] == 9 else arr[:, [1, 1]]
                zs = arr[:, [2, 5]] if arr.shape[1] == 9 else arr[:, [2, 2]]
                x0 = np.clip(((xs.min(1) - r) // 8).astype(int), 0, bx_n - 1)
                x1 = np.clip(((xs.max(1) + r) // 8).astype(int), 0, bx_n - 1)
                y0 = np.clip(((ys.min(1) - r) // 8).astype(int), 0, by_n - 1)
                y1 = np.clip(((ys.max(1) + r) // 8).astype(int), 0, by_n - 1)
                top = zs.max(1) + r + 1.0
                for dy in range(3):
                    for dx in range(3):
                        xx = np.minimum(x0 + dx, x1)
                        yy = np.minimum(y0 + dy, y1)
                        np.maximum.at(treetop, (yy, xx), top)
        yield "gpu"
        self.index, counter, owner = vox_classify_map(
            np.zeros(self.bricks, np.int32), height, treetop, prm,
            out=(np.full(self.bricks, -1, np.int32), np.zeros(1, np.int32), np.zeros(self.bricks, np.int32)), device=dev,
        )  # fmt: skip
        yield "gpu"
        self.stored = int(counter.numpy()[0])
        self.capacity = min(self.bricks, int(self.stored * (1.0 + cfg.headroom)) + 1024)
        self._counter = counter
        self.mat = vox_fill_map(owner, self.stored, height, biome, trees, cells, prm, out=np.zeros(self.capacity * 128, np.uint32), device=dev)
        if segs is not None:
            self._stamp_trees(segs, tufts)
        self.undo_stack.clear()
        self.redo_stack.clear()
        if self.physics is not None:
            self.physics.boxes.clear()
        self._far_land = None
        if self.water is not None or self.weather is not None:
            self._changed()

    @property
    def size(self) -> np.ndarray:
        """Size of the world (m)."""
        return np.array([self.config.nx, self.config.ny, self.config.nz]) * self.config.voxel

    @property
    def memory(self) -> int:
        """Bytes used on the GPU by the world."""
        return self.bricks * 4 + self.capacity * 512

    def height(self, x: float, y: float) -> float:
        """Height of the ground (m) at `(x, y)`: the top of the highest solid voxel of the column (plants are not
        ground), read on the GPU."""
        vs = self.config.voxel
        i, j = int(x / vs), int(y / vs)
        col = self.probe((i, j, 0), (self.config.nz, 1, 1))[:, 0, 0]
        solid = np.flatnonzero(SOLID[col])
        return float((solid[-1] + 1) * vs) if len(solid) else 0.0

    # ── Editing ──

    SHAPES = {"sphere": 0, "box": 1, "cylinder": 2}
    MODES = {"set": 0, "paint": 1, "fill": 2}

    def edit_sphere(self, centre, radius: float, material: int) -> int:
        """Sets the voxels within `radius` (m) of `centre` (m) to `material` (0: removes them). Returns the number of
        bricks stored for the edit. The arrays change in place on the GPU."""
        return self.edit(centre, (radius, radius, radius), material)

    def edit(self, centre, size, material: int, *, shape: str = "sphere", mode: str = "set") -> int:
        """Brush: the voxels inside `shape` ("sphere": an ellipsoid of half sizes `size`, "box", "cylinder" standing
        on z) centred on `centre` (m) take `material`; `mode` "set" all of them, "paint" only solid ones, "fill" only
        air. Undoable. Returns the number of bricks stored for it."""
        vs, dev = self.config.voxel, self.device
        c = np.asarray(centre, dtype=np.float64) / vs
        r = np.asarray(size, dtype=np.float64) / vs * np.ones(3)
        lo = np.floor((c - r) / 8.0).astype(np.int32)
        hi = np.floor((c + r) / 8.0).astype(np.int32)
        lo, hi = np.maximum(lo, 0), np.minimum(hi, self.dims - 1)
        span = (hi - lo + 1).astype(np.int32)
        if (span <= 0).any():
            return 0
        n = int(span.prod())
        self._snapshot(lo, span, self.undo_stack)
        self.redo_stack.clear()
        before = self.stored
        adding = int(material != 0 and mode != "paint")
        self.index, self._counter, fresh = vox_edit_alloc(
            np.zeros(n, np.int32), lo, span, self.dims, adding,
            out=(self.index, self._counter, np.zeros(2 * n, np.int32)), device=dev,
        )  # fmt: skip
        self.stored = int(self._counter.numpy()[0])
        self.ensure_capacity()
        if self.stored > before:
            self.mat = vox_edit_fill(fresh, self.capacity, out=self.mat, device=dev)
        words = int(span[0] * 8 * span[1] * 8 * span[2] * 2)
        prm = np.array([*c, *r, self.SHAPES[shape], self.MODES[mode]], dtype=np.float32)
        self.mat = vox_edit_sphere(np.zeros(words, np.int32), self.index, lo, span, self.dims, prm, int(material), out=self.mat, device=dev)
        self._changed(lo, span)
        return self.stored - before

    def copy(self, a, b) -> np.ndarray:
        """The voxels of the box between corners `a` and `b` (m, included): materials `(z, y, x)`, to `paste`."""
        vs = self.config.voxel
        lo = np.floor(np.minimum(a, b) / vs).astype(int)
        hi = np.floor(np.maximum(a, b) / vs).astype(int)
        lo = np.maximum(lo, 0)
        hi = np.minimum(hi, self.dims * 8 - 1)
        shape = tuple((hi - lo + 1)[::-1])
        return self.probe(lo, shape)

    def paste(self, block: np.ndarray, origin, *, air: bool = False) -> None:
        """Writes `block` (from `copy`, maybe rotated) with its lowest corner at `origin` (m); its air is written only
        if `air`. Undoable."""
        vs, dev = self.config.voxel, self.device
        block = np.ascontiguousarray(block, dtype=np.int32)
        o = np.floor(np.asarray(origin) / vs).astype(np.int32)
        size = np.array(block.shape[::-1])
        lo = np.maximum(o // 8, 0).astype(np.int32)
        hi = np.minimum((o + size - 1) // 8, self.dims - 1).astype(np.int32)
        span = (hi - lo + 1).astype(np.int32)
        if (span <= 0).any():
            return
        n = int(span.prod())
        self._snapshot(lo, span, self.undo_stack)
        self.redo_stack.clear()
        before = self.stored
        self.index, self._counter, fresh = vox_edit_alloc(
            np.zeros(n, np.int32), lo, span, self.dims, 1, out=(self.index, self._counter, np.zeros(2 * n, np.int32)), device=dev,
        )  # fmt: skip
        self.stored = int(self._counter.numpy()[0])
        self.ensure_capacity()
        if self.stored > before:
            self.mat = vox_edit_fill(fresh, self.capacity, out=self.mat, device=dev)
        self.mat = vox_write(block, self.index, o, self.dims, int(air), out=self.mat, device=dev)
        self._changed(lo, span)

    def store_voxels(self, lo, hi) -> None:
        """Every brick over voxels `lo` … `hi` (excluded) gets stored voxels (to write anything there)."""
        lo = np.maximum(np.asarray(lo) // 8, 0).astype(np.int32)
        hi = np.minimum((np.asarray(hi) + 7) // 8, self.dims).astype(np.int32)
        span = (hi - lo).astype(np.int32)
        if (span <= 0).any():
            return
        n = int(span.prod())
        before = self.stored
        self.index, self._counter, fresh = vox_edit_alloc(
            np.zeros(n, np.int32), lo, span, self.dims, 1, out=(self.index, self._counter, np.zeros(2 * n, np.int32)), device=self.device,
        )  # fmt: skip
        self.stored = int(self._counter.numpy()[0])
        self.ensure_capacity()
        if self.stored > before:
            self.mat = vox_edit_fill(fresh, self.capacity, out=self.mat, device=self.device)

    def clear_voxels(self, origin, block: np.ndarray) -> None:
        """Air where `block` (materials, `(z, y, x)`, from voxel `origin`) is not air (not undoable)."""
        self.store_voxels(origin, np.asarray(origin) + np.array(block.shape[::-1]))
        hole = np.where(np.asarray(block) != 0, 0, -1).astype(np.int32)
        self.mat = vox_write_mask(hole, self.index, np.asarray(origin, np.int32), self.dims, out=self.mat, device=self.device)

    def ensure_capacity(self) -> None:
        """Grows the storage of the voxels when the stored bricks outnumber its slots (one copy of the world)."""
        if self.stored <= self.capacity:
            return
        cap = min(self.bricks, int(self.stored * 1.5) + 1024)
        mat = np.zeros(cap * 128, np.uint32)
        mat[: self.capacity * 128] = self.mat.numpy()
        self.capacity, self.mat = cap, upload_u32(mat, device=self.device)

    def _changed(self, lo=None, span=None) -> None:
        self.version += 1
        if lo is not None:
            from .voxstream import mark_edited

            mark_edited(self, lo, span)
        if self.objects is not None:
            self.objects.dirty = True
        if self.water is not None:
            self.water.ground_changed()
        if self.weather is not None:
            self.weather.tops_changed()
        if self.physics is not None and lo is not None:
            self.physics.activate_bricks(lo, span)

    @property
    def sea_local(self) -> float:
        """The sea level in this world's frame (m above its floor)."""
        return self.config.sea_level - self.config.floor

    def ceiling(self) -> float:
        """Top of the highest brick holding anything (voxels): rays going up above it meet nothing (kept until the
        index changes)."""
        idx = self.index_host()
        key = id(idx)
        if getattr(self, "_ceiling_key", None) != key:
            layers = (idx.reshape(int(self.dims[2]), -1) != -1).any(axis=1)
            top = int(np.flatnonzero(layers).max()) + 1 if layers.any() else 0
            self._ceiling, self._ceiling_key = float(top * 8 + 1), key
        return self._ceiling

    def index_host(self) -> np.ndarray:
        """The brick index on the CPU (read back once after each change)."""
        if getattr(self, "_index_np", None) is None:
            self._index_np = self._index.numpy()
        return self._index_np

    def shift(self, sx: int, sy: int, sz: int = 0, pieces: dict | None = None) -> np.ndarray:
        """Moves this world by (sx, sy, sz) bricks through the endless land (`voxstream.py`; `pieces`: what comes in,
        made ahead); returns the offset of its frame (m): positions in it are to be moved by minus it."""
        from .voxstream import shift_world

        return shift_world(self, sx, sy, sz, pieces)

    # ── Undo, save ──

    UNDO_DEPTH = 64

    def _snapshot(self, lo, span, stack: list) -> None:
        """Copy (kept on the GPU) of the bricks of a box, before it changes."""
        if self.physics is not None and self.physics.bodies:
            self.physics.settle_all()
        n = int(np.prod(span))
        saved, words = vox_gather(
            np.zeros(n, np.int32), self.index, self.mat, np.asarray(lo, np.int32), np.asarray(span, np.int32), self.dims,
            out=(np.zeros(n, np.int32), np.zeros(n * 128, np.uint32)), device=self.device,
        )  # fmt: skip
        stack.append((np.asarray(lo, np.int32), np.asarray(span, np.int32), saved, words))
        if len(stack) > self.UNDO_DEPTH:
            del stack[0]

    def _swap(self, src: list, dst: list) -> bool:
        if not src:
            return False
        lo, span, saved, words = src.pop()
        self._snapshot(lo, span, dst)
        self.index, self.mat = vox_restore(saved, words, lo, span, self.dims, out=(self.index, self.mat), device=self.device)
        self._changed(lo, span)
        return True

    def undo(self) -> bool:
        """Undoes the last edit (up to `UNDO_DEPTH`); False if there is nothing to undo."""
        return self._swap(self.undo_stack, self.redo_stack)

    def redo(self) -> bool:
        return self._swap(self.redo_stack, self.undo_stack)

    def save(self, path) -> None:
        """Writes the world (compressed npz): configuration, brick index and stored voxels."""
        import json
        from dataclasses import asdict

        if self.physics is not None:
            self.physics.settle_all()
        extra = {}
        if self.water is not None:
            extra["water"] = self.water.h.numpy().astype(np.float32)
            extra["water_version"] = 2  # (1, without the key: the beds of the lakes could sink into the caves under them)
            extra["water_ground"] = np.round(self.water.ground.numpy() / self.config.voxel).astype(np.int16)
        # Chunks changed and left behind as the world moved through the land: one row each (corner, span), then their
        # index entries and words end to end
        if self.stash:
            rows = [(*c, *glo, *span) for c, (glo, span, _, _) in self.stash.items()]
            extra["stash_rows"] = np.array(rows, np.int64)
            extra["stash_saved"] = np.concatenate([v[2] for v in self.stash.values()]).astype(np.int32)
            extra["stash_words"] = np.concatenate([v[3] for v in self.stash.values()]).astype(np.uint32)
        extra["edited"] = np.array(sorted(self.edited), np.int64).reshape(-1, 3)
        extra["river_level"] = np.asarray(getattr(self, "river_level", np.zeros_like(self.heightmap)), np.float32)
        np.savez_compressed(
            path, config=json.dumps(asdict(self.config)), index=self.index.numpy(), mat=self.mat.numpy()[: self.stored * 128],
            stored=self.stored, heightmap=self.heightmap.astype(np.float32), biome=self.biome.astype(np.int8),
            springs=np.array(getattr(self, "springs", []), np.float32).reshape(-1, 2), **extra,
        )  # fmt: skip

    @classmethod
    def load(cls, path, *, device: str | None = None) -> VoxelWorld:
        """A world written by `save`, ready to edit."""
        import json

        with np.load(path) as d:
            w = cls(VoxelConfig(**json.loads(str(d["config"]))), device=device, generate=False)
            w.stored = int(d["stored"])
            w.capacity = min(w.bricks, int(w.stored * (1.0 + w.config.headroom)) + 1024)
            mat = np.zeros(w.capacity * 128, np.uint32)
            mat[: w.stored * 128] = d["mat"]
            w.index, w.mat = upload_i32(d["index"], device=device), upload_u32(mat, device=device)
            w._counter = upload_i32(np.array([w.stored], np.int32), device=device)
            w.heightmap, w.biome = d["heightmap"].astype(np.float64), d["biome"].astype(np.int32)
            w.tree_count = 0
            w.springs = [tuple(p) for p in d["springs"]] if "springs" in d else []
            water = d["water"].astype(np.float32) if "water" in d else None
            w.edited = {tuple(int(v) for v in r) for r in d["edited"]} if "edited" in d else set()
            w.edited = {c if len(c) == 3 else (*c, 0) for c in w.edited}
            w.river_level = d["river_level"].astype(np.float64) if "river_level" in d else np.zeros_like(w.heightmap)
            w.config.origin = tuple(float(v) for v in w.config.origin)
            if "stash_rows" in d:
                at = 0
                for r in d["stash_rows"]:
                    c, glo, span = (int(r[0]), int(r[1]), int(r[2])), r[3:6].copy(), r[6:9].astype(np.int32)
                    n = int(span.prod())
                    w.stash[c] = (glo, span, d["stash_saved"][at : at + n].copy(), d["stash_words"][at * 128 : (at + n) * 128].copy())
                    at += n
            old = int(d["water_version"]) < 2 if "water_version" in d else True
            ground = d["water_ground"].astype(np.float32) * w.config.voxel if "water_ground" in d else None
        if water is not None:
            from .voxwater import VoxelWater

            layer = VoxelWater(w, depth=water, ground=ground)
            if old and ground is not None:
                layer.mend()
        return w

    # ── Queries ──

    def probe(self, origin, shape) -> np.ndarray:
        """Materials of a block of voxels `(z, y, x)` of `shape` starting at voxel `origin` (x, y, z)."""
        tpl = np.zeros(shape, dtype=np.int32)
        return vox_probe(tpl, self.index, self.mat, np.asarray(origin, np.int32), self.dims, device=self.device).numpy()

    # ── Rendering ──

    def render(self, sky, cam: np.ndarray, width: int, height: int, *, haze: float = 6000.0, light: dict | None = None,
               jitter: tuple | None = None, gi: bool | None = None, limit=None) -> tuple:
        """`(r, g, b, cell, distance)`: radiance planes, to tone-map with `sky.tonemap`, the voxel seen by each pixel
        (`x | y << 10 | z << 20`, -1 for the sky) and its distance (m). `sky`: a `SkyRenderer` (sun, sky light);
        `limit`: per pixel, the distance (m) where something nearer is already known (a finer world in front): the
        view ray stops there, what lies beyond is not looked for;
        `light`: the light of a `DayCycle` (night, moon), otherwise the sun of `sky` by day."""
        if light is None:
            sun, e_sun, down, _ = sky_light(sky)
            light = {"dir": sun, "irradiance": e_sun, "down": down, "sky_scale": 1.0, "night_sky": np.zeros(3),
                     "night": 0.0, "sun_dir": sun, "sun_irradiance": e_sun, "moon_dir": -sun}  # fmt: skip
            light["ground"] = None
        # The sky as it lights things: the table holds single scattering by clean air, a deep blue; the real sky's
        # light on the ground is whiter (aerosols, light scattered many times, the ground's light sent back down) and
        # stronger (about 13 % of the light on open ground at noon, 25 % with a sun 20° up, not 7 and 12; raised less
        # than that: the bounced light of the ground and the walls fills the shadows too): its colour drawn toward grey
        # by `sky_white`, its strength raised by `sky_gain` (by day; the night sky as is)
        night = float(light.get("night", 0.0))
        sk_white = getattr(self, "sky_white", 0.5) * (1.0 - night)
        sk_gain = 1.0 + (getattr(self, "sky_gain", 1.25) - 1.0) * (1.0 - night)
        down = np.asarray(light["down"], float)
        dl = float(down @ np.array([0.2126, 0.7152, 0.0722]))
        down = sk_gain * (dl + (down - dl) * (1.0 - sk_white))
        # Light sent back by the terrain around (mean albedo ≈ 0.25), not by the dark ground of the sky model
        ground = 0.25 * (light["irradiance"] * max(light["dir"][2], 0.0) + math.pi * down) / math.pi
        prm = np.zeros(128, dtype=np.float32)
        prm[80] = self.config.snow_line - self.config.floor
        prm[81] = self.ceiling()
        prm[82] = 0.0 if getattr(self, "sea_plane", True) else 1.0
        # Cross-fade with the coarser world around (as the finer one) or the finer one inside (as the coarser one)
        prm[83], prm[84], prm[85] = getattr(self, "band", 0.0), getattr(self, "dither_frame", 0), getattr(self, "hole_band", 0.0)
        # Aerial perspective: the tint of the haze over mirrored relief and the scale height of the aerosols (m)
        prm[103:106] = getattr(self, "aerial", (0.68, 0.78, 1.0))  # (a little darker than the sky: layered ranges)
        prm[106] = getattr(self, "haze_height", 1100.0)
        # (the air's molecules, blue, as in the real air; the aerosols' forward lobe: a glow around the sun in the haze)
        prm[120], prm[121] = getattr(self, "rayleigh", 1.0), getattr(self, "haze_lobe", 0.6)
        # The world's corner in the land (voxels; + 2^21: positive): textures drawn in the land's coordinates
        o_ = self._origin_vox()
        prm[100:103] = (float(o_[0] + 2097152), float(o_[1] + 2097152), float(round(self.config.floor / self.config.voxel) + 2097152))
        prm[0:3] = self.dims
        prm[3] = self.config.voxel
        prm[32], prm[33] = self.time, EMISSION
        prm[42], prm[43] = (0.5, 0.5) if jitter is None else jitter
        prm[59:61] = self.wind
        prm[61] = min(float(np.linalg.norm(self.wind)) / 8.0, 1.0) * 0.5 + 0.15
        if self.sway or self.objects is not None:
            if self.objects is None:
                from .voxobj import VoxelObjects

                self.objects = VoxelObjects(self)
            self.objects.update(np.asarray(cam[:3], float))
            prm[62] = 1.0
            objs = self.objects.buffer
        else:
            if getattr(self, "_no_objs", None) is None:
                self._no_objs = upload_i32(np.zeros(16, np.int32), device=self.device)
            objs = self._no_objs
        far = self.far_terrain()
        prm[44:48] = (*far[2], self.sea_local + self.tide)
        prm[87], prm[88] = far[3], self._far_top
        prm[89:92], prm[92], prm[93], prm[94] = far[1], self.FINE_CELLS, self.FINE_CELLS, self.FAR_CELLS
        # The vast map (rows after the coarse one): the great ranges up to 30 km away
        prm[107:110], prm[110], prm[111] = self._far_vast, self.FINE_CELLS + self.FAR_CELLS, self.VAST_CELLS
        prm[112] = self.config.floor  # (the world's floor in the land: altitudes for the strata)
        prm[113] = getattr(self, "far_cube", 0.008)  # (the far relief's cubes: m wide per m away, about 4 pixels)
        # (the far relief drawn by this world, or only its shadows: a ring around draws it)
        prm[114] = 1.0 if self.far_enabled else 0.0
        prm[115] = 1.0 if getattr(self, "mountain_shadows", True) else 0.0
        fp = getattr(self, "sea_footprint", None)
        if fp is not None:
            prm[54], prm[55:59] = (1.0 if getattr(self, "sea_plane", True) else 0.0), fp
            floor = getattr(self, "hole_floor", None)
            if floor is not None:
                prm[63] = floor + 1000.0
                prm[86] = getattr(self, "hole_top", 1e9)
        prm[4:7], prm[7:10], prm[10:13], prm[13:16] = light["dir"], light["irradiance"], down, ground
        prm[123], prm[124] = sk_white, sk_gain
        # (the sun at the eye past the mountains: the haze near the eye is lit as the eye is)
        prm[122] = self.eye_sun(np.asarray(cam[:3], float), np.asarray(light["dir"], float)) if prm[115] > 0.5 else 1.0
        # Mist low down: `mist` if set, else thicker when the sun is low or down (dawn, dusk, night)
        sun_z = float(np.asarray(light.get("sun_dir", light["dir"]))[2])
        mist = getattr(self, "mist", None)
        self.mist_now = float(mist) if mist is not None else 0.12 + 0.5 * min(max(1.0 - sun_z / 0.35, 0.0), 1.0)
        prm[116] = self.mist_now
        # (the reach of the far relief: the half side of the vast map; the haze takes the land before its edge)
        prm[117] = 0.5 * self.VAST_CELLS * self.VAST_CELL
        prm[16], prm[17], prm[18] = haze, 3000.0, light["sky_scale"]
        prm[19:22], prm[22] = light["night_sky"], light["night"]
        prm[23:26], prm[26:29], prm[29:32] = light["sun_dir"], light["sun_irradiance"], light["moon_dir"]
        tpl = getattr(self, "_tpl", None)
        if tpl is None or tpl.shape != (height, width):
            self._tpl = tpl = np.zeros((height, width), np.float32)
        if limit is not None and tuple(limit.shape) == (height, width):
            tpl, prm[118] = limit, 1.0
        if self.light is not None and getattr(self.light, "lantern", None) is not None:
            # A lantern: a point light at `prm[96:99]` (m), its brightness `prm[99]`
            prm[96:99], prm[99] = self.light.lantern[:3], self.light.lantern_power
        if self.light is not None and self.light.planes is not None:
            self.light.render_params(prm)
            planes = self.light.planes
        else:
            if getattr(self, "_no_light", None) is None:
                self._no_light = tuple(upload_f32(np.zeros((1, 1, 1), np.float32), device=self.device) for _ in range(4))
            planes = self._no_light
        if self.weather is not None and self.weather.maps is not None:
            maps = self.weather.maps
            self.weather.render_params(prm)
        else:
            if getattr(self, "_no_maps", None) is None:
                self._no_maps = tuple(upload_f32(np.zeros((1, 1), np.float32), device=self.device) for _ in range(3))
            maps = self._no_maps
        cam16 = np.asarray(cam, np.float32).ravel()[:16]
        prm[64 : 64 + len(cam16)] = cam16
        prm[78], prm[79] = getattr(self, "band_reach", 1e9), getattr(self, "band_blocks", 0.0)
        # The clouds' shadow (`procedural.CloudShadow.frame`, in this world's frame), copied into the far relief's
        # array beside the vast map (one array: a new input would pass the GPU's count of buffers per kernel)
        csh = getattr(self, "cloud_shadow", None)
        if csh is not None and csh[0].shape[0] <= self.VAST_CELLS and csh[0].shape[1] <= far[0].shape[1] - self.VAST_CELLS:
            from .kernels.kclouds import cloud_shadow_put

            # (in place once the array is kept on the GPU: the first time, a copy)
            arr = cloud_shadow_put(csh[0], int(prm[110]), self.VAST_CELLS, out=far[0], device=self.device)
            self._far_land = (arr, *self._far_land[1:])
            far = (arr, *far[1:])
            prm[125], prm[126], prm[127], prm[119] = csh[1:5]
            prm[95] = float(min(csh[0].shape))
        gi = self.gi if gi is None else (self.gi if gi else None)
        if gi is not None:
            gi.params(prm)
        prm_dev = upload_f32(prm, device=self.device)
        out = vox_render(
            tpl, self.coarse(), self.mat, self._palette, sky._sky, prm_dev, *planes, *maps, far[0], objs, device=self.device,
        )  # fmt: skip
        if gi is None:
            return out[:5]
        if prm[52] > 1.5:
            # The bounce rays, traced apart: one thread per block of 2 × 2 pixels
            from .kernels.kbounce import vox_bounce

            qt = getattr(self, "_qtpl", None)
            if qt is None or qt.shape != ((height + 1) // 2, (width + 1) // 2):
                self._qtpl = qt = np.zeros(((height + 1) // 2, (width + 1) // 2), np.float32)
            gr, gg, gb = vox_bounce(qt, self.coarse(), self.mat, self._palette, sky._sky, prm_dev, planes[3], out[4], out[11],
                                    out=(out[5], out[6], out[7]), device=self.device)  # fmt: skip
            out = (*out[:5], gr, gg, gb, *out[8:])
        r, g, b = gi.resolve(out, cam, (prm[42], prm[43]))
        return r, g, b, out[3], out[4]

    # ── The coarse level of the bricks ──

    @property
    def index(self):
        """The brick index (on the GPU)."""
        return self._index

    @index.setter
    def index(self, value) -> None:
        # (every write of the index goes through here, in place or not: the coarse level is made again when needed,
        # and the copy on the CPU read back again)
        self._index = value
        self._index_np = None
        self._coarse = None

    def coarse(self):
        """The index followed by, per block of 8 × 8 × 8 bricks, whether it holds anything (`vox_coarse`): what the
        rendering reads as its index; made again after a change."""
        if getattr(self, "_coarse", None) is None:
            n = self.bricks + int(np.prod((self.dims + 7) // 8))
            self._coarse = vox_coarse(np.zeros(n, np.int32), self._index, self.dims, device=self.device)
        return self._coarse

    # ── Far terrain ──

    FAR_CELLS, FAR_CELL = 2048, 6.0  # beyond the voxels: a height field of 12 km at 6 m
    FINE_CELLS, FINE_CELL = 1024, 2.0  # and of 2 km at 2 m near
    VAST_CELLS, VAST_CELL = 1024, 64.0  # and of 65 km at 64 m: the great ranges on the horizon

    # The trees of the far relief, in this order (index 1 to 7 in its maps): leaf material, crown bottom and top above
    # the ground (m) of the simple trees of `voxtrees.simple_forest` of mean size (`SIMPLE`, `SPECIES`)
    FAR_SPECIES = ("oak", "beech", "birch", "pine", "spruce", "poplar", "dead")

    def _far_ground(self, prm: np.ndarray, n: int, step: float, bm: np.ndarray) -> tuple:
        """The ground of `n` × `n` cells (`prm[16:18]` their corner, `step` their side, in voxels) as the voxels have it,
        downsampled: what the generator puts on top of the ground (`vox_far_surface`, the very rules of `vox_fill_map`,
        the slope taken one voxel around as the voxels have it) at four points of each cell. Returns the material at one
        of them (drawn by a hash of the cell) and the mean of their albedos, blurred over what a cube of the far relief
        will cover there (`far_blur`: the cubes grow with the distance from the middle of the map, where the camera is
        about), packed (√albedo in 8 bits per channel, r + 256 g + 65536 b): far away a cube shows the mean of the land
        under it, the mixture the voxels near show (meadow, scree, rock and old snow in patches of a few metres look
        grey-green, not speckled), as a level of detail downsampled from the finer one. On the device until the end."""
        from .kernels.kvoxgen import far_albedo, far_blur, vox_far_surface

        kern = vox_far_surface()
        if getattr(self, "_pal_dev", None) is None:
            self._pal_dev = upload_f32(np.ascontiguousarray(palette()[:, :3]), device=self.device)
        tpl = np.zeros((n, n), np.float32)
        lakes = np.ascontiguousarray(bm, dtype=np.int32)
        mats = []
        for fx, fy in ((0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75)):
            ps = []
            for dx, dy in ((0.0, 0.0), (1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)):
                q = prm.copy()
                q[16] += fx * step + dx
                q[17] += fy * step + dy
                ps.append(q)
            cols = [vox_columns(tpl, q, device=self.device) for q in ps]
            mats.append(kern(cols[0][0], cols[1][0], cols[2][0], cols[3][0], cols[4][0], cols[0][1], lakes, ps[0], device=self.device))
        cell = step * self.config.voxel
        r, g, b, chosen = far_albedo(*mats, self._pal_dev, np.array([np.floor(prm[16] / step), np.floor(prm[17] / step), self.config.seed, 0], np.float32), device=self.device)
        bp = np.array([cell, getattr(self, "far_cube", 0.008), 0.0, 0.0], np.float32)
        r, g, b = far_blur(r, g, b, bp, device=self.device)
        bp[3] = 1.0
        r, g, b = far_blur(r, g, b, bp, device=self.device)
        q8 = [np.clip(np.round(np.sqrt(np.clip(c.numpy(), 0.0, 1.0)) * 255.0), 0, 255).astype(np.int64) for c in (r, g, b)]
        return chosen.numpy(), (q8[0] + 256 * q8[1] + 65536 * q8[2]).astype(np.float32)

    def _far_species(self, bm: np.ndarray, ground: np.ndarray, gi: np.ndarray, gj: np.ndarray) -> np.ndarray:
        """Per cell, the species (1 to 7, `FAR_SPECIES`) a tree standing there would be: the mixture of the biome
        (`voxtrees.MIX`), conifers taking over toward the tree line (`voxtrees._site`), from hashes of the cell."""
        from .voxtrees import CONIFERS, MIX

        cfg = self.config
        hh = (gi[None, :] * 83492791) ^ (gj[:, None] * 2654435761) ^ (cfg.seed * 19349663)
        hh = ((hh ^ (hh >> 13)) * 1274126177) & 0xFFFFFFFF
        u = ((hh >> 4) & 4095) / 4096.0
        v = ((hh >> 16) & 4095) / 4096.0
        index = {name: k + 1 for k, name in enumerate(self.FAR_SPECIES)}

        def draw(mix):
            names, weights = zip(*mix)
            cum = np.cumsum(weights) / sum(weights)
            out = np.full(u.shape, index[names[-1]], np.int32)
            for name, c in zip(names[::-1][1:], cum[::-1][1:]):
                out = np.where(u < c, index[name], out)
            return out

        sp = draw(MIX[0])
        for kind, mix in MIX.items():
            sp = np.where(bm == kind, draw(mix), sp)
        line = cfg.tree_line - cfg.floor
        high = np.clip((ground - (line - 380.0)) / 250.0, 0.0, 1.0)
        return np.where(v < high, draw(CONIFERS), sp).astype(np.int32)

    def _far_map(self, centre, n: int, cell: float) -> tuple:
        """Heights (m above the floor: the ground with the woods' canopy over it), codes (biome + 16 under a closed
        canopy, + 32 × the material on top of the ground, + 8192 × the species of the trees standing there (0: none),
        + 65536 × the chance (/ 255) of a tree on each site of 4.2 m there, as the near trees' (`voxtrees.CHANCE`)),
        the ground itself (m) and its mean albedo (packed, see `_far_ground`) of `n` × `n` cells of `cell` m around
        `centre` (land, m)."""
        cfg, vs = self.config, self.config.voxel
        prm = self._gen_params()
        prm[16] = (centre[0] - n * cell / 2) / vs
        prm[17] = (centre[1] - n * cell / 2) / vs
        prm[18] = cell / vs
        h, bm, _, _ = vox_columns(np.zeros((n, n), np.float32), prm, device=self.device)
        h, bm = h.numpy() * vs, bm.numpy()
        if cfg.mountains > 0.0:
            # The mountain lakes, flat at their level (the far relief draws their water: biome 10)
            from .voxlakes import dig

            habs = h.astype(np.float64) + cfg.floor
            dig(cfg, habs, (prm[16] * vs, prm[17] * vs), cell, bm, None, flat=True)
            h = (habs - cfg.floor).astype(np.float32)
        ground_mat, albedo = self._far_ground(prm, n, cell / vs, bm)
        ground = h.copy()
        # Woods: the canopy over the ground where trees stand (a closed one in forests and taiga, single crowns
        # elsewhere), lumpy, marked by biome + 16 (shaded as leaves): from afar a forest is a dark mass with an edge
        gi = np.floor(prm[16] * vs / cell).astype(np.int64) + np.arange(n)
        gj = np.floor(prm[17] * vs / cell).astype(np.int64) + np.arange(n)
        hh = (gi[None, :] * 73856093) ^ (gj[:, None] * 19349663) ^ (cfg.seed * 83492791)
        hh = ((hh ^ (hh >> 13)) * 1274126177) & 0xFFFFFFFF
        r1 = ((hh >> 8) & 1023) / 1023.0
        r2 = ((hh >> 18) & 1023) / 1023.0
        from .voxtrees import CHANCE

        line = cfg.tree_line - cfg.floor
        gy_, gx_ = np.gradient(h, cell)
        k_ = max(int(round(15.0 / cell)), 1)

        def by_biome(values: dict) -> np.ndarray:
            # As the trees near by (`voxtrees._site`): the edge between two biomes blurred over some 15 m, the forest
            # thinning out over the last 260 m below the tree line, none on slopes steeper than about 50°
            out = np.zeros(bm.shape, np.float64)
            for kind, v in values.items():
                out = np.where(bm == kind, v, out)
            for _ in range(2):
                p_ = np.pad(out, k_, mode="edge")
                c_ = np.cumsum(np.cumsum(p_, 0), 1)
                c_ = np.pad(c_, ((1, 0), (1, 0)))
                w_ = 2 * k_ + 1
                out = (c_[w_:, w_:] - c_[:-w_, w_:] - c_[w_:, :-w_] + c_[:-w_, :-w_]) / (w_ * w_)
            out = out * np.clip((line - h) / 260.0, 0.0, 1.0) ** 0.7
            # (the blur reaches over the shores of the lakes: none on their water)
            out = np.where(bm == 10, 0.0, out)
            return out * np.clip((1.2 - np.hypot(gx_, gy_)) / 0.45, 0.0, 1.0)

        share = by_biome({1: 0.85, 5: 0.75, 0: 0.12, 2: 0.08, 4: 0.7, 8: 0.04})
        # (the chance of a tree on each site of the near trees' grid of 4.2 m: the far relief's single crowns as many)
        site = by_biome(CHANCE) * (h > cfg.sea_level - cfg.floor + 0.5) * (h < line)
        wood = (r1 < share) & (h > cfg.sea_level - cfg.floor + 0.5) & (h < line)
        tall = np.where(np.isin(bm, (5, 4, 8)), 9.0, 7.0)
        # The canopy smoothed over its neighbours: crowns are wider than a cell (no pits of ten metres between two
        # cells of trees, no spikes); a cell is under the leaves where the smoothed canopy is high enough
        raw = np.where(wood, tall * (0.6 + 0.6 * r2), 0.0)
        lift = raw
        for _ in range(2 if cell < 4.0 else 1):
            p_ = np.pad(lift, 1, mode="edge")
            lift = sum(p_[1 + dy : 1 + dy + n, 1 + dx : 1 + dx + n] for dy in (-1, 0, 1) for dx in (-1, 0, 1)) / 9.0
        cover = lift > 0.35 * tall
        # A little of each cell's own crown kept: lumps of a few metres, the canopy reads as trees
        lift = lift * 0.7 + raw * 0.3
        # The water of a lake stays flat (a block of it raised as a crown would mirror the sky on its sides)
        lake = bm == 10
        cover, lift = cover & ~lake, np.where(lake, 0.0, lift)
        h = h + np.where(cover, lift, lift * 0.5)
        species = np.where(wood | cover | (site > 0.0), self._far_species(bm, ground, gi, gj), 0)
        code = np.where(cover, bm + 16, bm) + 32 * ground_mat + 8192 * species + 65536 * np.round(site * 255.0)
        return h, code.astype(np.float32), ground, albedo, (prm[16] * vs, prm[17] * vs)

    def far_terrain(self):
        """`(maps, fine, (x0, y0, cell), offset)`: the landscape around the voxel world, from the same noise, so that it
        goes on without an edge: a fine map of 2 km at 2 m near, a coarse one of 12 km at 6 m and a vast one of 65 km
        at 64 m (its corner: `_far_vast`) to the horizon, in one array (`maps[..., 0]` heights in m above the floor they were made with, `offset` m below this world's frame;
        `[..., 1]` codes: biome, canopy, the material on the ground and the trees' species, see `_far_map`;
        `[..., 2]` the ground under the trees, `[..., 3]` its mean albedo); `fine`: its corner (x0, y0, cell) in this frame. Made in the coordinates of the land and kept
        while the world moves through it (made again when it nears the edge of the fine map)."""
        cfg = self.config
        n, cell = self.FAR_CELLS, self.FAR_CELL
        centre = np.array(cfg.origin) + np.array([cfg.nx, cfg.ny]) * cfg.voxel / 2
        far = getattr(self, "_far_land", None)
        if far is None or np.abs(centre - far[3]).max() > self.FINE_CELLS * self.FINE_CELL / 4:
            hc, bc, gc, ac, cc = self._far_map(centre, n, cell)
            hf_, bf, gf, af, cf = self._far_map(centre, self.FINE_CELLS, self.FINE_CELL)
            hv, bv, gv, av, cv = self._far_map(centre, self.VAST_CELLS, self.VAST_CELL)
            nv = self.VAST_CELLS
            # (beside the vast map, in the columns it leaves free: the clouds' shadow map, written each frame (`render`))
            both = np.zeros((self.FINE_CELLS + n + nv, max(n, self.FINE_CELLS, nv), 4), np.float32)
            both[: self.FINE_CELLS, : self.FINE_CELLS] = np.stack([hf_, bf, gf, af], -1)
            both[self.FINE_CELLS : self.FINE_CELLS + n, :n] = np.stack([hc, bc, gc, ac], -1)
            both[self.FINE_CELLS + n :, :nv] = np.stack([hv, bv, gv, av], -1)
            self._far_land = far = (upload_f32(both, device=self.device), (cc, cf, cv), cfg.floor, centre, float(max(hc.max(), hf_.max(), hv.max())))
            self._far_heights = (hc.astype(np.float32), hv.astype(np.float32))  # (kept here too: `eye_sun`)
        arr, (cc, cf, cv), floor, _, top = far
        self._far_vast = (cv[0] - cfg.origin[0], cv[1] - cfg.origin[1], self.VAST_CELL)
        self._far_top = top + floor - cfg.floor
        self._far_fine = (cf[0] - cfg.origin[0], cf[1] - cfg.origin[1], self.FINE_CELL)
        return arr, self._far_fine, (cc[0] - cfg.origin[0], cc[1] - cfg.origin[1], cell), floor - cfg.floor

    def eye_sun(self, eye, sun) -> float:
        """How much of the sun reaches the point `eye` (m, this frame) past the far relief's mountains, 0 to 1, soft at
        the edge of their shadow: the same walk as the shadows of the mountains in `kernels/kvoxel.py`, on the CPU."""
        hs = getattr(self, "_far_heights", None)
        if hs is None or sun[2] <= 0.0:
            return 1.0
        _, _, coarse, offset = self.far_terrain()
        maps = ((hs[0], coarse[0], coarse[1], coarse[2]), (hs[1], *self._far_vast))
        vis, t = 1.0, max(coarse[2] * 2.0, 12.0)
        for _ in range(48):
            p = np.asarray(eye, float) + np.asarray(sun, float) * t
            for hm, x0, y0, c in maps:
                u, v = (p[0] - x0) / c - 0.5, (p[1] - y0) / c - 0.5
                if 0.0 <= u < hm.shape[1] - 1 and 0.0 <= v < hm.shape[0] - 1:
                    iu, iv, fu, fv = int(u), int(v), u - int(u), v - int(v)
                    h = (hm[iv, iu] * (1 - fu) + hm[iv, iu + 1] * fu) * (1 - fv) + (hm[iv + 1, iu] * (1 - fu) + hm[iv + 1, iu + 1] * fu) * fv
                    break
            else:
                return vis
            gap = p[2] - (float(h) + offset) + 16.0 + 0.004 * t
            vis = min(vis, min(max(gap / (0.02 * t + 2.0), 0.0), 1.0))
            if vis <= 0.0:
                return 0.0
            t += max(gap * 0.5, 0.02 * t + c * 0.5)
        return vis


def rules(voxel: float = 0.1) -> np.ndarray:
    """`(256, 8)` int32: kind (0 air, 1 solid, 2 granular, 3 burning), span, material when it catches fire (0: never),
    material left when burnt out (0: air), rank (0: foliage, 1: the rest) — the table of `kernels/kvoxsim.py`. The
    spans are given for voxels of 10 cm and scaled to `voxel` (m)."""
    r = np.zeros((256, 8), dtype=np.int32)
    for i, m in enumerate(MATERIALS[1:], start=1):
        r[i, 0] = 3 if m.burning else 2 if m.granular else 1
        r[i, 1] = int(round(m.span * 0.1 / voxel))
        r[i, 2] = MATERIAL_INDEX[m.burns] if m.burns else 0
        r[i, 3] = MATERIAL_INDEX[m.ashes] if m.ashes else 0
        r[i, 4] = 0 if ("leaves" in m.name or "needles" in m.name or m.passable) else 1
    return r


def palette() -> np.ndarray:
    """`(256, 8)`: albedo (RGB), emission, transparent (1), share of light it blocks, of each material number."""
    p = np.zeros((256, 8), dtype=np.float32)
    p[:, :3] = 0.4
    p[:, 5] = 1.0
    for i, m in enumerate(MATERIALS):
        p[i, :3], p[i, 3], p[i, 4] = m.albedo, m.emission, float(m.transparent)
        p[i, 5] = 0.0 if i == 0 else 0.1 if m.transparent else 0.12 if m.passable else 0.6 if "leaves" in m.name or "needles" in m.name else 1.0
        p[i, 6], p[i, 7] = (max(m.texture[0], 1e-3), m.texture[1])
    return p


def picked(cell: int) -> tuple[int, int, int] | None:
    """Voxel coordinates packed by `VoxelWorld.render` (None for the sky, and for a moving model: height 2047)."""
    if cell < 0 or (cell >> 20) & 2047 == 2047:
        return None
    return cell & 1023, (cell >> 10) & 1023, (cell >> 20) & 2047
