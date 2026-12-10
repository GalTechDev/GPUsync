"""Water of a voxel world: a layer that flows over the terrain, spray, and a smooth optical surface (not voxels).

    water = VoxelWater(world)            # lakes filled up to the sea level of the world
    water.step(dt)                       # flows (a few sub-steps), particles
    water.pour(origin, direction, dt)    # a stream of water (adds water where it lands)
    r, g, b, dist = water.render(world_image, dist, sky, cam, light)

The layer is a depth per column of voxels on the GPU (`kernels/kvoxwater.py`); edits of the terrain update the ground
under it (`world.edit_sphere` calls `ground_changed`), so a dug trench fills from the lake next to it."""

from __future__ import annotations

import math

import numpy as np

from .kernels.k3d import upload_f32, upload_i32
from .kernels.kvoxwater import vw_ceiling, vw_depth, vw_displace, vw_emit, vw_flux, vw_ground, vw_particles, vw_probe, vw_render, vw_spawn, vw_splat, vw_surface, vw_tiles
from .procedural import sky_light

TILE = 16
WET = 0.004  # depth (m) below which a cell counts as dry


class VoxelWater:
    """Shallow water over a `VoxelWorld`, one cell per column of voxels."""

    def __init__(self, world, *, particles: int = 1 << 15, fill: bool = True, depth: np.ndarray | None = None,
                 ground: np.ndarray | None = None) -> None:
        self.world, self.device = world, world.device
        cfg = world.config
        self.cell = cfg.voxel
        self.shape = (cfg.ny, cfg.nx)
        if particles & (particles - 1):
            raise ValueError("VoxelWater: the particle pool must be a power of two")
        self.pool = particles
        self.time = 0.0
        self.frame = 0
        self.damping = 0.9995
        self.max_dt = 1.0 / 60.0
        # Optics: extinction (1/m) and albedo of the water body. A mountain lake, not a pool: besides the water
        # itself (red absorbed within metres), the dissolved humus of the forest takes the blue and fine silt
        # scatters; the bottom shows through a few metres, the depths go a dark blue-green
        self.extinction = np.array([0.45, 0.13, 0.15])
        self.colour = np.array([0.006, 0.022, 0.022])
        self.ripples, self.caustics, self.foam, self.reflections = 1.0, 0.8, 1.0, 1.0
        # Rain on the layer (m per real second; the weather converts from game time), and how fast a thin film soaks
        # in; `raindrops` (0 to 1) draws the rings of the drops on the surface
        self.rain, self.infiltration, self.raindrops, self.evaporation = 0.0, 0.0, 0.0, 0.0
        self.spring_rate = 0.08  # m³/s of each spring (a brook)
        self.reground = 8  # frames between two searches of the ground (water entering hollows; edits search at once)
        self.tide = 0.0  # sea level offset at the edges of the world (m): the tide, set by the weather
        self.waves = 1.0  # the sea's swell and its breakers on the shores (0: calm; the weather may raise it)
        dev, shape = self.device, self.shape
        zero = np.zeros(shape, np.float32)
        if ground is not None:
            self.ground = upload_f32(np.asarray(ground, np.float32), device=dev)
        else:
            self.ground = vw_ground(zero, world.index, world.mat, world.dims, zero, zero, zero, self._ground_prm(full=True), device=dev)
        if depth is None:
            g = self.ground.numpy()
            depth = np.maximum(world.sea_local - g, 0.0).astype(np.float32) if fill else zero
            rl = getattr(world, "river_level", None)
            if rl is not None and fill:
                # Streams: water up to their level in their channels
                depth = np.maximum(depth, np.where(rl > 0, rl - g, 0.0)).astype(np.float32)
            self.ground = upload_f32(g, device=dev)
        self.h = upload_f32(np.asarray(depth, np.float32), device=dev)
        self.ceiling = self._roofs(self.ground)
        # Springs: a steady flow at the head of each stream (m³/s per cell, real seconds)
        src = np.zeros(self.shape, np.float32)
        for sx, sy in getattr(world, "springs", []):
            i, j = int(sx / self.cell), int(sy / self.cell)
            src[max(j - 2, 0) : j + 3, max(i - 2, 0) : i + 3] = self.spring_rate / 25.0
        self.sources = upload_f32(src, device=dev)
        self.flux = tuple(upload_f32(zero, device=dev) for _ in range(4))
        self.vx = self.vy = upload_f32(zero, device=dev)
        self.state = upload_f32(np.zeros((particles, 8), np.float32), device=dev)
        self.counter = upload_i32(np.zeros(1, np.int32), device=dev)
        self._pending: list[np.ndarray] = []
        self._surface = None
        world.water = self

    def _ground_prm(self, full: bool) -> np.ndarray:
        return np.array([self.cell, 1.0 if full else 0.0, 0.3, WET], np.float32)

    def _roofs(self, ground):
        """The roofs over the water (tunnels, caves: `vw_ceiling`)."""
        w = self.world
        return vw_ceiling(ground, self.h, w.index, w.mat, w.dims, self._ground_prm(full=False), device=self.device)

    def shift(self, dx: int, dy: int, dz: int = 0) -> None:
        """The world moved by (dx, dy) voxels through the land (`voxstream.py`): the layer follows (on the GPU), the strip
        that came in gets the sea and its rivers, at rest; the particles (spray) are dropped."""
        from .kernels.kvoxel import vox_move_map
        from .kernels.kvoxwater import vw_refill

        w, dev = self.world, self.device
        mv = np.array([dx, dy, 0.0, 0.0], np.float32)
        self.h = vox_move_map(self.h, np.array([dx, dy, 0.0, 1.0], np.float32), device=dev)
        self.sources = vox_move_map(self.sources, mv, device=dev)
        # The ground of the cells that came in: searched down from the top of the world (from 0 m, the search from
        # their level would stay there, and the sea would stand on it as a wall)
        top = float(w.dims[2] * 8 * w.config.voxel)
        self.ground = vox_move_map(self.ground, np.array([dx, dy, top, 0.0], np.float32), device=dev)
        if dz:
            # Up or down: the ground under the water (and the water on it) in the world's new frame; what fell below
            # its floor is gone
            g_ = self.ground.numpy() - dz * w.config.voxel
            h_ = np.where(g_ < 0.0, 0.0, np.maximum(self.h.numpy(), -1.0))
            self.ground, self.h = upload_f32(np.maximum(g_, 0.0).astype(np.float32), device=dev), upload_f32(h_.astype(np.float32), device=dev)
        self.ceiling = self._roofs(self.ground)
        self.ground_changed(displace=False)
        rl = getattr(w, "river_level", None)
        if rl is None:
            rl = np.zeros(self.shape, np.float32)
        if getattr(self, "_rl_key", None) is not id(rl):
            self._rl, self._rl_key = upload_f32(np.asarray(rl, np.float32), device=dev), id(rl)
        self.h = vw_refill(self.h, self.ground, self._rl, np.array([w.sea_local + self.tide, 0, 0, 0], np.float32), device=dev)
        zero = getattr(self, "_zero", None)
        if zero is None:
            self._zero = zero = np.zeros(self.shape, np.float32)
        self.flux = tuple(upload_f32(zero, device=dev) for _ in range(4))
        self.vx = self.vy = upload_f32(zero, device=dev)
        self.state = upload_f32(np.zeros((self.pool, 8), np.float32), device=dev)
        self.counter = upload_i32(np.zeros(1, np.int32), device=dev)
        self._surface = None
        self._shore = None  # (the world moved: the shore map again now)

    # ── Terrain ──

    def ground_changed(self, displace: bool = True) -> None:
        """The voxels changed: recompute the ground under the water (it flows into new holes; blocks built in it push it
        away, the volume they take is removed)."""
        w = self.world
        new = vw_ground(self.ground, w.index, w.mat, w.dims, self.ground, self.h, self.ceiling, self._ground_prm(full=False), device=self.device)
        if displace:
            self.h = vw_displace(self.h, self.ground, new, device=self.device)
        self.ground, self.ceiling = new, self._roofs(new)
        self._surface = None
        # (the shore made again after an edit only: the periodic search finds hollows opening, not new coasts)
        if displace:
            self._shore_stale = True

    def shore(self):
        """The depth of the sea (m, up to 4) smoothed over 3 m: the waves of the shore run along it (the steps of the
        voxels of the bottom would break their crests into dashes). Made again when the ground changes."""
        # (made again at most every 2 s of play when the ground changed: the ground is searched again every frames)
        stale = getattr(self, "_shore_stale", True) and self.time - getattr(self, "_shore_t", -1e9) > 2.0
        if getattr(self, "_shore", None) is None or stale:
            self._shore_stale, self._shore_t = False, self.time
            # (on the GPU, nothing read back: two box blurs of 31 cells each way, close to a Gaussian)
            from .kernels.kvoxwater import vw_shore

            d, sea = self.ground, float(self.world.sea_local + self.tide)
            for n, axis in enumerate((0, 1, 0, 1)):
                d = vw_shore(d, np.array([sea, axis, 1.0 if n == 0 else 0.0, 0.0], np.float32), device=self.device)
            self._shore = d
        return self._shore

    def mend(self) -> bool:
        """For the worlds saved before the beds of lakes were kept apart from the caves under them: where the layer has
        sunk into those caves, the ground again from the top and the lakes, rivers and sea filled to their level.
        Returns whether there was anything to mend."""
        w, dev = self.world, self.device
        zero = np.zeros(self.shape, np.float32)
        top = vw_ground(zero, w.index, w.mat, w.dims, zero, zero, zero, self._ground_prm(full=True), device=dev).numpy()
        rl = getattr(w, "river_level", None)
        level = np.maximum(np.where(rl > 0, rl, -1e9) if rl is not None else -1e9, w.sea_local)
        sunk = (top < level) & (self.ground.numpy() < top - 1.0)
        if sunk.sum() < 100:
            return False
        # (the water that went into the caves goes; what was poured on the land stays)
        h = np.where(self.ground.numpy() < top - 0.5, 0.0, self.h.numpy())
        h = np.where(top < level, level - top, h)
        self.ground, self.h = upload_f32(top, device=dev), upload_f32(h.astype(np.float32), device=dev)
        self.ceiling = self._roofs(self.ground)
        self._surface = None
        return True

    @property
    def volume(self) -> float:
        """Water in the layer (m³; reads the GPU)."""
        return float(self.h.numpy().astype(np.float64).sum() * self.cell * self.cell)

    # ── Sources ──

    def pour(self, origin, direction, dt: float, *, rate: float = 0.05, speed: float = 4.0) -> None:
        """A stream of water from `origin` along `direction` for `dt` s: `rate` m³/s, carried by particles."""
        rng = np.random.default_rng(self.frame * 31 + 7)
        n = max(int(dt * 900), 1)
        d = np.asarray(direction, np.float64)
        d = d / (np.linalg.norm(d) + 1e-9)
        rows = np.zeros((n, 8), np.float32)
        rows[:, 0:3] = np.asarray(origin) + d * rng.uniform(0.0, speed * dt, (n, 1))
        rows[:, 3:6] = d * speed + rng.normal(0.0, 0.25, (n, 3))
        rows[:, 6] = 4.0
        rows[:, 7] = rate * dt / n
        self._pending.append(rows)

    def splash(self, position, strength: float = 1.0, *, count: int = 120) -> None:
        """Spray thrown up around `position` (a body falling into the water), without volume."""
        rng = np.random.default_rng(self.frame * 17 + 3)
        a = rng.uniform(0.0, 2.0 * math.pi, count)
        s = rng.uniform(0.3, 1.0, count) * strength
        rows = np.zeros((count, 8), np.float32)
        rows[:, 0] = position[0] + 0.25 * np.cos(a)
        rows[:, 1] = position[1] + 0.25 * np.sin(a)
        rows[:, 2] = position[2] + 0.02
        rows[:, 3] = 1.2 * s * np.cos(a)
        rows[:, 4] = 1.2 * s * np.sin(a)
        rows[:, 5] = rng.uniform(1.5, 3.5, count) * strength
        rows[:, 6] = 2.0
        self._pending.append(rows)

    def depth_at(self, x: float, y: float) -> tuple[float, float]:
        """`(depth, surface level)` (m) at `(x, y)`, read on the GPU (for the player), one call late."""
        i = min(max(int(x / self.cell), 0), self.shape[1] - 1)
        j = min(max(int(y / self.cell), 0), self.shape[0] - 1)
        # Read one frame late: waiting for this frame's result would stall the GPU pipeline
        fresh = vw_probe(np.zeros(2, np.float32), self.h, self.ground, np.array([i, j], np.int32), device=self.device)
        last, self._probe = getattr(self, "_probe", None), fresh
        h, g = (last if last is not None else fresh).numpy()
        return float(h), float(g + h)

    # ── Simulation ──

    def step(self, dt: float) -> None:
        """Advances the water by `dt` s (sub-steps of at most `max_dt`)."""
        dev, w = self.device, self.world
        # A long frame (a hitch) is simulated in slow motion rather than with unstable steps
        dt = min(dt, 4 * self.max_dt)
        n = max(1, int(math.ceil(dt / self.max_dt - 1e-6)))
        sub = dt / n
        prm = np.zeros(16, np.float32)
        prm[:10] = (sub, 9.81, self.cell, self.damping, 1.0, WET, self.rain, self.infiltration, self.evaporation, self.world.sea_local + self.tide)
        # Particles: they land (their volume goes into `dv`), then the new ones are put in
        pprm = np.array([dt, self.cell, w.config.voxel, 9.81, 0.4, WET, 0.0, 0.0], np.float32)
        srf = self.surface
        self.state, dv = vw_particles(self.state, self.h, self.ground, srf, w.index, w.mat, w.dims, pprm, device=dev)
        if self._pending:
            rows = np.concatenate(self._pending).astype(np.float32)
            self._pending.clear()
            self.state, self.counter = vw_emit(rows, self.pool, out=(self.state, self.counter), device=dev)
        fprm = prm[:8].copy()
        for k in range(n):
            prm[4] = 1.0 if k == 0 else 0.0
            self.flux = vw_flux(self.h, self.ground, *self.flux, self.ceiling, fprm, device=dev)
            self.h, self.vx, self.vy = vw_depth(self.h, *self.flux, dv, self.ground, self.sources, prm, device=dev)
        sprm = np.array([self.cell, (self.frame * 977 + 13) & 0xFFFFFF, 0.35, 40.0, self.pool, WET, 0.0, 0.0], np.float32)
        self.state, self.counter = vw_spawn(self.h, self.ground, *self.flux, sprm, out=(self.state, self.counter), device=dev)
        self.time += dt
        self.frame += 1
        self._surface = None
        # Now and then, the ground again: water creeps into hollows open to it (tunnels, caves) without an edit
        if self.frame % self.reground == 0:
            self.ground_changed(displace=False)

    @property
    def surface(self):
        if self._surface is None:
            prm = np.array([0, 0, 0, 0, 0, WET, 0, 0], np.float32)
            srf = vw_surface(self.h, self.ground, self.ceiling, prm, device=self.device)
            ty, tx = -(-self.shape[0] // TILE), -(-self.shape[1] // TILE)
            tiles = vw_tiles(np.zeros((ty, tx), np.float32), srf, TILE, device=self.device)
            self._surface = (srf, tiles)
        return self._surface[0]

    # ── Rendering ──

    def render(self, image, dist, sky, cam: np.ndarray, light: dict | None = None, *, haze: float = 6000.0) -> tuple:
        """`(r, g, b, distance)`: the image of the terrain with the water and its spray over it."""
        dev = self.device
        r, g, b = image
        if light is None:
            sun, e_sun, down, _ = sky_light(sky)
            light = {"dir": sun, "irradiance": e_sun, "down": down, "sky_scale": 1.0, "night_sky": np.zeros(3)}
        self.surface
        srf, tiles = self._surface
        cam_gpu = upload_f32(np.asarray(cam, np.float32), device=dev)
        hh, ww = dist.shape
        # Spray drawn at half resolution (soft blobs; half the memory to clear each frame, a quarter)
        half = getattr(self, "_half", None)
        if half is None or half.shape != (hh // 2, ww // 2):
            self._half = half = np.zeros((hh // 2, ww // 2), np.float32)
        zb, cover = vw_splat(self.state, half, cam_gpu, np.array([0.035, 0, 0, 0], np.float32), device=dev)
        prm = np.zeros(80, np.float32)
        prm[0], prm[1], prm[2], prm[3] = self.cell, TILE, WET, self.time % 3600.0
        prm[4:7], prm[7:10], prm[10:13] = light["dir"], light["irradiance"], light["down"]
        prm[13], prm[14], prm[15:18] = haze, light["sky_scale"], light["night_sky"]
        prm[18:21], prm[21:24] = self.extinction, self.colour
        prm[24], prm[25], prm[26], prm[27], prm[28] = self.ripples, 400.0, self.caustics, self.foam, 1.0
        prm[29] = 8.0  # flames: a little brighter than a white surface in full sun
        # The open sea beyond the layer (the coarse ring around has none of its own)
        prm[38] = self.waves
        prm[36], prm[37] = self.world.sea_local + self.tide, 1.0 if self.world.landscape is not None else 0.0
        prm[30] = self.reflections
        light = self.world.light
        if light is not None and light.planes is not None:
            prm[32:35], prm[35] = light.origin, 4 * self.world.config.voxel
            ls = light.planes[3]
        else:
            if getattr(self, "_no_ls", None) is None:
                self._no_ls = upload_f32(np.ones((1, 1, 1), np.float32), device=dev)
            ls = self._no_ls
        prm[31] = self.raindrops
        w_ = self.world
        prm[39:42] = getattr(w_, "aerial", (0.68, 0.78, 1.0))
        prm[42] = getattr(w_, "haze_height", 1100.0)
        prm[43] = getattr(w_, "mist_now", 0.0)
        # The far relief's maps, for what the water mirrors off the image (the world's own, in its frame)
        far = None
        if self.reflections > 0.0:
            arr, _, coarse, offset = w_.far_terrain()
            prm[48:51], prm[51], prm[52] = coarse, w_.FINE_CELLS, w_.FAR_CELLS
            prm[53:56], prm[56], prm[57] = w_._far_vast, w_.FINE_CELLS + w_.FAR_CELLS, w_.VAST_CELLS
            prm[58], prm[59] = offset, w_._far_top
            csh = getattr(w_, "cloud_shadow", None)
            if csh is not None:
                prm[60], prm[61], prm[62:65] = float(min(csh[0].shape)), csh[4], csh[1:4]
            far = getattr(w_, "_far_land", (arr,))[0]
        if far is None:
            if getattr(self, "_no_far", None) is None:
                self._no_far = upload_f32(np.zeros((2, 2, 4), np.float32), device=dev)
            far = self._no_far
        return vw_render(r, g, b, dist, srf, tiles, self.h, self.vx, self.vy, zb, cover, self.world._palette, sky._sky, cam_gpu, upload_f32(prm, device=dev), ls,
                         self.shore(), far, device=dev)  # fmt: skip
