"""Procedural cumulus: a noise-shaped cloud drawn over a clear sky, for real-time rendering.

The shape is not simulated (see `kernels/kclouds.py`): a cloud mask with a flat base and a dome, Perlin-Worley noise
for the mass, Worley noise eroding the edges. The light uses the sun and the sky of `SkyRenderer`."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .kernels.k3d import upload_f32
from .kernels.kclouds import cloud_field, cloud_grid_put, cloud_procedural, cloud_shadow


def _band_noise(n: int, low: float, high: float, rng: np.random.Generator) -> np.ndarray:
    """Periodic noise whose spectrum lies between `low` and `high` cycles per period, scaled to [0, 1]."""
    k = np.fft.fftfreq(n) * n
    kk = np.sqrt(k[:, None, None] ** 2 + k[None, :, None] ** 2 + k[None, None, :] ** 2)
    amp = np.where((kk >= low) & (kk <= high), 1.0 / np.maximum(kk, 1.0), 0.0)
    field = np.fft.ifftn(amp * np.exp(2j * np.pi * rng.random((n, n, n)))).real
    lo, hi = np.percentile(field, [1, 99])
    return np.clip((field - lo) / (hi - lo), 0.0, 1.0)


def _worley(n: int, cells: int, rng: np.random.Generator) -> np.ndarray:
    """Periodic inverted Worley noise (1 at the feature points, 0 far away), `cells` cells per period."""
    pts = rng.random((cells, cells, cells, 3))  # one feature point in each cell
    x = (np.arange(n) + 0.5) / n * cells
    gx, gy, gz = np.meshgrid(x, x, x, indexing="ij")
    best = np.full((n, n, n), 9.0)
    ci, cj, ck = (np.floor(g).astype(int) for g in (gx, gy, gz))
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            for dk in (-1, 0, 1):
                a, b, c = ci + di, cj + dj, ck + dk
                p = pts[a % cells, b % cells, c % cells]
                d2 = (a + p[..., 0] - gx) ** 2 + (b + p[..., 1] - gy) ** 2 + (c + p[..., 2] - gz) ** 2
                best = np.minimum(best, d2)
    return np.clip(1.0 - np.sqrt(best), 0.0, 1.0).transpose(2, 1, 0)


def cloud_noise(base: int = 96, detail: int = 32, seed: int = 7) -> tuple[np.ndarray, np.ndarray]:
    """Periodic noise volumes `(z, y, x)`: mass (Perlin-Worley) and detail (Worley octaves), in [0, 1]."""
    rng = np.random.default_rng(seed)
    perlin = 0.5 * _band_noise(base, 1, 4, rng) + 0.3 * _band_noise(base, 4, 8, rng) + 0.2 * _band_noise(base, 8, 16, rng)
    wfbm = 0.625 * _worley(base, 4, rng) + 0.25 * _worley(base, 8, rng) + 0.125 * _worley(base, 16, rng)
    # Perlin-Worley (Schneider 2015): the billows of Worley inside the large shapes of Perlin
    mass = wfbm + perlin * (1.0 - wfbm)
    mass = (mass - mass.min()) / (mass.max() - mass.min())
    fine = 0.625 * _worley(detail, 4, rng) + 0.25 * _worley(detail, 8, rng) + 0.125 * _worley(detail, 16, rng)
    fine = (fine - fine.min()) / (fine.max() - fine.min())
    return mass.astype(np.float32), fine.astype(np.float32)


def sky_light(sky) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sun direction and irradiance, sky radiance from above and from the ground (means over the hemispheres), from
    the sky of a `SkyRenderer`. Kept until the sky changes (`set_sun` makes a new table)."""
    cached = getattr(sky, "_light_cache", None)
    if cached is not None and cached[0] is sky._sky:
        return cached[1]
    table = sky._sky.numpy().astype(np.float64)  # (rows, azimuths, 3), rows: sin(elevation) = (row / (n - 1))²
    n = table.shape[0]
    mu = np.maximum((np.arange(n) / (n - 1)) ** 2, 2e-3)
    # Cosine-weighted mean over the upper hemisphere: irradiance / pi
    weight = np.gradient(mu) * mu
    down = (table.mean(axis=1) * weight[:, None]).sum(0) / weight.sum()
    sun, e_sun = np.asarray(sky.sun, float), np.asarray(sky._sun_gpu.numpy()[4:7], float)
    ground = np.asarray(sky.ground_albedo, float) * (e_sun * max(sun[2], 0.0) + math.pi * down) / math.pi
    sky._light_cache = (sky._sky, (sun, e_sun, down, ground))
    return sun, e_sun, down, ground


@dataclass
class Cumulus:
    """One procedural cumulus. Lengths in m; `liquid_water` (g/m³) sets the extinction with `droplet_radius` (µm).

    The shape is a pile of bubbles, like the thermals that build a cumulus: a first layer covers the footprint of
    `radius` just above the flat `base`, then each bubble carries smaller ones on top of it, fewer and fewer with
    height (`growth`), up to `top`. `shear` (m of horizontal shift per m of height) leans the towers downwind (+x).
    Change `seed` for another cloud of the same kind."""

    x: float = 0.0
    y: float = 0.0
    base: float = 800.0
    top: float = 2800.0
    radius: float = 1500.0
    growth: float = 1.6
    shear: float = 0.0
    seed: int = 1
    coverage: float = 1.0
    liquid_water: float = 0.5
    droplet_radius: float = 10.0
    mass_period: float = 1600.0
    detail_period: float = 350.0
    erosion: float = 0.45
    base_sharpness: float = 0.02

    @property
    def extinction(self) -> float:
        """Maximum extinction (1/m): 3 LWC / (2 rho_w r_e) for droplets much larger than the wavelength."""
        return 1.5 * self.liquid_water * 1e-3 / (1000.0 * self.droplet_radius * 1e-6)

    def bubbles(self, limit: int = 160) -> np.ndarray:
        """`(n, 4)`: x, y, z, radius of each bubble."""
        rng = np.random.default_rng(self.seed)
        depth = self.top - self.base
        r0 = min(0.32 * self.radius, 0.45 * depth)
        count = int(np.clip(1.2 * (self.radius / r0) ** 2, 3, 36))
        out = []
        for _ in range(count):
            a, d = rng.uniform(0.0, 2.0 * np.pi), self.radius * 0.85 * np.sqrt(rng.uniform())
            r = r0 * rng.uniform(0.75, 1.15)
            out.append((self.x + d * np.cos(a), self.y + d * np.sin(a), self.base + 0.45 * r, r))
        layer = list(out)
        while layer and len(out) < limit:
            new = []
            for x, y, z, r in layer:
                h = (z - self.base) / depth
                for _ in range(rng.poisson(max(self.growth * (1.0 - h * h), 0.0))):
                    rc = r * rng.uniform(0.84, 1.02)
                    zc = z + r * rng.uniform(0.5, 0.8)
                    if zc + 0.8 * rc > self.top or len(out) + len(new) >= limit:
                        continue
                    # Drift toward the core, where the updraft is strongest
                    xc = x + 0.2 * (self.x - x) + rng.normal(0.0, 0.25 * r) + self.shear * (zc - z)
                    yc = y + 0.2 * (self.y - y) + rng.normal(0.0, 0.25 * r)
                    new.append((xc, yc, zc, rc))
            # Layers never widen: the most central bubbles carry the next one (the core rises the most)
            if len(new) > len(layer):
                new.sort(key=lambda b: (b[0] - self.x) ** 2 + (b[1] - self.y) ** 2 + rng.uniform(0.0, 0.3) * self.radius**2)
                new = new[: len(layer)]
            out += new
            layer = new
        return np.asarray(out, dtype=np.float32)


class ProceduralClouds:
    """Draws procedural cumulus over the clear-sky image of a `SkyRenderer` (`sky`), lit by its sun and its sky."""

    def __init__(self, sky, *, device: str | None = None, seed: int = 7) -> None:
        self.sky, self.device = sky, device
        mass, fine = cloud_noise(seed=seed)
        self._mass, self._fine = upload_f32(mass, device=device), upload_f32(fine, device=device)
        self.offset = np.zeros(3)
        self.phase = (0.8, -0.3, 0.75)  # forward and backward asymmetry, weight of the forward lobe
        self.aerial = 25e3
        self.steps = 96
        # Octaves of Wrenninge (attenuation, weight, count) and weight of the ambient light, fitted on the path-traced
        # reference (`SkyRenderer`) of the same density: side, front and back light, mean radiance within 12 %
        self.multiple = (0.4, 0.9, 4, 1.5)

    def _shape(self, c: Cumulus):
        """Box of the cloud and its bubble field on a grid (`cloud_field`), kept while the shape does not change (a
        cloud drifting with the wind keeps its grid: the box follows its position)."""
        from dataclasses import replace

        key = (c.base, c.top, c.radius, c.growth, c.shear, c.seed)
        cache = self.__dict__.setdefault("_shapes", {})
        if key not in cache:
            bub = replace(c, x=0.0, y=0.0).bubbles()
            lo = (bub[:, :3] - bub[:, 3:]).min(axis=0)
            hi = (bub[:, :3] + bub[:, 3:]).max(axis=0)
            lo[2] = c.base
            # Nodes about every 60 m (bubbles of 150 to 500 m), 96 at most per axis
            n = np.clip(np.ceil((hi - lo) / 60.0).astype(int) + 1, 8, 96)
            box = np.zeros(8, dtype=np.float32)
            box[:6] = (*lo, *hi)
            tpl = np.zeros((n[2], n[1], n[0]), dtype=np.float32)
            grid = cloud_field(tpl, bub, box, device=self.device)
            if len(cache) > 64:
                cache.clear()
            cache[key] = (lo, hi, grid)
        lo, hi, grid = cache[key]
        shift = np.array([c.x, c.y, 0.0])
        return lo + shift, hi + shift, grid

    def light(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        return sky_light(self.sky)

    def render(self, cam: np.ndarray, background: tuple, clouds: list[Cumulus], *, frame: int = 0, depth=None, light: dict | None = None) -> tuple:
        """RGB radiance (three planes) of `background` seen through `clouds`. `depth`: distance (m) of the scenery of
        each pixel (clouds behind it are hidden), or None for a sky without scenery. `light`: the light of a
        `DayCycle` (sun or moon, night), otherwise the sun of the sky by day."""
        out = background
        if depth is None:
            shape = background[0].shape
            if getattr(self, "_far", None) is None or self._far.shape != shape:
                self._far = upload_f32(np.full(shape, 1e30, np.float32), device=self.device)
            depth = self._far
        sun, e_sun, down, ground = self.light()
        if light is not None:
            sun, e_sun, down = light["dir"], light["irradiance"], light["down"]
            ground = 0.25 * (e_sun * max(sun[2], 0.0) + math.pi * down) / math.pi
        cam_gpu = upload_f32(np.asarray(cam, dtype=np.float32), device=self.device)
        for c in clouds:
            lo, hi, grid = self._shape(c)
            prm = np.zeros(48, dtype=np.float32)
            prm[0:3], prm[3:6], prm[6:9], prm[9:12] = sun, e_sun, down, ground
            prm[12:14] = (c.base, hi[2])
            prm[36:42] = (*lo, *hi)
            prm[17:22] = (c.coverage, c.extinction, c.mass_period, c.detail_period, c.erosion)
            prm[22:25] = self.offset
            prm[25:28] = self.phase
            prm[28:32] = (frame % 4096, self.aerial, c.base_sharpness, self.steps)
            prm[32:36] = self.multiple
            out = cloud_procedural(*out, depth, self._mass, self._fine, grid, cam_gpu, upload_f32(prm, device=self.device), device=self.device)
        return out


class CumulusField:
    """Fair-weather cumulus over a square of `side` (m) around `centre`, living in game time.

    Each cloud is born, grows, then dissolves (`coverage` up then down) over 20 to 50 minutes and drifts with
    `wind` (m/s, at cloud level). Their number follows the daily cycle of convection: none in the morning, they form
    from about 10:00, are the most numerous around 15:00 and are gone after 19:30. `advance(game_seconds, hour)`."""

    def __init__(self, centre, *, side: float = 30e3, wind=(6.0, 2.0), count: int = 12, base: float = 900.0, seed: int = 1):
        self.centre = np.asarray(centre, dtype=np.float64)[:2]
        self.side, self.wind, self.count, self.base = float(side), np.asarray(wind, dtype=np.float64), int(count), float(base)
        self.rng = np.random.default_rng(seed)
        self.clouds: list[tuple[Cumulus, float, float]] = []  # (cloud, age, lifetime), game seconds

    @staticmethod
    def activity(hour: float) -> float:
        """Share of the cumulus field present at this hour (0 to 1)."""
        rise = min(max((hour - 9.5) / 3.0, 0.0), 1.0)
        fall = min(max((19.5 - hour) / 2.5, 0.0), 1.0)
        return rise * fall

    def _spawn(self, hour: float) -> None:
        r = self.rng
        half = self.side / 2.0
        x, y = self.centre + r.uniform(-half, half, 2)
        # Deeper clouds in the afternoon (the boundary layer has warmed): humilis, mediocris, sometimes congestus
        strength = min(max((hour - 10.0) / 5.0, 0.0), 1.0)
        depth = r.uniform(500.0, 1200.0) + strength * r.uniform(0.0, 1500.0) * (1.0 if r.random() < 0.6 else 0.3)
        radius = r.uniform(700.0, 1500.0)
        c = Cumulus(
            x=x, y=y, base=self.base, top=self.base + depth, radius=radius, growth=1.2 + 0.8 * min(depth / 2500.0, 1.0),
            shear=0.05, seed=int(r.integers(1, 10**6)), coverage=0.0,
        )  # fmt: skip
        self.clouds.append((c, 0.0, r.uniform(1200.0, 3000.0)))

    def advance(self, seconds: float, hour: float) -> None:
        """`seconds` of game time (real seconds × `DayCycle.speed`)."""
        alive = []
        half = self.side / 2.0
        for c, age, life in self.clouds:
            age += seconds
            if age >= life:
                continue
            c.x += self.wind[0] * seconds
            c.y += self.wind[1] * seconds
            # Out of the square downwind: gone; a new one forms elsewhere
            if abs(c.x - self.centre[0]) > half or abs(c.y - self.centre[1]) > half:
                continue
            k = age / life
            c.coverage = min(k / 0.25, 1.0) * min((1.0 - k) / 0.35, 1.0)
            c.erosion = 0.45 + 0.35 * max(0.0, (k - 0.65) / 0.35)
            alive.append((c, age, life))
        self.clouds = alive
        target = int(round(self.count * self.activity(hour)))
        if len(self.clouds) < target and self.rng.random() < seconds / 120.0 + 0.02:
            self._spawn(hour)

    def visible(self) -> list[Cumulus]:
        return [c for c, _, _ in self.clouds if c.coverage > 0.02]

    def shift(self, dx: float, dy: float, dz: float = 0.0) -> None:
        """The frame of the ground moved by (dx, dy, dz) m (a world streamed through the land): the sky stays where it
        was."""
        self.centre = self.centre - np.array([dx, dy])
        self.base -= dz
        for c, _, _ in self.clouds:
            c.x -= dx
            c.y -= dy
            c.base -= dz
            c.top -= dz


class CloudShadow:
    """The shadow of the clouds on the land: their optical depth toward the sun on a map of `size` × `size` cells of
    `cell` (m), on a horizontal plane at the cloud base, centred where the camera's own sun ray crosses it (a point of
    the land reads the cell its sun ray crosses). Rebuilt each frame from the clouds as they are drawn (drift,
    growth), all of them in one pass. The voxel renderer turns it into the light let through, `1 / (1 + 0.1125 tau)`:
    a thick cloud lets a fifth of the sun through, scattered forward (two-stream, g 0.85).

        shadow = CloudShadow()
        shadow.update(sun, eye, base, [(clouds, field.visible()), (cap_render, caps.visible())])
        world.cloud_shadow = shadow.frame()"""

    def __init__(self, *, size: int = 512, cell: float = 40.0, device=None) -> None:
        self.size, self.cell, self.device = int(size), float(cell), device
        self.tau = None
        self.corner = np.zeros(2)
        self.plane = 0.0
        self._tpl = None  # (the shape of the map, on the device)
        self._grids = (None, None, None)  # (the masks' ids, the masks one after another on the device, the masks)

    def update(self, sun, eye, plane: float, sources: list) -> None:
        """`sun`: direction toward it; `eye`: the camera (m, its frame); `plane`: height of the map (m, the cloud base);
        `sources`: (`ProceduralClouds`, clouds) pairs."""
        sun = np.asarray(sun, np.float64)
        pairs = [(r, c) for r, cs in sources for c in cs]
        if sun[2] <= 0.02 or not pairs:
            self.tau = None
            return
        eye = np.asarray(eye, np.float64)
        # (where the camera's sun ray crosses the plane, on the grid of cells: the map does not slide under the land)
        q = eye[:2] + sun[:2] * (plane - eye[2]) / sun[2]
        half = self.size * self.cell / 2.0
        self.corner = np.floor((q - half) / self.cell) * self.cell
        self.plane = float(plane)
        shapes = [r._shape(c) for r, c in pairs]
        # The masks of the clouds one after another, copied again when a cloud is born, dies or changes shape (the
        # masks themselves are kept: their ids stay theirs)
        grids = [g for _, _, g in shapes]
        keys = tuple(id(g) for g in grids)
        offs = np.cumsum([0] + [int(np.prod(g.shape)) for g in grids])
        if self._grids[0] != keys:
            flat = upload_f32(np.zeros(int(offs[-1]), np.float32), device=self.device)
            for g, o in zip(grids, offs):
                flat = cloud_grid_put(g, int(o), out=flat, device=self.device)
            self._grids = (keys, flat, grids)
        table = np.zeros((len(pairs) + 1, 24), np.float32)
        table[0, 0:3] = sun
        table[0, 3:7] = (*self.corner, self.cell, self.plane)
        for n, ((lo, hi, grid), (r, c)) in enumerate(zip(shapes, pairs), start=1):
            gz, gy, gx = grid.shape
            table[n, 0:4] = (offs[n - 1], gx, gy, gz)
            table[n, 4:10] = (c.base, hi[2], c.coverage, c.extinction, c.base_sharpness, c.mass_period)
            table[n, 10:13] = r.offset
            table[n, 13:19] = (*lo, *hi)
        if self._tpl is None:
            self._tpl = upload_f32(np.zeros((self.size, self.size), np.float32), device=self.device)
        self.tau = cloud_shadow(self._tpl, pairs[0][0]._mass, self._grids[1], upload_f32(table, device=self.device), device=self.device)

    def frame(self):
        """What the voxel renderer reads (`VoxelWorld.cloud_shadow`): the map, its corner x, y, cell and plane (m); or
        None (no cloud, or the sun down)."""
        if self.tau is None:
            return None
        return (self.tau, float(self.corner[0]), float(self.corner[1]), self.cell, self.plane)
