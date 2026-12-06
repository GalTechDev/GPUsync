"""Weather and seasons of a voxel world: cloud cover, rain, snow, wind and fog that change over the days, with what
they leave behind (wet ground, puddles in the water layer, snow cover), and the seasons (height of the sun, colours of
the leaves, dry grass, temperature).

    weather = VoxelWeather(world, cycle, season="autumn")
    weather.advance(dt)                      # each frame (real seconds; the day runs at `cycle.speed`)
    light = weather.light(cycle.light())     # the light under the clouds
    rgb = weather.render(rgb, dist, cam, light)

The weather is a sequence of regimes (clear, fair, cloudy, overcast, rain, storm), drawn by season and eased into one
another; it can also follow a simulated `Weather` (`follow`). Rain and snow fall around the camera
(`kernels/kvoxweather.py`); the rain feeds the water layer of the world (`VoxelWater.rain`)."""

from __future__ import annotations

import math

import numpy as np

from .kernels.k3d import upload_f32
from .kernels.kvoxweather import wx_compose, wx_cover, wx_precip, wx_top

# cover of the sky, share of the cumulus field, rain (mm/h of water), wind (m/s), humidity (fog)
REGIMES = {
    "clear": (0.0, 0.25, 0.0, 2.0, 0.55),
    "fair": (0.1, 1.0, 0.0, 4.0, 0.6),
    "cloudy": (0.55, 1.3, 0.0, 6.0, 0.7),
    "overcast": (0.92, 0.0, 0.3, 5.0, 0.85),
    "rain": (1.0, 0.0, 4.0, 7.0, 0.95),
    "storm": (1.0, 0.0, 18.0, 13.0, 1.0),
}

# mean temperature (°C), daily swing, chance of each regime (in the order of REGIMES), autumn colours, dry grass
SEASONS = {
    "spring": (12.0, 6.0, (0.2, 0.3, 0.2, 0.1, 0.15, 0.05), 0.0, 0.0),
    "summer": (23.0, 8.0, (0.35, 0.35, 0.12, 0.03, 0.05, 0.10), 0.0, 0.35),
    "autumn": (11.0, 5.0, (0.12, 0.2, 0.25, 0.2, 0.2, 0.03), 0.85, 0.2),
    "winter": (-3.0, 4.0, (0.2, 0.15, 0.2, 0.25, 0.2, 0.0), 0.35, 0.5),
}
SEASON_ORDER = ("spring", "summer", "autumn", "winter")


class VoxelWeather:
    """Weather over a `VoxelWorld`, in the time of a `DayCycle`."""

    def __init__(self, world, cycle, *, season: str = "summer", regime: str = "fair", seed: int = 0,
                 days_per_season: float = 7.0, drops: int = 24000) -> None:  # fmt: skip
        self.world, self.cycle, self.device = world, cycle, world.device
        self.rng = np.random.default_rng(seed)
        self.days_per_season = float(days_per_season)
        self.day = SEASON_ORDER.index(season) * self.days_per_season + 0.5 * self.days_per_season
        self.regime, self.left = regime, 4 * 3600.0
        cover, share, rain, wind, hum = REGIMES[regime]
        self.cover, self.cumulus, self.rain, self.humidity = cover, share, rain, hum
        a = self.rng.uniform(0, 2 * math.pi)
        self.wind = np.array([math.cos(a), math.sin(a)]) * wind
        self.temperature = SEASONS[season][0]
        self.time = 0.0
        self.drops = drops
        self.follow_weather = None
        self.warp = 1.0  # game time runs `warp` times faster than usual (the water layer is stepped in real time)
        self.tide = 0.3  # half range of the tide (m)
        shape = (world.config.ny, world.config.nx)
        zero = np.zeros(shape, np.float32)
        self.snow = upload_f32(zero, device=self.device)
        self.wet = upload_f32(zero, device=self.device)
        self.top = None
        self.tops_changed()
        self._drops_tpl = np.zeros(drops, np.int32)
        self._acc_tpl = None
        world.weather = self
        self._apply_season()

    # ── State ──

    @property
    def maps(self):
        if self.top is None:
            return None
        if not getattr(self, "_covered", False) and self.world.water is not None:
            # Before the first step: the ground under the water marked as such (no time passes)
            from .kernels.kvoxweather import wx_cover

            self.snow, self.wet = wx_cover(self.snow, self.wet, self.world.water.h, np.zeros(8, np.float32), device=self.device)
            self._covered = True
        return (self.snow, self.wet, self.top)

    @property
    def season(self) -> str:
        return SEASON_ORDER[int(self.day // self.days_per_season) % 4]

    @property
    def snowing(self) -> bool:
        return self.rain > 0.05 and self.temperature < 0.5

    def shift(self, dx: int, dy: int, dz: int = 0) -> None:
        """The world moved by (dx, dy) voxels through the land: snow and wet ground follow (none on the strip that came
        in: it settles there with the weather)."""
        from .kernels.kvoxel import vox_move_map

        mv = np.array([dx, dy, 0.0, 0.0], np.float32)
        self.snow = vox_move_map(self.snow, mv, device=self.device)
        self.wet = vox_move_map(self.wet, mv, device=self.device)
        self.tops_changed()

    def tops_changed(self) -> None:
        """The voxels changed: the top of each column again (what gets snow and rain)."""
        w = self.world
        self.top = wx_top(np.zeros((w.config.ny, w.config.nx), np.float32), w.index, w.mat, w.dims, w.config.voxel, device=self.device)

    def force(self, regime: str, *, hours: float = 6.0) -> None:
        """Sets the coming regime (eased in over half an hour of game time)."""
        self.regime, self.left = regime, hours * 3600.0

    def next_season(self) -> str:
        self.day = (math.floor(self.day / self.days_per_season) + 1.5) * self.days_per_season
        self._apply_season()
        return self.season

    def follow(self, weather, x: float, y: float) -> None:
        """Takes cover, rain, wind and temperature from a simulated `Weather` at `(x, y)` (m of its map) from now on."""
        self.follow_weather = (weather, x, y)

    def _apply_season(self) -> None:
        # Day of the year: spring starts at the equinox (day 80)
        doy = 80.0 + self.day / (4 * self.days_per_season) * 365.25
        self.cycle.declination = 23.44 * math.sin(2.0 * math.pi * (doy - 80.0) / 365.25)

    def _targets(self) -> tuple:
        if self.follow_weather is not None:
            weather, x, y = self.follow_weather
            s = weather.sample(x, y)
            rain = float(s.get("rain", 0.0))
            cover = float(min(max(s.get("cloud", 0.0), 0.0), 1.0))
            wind = math.hypot(float(s["u"][0]), float(s["v"][0]))
            self.wind = np.array([float(s["u"][0]), float(s["v"][0])])
            self.temperature = float(s.get("t2", s["t"][0])) - 273.15
            return cover, 1.0 - cover, rain, wind, 0.6 + 0.4 * cover
        return REGIMES[self.regime]

    # ── Time ──

    def advance(self, dt: float) -> None:
        """`dt` real seconds: the regime runs its course, the state eases toward it, rain and snow do their work."""
        game = dt * self.cycle.speed
        self.time += dt
        self.day += game / 86400.0
        if int((self.day - game / 86400.0) // self.days_per_season) != int(self.day // self.days_per_season):
            self._apply_season()
        self.left -= game
        if self.left <= 0.0 and self.follow_weather is None:
            weights = np.array(SEASONS[self.season][2])
            self.regime = str(self.rng.choice(list(REGIMES), p=weights / weights.sum()))
            self.left = self.rng.uniform(2.0, 9.0) * 3600.0
        cover, share, rain, wind, hum = self._targets()
        k = 1.0 - math.exp(-game / 1800.0)  # half an hour of game time to change
        self.cover += (cover - self.cover) * k
        self.cumulus += (share - self.cumulus) * k
        self.rain += (rain - self.rain) * k
        self.humidity += (hum - self.humidity) * k
        speed = float(np.linalg.norm(self.wind))
        if speed > 1e-6:
            self.wind *= (speed + (wind - speed) * k) / speed
        # Wind veers slowly
        a = self.rng.normal(0.0, 0.02 * math.sqrt(max(game, 0.0) / 60.0))
        c, s = math.cos(a), math.sin(a)
        self.wind = np.array([c * self.wind[0] - s * self.wind[1], s * self.wind[0] + c * self.wind[1]])
        if self.follow_weather is None:
            mean, swing = SEASONS[self.season][:2]
            target = mean + swing * math.cos((self.cycle.hour - 15.0) / 24.0 * 2.0 * math.pi) - 3.0 * self.cover - 0.3 * self.rain
            self.temperature += (target - self.temperature) * (1.0 - math.exp(-game / 3600.0))
        self._surfaces(game, dt)

    def _surfaces(self, game: float, dt: float) -> None:
        w = self.world
        water = w.water
        # Tide: two highs a day (12 h 25 min), `tide` metres up and down around the sea level
        self.game_time = getattr(self, "game_time", 0.0) + game
        level = self.tide * np.sin(2.0 * np.pi * self.game_time / (12.42 * 3600.0))
        w.tide = float(level)
        w.wind = self.wind.copy()
        if w.landscape is not None:
            w.landscape.ring.tide = float(level)
        rain_ms = self.rain * 1e-3 / 3600.0  # m of water per game second
        sun = max(self.cycle.daylight, 0.0) * (1.0 - self.cover)
        snowfall = rain_ms * 10.0 if self.snowing else 0.0  # fresh snow: ten times the water
        melt = max(self.temperature, 0.0) * 4.6e-7 * (1.0 + 2.0 * sun)
        wetting = (1.0 / 900.0) if (self.rain > 0.05 and not self.snowing) else 0.0
        drying = (0.2 + 0.8 * sun) / 7200.0
        prm = np.array([game, snowfall, melt, wetting, drying, 0, 0, 0], np.float32)
        if water is not None:
            depth = water.h
        else:
            if getattr(self, "_no_water", None) is None:
                self._no_water = upload_f32(np.zeros((w.config.ny, w.config.nx), np.float32), device=self.device)
            depth = self._no_water
        self.snow, self.wet = wx_cover(self.snow, self.wet, depth, prm, device=self.device)
        if water is not None:
            water.tide = w.tide
            liquid = 0.0 if self.snowing else rain_ms
            water.rain = liquid * self.cycle.speed
            water.infiltration = 6e-3 / 3600.0 * self.cycle.speed * self.warp
            # Lakes give back to the air what the rain brought: 3 mm per game hour in the sun, 1 under clouds
            water.evaporation = 0.0 if liquid > 0 else (1e-3 + 2e-3 * sun) / 3600.0 * self.cycle.speed * self.warp
            water.rain *= self.warp
            water.raindrops = min(self.rain / 6.0, 1.0) if liquid > 0 else 0.0
            water.ripples = 1.0 + min(float(np.linalg.norm(self.wind)) / 8.0, 1.5)

    # ── Light and image ──

    @property
    def exposure_gain(self) -> float:
        """Eyes (and cameras) open up under a dark sky."""
        return 1.0 / (1.0 - 0.3 * self.cover)

    def light(self, light: dict) -> dict:
        """The light under the clouds: the sun dimmed (gone under a full deck), a grey sky all around."""
        c = self.cover
        out = dict(light)
        e = np.asarray(light["irradiance"], np.float64)
        down = np.asarray(light["down"], np.float64)
        glob = e * max(float(light["dir"][2]), 0.0) + math.pi * down
        grey = np.full(3, float(glob @ np.array([0.2126, 0.7152, 0.0722]))) * np.array([0.95, 1.0, 1.08]) * 0.22 / math.pi
        out["irradiance"] = e * (1.0 - c) ** 1.6
        out["sun_irradiance"] = np.asarray(light["sun_irradiance"]) * (1.0 - c) ** 1.6
        out["down"] = down * (1.0 - c) + grey * c
        out["deck"] = grey * math.pi * 0.55
        return out

    def fog_density(self) -> float:
        """Fog for `HeightFog`: morning mist when the air is humid, a veil in the rain."""
        from .fog import HeightFog

        return HeightFog.morning(self.cycle.hour, self.humidity) + 0.0015 * min(self.rain, 20.0) ** 0.7

    def render_params(self, prm: np.ndarray) -> None:
        _, _, _, autumn, dry = SEASONS[self.season]
        prm[39], prm[40], prm[41] = 1.0, autumn, dry

    def render(self, rgb, dist, cam, light: dict):
        """The image under the weather: overcast deck in the sky, rain streaks or snowflakes."""
        dev = self.device
        r, g, b = rgb
        hh, ww = dist.shape
        if self._acc_tpl is None or self._acc_tpl.shape != (hh // 2, ww // 2):
            self._acc_tpl = np.zeros((hh // 2, ww // 2), np.float32)
        cam_gpu = upload_f32(np.asarray(cam, np.float32), device=dev)
        intensity = min(self.rain / 8.0, 1.0) ** 0.6 if self.rain > 0.05 else 0.0
        down = np.asarray(light["down"], np.float64)
        if intensity > 0.0:
            snow = self.snowing
            p = np.zeros(16, np.float32)
            p[0], p[1], p[2:4] = self.time, float(snow), self.wind * (0.6 if snow else 1.0)
            p[4], p[5], p[6], p[7] = (1.0 if snow else 7.5), 24.0, 14.0, self.world.config.voxel
            p[8], p[9] = 1.0 / 50.0, intensity
            acc = wx_precip(self._drops_tpl, dist, self.top, cam_gpu, p, out=np.zeros_like(self._acc_tpl), device=dev)
        else:
            acc = upload_f32(self._acc_tpl, device=dev) if getattr(self, "_acc0", None) is None else self._acc0
            self._acc0 = acc
        q = np.zeros(16, np.float32)
        q[0] = self.cover
        q[1:4] = light.get("deck", down * math.pi * 0.5)
        q[4], q[5:7], q[7] = self.time * self.cycle.speed * 0.02, self.wind * 10.0, 1500.0
        if self.snowing:
            e = np.asarray(light["irradiance"]) * max(float(light["dir"][2]), 0.0)
            q[8:11] = (e * 0.8 + math.pi * down) * 0.85 / math.pi
        else:
            q[8:11] = down * 0.9 + 0.02 * np.asarray(light["irradiance"])
        q[11] = float(self.snowing)
        q[12] = 0.08 * intensity if not self.snowing else 0.05 * intensity
        if self.cover <= 0.0 and intensity <= 0.0:
            return rgb
        return wx_compose(r, g, b, dist, acc, cam_gpu, q, device=dev)
