"""The sky over a voxel landscape: three layers of clouds and the low clouds that catch on the mountains.

    layers = SkyLayers(device=device)
    rgb = layers.apply(rgb, dist, cam, light, weather, origin)    # before the cumulus: altocumulus and cirrus sheets
    caps = CapClouds(ground)                                       # ground(x, y): height of the land (m), or None
    caps.advance(seconds, weather)                                 # each frame (game time)
    clouds.render(cam, rgb, field.visible() + caps.visible(), ...)  # the low layer and the caps, in volume

Low layer: the cumulus of `CumulusField` (about 900 m). Middle: altocumulus (3.5 km), high: cirrus (8.5 km), drawn as
sheets (`kernels/kskylayers.py`), their cover from the weather. Caps: low clouds (100 to 170 m across) drifting
with the wind; one that meets a summit rising into it stops there, settles around it and stays while the air is
humid (orographic cloud), and new ones form over the high ground when it is. Valley clouds: wide thin layers lying a
few hundred metres above the floor of the valleys between the ranges, wrapping their lower slopes."""

from __future__ import annotations

import math

import numpy as np

from .kernels.k3d import upload_f32
from .kernels.kskylayers import sky_layers
from .procedural import Cumulus


class SkyLayers:
    """Altocumulus and cirrus sheets; their cover follows the weather (`VoxelWeather`)."""

    def __init__(self, *, device: str | None = None, seed: int = 3, mid: float = 3500.0, high: float = 8500.0) -> None:
        self.device, self.seed, self.mid, self.high = device, seed, mid, high
        self.time = 0.0
        # Where the sheets have drifted to (m), and the direction they stretch along (eased toward the wind's): the
        # drift is the wind summed frame by frame (wind × total time would jump with every veer of the wind)
        self.drift = np.zeros(2)
        self.axis = None

    def covers(self, weather) -> tuple[float, float]:
        """(altocumulus, cirrus) cover from the regime: cirrus come before a change, altocumulus in grey weather."""
        if weather is None:
            return 0.25, 0.35
        c = float(weather.cover)
        hum = float(weather.humidity)
        alto = min(max(0.15 + 0.9 * c * (1.0 - 0.6 * c) + 0.3 * (hum - 0.6), 0.0), 0.85)
        cirrus = min(max(0.2 + 0.5 * hum - 0.4 * c * c, 0.0), 0.8)
        return alto, cirrus

    def apply(self, rgb, dist, cam, light: dict, weather=None, origin=(0.0, 0.0), dt: float = 0.0, floor: float = 0.0):
        self.time += dt
        alto, cirrus = self.covers(weather)
        wind = np.asarray(weather.wind if weather is not None else (6.0, 2.0), float) * 3.0  # stronger aloft
        self.drift += wind * dt
        u = wind / (np.linalg.norm(wind) + 1e-9)
        if self.axis is None:
            self.axis = u
        else:
            k = min(dt / 600.0, 1.0)
            a = self.axis + (u - self.axis) * k
            self.axis = a / (np.linalg.norm(a) + 1e-9)
        prm = np.zeros(32, np.float32)
        prm[0:3], prm[3:6], prm[6:9] = light["dir"], light["irradiance"], light["down"]
        prm[9], prm[10:12] = 0.0, self.axis
        prm[19:21] = self.drift % 1.0e6
        prm[12], prm[13], prm[14] = alto, cirrus, self.seed
        prm[15:17], prm[17], prm[18] = origin, self.mid - floor, self.high - floor  # (heights in the camera's frame)
        r, g, b = rgb
        return sky_layers(r, g, b, dist, upload_f32(np.asarray(cam, np.float32), device=self.device), prm, device=self.device)

    def shift(self, dx: float, dy: float) -> None:
        """Nothing to move: the sheets are drawn in the coordinates of the land (`origin` of `apply`)."""


class CapClouds:
    """Low clouds that catch on the summits. `ground(x, y)`: height (m) of the land at a point of the camera's frame
    (None: unknown, out of reach)."""

    def __init__(self, ground, *, base: float = 1900.0, count: int = 5, reach: float = 1500.0, seed: int = 5, valleys: int = 4) -> None:
        # `base`: the base of the low clouds in the land (m); `floor`: the camera frame's floor in the land
        self.ground, self.base, self.count, self.reach = ground, base, count, reach
        self.floor = 0.0
        self.valleys, self.valley_reach = valleys, 3500.0  # layers of low cloud in the valleys, and how far from the camera
        self.sea = 10.0  # (the sea level in the land, m: no valley cloud below it)
        self.rng = np.random.default_rng(seed)
        self.clouds: list[dict] = []
        self.centre = np.zeros(2)

    def _height(self, x: float, y: float, r: float) -> float:
        """Highest ground under a cloud (its middle and four points of its rim)."""
        best = -1e9
        for ox, oy in ((0.0, 0.0), (r, 0.0), (-r, 0.0), (0.0, r), (0.0, -r)):
            h = self.ground(x + ox * 0.6, y + oy * 0.6)
            if h is not None:
                best = max(best, h)
        return best

    def _spawn(self, weather, near_peak: bool) -> None:
        r = self.rng
        wind = np.asarray(weather.wind, float)
        up = -wind / (np.linalg.norm(wind) + 1e-6)
        # Upwind of the camera, or right over the high ground when the air is humid (it forms there)
        for _ in range(12):
            if near_peak:
                p = self.centre + r.uniform(-self.reach, self.reach, 2)
            else:
                p = self.centre + up * r.uniform(0.6, 1.0) * self.reach + np.array([-up[1], up[0]]) * r.uniform(-0.6, 0.6) * self.reach
            h = self._height(p[0], p[1], 30.0)
            if not near_peak or h > self.base - self.floor - 15.0:
                break
        else:
            return
        # (smaller ones would hold no bubble: the cumulus are built of bubbles of tens of metres at least)
        radius = r.uniform(100.0, 170.0)
        c = Cumulus(x=float(p[0]), y=float(p[1]), base=self.base - self.floor, top=self.base - self.floor + r.uniform(25.0, 45.0), radius=radius,
                    growth=1.2, shear=0.05, seed=int(r.integers(1, 10**6)), coverage=0.0, mass_period=400.0,
                    detail_period=90.0, erosion=0.35, base_sharpness=0.2)  # fmt: skip
        self.clouds.append({"c": c, "age": 0.0, "life": r.uniform(900.0, 2400.0), "caught": False})

    def _spawn_valley(self, weather) -> None:
        """A layer of low cloud lying in a valley between the ranges (ground well below the land around it), a few
        hundred metres above its floor: wide and thin, it wraps the lower slopes."""
        r = self.rng
        for _ in range(10):
            a = r.uniform(0.0, 2.0 * math.pi)
            dist = r.uniform(600.0, self.valley_reach)
            p = self.centre + np.array([math.cos(a), math.sin(a)]) * dist
            g = self.ground(p[0], p[1])
            if g is None:
                continue
            around = [self.ground(p[0] + 1400.0 * math.cos(b), p[1] + 1400.0 * math.sin(b)) for b in np.linspace(0, 2 * math.pi, 6, endpoint=False)]
            around = [x for x in around if x is not None]
            if len(around) < 4 or np.mean(around) - g < 350.0:
                continue
            base = max(g, self.sea - self.floor) + r.uniform(90.0, 260.0)
            radius = r.uniform(350.0, 750.0)
            c = Cumulus(x=float(p[0]), y=float(p[1]), base=base, top=base + r.uniform(60.0, 150.0), radius=radius, growth=0.55,
                        shear=0.02, seed=int(r.integers(1, 10**6)), coverage=0.0, mass_period=900.0, detail_period=160.0,
                        erosion=0.3, base_sharpness=0.35)  # fmt: skip
            self.clouds.append({"c": c, "age": 0.0, "life": r.uniform(1800.0, 4200.0), "caught": False, "valley": True})
            return

    def advance(self, seconds: float, weather, centre=None) -> None:
        """`seconds` of game time; `centre`: where the camera is (m), the caps live around it."""
        if centre is not None:
            self.centre = np.asarray(centre, float)[:2]
        if weather is None:
            return
        hum = float(weather.humidity)
        wind = np.asarray(weather.wind, float)
        alive = []
        for d in self.clouds:
            c = d["c"]
            d["age"] += seconds
            if d.get("valley"):
                # Lying in its valley: drifts slowly, fades in and out
                c.x += wind[0] * 0.08 * seconds
                c.y += wind[1] * 0.08 * seconds
                k = d["age"] / d["life"]
                c.coverage = min(k / 0.12, 1.0) * min((1.0 - k) / 0.2, 1.0) * min(0.4 + hum, 1.0)
                far = np.hypot(c.x - self.centre[0], c.y - self.centre[1]) > self.valley_reach * 1.5
                if k < 1.0 and not far:
                    alive.append(d)
                continue
            h = self._height(c.x, c.y, c.radius)
            # Caught: the summit rises into the cloud; it stays, wrapped around the top, while the air is humid
            d["caught"] = h > self.base - self.floor - 15.0
            speed = 0.04 if d["caught"] else 0.8
            c.x += wind[0] * speed * seconds
            c.y += wind[1] * speed * seconds
            if d["caught"]:
                c.base = max(h - 14.0, 0.5 * (c.base + h - 14.0))
                c.top = max(c.top, h + 18.0)
                if hum > 0.6:
                    # Fed by the humid air rising over the summit: it does not wane while it lasts
                    d["life"] = max(d["life"], d["age"] / 0.6)
            k = d["age"] / d["life"]
            c.coverage = min(k / 0.15, 1.0) * min((1.0 - k) / 0.25, 1.0) * min(hum / 0.6, 1.0)
            far = np.hypot(c.x - self.centre[0], c.y - self.centre[1]) > self.reach * 1.6
            if k < 1.0 and not far:
                alive.append(d)
        self.clouds = alive
        caps = [d for d in self.clouds if not d.get("valley")]
        target = int(round(self.count * min(max((hum - 0.45) / 0.4, 0.0), 1.0)))
        if len(caps) < target and self.rng.random() < seconds / 30.0 + 0.02:
            self._spawn(weather, near_peak=self.rng.random() < 0.6)
        # The valleys hold a few layers of low cloud, more when the air is humid
        valleys = len(self.clouds) - len(caps)
        if valleys < int(round(self.valleys * min(0.5 + hum, 1.0))) and self.rng.random() < seconds / 20.0 + 0.05:
            self._spawn_valley(weather)

    def visible(self) -> list:
        return [d["c"] for d in self.clouds if d["c"].coverage > 0.02]

    def shift(self, dx: float, dy: float, dz: float = 0.0) -> None:
        """The camera's frame moved through the land: the clouds stay where they are in it."""
        self.centre = self.centre - np.array([dx, dy])
        self.floor += dz
        for d in self.clouds:
            d["c"].x -= dx
            d["c"].y -= dy
            d["c"].base -= dz
            d["c"].top -= dz
