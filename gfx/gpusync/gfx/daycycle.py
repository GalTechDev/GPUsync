"""Day and night: the sun and the moon move, the sky and the light follow, in accelerated time.

`DayCycle` keeps the time of day. By default a full day of 24 hours lasts 20 minutes of real time (the pace of
Minecraft: time runs 72 times faster than real life), the sun rises at 6:00 and sets at 18:00 (equinox), and the
sky tables of the `SkyRenderer` are recomputed in a background thread when the sun has moved enough."""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor

import numpy as np


def smoothstep(a: float, b: float, x: float) -> float:
    t = min(max((x - a) / (b - a), 0.0), 1.0)
    return t * t * (3.0 - 2.0 * t)


class DayCycle:
    """Time of day (hours) for a `sky` (`SkyRenderer`): `advance(dt)` each frame, then `light()` for the renderers.

    `day_length`: real seconds per day (1200: 20 minutes). `latitude` (degrees) tilts the path of the sun."""

    def __init__(self, sky, *, hour: float = 9.0, day_length: float = 1200.0, latitude: float = 45.0, declination: float = 0.0):
        self.sky, self.hour = sky, float(hour) % 24.0
        self.day_length, self.latitude, self.declination = float(day_length), float(latitude), float(declination)
        self._pool = ThreadPoolExecutor(1)
        self._job = None
        self._shown = None  # (elevation, azimuth) of the sky tables in use
        self.refresh(wait=True)

    @property
    def speed(self) -> float:
        """Time acceleration: game seconds per real second (72 for a 20-minute day)."""
        return 86400.0 / self.day_length

    def sun_angles(self, hour: float | None = None) -> tuple[float, float]:
        """Elevation and azimuth of the sun (degrees; azimuth 0 = north, 90 = east)."""
        h = self.hour if hour is None else hour
        lat, dec = math.radians(self.latitude), math.radians(self.declination)
        ha = math.radians((h - 12.0) * 15.0)
        el = math.asin(math.sin(lat) * math.sin(dec) + math.cos(lat) * math.cos(dec) * math.cos(ha))
        az = math.atan2(-math.cos(dec) * math.sin(ha), math.sin(dec) * math.cos(lat) - math.cos(dec) * math.sin(lat) * math.cos(ha))
        return math.degrees(el), math.degrees(az) % 360.0

    @staticmethod
    def direction(el: float, az: float) -> np.ndarray:
        e, a = math.radians(el), math.radians(az)
        return np.array([math.cos(e) * math.sin(a), math.cos(e) * math.cos(a), math.sin(e)])

    @property
    def daylight(self) -> float:
        """Share of daylight: 1 by day, 0 at night, through twilight (sun from -8° to +4°)."""
        return smoothstep(-8.0, 4.0, self.sun_angles()[0])

    def advance(self, dt: float) -> None:
        """`dt` real seconds."""
        h = self.hour + dt * self.speed / 3600.0
        self.day = getattr(self, "day", 1) + int(h // 24.0)  # a new day at midnight
        self.hour = h % 24.0
        self.refresh()

    def refresh(self, wait: bool = False) -> None:
        """Recomputes the sky tables (≈ 0.2 s of CPU, in a thread) when the sun has moved by more than half a degree."""
        if self._job is not None and (wait or self._job.done()):
            data, angles = self._job.result()
            self.sky.set_sun(update=False, data=data)
            self._shown, self._job = angles, None
        el, az = self.sun_angles()
        # Below the horizon, the sky of a sun just at the horizon, dimmed by `daylight`
        target = (max(el, 0.5), az)
        moved = self._shown is None or abs(target[0] - self._shown[0]) + abs(((target[1] - self._shown[1] + 180.0) % 360.0) - 180.0) > 0.5
        if moved and self._job is None:
            self._job = self._pool.submit(lambda t=target: (self.sky.sun_data(*t), t))
            if wait:
                self.refresh(wait=True)

    def light(self) -> dict:
        """Light for the renderers: `dir` and `irradiance` of the main light (the sun, or the moon at night), sky
        radiance from above (`down`) and from the ground (`ground`), `sky_scale` (multiplies the sky tables),
        `sun_dir` and `moon_dir` (discs), `night` (0 by day, 1 at night: stars, night sky)."""
        from .procedural import sky_light

        sun_dir, e_sun, down, ground = sky_light(self.sky)
        el, az = self.sun_angles()
        sun = self.direction(el, az)
        moon = -sun
        day = self.daylight
        night = 1.0 - day
        # Sunlight fades through the horizon (reddened by the sky tables); then the moon
        sun_part = smoothstep(-2.0, 3.0, el)
        moon_part = smoothstep(-2.0, 6.0, -el)
        moon_e = np.array([0.10, 0.13, 0.20])  # brighter than reality (1/400 000 of the sun): playable nights
        if sun_part > 0.0:
            main_dir, irr = sun, e_sun * sun_part
        else:
            main_dir, irr = moon, moon_e * moon_part
        night_sky = np.array([0.0015, 0.0025, 0.006])
        # What the eye adapts to: the light falling on open ground (green)
        self._seen = float(irr[1] * max(main_dir[2], 0.0) / math.pi + (down * day + night_sky * night)[1])
        return {
            "dir": main_dir,
            "irradiance": irr,
            "down": down * day + night_sky * night,
            "ground": ground * day + 0.25 * (irr * max(main_dir[2], 0.0) / math.pi + night_sky) * night,
            "sky_scale": day,
            "night_sky": night_sky * night,
            "sun_dir": sun,
            "sun_irradiance": e_sun * sun_part,
            "moon_dir": moon,
            "night": night,
        }

    @property
    def exposure_gain(self) -> float:
        """Exposure factor as eyes adapt, from the light on open ground (`light()`): none in full day, up to about 20
        times at night; part of the change only (a night stays darker than a day), smooth through the twilight
        (when neither the sun nor the moon is up yet)."""
        seen = getattr(self, "_seen", None)
        if seen is None:
            self.light()
            seen = self._seen
        return max(1.0, (1.5 / max(seen, 1e-4)) ** 0.6)

    @property
    def days(self) -> int:
        """The day of the game (1 the first day; one more at each midnight passed by `advance`)."""
        return getattr(self, "day", 1)

    def clock(self) -> str:
        h = int(self.hour)
        return f"{h:02d}:{int((self.hour - h) * 60):02d}"
