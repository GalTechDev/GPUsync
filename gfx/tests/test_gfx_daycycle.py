"""The day cycle: time runs, days are counted, the eye adapts to the light."""

import gpusync.gfx as gfx
from gpusync.gfx.daycycle import DayCycle


def _cycle(hour):
    small = gfx.Atmosphere(gfx.AtmosphereConfig(nx=8, ny=8, nz=20, dx=1000.0, dy=1000.0, dz=150.0, rain=False))
    return DayCycle(gfx.CloudRenderer(small), hour=hour)


def test_days_are_counted_at_midnight():
    c = _cycle(22.0)
    assert c.days == 1
    c.advance(1200.0 * 3.0 / 24.0)  # three hours of game
    assert c.days == 2 and abs(c.hour - 1.0) < 1e-6
    c.advance(1200.0 * 2.0)  # two whole days
    assert c.days == 4


def test_the_eye_opens_at_night_and_not_by_day():
    c = _cycle(12.0)
    assert c.exposure_gain == 1.0
    c.hour = 0.5
    c.refresh(wait=True)
    c.light()
    assert c.exposure_gain > 8.0
