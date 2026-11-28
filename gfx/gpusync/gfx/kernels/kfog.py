"""Height fog over an HDR image (three planes and the distance of each pixel): dense near the ground, thinning with
height, lit by the sky and, in the direction of the sun, by forward scattering (morning mist, haze of a valley)."""

import gpusync as gs


@gs.kernel
def fog_apply(
    r: gs.f32["h", "w"], g: gs.f32["h", "w"], b: gs.f32["h", "w"], dist: gs.f32["h", "w"], cam: gs.f32["c16"], prm: gs.f32["c16"]
) -> (gs.f32["h", "w"], gs.f32["h", "w"], gs.f32["h", "w"]):
    """Exponential fog: density `prm[0]` (1/m) at height `prm[1]` (m), divided by e every `prm[2]` m upward. Along the
    view its optical depth has a closed form. Light: sky `prm[3:6]` (radiance, all around), sun `prm[6:9]`
    (irradiance) from `prm[9:12]`, Henyey-Greenstein phase of asymmetry `prm[12]`; the sky (distance ≥ 1e29) counts at
    `prm[13]` m."""
    py, px = gs.index()
    hh = r.shape[0]
    ww = r.shape[1]
    ax = ((float(px) + 0.5) / float(ww) * 2.0 - 1.0) * float(ww) / float(hh) * cam[12]
    ay = (1.0 - (float(py) + 0.5) / float(hh) * 2.0) * cam[12]
    dx = cam[3] + cam[6] * ax + cam[9] * ay
    dy = cam[4] + cam[7] * ax + cam[10] * ay
    dz = cam[5] + cam[8] * ax + cam[11] * ay
    dn = gs.sqrt(dx * dx + dy * dy + dz * dz)
    dx = dx / dn
    dy = dy / dn
    dz = dz / dn
    t = gs.min(dist[py, px], prm[13])
    hs = prm[2]
    # ∫ d0 · exp(−(z0 + dz·s − zr) / H) ds from 0 to t
    # (Below the base height the density is taken as at the base, not growing on)
    base = prm[0] * gs.exp(-(gs.max(cam[2], prm[1]) - prm[1]) / hs)
    k = dz / hs
    depth = base * t
    if gs.abs(k * t) > 1e-4:
        depth = base * (1.0 - gs.exp(-k * t)) / k
    trans = gs.exp(-gs.max(depth, 0.0))
    cs = dx * prm[9] + dy * prm[10] + dz * prm[11]
    gg = prm[12]
    phase = (1.0 - gg * gg) / (12.566371 * gs.pow(gs.max(1.0 + gg * gg - 2.0 * gg * cs, 1e-4), 1.5))
    lr = prm[3] + prm[6] * phase
    lg = prm[4] + prm[7] * phase
    lb = prm[5] + prm[8] * phase
    return r[py, px] * trans + lr * (1.0 - trans), g[py, px] * trans + lg * (1.0 - trans), b[py, px] * trans + lb * (1.0 - trans)
