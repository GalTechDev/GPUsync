"""The middle and high cloud layers: altocumulus (puffs in banks, about 3.5 km up) and cirrus (streaks drawn out by the
wind, about 8.5 km up), as thin sheets crossed by the view ray (the low cumulus are drawn apart, in volume).

Each sheet: where the ray crosses its height, a coverage from fBm of value noise in the coordinates of the land
(moving with the wind), an optical depth, light from the sun (forward scattering, thin edges brighter) and from the
sky, and a fade toward the horizon (long paths through the haze)."""

import gpusync as gs


@gs.kernel
def sky_layers(
    r: gs.f32["h", "w"],
    g: gs.f32["h", "w"],
    b: gs.f32["h", "w"],
    depth: gs.f32["h", "w"],
    cam: gs.f32["c16"],
    prm: gs.f32["c32"],
) -> (gs.f32["h", "w"], gs.f32["h", "w"], gs.f32["h", "w"]):
    """`prm`: 0-2 direction of the sun, 3-5 its irradiance, 6-8 sky radiance from above, 9 (unused), 10-11 the
    direction the sheets stretch along (the wind's, eased), 12 cover of the altocumulus (0 to 1), 13 of the cirrus, 14 seed, 15-16 where the camera's frame sits in the
    land (m), 17 height of the altocumulus (m), 18 of the cirrus (m), 19-20 how far the sheets have drifted (m)."""
    py, px = gs.index()
    hh = r.shape[0]
    ww = r.shape[1]
    out_r = r[py, px]
    out_g = g[py, px]
    out_b = b[py, px]
    ax = ((float(px) + 0.5) / float(ww) * 2.0 - 1.0) * float(ww) / float(hh) * cam[12]
    ay = (1.0 - (float(py) + 0.5) / float(hh) * 2.0) * cam[12]
    dx = cam[3] + cam[6] * ax + cam[9] * ay
    dy = cam[4] + cam[7] * ax + cam[10] * ay
    dz = cam[5] + cam[8] * ax + cam[11] * ay
    dn = gs.sqrt(dx * dx + dy * dy + dz * dz)
    dx = dx / dn
    dy = dy / dn
    dz = dz / dn
    if dz > 0.004:
        wsp = gs.sqrt(prm[10] * prm[10] + prm[11] * prm[11]) + 1e-3
        wux = prm[10] / wsp
        wuy = prm[11] / wsp
        cs = dx * prm[0] + dy * prm[1] + dz * prm[2]
        corner = gs.local(gs.f32, 4)
        # High layer first (farther), then the middle one over it
        for layer in range(2):
            hgt = prm[18] if layer == 0 else prm[17]
            cover = prm[13] if layer == 0 else prm[12]
            t = (hgt - cam[2]) / dz
            if cover > 0.01 and t > 0.0 and t < depth[py, px]:
                # Where in the land (moving with the wind), in the frame of the wind
                qx = cam[0] + dx * t + prm[15] - prm[19]
                qy = cam[1] + dy * t + prm[16] - prm[20]
                along = qx * wux + qy * wuy
                across = -qx * wuy + qy * wux
                acc = 0.0
                amp = 1.0
                norm = 0.0
                for o in range(5):
                    fq = gs.pow(2.03, float(o))
                    u = along / (4200.0 if layer == 0 else 1600.0) * fq
                    v = across / (700.0 if layer == 0 else 1300.0) * fq
                    if layer == 1 and o >= 2:
                        # Puffs: the fine octaves isotropic, irregular (rotated a little at each octave)
                        u = (along * 0.94 + across * 0.34) / 700.0 * fq * 0.5 + float(o) * 0.37
                        v = (across * 0.94 - along * 0.34) / 700.0 * fq * 0.5 - float(o) * 0.61
                    iu = int(gs.floor(u))
                    iv = int(gs.floor(v))
                    fu = u - float(iu)
                    fv = v - float(iv)
                    fu = fu * fu * (3.0 - 2.0 * fu)
                    fv = fv * fv * (3.0 - 2.0 * fv)
                    for c in range(4):
                        hq = gs.u32(iu + c % 2) * gs.u32(374761393) + gs.u32(iv + c // 2) * gs.u32(668265263) + gs.u32(int(prm[14]) * 31 + layer * 977 + o * 7919)
                        hq = (hq ^ (hq >> gs.u32(13))) * gs.u32(1274126177)
                        hq = hq ^ (hq >> gs.u32(16))
                        corner[c] = float(hq & gs.u32(65535)) / 65535.0
                    nval = (corner[0] * (1.0 - fu) + corner[1] * fu) * (1.0 - fv) + (corner[2] * (1.0 - fu) + corner[3] * fu) * fv
                    acc += amp * nval
                    norm += amp
                    amp *= 0.5 if layer == 0 else 0.55
                n = acc / norm
                # Coverage: the noise above a threshold set by the cover, soft edges
                thr = 0.8 - cover * 0.42
                dens = gs.min(gs.max((n - thr) / (0.12 if layer == 1 else 0.2), 0.0), 1.0)
                dens = dens * dens * (3.0 - 2.0 * dens)
                tau = dens * (0.22 if layer == 0 else 1.6)
                trans = gs.exp(-tau / gs.max(dz, 0.08) * 0.35)
                # Thin sheets glow toward the sun (forward scattering); thick parts grey underneath
                fwd = 0.25 + 1.6 * gs.exp((cs - 1.0) * 12.0) + 0.5 * gs.exp((cs - 1.0) * 2.0)
                body = (1.0 - trans) * (1.0 if layer == 0 else (0.75 - 0.35 * dens))
                sun_up = gs.max(prm[2], 0.0) * 0.8 + 0.2
                sr = body * (prm[3] * fwd * sun_up / 3.14159265 * 0.9 + prm[6] * 1.6)
                sg = body * (prm[4] * fwd * sun_up / 3.14159265 * 0.9 + prm[7] * 1.6)
                sb = body * (prm[5] * fwd * sun_up / 3.14159265 * 0.9 + prm[8] * 1.6)
                # Far toward the horizon: the sheet fades into the haze
                fade = gs.min(gs.max((dz - 0.004) / 0.09, 0.0), 1.0)
                trans = 1.0 - (1.0 - trans) * fade
                out_r = out_r * trans + sr * fade
                out_g = out_g * trans + sg * fade
                out_b = out_b * trans + sb * fade
    return out_r, out_g, out_b
