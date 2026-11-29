"""Seas of cloud lying in the valleys (`voxvalley.py`): a flat-topped layer filling the valleys between the ranges.

A map of the land (`vmap`, cells of `prm[18]` m from the corner `prm[16:18]`, in the camera's frame) gives, per cell, the
altitude of the layer's top and how much cloud it holds (0: none, a valley: up to 1). The view ray is marched where it
lies below the highest top, up to what it meets; at each step the density is the cell's share, full a little under
the top and fading over its last `prm[22]` m, broken by drifting noise. Light: the sun through the cloud above the
point (to the top, slanted by the sun's height), forward scattering, and the sky from above."""

import gpusync as gs


@gs.kernel
def valley_clouds(
    r: gs.f32["h", "w"],
    g: gs.f32["h", "w"],
    b: gs.f32["h", "w"],
    depth: gs.f32["h", "w"],
    vmap: gs.f32["my", "mx", "c2"],
    cam: gs.f32["c16"],
    prm: gs.f32["c32"],
) -> (gs.f32["h", "w"], gs.f32["h", "w"], gs.f32["h", "w"]):
    """`prm`: 0-2 direction of the sun, 3-5 its irradiance, 6-8 sky radiance from above, 9 density (1/m), 10 highest top
    (m), 11 frame (jitter), 12-13 drift of the noise (m), 14 steps, 15 farthest (m), 16-17 corner of the map, 18 its
    cell (m), 19 scale of the noise (m), 20 lowest ground under the map (m), 21 time (s), 22 fade under the top (m), 23
    the frame's floor in the land (the map's tops are altitudes in the land), 24 thickness of the layer (m)."""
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
    tend = gs.min(depth[py, px], prm[15])
    # Where the ray lies between the lowest ground and the highest top
    t0 = 0.0
    t1 = tend
    if gs.abs(dz) > 1e-5:
        ta = (prm[10] - cam[2]) / dz
        tb = (prm[20] - cam[2]) / dz
        t0 = gs.max(gs.min(ta, tb), 0.0)
        t1 = gs.min(gs.max(ta, tb), tend)
    elif cam[2] > prm[10] or cam[2] < prm[20]:
        t1 = -1.0
    if t1 > t0 + 1.0:
        hj = gs.u32(px) * gs.u32(2654435761) ^ gs.u32(py) * gs.u32(2246822519) ^ gs.u32(int(prm[11])) * gs.u32(3266489917)
        hj = (hj ^ (hj >> gs.u32(15))) * gs.u32(2246822519)
        jit = 0.5 + (float(hj & gs.u32(65535)) / 65536.0 - 0.5) * 0.25  # (a little dither only: no grain)
        nst = int(prm[14])
        # Steps closer near (their length grows with the distance): the cloud near is sharp, the far one cheap
        span = t1 - t0
        trans = 1.0
        sr = 0.0
        sg = 0.0
        sb = 0.0
        cs = dx * prm[0] + dy * prm[1] + dz * prm[2]
        phase = 0.35 + 1.4 * gs.exp((cs - 1.0) * 8.0) + 0.25 * gs.exp((cs - 1.0) * 1.5)
        sun_up = gs.max(prm[2], 0.05)
        noise = gs.local(gs.f32, 4)
        for k in range(48):
            if k >= nst or trans < 0.02:
                break
            fa = (float(k) + jit) / float(nst)
            fb = (float(k) + 1.0 + jit) / float(nst)
            ta_ = t0 + span * fa * fa
            tb_ = t0 + span * fb * fb
            ts = 0.5 * (ta_ + tb_)
            dt_ = tb_ - ta_
            qx = cam[0] + dx * ts
            qy = cam[1] + dy * ts
            qz = cam[2] + dz * ts
            mu = (qx - prm[16]) / prm[18] - 0.5
            mv = (qy - prm[17]) / prm[18] - 0.5
            if mu >= 0.0 and mv >= 0.0 and mu < float(vmap.shape[1] - 1) and mv < float(vmap.shape[0] - 1):
                iu = int(mu)
                iv = int(mv)
                fu = mu - float(iu)
                fv = mv - float(iv)
                top = (vmap[iv, iu, 0] * (1.0 - fu) + vmap[iv, iu + 1, 0] * fu) * (1.0 - fv) + (vmap[iv + 1, iu, 0] * (1.0 - fu) + vmap[iv + 1, iu + 1, 0] * fu) * fv - prm[23]
                share = (vmap[iv, iu, 1] * (1.0 - fu) + vmap[iv, iu + 1, 1] * fu) * (1.0 - fv) + (vmap[iv + 1, iu, 1] * (1.0 - fu) + vmap[iv + 1, iu + 1, 1] * fu) * fv
                below = top - qz
                if share > 0.01 and below > -40.0:
                    # Drifting noise, two octaves: billows on the top, holes here and there
                    nx_ = (qx + prm[12]) / prm[19]
                    ny_ = (qy + prm[13]) / prm[19]
                    nz_ = qz / (prm[19] * 0.5)
                    nacc = 0.0
                    namp = 0.65
                    for o in range(2):
                        ix = int(gs.floor(nx_))
                        iy = int(gs.floor(ny_))
                        iz = int(gs.floor(nz_))
                        gx = nx_ - float(ix)
                        gy = ny_ - float(iy)
                        gz = nz_ - float(iz)
                        gx = gx * gx * (3.0 - 2.0 * gx)
                        gy = gy * gy * (3.0 - 2.0 * gy)
                        gz = gz * gz * (3.0 - 2.0 * gz)
                        for c in range(4):
                            hq = gs.u32(ix + c % 2) * gs.u32(73856093) ^ gs.u32(iy + c // 2) * gs.u32(19349663) ^ gs.u32(iz) * gs.u32(83492791) ^ gs.u32(o * 911 + 17)
                            hq = (hq ^ (hq >> gs.u32(13))) * gs.u32(1274126177)
                            hr = gs.u32(ix + c % 2) * gs.u32(73856093) ^ gs.u32(iy + c // 2) * gs.u32(19349663) ^ gs.u32(iz + 1) * gs.u32(83492791) ^ gs.u32(o * 911 + 17)
                            hr = (hr ^ (hr >> gs.u32(13))) * gs.u32(1274126177)
                            noise[c] = float((hq >> gs.u32(8)) & gs.u32(1023)) / 1023.0 * (1.0 - gz) + float((hr >> gs.u32(8)) & gs.u32(1023)) / 1023.0 * gz
                        nv = (noise[0] * (1.0 - gx) + noise[1] * gx) * (1.0 - gy) + (noise[2] * (1.0 - gx) + noise[3] * gx) * gy
                        nacc += namp * nv
                        namp *= 0.5
                        nx_ = nx_ * 2.6 + 3.1
                        ny_ = ny_ * 2.6 - 1.7
                        nz_ = nz_ * 2.6 + 0.9
                    nval = nacc / 0.975
                    # The top bulges where the noise is high
                    topn = top + (nval - 0.5) * prm[22] * 1.6
                    prof = gs.min(gs.max((topn - qz) / prm[22], 0.0), 1.0)
                    # (and its base, `prm[24]` m under the top: under it, clear air beneath a ceiling of cloud)
                    prof = prof * gs.min(gs.max((qz - (topn - prm[24])) / prm[22], 0.0), 1.0)
                    dens = prm[9] * share * prof * gs.min(gs.max((nval - 0.12) * 1.8, 0.0), 1.0)
                    if dens > 0.0:
                        st = gs.exp(-dens * dt_)
                        # Sun through the cloud above this point (to the top, slanted)
                        tsun = gs.exp(-prm[9] * share * gs.max(topn - qz, 0.0) / sun_up * 0.5)
                        lr = prm[3] * tsun * phase / 3.14159265 + prm[6] * (0.55 + 0.45 * prof) * 1.4
                        lg = prm[4] * tsun * phase / 3.14159265 + prm[7] * (0.55 + 0.45 * prof) * 1.4
                        lb = prm[5] * tsun * phase / 3.14159265 + prm[8] * (0.55 + 0.45 * prof) * 1.4
                        sr += trans * (1.0 - st) * lr
                        sg += trans * (1.0 - st) * lg
                        sb += trans * (1.0 - st) * lb
                        trans = trans * st
        out_r = out_r * trans + sr
        out_g = out_g * trans + sg
        out_b = out_b * trans + sb
    return out_r, out_g, out_b
