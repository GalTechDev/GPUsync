"""Waterfalls (`voxfalls.py`): ribbons of falling water down the steep ground below the lakes, and their spray.

Each piece of a fall is a segment (`segs`: x0 y0 z0 x1 y1 z1 in the camera's frame, width, and how far down the fall it
starts, m). The view ray meets it where it passes within half the width of the segment (a round sheet of water), before
what it met in the scenery: white water in streaks rushing down (noise along the fall moving with the time), lit by the
sun and the sky; at the foot of each fall (`feet`: x y z radius), a cloud of spray."""

import gpusync as gs


@gs.kernel
def waterfalls(
    r: gs.f32["h", "w"],
    g: gs.f32["h", "w"],
    b: gs.f32["h", "w"],
    depth: gs.f32["h", "w"],
    segs: gs.f32["n", "c8"],
    feet: gs.f32["m", "c4"],
    cam: gs.f32["c16"],
    prm: gs.f32["c16"],
) -> (gs.f32["h", "w"], gs.f32["h", "w"], gs.f32["h", "w"]):
    """`prm`: 0-2 direction of the sun, 3-5 its irradiance, 6-8 sky radiance from above, 9 time (s), 10 segments,
    11 feet, 12 haze distance (m)."""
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
    dmax = depth[py, px]
    best_t = dmax
    alpha = 0.0
    shade = 0.0
    for k in range(64):
        if k >= int(prm[10]):
            break
        ux = segs[k, 3] - segs[k, 0]
        uy = segs[k, 4] - segs[k, 1]
        uz = segs[k, 5] - segs[k, 2]
        ul = gs.sqrt(ux * ux + uy * uy + uz * uz) + 1e-6
        ux = ux / ul
        uy = uy / ul
        uz = uz / ul
        # Closest points of the view ray (t) and the segment's line (s)
        wx = cam[0] - segs[k, 0]
        wy = cam[1] - segs[k, 1]
        wz = cam[2] - segs[k, 2]
        bdot = dx * ux + dy * uy + dz * uz
        dd = dx * wx + dy * wy + dz * wz
        ee = ux * wx + uy * wy + uz * wz
        den = 1.0 - bdot * bdot
        if den > 1e-6:
            t = (bdot * ee - dd) / den
            s = (ee - bdot * dd) / den
            s = gs.min(gs.max(s, 0.0), ul)
            t = gs.max(-(wx - ux * s) * dx - (wy - uy * s) * dy - (wz - uz * s) * dz, 0.0)
            qx = cam[0] + dx * t - (segs[k, 0] + ux * s)
            qy = cam[1] + dy * t - (segs[k, 1] + uy * s)
            qz = cam[2] + dz * t - (segs[k, 2] + uz * s)
            dist = gs.sqrt(qx * qx + qy * qy + qz * qz)
            half = segs[k, 6] * 0.5
            if dist < half and t < best_t and t > 0.5:
                # Streaks rushing down: noise across the sheet and along the fall, moving with the time
                across = (qx * uy - qy * ux) / gs.max(half, 1e-3)
                down = segs[k, 7] + s
                ny_ = down / 3.0 - prm[9] * 2.6
                nx_ = across * 5.0 + float(k) * 7.31
                ix = int(gs.floor(nx_))
                iy = int(gs.floor(ny_))
                fx = nx_ - float(ix)
                fy = ny_ - float(iy)
                fx = fx * fx * (3.0 - 2.0 * fx)
                fy = fy * fy * (3.0 - 2.0 * fy)
                h00 = gs.u32(ix) * gs.u32(73856093) ^ gs.u32(iy) * gs.u32(19349663)
                h10 = gs.u32(ix + 1) * gs.u32(73856093) ^ gs.u32(iy) * gs.u32(19349663)
                h01 = gs.u32(ix) * gs.u32(73856093) ^ gs.u32(iy + 1) * gs.u32(19349663)
                h11 = gs.u32(ix + 1) * gs.u32(73856093) ^ gs.u32(iy + 1) * gs.u32(19349663)
                h00 = (h00 ^ (h00 >> gs.u32(13))) * gs.u32(1274126177)
                h10 = (h10 ^ (h10 >> gs.u32(13))) * gs.u32(1274126177)
                h01 = (h01 ^ (h01 >> gs.u32(13))) * gs.u32(1274126177)
                h11 = (h11 ^ (h11 >> gs.u32(13))) * gs.u32(1274126177)
                v00 = float((h00 >> gs.u32(8)) & gs.u32(1023)) / 1023.0
                v10 = float((h10 >> gs.u32(8)) & gs.u32(1023)) / 1023.0
                v01 = float((h01 >> gs.u32(8)) & gs.u32(1023)) / 1023.0
                v11 = float((h11 >> gs.u32(8)) & gs.u32(1023)) / 1023.0
                nv = (v00 * (1.0 - fx) + v10 * fx) * (1.0 - fy) + (v01 * (1.0 - fx) + v11 * fx) * fy
                edge = 1.0 - (dist / half) * (dist / half)
                best_t = t
                # (a dense core, veils of spray at its sides)
                alpha = gs.min(gs.max(0.45 + 0.8 * (nv - 0.5), 0.0), 1.0) * gs.min(edge * 1.6, 1.0) * (0.55 + 0.45 * edge)
                shade = 0.75 + 0.35 * nv
    if alpha > 0.0:
        # White water: the sun on it (it faces every way), the sky; a little darker in the streaks' troughs
        lit = gs.max(prm[2], 0.0) * 0.6 + 0.25
        cr = (prm[3] * lit / 3.14159265 + prm[6] * 2.2) * 0.82 * shade
        cg = (prm[4] * lit / 3.14159265 + prm[7] * 2.2) * 0.88 * shade
        cb = (prm[5] * lit / 3.14159265 + prm[8] * 2.2) * 0.92 * shade
        fade = gs.exp(-best_t / prm[12])
        alpha = alpha * fade
        out_r = out_r * (1.0 - alpha) + cr * alpha
        out_g = out_g * (1.0 - alpha) + cg * alpha
        out_b = out_b * (1.0 - alpha) + cb * alpha
    # Spray at the feet: soft spheres along the ray, before what is behind
    for k in range(32):
        if k >= int(prm[11]):
            break
        wx = feet[k, 0] - cam[0]
        wy = feet[k, 1] - cam[1]
        wz = feet[k, 2] - cam[2]
        tc = wx * dx + wy * dy + wz * dz
        if tc > 0.0 and tc - feet[k, 3] < best_t:
            d2 = wx * wx + wy * wy + wz * wz - tc * tc
            rr = feet[k, 3] * feet[k, 3]
            if d2 < rr:
                sp = (1.0 - d2 / rr) * 0.55 * gs.exp(-tc / prm[12])
                lit = gs.max(prm[2], 0.0) * 0.5 + 0.3
                out_r = out_r * (1.0 - sp) + (prm[3] * lit / 3.14159265 + prm[6] * 2.4) * 0.85 * sp
                out_g = out_g * (1.0 - sp) + (prm[4] * lit / 3.14159265 + prm[7] * 2.4) * 0.9 * sp
                out_b = out_b * (1.0 - sp) + (prm[5] * lit / 3.14159265 + prm[8] * 2.4) * 0.95 * sp
    return out_r, out_g, out_b
