"""Procedural clouds: ray marching of a noise-shaped density, with approximate multiple scattering.

The density follows Schneider (Horizon Zero Dawn, 2015): a cloud mask with a height profile, a low-frequency
Perlin-Worley noise for the mass, eroded by a high-frequency Worley noise at the edges. The light follows Hillaire
(Frostbite, 2016): energy-conserving integration over each step, sun optical depth by a short march toward the sun,
multiple scattering by the octaves of Wrenninge et al. (2013), and an ambient sky term graded with height."""

import gpusync as gs


@gs.kernel
def cloud_procedural(
    bg_r: gs.f32["h", "w"],
    bg_g: gs.f32["h", "w"],
    bg_b: gs.f32["h", "w"],
    scenery: gs.f32["h", "w"],
    base: gs.f32["nb", "nb2", "nb3"],
    detail: gs.f32["nd", "nd2", "nd3"],
    field_grid: gs.f32["gz", "gy", "gx"],
    cam: gs.f32["c16"],
    prm: gs.f32["c48"],
) -> (gs.f32["h", "w"], gs.f32["h", "w"], gs.f32["h", "w"]):
    """RGB radiance of the background `bg` seen through the clouds; `scenery`: distance (m) of what is drawn in the
    background (scenery hides the clouds behind it).

    `prm`: 0-2 direction toward the sun, 3-5 sun irradiance, 6-8 sky radiance from above, 9-11 radiance from the
    ground, 12 cloud base (m), 13 top, 17 coverage, 18 maximum extinction
    (1/m), 19 period of the base noise (m), 20 period of the detail noise, 21 erosion, 22-24 noise offset (m, wind),
    25 forward and 26 backward asymmetry, 27 weight of the forward lobe, 28 frame number, 29 distance of the aerial
    perspective (m), 30 sharpness of the base (fraction of the height), 31 number of steps, 32 attenuation and 33 weight
    of each multiple-scattering octave, 34 number of octaves, 35 weight of the ambient light, 36-41 box around the
    cloud (x, y, z low then high).

    The cloud mask comes from `field_grid` (`cloud_field`, over the box), read with trilinear interpolation: the union
    of the bubbles, each one sitting on a full column down to the flat base."""
    py, px = gs.index()
    hh = bg_r.shape[0]
    ww = bg_r.shape[1]
    ax = ((float(px) + 0.5) / float(ww) * 2.0 - 1.0) * float(ww) / float(hh) * cam[12]
    ay = (1.0 - (float(py) + 0.5) / float(hh) * 2.0) * cam[12]
    rx = cam[3] + cam[6] * ax + cam[9] * ay
    ry = cam[4] + cam[7] * ax + cam[10] * ay
    rz = cam[5] + cam[8] * ax + cam[11] * ay
    norm = gs.sqrt(rx * rx + ry * ry + rz * rz)
    rx = rx / norm
    ry = ry / norm
    rz = rz / norm
    br = bg_r[py, px]
    bgc = bg_g[py, px]
    bb = bg_b[py, px]
    zb = prm[12]
    zt = prm[13]
    gxn = field_grid.shape[2]
    gyn = field_grid.shape[1]
    gzn = field_grid.shape[0]
    # Box around the cloud
    lo = gs.local(gs.f32, 3)
    hi = gs.local(gs.f32, 3)
    for a in range(3):
        lo[a] = prm[36 + a]
        hi[a] = prm[39 + a]
    t0 = 0.0
    t1 = 1e30
    for a in range(3):
        o = cam[a]
        d = rx
        if a == 1:
            d = ry
        elif a == 2:
            d = rz
        if gs.abs(d) < 1e-9:
            if o < lo[a] or o > hi[a]:
                t1 = -1.0
        else:
            ta = (lo[a] - o) / d
            tb = (hi[a] - o) / d
            t0 = gs.max(t0, gs.min(ta, tb))
            t1 = gs.min(t1, gs.max(ta, tb))
    if rz < 0.0:
        t1 = gs.min(t1, -cam[2] / rz)
    t1 = gs.min(t1, scenery[py, px])
    if t1 <= t0:
        return br, bgc, bb
    nb = base.shape[0]
    nd = detail.shape[0]
    sx = prm[0]
    sy = prm[1]
    sz = prm[2]
    cos_t = rx * sx + ry * sy + rz * sz
    sig_max = prm[18]
    coverage = prm[17]
    erosion = prm[21]
    sharp = prm[30]
    # Phase function: two Henyey-Greenstein lobes
    g1 = prm[25]
    g2 = prm[26]
    wf = prm[27]
    # Jitter of the first step (hash of the pixel and of the frame)
    hsh = gs.u32(px) * gs.u32(1973) + gs.u32(py) * gs.u32(9277) + gs.u32(int(prm[28])) * gs.u32(26699)
    hsh = (hsh ^ (hsh >> gs.u32(13))) * gs.u32(1274126177)
    hsh = hsh ^ (hsh >> gs.u32(16))
    jitter = float(hsh & gs.u32(65535)) / 65536.0
    steps = int(prm[31])
    dt = (t1 - t0) / float(steps)
    tr = 1.0
    lr = 0.0
    lg = 0.0
    lb = 0.0
    depth = 0.0
    weight = 0.0
    for it in range(256):
        if it >= steps or tr < 0.003:
            break
        s = t0 + (float(it) + jitter) * dt
        x = cam[0] + rx * s
        y = cam[1] + ry * s
        z = cam[2] + rz * s
        h = (z - zb) / (zt - zb)
        # Cloud mask: precomputed field of the bubbles, trilinear
        fgx = gs.min(gs.max((x - lo[0]) / (hi[0] - lo[0]) * float(gxn - 1), 0.0), float(gxn) - 1.001)
        fgy = gs.min(gs.max((y - lo[1]) / (hi[1] - lo[1]) * float(gyn - 1), 0.0), float(gyn) - 1.001)
        fgz = gs.min(gs.max((z - lo[2]) / (hi[2] - lo[2]) * float(gzn - 1), 0.0), float(gzn) - 1.001)
        gi = int(fgx)
        gj = int(fgy)
        gk = int(fgz)
        wx0 = fgx - float(gi)
        wy0 = fgy - float(gj)
        wz0 = fgz - float(gk)
        f00 = field_grid[gk, gj, gi] * (1.0 - wx0) + field_grid[gk, gj, gi + 1] * wx0
        f01 = field_grid[gk, gj + 1, gi] * (1.0 - wx0) + field_grid[gk, gj + 1, gi + 1] * wx0
        f10 = field_grid[gk + 1, gj, gi] * (1.0 - wx0) + field_grid[gk + 1, gj, gi + 1] * wx0
        f11 = field_grid[gk + 1, gj + 1, gi] * (1.0 - wx0) + field_grid[gk + 1, gj + 1, gi + 1] * wx0
        field = (f00 * (1.0 - wy0) + f01 * wy0) * (1.0 - wz0) + (f10 * (1.0 - wy0) + f11 * wy0) * wz0
        mask = gs.min(gs.max(field * 1.25, 0.0), 1.0) * coverage
        grad = gs.min(gs.max(h / sharp, 0.0), 1.0)
        dens = 0.0
        if mask * grad > 0.0:
            # Base noise (trilinear, periodic)
            u = (x + prm[22]) / prm[19] * float(nb)
            v = (y + prm[23]) / prm[19] * float(nb)
            q = (z + prm[24]) / prm[19] * float(nb)
            i0 = int(gs.floor(u))
            j0 = int(gs.floor(v))
            k0 = int(gs.floor(q))
            fu = u - float(i0)
            fv = v - float(j0)
            fq = q - float(k0)
            i0 = ((i0 % nb) + nb) % nb
            j0 = ((j0 % nb) + nb) % nb
            k0 = ((k0 % nb) + nb) % nb
            i1 = (i0 + 1) % nb
            j1 = (j0 + 1) % nb
            k1 = (k0 + 1) % nb
            c00 = base[k0, j0, i0] * (1.0 - fu) + base[k0, j0, i1] * fu
            c01 = base[k0, j1, i0] * (1.0 - fu) + base[k0, j1, i1] * fu
            c10 = base[k1, j0, i0] * (1.0 - fu) + base[k1, j0, i1] * fu
            c11 = base[k1, j1, i0] * (1.0 - fu) + base[k1, j1, i1] * fu
            noise = (c00 * (1.0 - fv) + c01 * fv) * (1.0 - fq) + (c10 * (1.0 - fv) + c11 * fv) * fq
            shape = (noise * grad - (1.0 - mask)) / gs.max(mask, 1e-3)
            if shape > 0.0:
                # Detail noise: wispy at the bottom, billowy higher up
                u = (x + prm[22]) / prm[20] * float(nd)
                v = (y + prm[23]) / prm[20] * float(nd)
                q = (z + prm[24]) / prm[20] * float(nd)
                i0 = int(gs.floor(u))
                j0 = int(gs.floor(v))
                k0 = int(gs.floor(q))
                fu = u - float(i0)
                fv = v - float(j0)
                fq = q - float(k0)
                i0 = ((i0 % nd) + nd) % nd
                j0 = ((j0 % nd) + nd) % nd
                k0 = ((k0 % nd) + nd) % nd
                i1 = (i0 + 1) % nd
                j1 = (j0 + 1) % nd
                k1 = (k0 + 1) % nd
                c00 = detail[k0, j0, i0] * (1.0 - fu) + detail[k0, j0, i1] * fu
                c01 = detail[k0, j1, i0] * (1.0 - fu) + detail[k0, j1, i1] * fu
                c10 = detail[k1, j0, i0] * (1.0 - fu) + detail[k1, j0, i1] * fu
                c11 = detail[k1, j1, i0] * (1.0 - fu) + detail[k1, j1, i1] * fu
                det = (c00 * (1.0 - fv) + c01 * fv) * (1.0 - fq) + (c10 * (1.0 - fv) + c11 * fv) * fq
                mix = gs.min(gs.max(h * 4.0, 0.0), 1.0)
                det = det * (1.0 - mix) + (1.0 - det) * mix
                dens = gs.min(gs.max((shape - det * erosion) / gs.max(1.0 - det * erosion, 1e-3), 0.0), 1.0)
        if dens > 0.0:
            sigma = dens * sig_max
            # Optical depth toward the sun: six steps of growing length, mass noise only
            tau = 0.0
            seg = 25.0
            lx = x
            ly = y
            lz = z
            for l in range(6):
                lx += sx * seg * 0.5
                ly += sy * seg * 0.5
                lz += sz * seg * 0.5
                lh = (lz - zb) / (zt - zb)
                if lh < 1.0:
                    lfield = 0.0
                    if lx >= lo[0] and lx <= hi[0] and ly >= lo[1] and ly <= hi[1]:
                        lgx = gs.min(gs.max((lx - lo[0]) / (hi[0] - lo[0]) * float(gxn - 1), 0.0), float(gxn) - 1.001)
                        lgy = gs.min(gs.max((ly - lo[1]) / (hi[1] - lo[1]) * float(gyn - 1), 0.0), float(gyn) - 1.001)
                        lgz = gs.min(gs.max((lz - lo[2]) / (hi[2] - lo[2]) * float(gzn - 1), 0.0), float(gzn) - 1.001)
                        li = int(lgx)
                        lj = int(lgy)
                        lk = int(lgz)
                        vx0 = lgx - float(li)
                        vy0 = lgy - float(lj)
                        vz0 = lgz - float(lk)
                        g00 = field_grid[lk, lj, li] * (1.0 - vx0) + field_grid[lk, lj, li + 1] * vx0
                        g01 = field_grid[lk, lj + 1, li] * (1.0 - vx0) + field_grid[lk, lj + 1, li + 1] * vx0
                        g10 = field_grid[lk + 1, lj, li] * (1.0 - vx0) + field_grid[lk + 1, lj, li + 1] * vx0
                        g11 = field_grid[lk + 1, lj + 1, li] * (1.0 - vx0) + field_grid[lk + 1, lj + 1, li + 1] * vx0
                        lfield = (g00 * (1.0 - vy0) + g01 * vy0) * (1.0 - vz0) + (g10 * (1.0 - vy0) + g11 * vy0) * vz0
                    lmask = gs.min(gs.max(lfield * 1.25, 0.0), 1.0) * coverage
                    lgrad = gs.min(gs.max(lh / sharp, 0.0), 1.0)
                    if lmask * lgrad > 0.0:
                        u = (lx + prm[22]) / prm[19] * float(nb)
                        v = (ly + prm[23]) / prm[19] * float(nb)
                        q = (lz + prm[24]) / prm[19] * float(nb)
                        i0 = int(gs.floor(u))
                        j0 = int(gs.floor(v))
                        k0 = int(gs.floor(q))
                        fu = u - float(i0)
                        fv = v - float(j0)
                        fq = q - float(k0)
                        i0 = ((i0 % nb) + nb) % nb
                        j0 = ((j0 % nb) + nb) % nb
                        k0 = ((k0 % nb) + nb) % nb
                        i1 = (i0 + 1) % nb
                        j1 = (j0 + 1) % nb
                        k1 = (k0 + 1) % nb
                        c00 = base[k0, j0, i0] * (1.0 - fu) + base[k0, j0, i1] * fu
                        c01 = base[k0, j1, i0] * (1.0 - fu) + base[k0, j1, i1] * fu
                        c10 = base[k1, j0, i0] * (1.0 - fu) + base[k1, j0, i1] * fu
                        c11 = base[k1, j1, i0] * (1.0 - fu) + base[k1, j1, i1] * fu
                        lnoise = (c00 * (1.0 - fv) + c01 * fv) * (1.0 - fq) + (c10 * (1.0 - fv) + c11 * fv) * fq
                        lshape = gs.min(gs.max((lnoise * lgrad - (1.0 - lmask)) / gs.max(lmask, 1e-3), 0.0), 1.0)
                        tau += lshape * sig_max * seg
                lx += sx * seg * 0.5
                ly += sy * seg * 0.5
                lz += sz * seg * 0.5
                seg *= 2.0
            # Multiple scattering: octaves of Wrenninge (a = b = c = 0.5)
            ms = 0.0
            att = 1.0
            con = 1.0
            ecc = 1.0
            for octave in range(8):
                if octave >= int(prm[34]):
                    break
                ga = g1 * ecc
                gb = g2 * ecc
                pa = (1.0 - ga * ga) / (12.566371 * gs.pow(gs.max(1.0 + ga * ga - 2.0 * ga * cos_t, 1e-4), 1.5))
                pb = (1.0 - gb * gb) / (12.566371 * gs.pow(gs.max(1.0 + gb * gb - 2.0 * gb * cos_t, 1e-4), 1.5))
                ms += con * (wf * pa + (1.0 - wf) * pb) * gs.exp(-tau * att)
                att *= prm[32]
                con *= prm[33]
                ecc *= 0.5
            hgt = gs.min(gs.max(h, 0.0), 1.0)
            amb_r = prm[9] + (prm[6] - prm[9]) * hgt
            amb_g = prm[10] + (prm[7] - prm[10]) * hgt
            amb_b = prm[11] + (prm[8] - prm[11]) * hgt
            sr = prm[3] * ms + amb_r * prm[35]
            sg = prm[4] * ms + amb_g * prm[35]
            sb = prm[5] * ms + amb_b * prm[35]
            ext = gs.exp(-sigma * dt)
            # Energy-conserving integration over the step (Hillaire 2016): scattering albedo 1
            part = tr * (1.0 - ext)
            lr += part * sr
            lg += part * sg
            lb += part * sb
            depth += part * s
            weight += part
            tr *= ext
    if weight <= 0.0:
        return br, bgc, bb
    # Aerial perspective: the cloud fades into the background with distance
    fade = gs.exp(-(depth / weight) / prm[29])
    alpha = 1.0 - tr
    out_r = br * tr + (lr * fade + br * alpha * (1.0 - fade))
    out_g = bgc * tr + (lg * fade + bgc * alpha * (1.0 - fade))
    out_b = bb * tr + (lb * fade + bb * alpha * (1.0 - fade))
    return out_r, out_g, out_b


@gs.kernel
def cloud_field(tpl: gs.f32["gz", "gy", "gx"], bub: gs.f32["nbub", "c4"], box: gs.f32["c8"]) -> gs.f32["gz", "gy", "gx"]:
    """Field of the bubbles at the nodes of a grid over the box `box` (x, y, z low then high): max over the bubbles of
    `1 - d²/r²`, `d` measured to the bubble or to the column under it (down to the base). Computed once per cloud."""
    k, j, i = gs.index()
    x = box[0] + (box[3] - box[0]) * float(i) / float(tpl.shape[2] - 1)
    y = box[1] + (box[4] - box[1]) * float(j) / float(tpl.shape[1] - 1)
    z = box[2] + (box[5] - box[2]) * float(k) / float(tpl.shape[0] - 1)
    field = -1.0
    for b in range(bub.shape[0]):
        ex0 = x - bub[b, 0]
        ey0 = y - bub[b, 1]
        ez0 = gs.max(z - bub[b, 2], 0.0)
        rb = bub[b, 3]
        field = gs.max(field, 1.0 - (ex0 * ex0 + ey0 * ey0 + ez0 * ez0) / (rb * rb))
    return field


@gs.kernel
def cloud_shadow(tpl: gs.f32["my", "mx"], base: gs.f32["nb", "nb2", "nb3"], grids: gs.f32["ng"], table: gs.f32["nc", "c24"]) -> gs.f32["my", "mx"]:
    """Optical depth of the clouds toward the sun over a map: each cell is a point of a plane, the line through it
    along the sun crosses each cloud (the same mask and mass noise as `cloud_procedural`, without the fine erosion)
    in 24 steps. What lies under the plane reads the cell where its sun ray crosses it.

    `table` row 0: 0-2 direction toward the sun, 3-4 corner of the map (m), 5 its cell (m), 6 height of its plane (m);
    then one row per cloud: 0 first node of its mask in `grids` (`cloud_field`, flattened), 1-3 its nodes along x, y,
    z, 4 cloud base, 5 top, 6 coverage, 7 maximum extinction (1/m), 8 sharpness of the base, 9 period of the base
    noise (m), 10-12 noise offset (m), 13-18 box around the cloud (x, y, z low then high)."""
    j, i = gs.index()
    acc = 0.0
    sx = table[0, 0]
    sy = table[0, 1]
    sz = gs.max(table[0, 2], 0.02)
    ox = table[0, 3] + (float(i) + 0.5) * table[0, 5]
    oy = table[0, 4] + (float(j) + 0.5) * table[0, 5]
    oz = table[0, 6]
    nb = base.shape[0]
    for c in range(1, table.shape[0]):
        lx = table[c, 13]
        ly = table[c, 14]
        lz = table[c, 15]
        hx = table[c, 16]
        hy = table[c, 17]
        hz = table[c, 18]
        # The line meets the box: along z first (the sun is up), then x and y
        t0 = (lz - oz) / sz
        t1 = (hz - oz) / sz
        if gs.abs(sx) > 1e-9:
            ta = (lx - ox) / sx
            tb = (hx - ox) / sx
            t0 = gs.max(t0, gs.min(ta, tb))
            t1 = gs.min(t1, gs.max(ta, tb))
        elif ox < lx or ox > hx:
            t1 = -1e30
        if gs.abs(sy) > 1e-9:
            ta = (ly - oy) / sy
            tb = (hy - oy) / sy
            t0 = gs.max(t0, gs.min(ta, tb))
            t1 = gs.min(t1, gs.max(ta, tb))
        elif oy < ly or oy > hy:
            t1 = -1e30
        if t1 > t0:
            off = int(table[c, 0])
            gxn = int(table[c, 1])
            gyn = int(table[c, 2])
            gzn = int(table[c, 3])
            zb = table[c, 4]
            zt = table[c, 5]
            dt = (t1 - t0) / 24.0
            for it in range(24):
                s = t0 + (float(it) + 0.5) * dt
                x = ox + sx * s
                y = oy + sy * s
                z = oz + sz * s
                h = (z - zb) / (zt - zb)
                fgx = gs.min(gs.max((x - lx) / (hx - lx) * float(gxn - 1), 0.0), float(gxn) - 1.001)
                fgy = gs.min(gs.max((y - ly) / (hy - ly) * float(gyn - 1), 0.0), float(gyn) - 1.001)
                fgz = gs.min(gs.max((z - lz) / (hz - lz) * float(gzn - 1), 0.0), float(gzn) - 1.001)
                gi = int(fgx)
                gj = int(fgy)
                gk = int(fgz)
                wx0 = fgx - float(gi)
                wy0 = fgy - float(gj)
                wz0 = fgz - float(gk)
                n0 = off + (gk * gyn + gj) * gxn + gi
                n1 = n0 + gyn * gxn
                f00 = grids[n0] * (1.0 - wx0) + grids[n0 + 1] * wx0
                f01 = grids[n0 + gxn] * (1.0 - wx0) + grids[n0 + gxn + 1] * wx0
                f10 = grids[n1] * (1.0 - wx0) + grids[n1 + 1] * wx0
                f11 = grids[n1 + gxn] * (1.0 - wx0) + grids[n1 + gxn + 1] * wx0
                field = (f00 * (1.0 - wy0) + f01 * wy0) * (1.0 - wz0) + (f10 * (1.0 - wy0) + f11 * wy0) * wz0
                mask = gs.min(gs.max(field * 1.25, 0.0), 1.0) * table[c, 6]
                grad = gs.min(gs.max(h / table[c, 8], 0.0), 1.0)
                if mask * grad > 0.0 and h < 1.0:
                    u = (x + table[c, 10]) / table[c, 9] * float(nb)
                    v = (y + table[c, 11]) / table[c, 9] * float(nb)
                    q = (z + table[c, 12]) / table[c, 9] * float(nb)
                    i0 = int(gs.floor(u))
                    j0 = int(gs.floor(v))
                    k0 = int(gs.floor(q))
                    fu = u - float(i0)
                    fv = v - float(j0)
                    fq = q - float(k0)
                    i0 = ((i0 % nb) + nb) % nb
                    j0 = ((j0 % nb) + nb) % nb
                    k0 = ((k0 % nb) + nb) % nb
                    i1 = (i0 + 1) % nb
                    j1 = (j0 + 1) % nb
                    k1 = (k0 + 1) % nb
                    c00 = base[k0, j0, i0] * (1.0 - fu) + base[k0, j0, i1] * fu
                    c01 = base[k0, j1, i0] * (1.0 - fu) + base[k0, j1, i1] * fu
                    c10 = base[k1, j0, i0] * (1.0 - fu) + base[k1, j0, i1] * fu
                    c11 = base[k1, j1, i0] * (1.0 - fu) + base[k1, j1, i1] * fu
                    noise = (c00 * (1.0 - fv) + c01 * fv) * (1.0 - fq) + (c10 * (1.0 - fv) + c11 * fv) * fq
                    shape = (noise * grad - (1.0 - mask)) / gs.max(mask, 1e-3)
                    acc += gs.min(gs.max(shape, 0.0), 1.0) * table[c, 7] * dt
    return acc


@gs.kernel(grid="tau")
def cloud_shadow_put(tau: gs.f32["my", "mx"], row0: gs.i32, col0: gs.i32, far: gs.Out[gs.f32["fy", "fx", "fc"]]):
    """Copies the clouds' shadow map into the far relief's array (channel 0) from row `row0`, column `col0`
    (`kernels/kvoxel.py` reads it there)."""
    j, i = gs.index()
    gs.write(far, (row0 + j, col0 + i, 0), tau[j, i])


@gs.kernel(grid="grid")
def cloud_grid_put(grid: gs.f32["gz", "gy", "gx"], off: gs.i32, flat: gs.Out[gs.f32["ng"]]):
    """Copies a cloud's mask (`cloud_field`) into `flat` from node `off` (the masks of `cloud_shadow`, one after
    another)."""
    k, j, i = gs.index()
    gs.write(flat, off + (k * grid.shape[1] + j) * grid.shape[2] + i, grid[k, j, i])
