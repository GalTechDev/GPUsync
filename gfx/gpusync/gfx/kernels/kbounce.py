"""Bounced light of a voxel world in its own kernel: one thread per block of 2 × 2 pixels, the pixel of the block whose
turn it is this frame (the denoiser of `voxgi.py` fills the others).

Traced inside `vox_render`, the bounce ray of one pixel in four made the three others of its SIMD group wait for it
(they run in lockstep): the cost of a ray in every pixel for a quarter of the light. Here every thread traces one.

From the surface the view ray met (its distance and its face, outputs of `vox_render`): a ray around the normal of
the face (cosine-weighted), its hit, the shadow ray from that hit toward the sun, and the light it sends back (sun,
sky, glow) or the sky itself; written into the pixel's bounced light (`out=` the outputs of `vox_render`)."""

import gpusync as gs


@gs.kernel(grid="tpl")
def vox_bounce(
    tpl: gs.f32["qh", "qw"],
    index: gs.i32["nb"],
    mat: gs.u32["words"],
    palette: gs.f32["c256", "c8"],
    sky: gs.f32["sr", "sc", "c3"],
    prm: gs.f32["c128"],
    ls: gs.f32["lz", "ly", "lx"],
    dist: gs.f32["h", "w"],
    face: gs.i32["h", "w"],
    gr: gs.Out[gs.f32["h", "w"]],
    gg: gs.Out[gs.f32["h", "w"]],
    gb: gs.Out[gs.f32["h", "w"]],
):
    """`prm`: those of `vox_render` (the camera at 64-79, the pixel offset at 42-43, the frame at 49, the longest
    bounce at 51, the brightest sample at 53, the light volume at 34-38, the ceiling at 81)."""
    qy, qx = gs.index()
    hh = dist.shape[0]
    ww = dist.shape[1]
    k = int(prm[49]) % 4
    px = qx * 2 + (k & 1)
    py = qy * 2 + (k >> 1)
    if px < ww and py < hh:
        f = face[py, px]
        dd = dist[py, px]
        if f >= 0 and dd < 1e29:
            bxn = int(prm[0])
            byn = int(prm[1])
            bzn = int(prm[2])
            vs = prm[3]
            # The view ray of the pixel (as `vox_render`) and the surface it met
            ax = ((float(px) + prm[42]) / float(ww) * 2.0 - 1.0) * float(ww) / float(hh) * prm[76]
            ay = (1.0 - (float(py) + prm[43]) / float(hh) * 2.0) * prm[76]
            vdx = prm[67] + prm[70] * ax + prm[73] * ay
            vdy = prm[68] + prm[71] * ax + prm[74] * ay
            vdz = prm[69] + prm[72] * ax + prm[75] * ay
            vn = gs.sqrt(vdx * vdx + vdy * vdy + vdz * vdz)
            nax = f // 2
            nsg = 1.0 if f % 2 == 1 else -1.0
            ht = dd / vs
            ox = prm[64] / vs + vdx / vn * ht + (nsg * 0.01 if nax == 0 else 0.0)
            oy = prm[65] / vs + vdy / vn * ht + (nsg * 0.01 if nax == 1 else 0.0)
            oz = prm[66] / vs + vdz / vn * ht + (nsg * 0.01 if nax == 2 else 0.0)
            # Random numbers of this pixel and frame
            hr = gs.u32(px) * gs.u32(1973) + gs.u32(py) * gs.u32(9277) + gs.u32(int(prm[49])) * gs.u32(26699) + gs.u32(77)
            hr = (hr ^ (hr >> gs.u32(16))) * gs.u32(2246822519)
            hr = (hr ^ (hr >> gs.u32(13))) * gs.u32(3266489917)
            hr = hr ^ (hr >> gs.u32(16))
            rn1 = float(hr & gs.u32(65535)) / 65536.0
            rn2 = float(hr >> gs.u32(16)) / 65536.0
            # Cosine-weighted around the normal
            cr_ = gs.sqrt(rn1)
            ca_ = 6.2831853 * rn2
            ta_ = cr_ * gs.cos(ca_)
            tb_ = cr_ * gs.sin(ca_)
            tn_ = gs.sqrt(gs.max(1.0 - rn1, 0.0)) * nsg
            dx = tn_ if nax == 0 else ta_
            dy = tn_ if nax == 1 else (tb_ if nax == 2 else ta_)
            dz = tn_ if nax == 2 else tb_
            b_dx = dx
            b_dy = dy
            b_dz = dz
            lim = gs.local(gs.f32, 3)
            lim[0] = float(bxn * 8)
            lim[1] = float(byn * 8)
            lim[2] = float(bzn * 8)
            b_found = 0
            b_m = 0
            b_nax = 2
            b_nsg = 1.0
            b_lit = 1.0
            b_x = 0.0
            b_y = 0.0
            b_z = 0.0
            steps = int(prm[51])
            spent = 0
            for walk in range(2):
                found = 0
                # The shadow ray of the bounce: half the reach (a soft, local occlusion of the sun)
                if walk == 1:
                    steps = int(prm[51]) // 2
                hit_m = 0
                t0 = 0.0
                t1 = 1e30
                eax = 2
                for a in range(3):
                    o = ox
                    d = dx
                    if a == 1:
                        o = oy
                        d = dy
                    elif a == 2:
                        o = oz
                        d = dz
                    if gs.abs(d) < 1e-9:
                        if o < 0.0 or o > lim[a]:
                            t1 = -1.0
                    else:
                        ta = (0.0 - o) / d
                        tb = (lim[a] - o) / d
                        if gs.min(ta, tb) > t0:
                            t0 = gs.min(ta, tb)
                            eax = a
                        t1 = gs.min(t1, gs.max(ta, tb))
                t = t0
                last = eax
                carry = 0
                ccx = 0
                ccy = 0
                ccz = 0
                if t1 > t0:
                    for it in range(768):
                        if t >= t1 or found != 0:
                            break
                        if it >= steps:
                            spent = 1 if walk == 0 else spent
                            break
                        if dz > 0.0 and oz + dz * t > prm[81]:
                            break
                        cx = ccx
                        cy = ccy
                        cz = ccz
                        if carry == 0:
                            cx = int(gs.floor(ox + dx * (t + 1e-3)))
                            cy = int(gs.floor(oy + dy * (t + 1e-3)))
                            cz = int(gs.floor(oz + dz * (t + 1e-3)))
                        carry = 0
                        if cx < 0 or cy < 0 or cz < 0 or cx >= bxn * 8 or cy >= byn * 8 or cz >= bzn * 8:
                            break
                        v = index[((cz >> 3) * byn + (cy >> 3)) * bxn + (cx >> 3)]
                        if v <= -2:
                            found = 1
                            hit_m = -2 - v
                        elif v == -1:
                            # (a whole block of 8 × 8 × 8 bricks of air in one jump: the coarse level after the bricks in `index`)
                            esz = 8
                            if index[bxn * byn * bzn + ((cz >> 6) * ((byn + 7) >> 3) + (cy >> 6)) * ((bxn + 7) >> 3) + (cx >> 6)] == 0:
                                esz = 64
                            ebx = (cx // esz) * esz
                            eby = (cy // esz) * esz
                            ebz = (cz // esz) * esz
                            texit = 1e30
                            for a in range(3):
                                d = dx
                                o = ox
                                c = ebx
                                if a == 1:
                                    d = dy
                                    o = oy
                                    c = eby
                                elif a == 2:
                                    d = dz
                                    o = oz
                                    c = ebz
                                if gs.abs(d) > 1e-9:
                                    edge = float(c + esz) if d > 0.0 else float(c)
                                    te = (edge - o) / d
                                    if te < texit:
                                        texit = te
                                        last = a
                            t = gs.max(texit, t)
                            ccx = gs.min(gs.max(int(gs.floor(ox + dx * t)), ebx), ebx + esz - 1)
                            ccy = gs.min(gs.max(int(gs.floor(oy + dy * t)), eby), eby + esz - 1)
                            ccz = gs.min(gs.max(int(gs.floor(oz + dz * t)), ebz), ebz + esz - 1)
                            if last == 0:
                                ccx = ebx + esz if dx > 0.0 else ebx - 1
                            elif last == 1:
                                ccy = eby + esz if dy > 0.0 else eby - 1
                            else:
                                ccz = ebz + esz if dz > 0.0 else ebz - 1
                            carry = 1
                        else:
                            sx = 1 if dx > 0.0 else -1
                            sy = 1 if dy > 0.0 else -1
                            sz = 1 if dz > 0.0 else -1
                            tdx = 1.0 / gs.max(gs.abs(dx), 1e-9)
                            tdy = 1.0 / gs.max(gs.abs(dy), 1e-9)
                            tdz = 1.0 / gs.max(gs.abs(dz), 1e-9)
                            tmx = (float(cx + (1 if sx > 0 else 0)) - ox) / dx if gs.abs(dx) > 1e-9 else 1e30
                            tmy = (float(cy + (1 if sy > 0 else 0)) - oy) / dy if gs.abs(dy) > 1e-9 else 1e30
                            tmz = (float(cz + (1 if sz > 0 else 0)) - oz) / dz if gs.abs(dz) > 1e-9 else 1e30
                            bxb = cx >> 3
                            byb = cy >> 3
                            bzb = cz >> 3
                            for kk in range(25):
                                word = mat[v * 128 + ((cz & 7) >> 2) * 64 + (cy & 7) * 8 + (cx & 7)]
                                m = int((word >> gs.u32((cz & 3) * 8)) & gs.u32(255))
                                # Plants and glass let the light through (thin, or clear)
                                if (m >= 30 and m <= 36) or m == 46:
                                    m = 0
                                if m != 0 and palette[m, 4] > 0.5:
                                    m = 0
                                if m != 0:
                                    found = 1
                                    hit_m = m
                                    break
                                if tmx < tmy and tmx < tmz:
                                    t = tmx
                                    tmx += tdx
                                    cx += sx
                                    last = 0
                                elif tmy < tmz:
                                    t = tmy
                                    tmy += tdy
                                    cy += sy
                                    last = 1
                                else:
                                    t = tmz
                                    tmz += tdz
                                    cz += sz
                                    last = 2
                                if (cx >> 3) != bxb or (cy >> 3) != byb or (cz >> 3) != bzb:
                                    ccx = cx
                                    ccy = cy
                                    ccz = cz
                                    carry = 1
                                    break
                if walk == 0:
                    if found == 0:
                        break
                    b_found = 1
                    b_m = hit_m
                    b_nax = last
                    d = dx
                    if b_nax == 1:
                        d = dy
                    elif b_nax == 2:
                        d = dz
                    b_nsg = -1.0 if d > 0.0 else 1.0
                    ox = ox + dx * t + (b_nsg * 0.01 if b_nax == 0 else 0.0)
                    oy = oy + dy * t + (b_nsg * 0.01 if b_nax == 1 else 0.0)
                    oz = oz + dz * t + (b_nsg * 0.01 if b_nax == 2 else 0.0)
                    b_x = ox
                    b_y = oy
                    b_z = oz
                    dx = prm[4]
                    dy = prm[5]
                    dz = prm[6]
                elif found != 0:
                    b_lit = 0.0
            gi_r = 0.0
            gi_g = 0.0
            gi_b = 0.0
            if b_found != 0:
                bnz = b_nsg if b_nax == 2 else 0.0
                bcos = gs.max((b_nsg if b_nax == 0 else 0.0) * prm[4] + (b_nsg if b_nax == 1 else 0.0) * prm[5] + bnz * prm[6], 0.0) * b_lit
                bup = 0.5 + 0.5 * bnz
                bopen = 1.0
                if prm[38] > 0.0:
                    bu = int(gs.floor((b_x + (2.0 * b_nsg if b_nax == 0 else 0.0)) * 0.25 - prm[34]))
                    bv = int(gs.floor((b_y + (2.0 * b_nsg if b_nax == 1 else 0.0)) * 0.25 - prm[35]))
                    bw = int(gs.floor((b_z + (2.0 * b_nsg if b_nax == 2 else 0.0)) * 0.25 - prm[36]))
                    if bu >= 0 and bv >= 0 and bw >= 0 and bu < ls.shape[2] and bv < ls.shape[1] and bw < ls.shape[0]:
                        bopen = gs.min(ls[bw, bv, bu], 1.0)
                gi_r = palette[b_m, 0] * (prm[7] * bcos / 3.14159265 + 0.45 * bopen * (prm[10] * bup + prm[13] * (1.0 - bup)))
                gi_g = palette[b_m, 1] * (prm[8] * bcos / 3.14159265 + 0.45 * bopen * (prm[11] * bup + prm[14] * (1.0 - bup)))
                gi_b = palette[b_m, 2] * (prm[9] * bcos / 3.14159265 + 0.45 * bopen * (prm[12] * bup + prm[15] * (1.0 - bup)))
                if palette[b_m, 3] > 0.0:
                    gtop = gs.max(gs.max(palette[b_m, 0], palette[b_m, 1]), gs.max(palette[b_m, 2], 1e-3))
                    gi_r += palette[b_m, 3] * prm[33] * palette[b_m, 0] / gtop
                    gi_g += palette[b_m, 3] * prm[33] * palette[b_m, 1] / gtop
                    gi_b += palette[b_m, 3] * prm[33] * palette[b_m, 2] / gtop
            elif spent != 0:
                # Out of reach before meeting anything or leaving the world (deep in a wood, a cave): the light of the
                # place (how open it is to the sky) instead of the full sky
                sopen = 1.0
                if prm[38] > 0.0:
                    su = int(gs.floor(ox * 0.25 - prm[34]))
                    sv = int(gs.floor(oy * 0.25 - prm[35]))
                    sw_ = int(gs.floor(oz * 0.25 - prm[36]))
                    if su >= 0 and sv >= 0 and sw_ >= 0 and su < ls.shape[2] and sv < ls.shape[1] and sw_ < ls.shape[0]:
                        sopen = gs.min(ls[sw_, sv, su], 1.0)
                gi_r = 0.6 * sopen * (prm[10] * 0.6 + prm[13] * 0.4)
                gi_g = 0.6 * sopen * (prm[11] * 0.6 + prm[14] * 0.4)
                gi_b = 0.6 * sopen * (prm[12] * 0.6 + prm[15] * 0.4)
            elif b_dz < 0.0:
                gi_r = prm[13]
                gi_g = prm[14]
                gi_b = prm[15]
            else:
                gsel = gs.min(gs.sqrt(gs.max(b_dz, 0.0)) * float(sky.shape[0] - 1), float(sky.shape[0]) - 1.001)
                gsaz = (gs.atan2(b_dy, b_dx) / 6.2831853 + 0.5) * float(sky.shape[1]) - 0.5
                gsrow = int(gsel)
                gfr = gsel - float(gsrow)
                gscol = int(gs.floor(gsaz))
                gfc = gsaz - float(gscol)
                gc0 = ((gscol % sky.shape[1]) + sky.shape[1]) % sky.shape[1]
                gc1 = (gc0 + 1) % sky.shape[1]
                gi_r = ((sky[gsrow, gc0, 0] * (1.0 - gfc) + sky[gsrow, gc1, 0] * gfc) * (1.0 - gfr) + (sky[gsrow + 1, gc0, 0] * (1.0 - gfc) + sky[gsrow + 1, gc1, 0] * gfc) * gfr) * prm[18] + prm[19]
                gi_g = ((sky[gsrow, gc0, 1] * (1.0 - gfc) + sky[gsrow, gc1, 1] * gfc) * (1.0 - gfr) + (sky[gsrow + 1, gc0, 1] * (1.0 - gfc) + sky[gsrow + 1, gc1, 1] * gfc) * gfr) * prm[18] + prm[20]
                gi_b = ((sky[gsrow, gc0, 2] * (1.0 - gfc) + sky[gsrow, gc1, 2] * gfc) * (1.0 - gfr) + (sky[gsrow + 1, gc0, 2] * (1.0 - gfc) + sky[gsrow + 1, gc1, 2] * gfc) * gfr) * prm[18] + prm[21]
                # The sky as it lights things (`prm[123]` whiter, `prm[124]` brighter, as `down` is: see `VoxelWorld.render`)
                gsl = 0.2126 * gi_r + 0.7152 * gi_g + 0.0722 * gi_b
                gi_r = prm[124] * (gsl + (gi_r - gsl) * (1.0 - prm[123]))
                gi_g = prm[124] * (gsl + (gi_g - gsl) * (1.0 - prm[123]))
                gi_b = prm[124] * (gsl + (gi_b - gsl) * (1.0 - prm[123]))
            glum = 0.2126 * gi_r + 0.7152 * gi_g + 0.0722 * gi_b
            gcap = prm[53] / gs.max(glum, prm[53])
            gs.write(gr, (py, px), gi_r * gcap)
            gs.write(gg, (py, px), gi_g * gcap)
            gs.write(gb, (py, px), gi_b * gcap)
