"""Temporal reconstruction: an image rendered at half resolution (a quarter of the rays), its sample moving inside
each 2 × 2 block from frame to frame, rebuilt at full resolution from the new samples and the previous image
reprojected (by the distance of each pixel and the two cameras), clamped to the colours of the new samples around
(no ghost trails). A still camera gets the full resolution back in four frames."""

import gpusync as gs


@gs.kernel
def tu_resolve(
    tpl: gs.f32["H", "W"],
    cr: gs.f32["h", "w"],
    cg: gs.f32["h", "w"],
    cb: gs.f32["h", "w"],
    cd: gs.f32["h", "w"],
    cc: gs.i32["h", "w"],
    hr: gs.f32["H", "W"],
    hg: gs.f32["H", "W"],
    hb: gs.f32["H", "W"],
    hd: gs.f32["H", "W"],
    cam: gs.f32["c16"],
    prev: gs.f32["c16"],
    prm: gs.f32["c8"],
) -> (gs.f32["H", "W"], gs.f32["H", "W"], gs.f32["H", "W"], gs.f32["H", "W"], gs.i32["H", "W"]):
    """Full image (RGB, distance, voxel seen). `prm`: 0-1 where the samples of this frame sit in their 2 × 2 block
    (0 or 1), 2 history usable (0 / 1), 3 camera still (the history is taken whole: exact after four frames), 4 frames
    it has been still (from the ninth, every new sample is blended into the pixel's past; moving, into where it was)."""
    y, x = gs.index()
    hh = tpl.shape[0]
    ww = tpl.shape[1]
    sh = cr.shape[0]
    sw = cr.shape[1]
    jx = int(prm[0])
    jy = int(prm[1])
    # Nearest sample of this frame
    ni = gs.min(gs.max(int(gs.floor((float(x) - float(jx)) * 0.5 + 0.5)), 0), sw - 1)
    nj = gs.min(gs.max(int(gs.floor((float(y) - float(jy)) * 0.5 + 0.5)), 0), sh - 1)
    d = cd[nj, ni]
    cell = cc[nj, ni]
    exact = 0
    if x == ni * 2 + jx and y == nj * 2 + jy:
        exact = 1
    # Spatial estimate: bilinear between the samples of this frame
    u = gs.min(gs.max((float(x) - float(jx)) * 0.5, 0.0), float(sw) - 1.001)
    v = gs.min(gs.max((float(y) - float(jy)) * 0.5, 0.0), float(sh) - 1.001)
    iu = int(u)
    iv = int(v)
    fu = u - float(iu)
    fv = v - float(iv)
    sr = (cr[iv, iu] * (1.0 - fu) + cr[iv, iu + 1] * fu) * (1.0 - fv) + (cr[iv + 1, iu] * (1.0 - fu) + cr[iv + 1, iu + 1] * fu) * fv
    sg = (cg[iv, iu] * (1.0 - fu) + cg[iv, iu + 1] * fu) * (1.0 - fv) + (cg[iv + 1, iu] * (1.0 - fu) + cg[iv + 1, iu + 1] * fu) * fv
    sb = (cb[iv, iu] * (1.0 - fu) + cb[iv, iu + 1] * fu) * (1.0 - fv) + (cb[iv + 1, iu] * (1.0 - fu) + cb[iv + 1, iu + 1] * fu) * fv
    out_r = sr
    out_g = sg
    out_b = sb
    if exact == 0:
        # The distance between the four samples around, when they lie on one surface (within 8 %): what is drawn
        # over this image at full resolution (the water's depth, the haze) then varies smoothly from pixel to pixel,
        # not in steps of two (rows of the far sea, seen grazing from high up, alternated)
        d00 = cd[iv, iu]
        d10 = cd[iv, iu + 1]
        d01 = cd[iv + 1, iu]
        d11 = cd[iv + 1, iu + 1]
        dlo = gs.min(gs.min(d00, d10), gs.min(d01, d11))
        dhi = gs.max(gs.max(d00, d10), gs.max(d01, d11))
        if dhi < 1e29 and dhi - dlo < 0.08 * dlo + 0.02:
            d = (d00 * (1.0 - fu) + d10 * fu) * (1.0 - fv) + (d01 * (1.0 - fu) + d11 * fu) * fv
    if exact != 0:
        out_r = cr[nj, ni]
        out_g = cg[nj, ni]
        out_b = cb[nj, ni]
        if prm[2] > 0.0 and prm[3] > 0.5 and prm[4] > 8.5 and (cell < 0 or ((cell >> 20) & 2047) != 2047):
            # Still camera: the new sample blended into the pixel's past (within the colours of the new samples around:
            # no trail), so that what changes from frame to frame by design (the cross-fade dither between two
            # worlds, the samples of the sun's disc) settles to its average instead of a frozen speckle
            elo_r = 1e30
            elo_g = 1e30
            elo_b = 1e30
            ehi_r = -1e30
            ehi_g = -1e30
            ehi_b = -1e30
            for en in range(9):
                eqi = gs.min(gs.max(ni + en % 3 - 1, 0), sw - 1)
                eqj = gs.min(gs.max(nj + en // 3 - 1, 0), sh - 1)
                elo_r = gs.min(elo_r, cr[eqj, eqi])
                elo_g = gs.min(elo_g, cg[eqj, eqi])
                elo_b = gs.min(elo_b, cb[eqj, eqi])
                ehi_r = gs.max(ehi_r, cr[eqj, eqi])
                ehi_g = gs.max(ehi_g, cg[eqj, eqi])
                ehi_b = gs.max(ehi_b, cb[eqj, eqi])
            out_r = gs.min(gs.max(hr[y, x], elo_r), ehi_r) * 0.7 + out_r * 0.3
            out_g = gs.min(gs.max(hg[y, x], elo_g), ehi_g) * 0.7 + out_g * 0.3
            out_b = gs.min(gs.max(hb[y, x], elo_b), ehi_b) * 0.7 + out_b * 0.3
        elif prm[2] > 0.0 and prm[3] < 0.5 and (cell < 0 or ((cell >> 20) & 2047) != 2047):
            # Moving camera: the new sample blended with where this point was in the previous image (within the colours
            # of the new samples around), so that the noise of a moving image is already near what a still one settles
            # to: no visible settling when the camera stops
            mlo_r = 1e30
            mlo_g = 1e30
            mlo_b = 1e30
            mhi_r = -1e30
            mhi_g = -1e30
            mhi_b = -1e30
            for mn in range(9):
                mqi = gs.min(gs.max(ni + mn % 3 - 1, 0), sw - 1)
                mqj = gs.min(gs.max(nj + mn // 3 - 1, 0), sh - 1)
                mlo_r = gs.min(mlo_r, cr[mqj, mqi])
                mlo_g = gs.min(mlo_g, cg[mqj, mqi])
                mlo_b = gs.min(mlo_b, cb[mqj, mqi])
                mhi_r = gs.max(mhi_r, cr[mqj, mqi])
                mhi_g = gs.max(mhi_g, cg[mqj, mqi])
                mhi_b = gs.max(mhi_b, cb[mqj, mqi])
            max_ = ((float(x) + 0.5) / float(ww) * 2.0 - 1.0) * float(ww) / float(hh) * cam[12]
            may_ = (1.0 - (float(y) + 0.5) / float(hh) * 2.0) * cam[12]
            mdx = cam[3] + cam[6] * max_ + cam[9] * may_
            mdy = cam[4] + cam[7] * max_ + cam[10] * may_
            mdz = cam[5] + cam[8] * max_ + cam[11] * may_
            mdn = gs.sqrt(mdx * mdx + mdy * mdy + mdz * mdz)
            mt = gs.min(d, 1e5)
            mpx = cam[0] + mdx / mdn * mt - prev[0]
            mpy = cam[1] + mdy / mdn * mt - prev[1]
            mpz = cam[2] + mdz / mdn * mt - prev[2]
            mzf = mpx * prev[3] + mpy * prev[4] + mpz * prev[5]
            if mzf > 0.05:
                mqx = ((mpx * prev[6] + mpy * prev[7] + mpz * prev[8]) / mzf / (float(ww) / float(hh) * prev[12]) + 1.0) * 0.5 * float(ww) - 0.5
                mqy = (1.0 - (mpx * prev[9] + mpy * prev[10] + mpz * prev[11]) / mzf / prev[12]) * 0.5 * float(hh) - 0.5
                if mqx >= 0.0 and mqy >= 0.0 and mqx < float(ww) - 1.0 and mqy < float(hh) - 1.0:
                    mix_ = int(mqx)
                    miy = int(mqy)
                    mgx = mqx - float(mix_)
                    mgy = mqy - float(miy)
                    mseen = hd[int(mqy + 0.5), int(mqx + 0.5)]
                    mfar = gs.sqrt(mpx * mpx + mpy * mpy + mpz * mpz)
                    msame = 0
                    if d > 1e29 and mseen > 1e29:
                        msame = 1
                    elif d < 1e29 and gs.abs(mseen - mfar) < 0.05 * mfar + 0.05:
                        msame = 1
                    if msame != 0:
                        mpr = (hr[miy, mix_] * (1.0 - mgx) + hr[miy, mix_ + 1] * mgx) * (1.0 - mgy) + (hr[miy + 1, mix_] * (1.0 - mgx) + hr[miy + 1, mix_ + 1] * mgx) * mgy
                        mpg = (hg[miy, mix_] * (1.0 - mgx) + hg[miy, mix_ + 1] * mgx) * (1.0 - mgy) + (hg[miy + 1, mix_] * (1.0 - mgx) + hg[miy + 1, mix_ + 1] * mgx) * mgy
                        mpb = (hb[miy, mix_] * (1.0 - mgx) + hb[miy, mix_ + 1] * mgx) * (1.0 - mgy) + (hb[miy + 1, mix_] * (1.0 - mgx) + hb[miy + 1, mix_ + 1] * mgx) * mgy
                        out_r = gs.min(gs.max(mpr, mlo_r), mhi_r) * 0.5 + out_r * 0.5
                        out_g = gs.min(gs.max(mpg, mlo_g), mhi_g) * 0.5 + out_g * 0.5
                        out_b = gs.min(gs.max(mpb, mlo_b), mhi_b) * 0.5 + out_b * 0.5
    elif prm[2] > 0.0 and (cell < 0 or ((cell >> 20) & 2047) != 2047):
        # (not on a moving model, `vox_render` marks it: the new samples only, sharp)
        # Colours of the new samples around: the history is kept within them
        lo_r = 1e30
        lo_g = 1e30
        lo_b = 1e30
        hi_r = -1e30
        hi_g = -1e30
        hi_b = -1e30
        for n in range(9):
            qi = gs.min(gs.max(ni + n % 3 - 1, 0), sw - 1)
            qj = gs.min(gs.max(nj + n // 3 - 1, 0), sh - 1)
            lo_r = gs.min(lo_r, cr[qj, qi])
            lo_g = gs.min(lo_g, cg[qj, qi])
            lo_b = gs.min(lo_b, cb[qj, qi])
            hi_r = gs.max(hi_r, cr[qj, qi])
            hi_g = gs.max(hi_g, cg[qj, qi])
            hi_b = gs.max(hi_b, cb[qj, qi])
        if prm[3] > 0.5:
            # Still camera: the pixel itself, from the previous image, while the same surface is there (what moves
            # in the world, a tuft tilting in the wind, gets the new samples instead of a trail of old ones)
            # (the four new samples around it see what the previous image held at their own pixels: nothing moved)
            same_s = 1
            for n4 in range(4):
                si = gs.min(iu + (n4 & 1), sw - 1)
                sj = gs.min(iv + (n4 >> 1), sh - 1)
                nd = cd[sj, si]
                od = hd[gs.min(sj * 2 + jy, hh - 1), gs.min(si * 2 + jx, ww - 1)]
                if nd > 1e29 or od > 1e29:
                    if nd < 1e29 or od < 1e29:
                        same_s = 0
                elif gs.abs(nd - od) > 0.003 * nd + 0.005:
                    same_s = 0
            if same_s != 0:
                out_r = hr[y, x]
                out_g = hg[y, x]
                out_b = hb[y, x]
            else:
                # Something moves there: the previous pixel within the colours of the new samples around (sharp, no
                # trail of what was there before)
                out_r = gs.min(gs.max(hr[y, x], lo_r), hi_r)
                out_g = gs.min(gs.max(hg[y, x], lo_g), hi_g)
                out_b = gs.min(gs.max(hb[y, x], lo_b), hi_b)
            # Its distance: its own last sample (exact within four frames; what the test above compares)
            d = hd[y, x]
        # Where this pixel was in the previous image
        ax = ((float(x) + 0.5) / float(ww) * 2.0 - 1.0) * float(ww) / float(hh) * cam[12]
        ay = (1.0 - (float(y) + 0.5) / float(hh) * 2.0) * cam[12]
        dx = cam[3] + cam[6] * ax + cam[9] * ay
        dy = cam[4] + cam[7] * ax + cam[10] * ay
        dz = cam[5] + cam[8] * ax + cam[11] * ay
        dn = gs.sqrt(dx * dx + dy * dy + dz * dz)
        t = gs.min(d, 1e5)
        px = cam[0] + dx / dn * t - prev[0]
        py = cam[1] + dy / dn * t - prev[1]
        pz = cam[2] + dz / dn * t - prev[2]
        zf = px * prev[3] + py * prev[4] + pz * prev[5]
        if zf > 0.05 and prm[3] < 0.5:
            qx = ((px * prev[6] + py * prev[7] + pz * prev[8]) / zf / (float(ww) / float(hh) * prev[12]) + 1.0) * 0.5 * float(ww) - 0.5
            qy = (1.0 - (px * prev[9] + py * prev[10] + pz * prev[11]) / zf / prev[12]) * 0.5 * float(hh) - 0.5
            if qx >= 0.0 and qy >= 0.0 and qx < float(ww) - 1.0 and qy < float(hh) - 1.0:
                ix = int(qx)
                iy = int(qy)
                gx = qx - float(ix)
                gy = qy - float(iy)
                # Same surface there? (distance seen then against the distance of this point from the old camera)
                seen = hd[int(qy + 0.5), int(qx + 0.5)]
                far = gs.sqrt(px * px + py * py + pz * pz)
                same = 0
                if d > 1e29 and seen > 1e29:
                    same = 1
                elif d < 1e29 and gs.abs(seen - far) < 0.05 * far + 0.05:
                    same = 1
                if same != 0:
                    pr = (hr[iy, ix] * (1.0 - gx) + hr[iy, ix + 1] * gx) * (1.0 - gy) + (hr[iy + 1, ix] * (1.0 - gx) + hr[iy + 1, ix + 1] * gx) * gy
                    pg = (hg[iy, ix] * (1.0 - gx) + hg[iy, ix + 1] * gx) * (1.0 - gy) + (hg[iy + 1, ix] * (1.0 - gx) + hg[iy + 1, ix + 1] * gx) * gy
                    pb = (hb[iy, ix] * (1.0 - gx) + hb[iy, ix + 1] * gx) * (1.0 - gy) + (hb[iy + 1, ix] * (1.0 - gx) + hb[iy + 1, ix + 1] * gx) * gy
                    out_r = gs.min(gs.max(pr, lo_r), hi_r)
                    out_g = gs.min(gs.max(pg, lo_g), hi_g)
                    out_b = gs.min(gs.max(pb, lo_b), hi_b)
    return out_r, out_g, out_b, d, cell
