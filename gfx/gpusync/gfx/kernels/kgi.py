"""Denoising of the bounced light of a voxel image (one noisy sample per pixel and frame).

1. `gi_temporal`: the previous result, reprojected by the distance of each pixel and the two cameras, is kept where it
   saw the same face at the same distance, and the new sample is averaged in (up to `prm[5]` frames).
2. `gi_filter`: a few passes of an edge-stopping 3 × 3 filter with growing steps (à-trous): only pixels of the same
   face orientation and a close distance are mixed.
3. `gi_compose`: radiance = direct light + albedo × occlusion × haze × bounced light."""

import gpusync as gs


@gs.kernel
def gi_temporal(
    tpl: gs.f32["h", "w"],
    gr: gs.f32["h", "w"],
    gg: gs.f32["h", "w"],
    gb: gs.f32["h", "w"],
    vis: gs.f32["h", "w"],
    dist: gs.f32["h", "w"],
    face: gs.i32["h", "w"],
    hr: gs.f32["h", "w"],
    hg: gs.f32["h", "w"],
    hb: gs.f32["h", "w"],
    hd: gs.f32["h", "w"],
    hf: gs.i32["h", "w"],
    hn: gs.f32["h", "w"],
    hv: gs.f32["h", "w"],
    cam: gs.f32["c16"],
    prev: gs.f32["c16"],
    prm: gs.f32["c8"],
) -> (gs.f32["h", "w"], gs.f32["h", "w"], gs.f32["h", "w"], gs.f32["h", "w"], gs.f32["h", "w"]):
    """Accumulated bounced light, its number of frames, and the accumulated visibility of the sun. `prm`: 0-1 where the rays of this frame pass in their
    pixels, 2-3 those of the previous frame, 4 history usable, 5 most frames averaged."""
    y, x = gs.index()
    hh = tpl.shape[0]
    ww = tpl.shape[1]
    f = face[y, x]
    out_r = gr[y, x]
    out_g = gg[y, x]
    out_b = gb[y, x]
    out_v = vis[y, x]
    fresh = 1.0 if out_r >= 0.0 else 0.0
    count = fresh
    if f >= 0 and prm[4] > 0.0:
        aspect = float(ww) / float(hh)
        ax = ((float(x) + prm[0]) / float(ww) * 2.0 - 1.0) * aspect * cam[12]
        ay = (1.0 - (float(y) + prm[1]) / float(hh) * 2.0) * cam[12]
        dx = cam[3] + cam[6] * ax + cam[9] * ay
        dy = cam[4] + cam[7] * ax + cam[10] * ay
        dz = cam[5] + cam[8] * ax + cam[11] * ay
        dn = gs.sqrt(dx * dx + dy * dy + dz * dz)
        d = dist[y, x]
        qx = cam[0] + dx / dn * d - prev[0]
        qy = cam[1] + dy / dn * d - prev[1]
        qz = cam[2] + dz / dn * d - prev[2]
        zf = qx * prev[3] + qy * prev[4] + qz * prev[5]
        if zf > 0.05:
            far = gs.sqrt(qx * qx + qy * qy + qz * qz)
            u = ((qx * prev[6] + qy * prev[7] + qz * prev[8]) / zf / (aspect * prev[12]) + 1.0) * 0.5 * float(ww) - prm[2]
            v = (1.0 - (qx * prev[9] + qy * prev[10] + qz * prev[11]) / zf / prev[12]) * 0.5 * float(hh) - prm[3]
            iu = int(gs.floor(u))
            iv = int(gs.floor(v))
            fu = u - float(iu)
            fv = v - float(iv)
            sw = 0.0
            sr = 0.0
            sg = 0.0
            sb = 0.0
            sn = 0.0
            sv = 0.0
            for c in range(4):
                cu = iu + c % 2
                cv = iv + c // 2
                if cu >= 0 and cv >= 0 and cu < ww and cv < hh:
                    if hf[cv, cu] == f and hn[cv, cu] > 0.0 and gs.abs(hd[cv, cu] - far) < 0.04 * far + 0.04:
                        wgt = (fu if c % 2 == 1 else 1.0 - fu) * (fv if c // 2 == 1 else 1.0 - fv)
                        sw += wgt
                        sr += hr[cv, cu] * wgt
                        sg += hg[cv, cu] * wgt
                        sb += hb[cv, cu] * wgt
                        sn += hn[cv, cu] * wgt
                        sv += hv[cv, cu] * wgt
            if sw > 0.05:
                count = gs.min(sn / sw + fresh, prm[5])
                # The visibility of the sun has a new sample in every pixel
                av = 1.0 / gs.min(sn / sw + 1.0, prm[5])
                out_v = sv / sw * (1.0 - av) + out_v * av
                if fresh > 0.0:
                    a = 1.0 / gs.max(count, 1.0)
                    out_r = sr / sw * (1.0 - a) + out_r * a
                    out_g = sg / sw * (1.0 - a) + out_g * a
                    out_b = sb / sw * (1.0 - a) + out_b * a
                else:
                    out_r = sr / sw
                    out_g = sg / sw
                    out_b = sb / sw
    if f >= 0 and out_r < 0.0:
        # No ray here this frame and nothing to reproject: the rays of this frame next to it (same face)
        nw = 0.0
        nr = 0.0
        ng = 0.0
        nb = 0.0
        for n in range(25):
            nx_ = x + n % 5 - 2
            ny_ = y + n // 5 - 2
            if nx_ >= 0 and ny_ >= 0 and nx_ < ww and ny_ < hh:
                if face[ny_, nx_] == f and gr[ny_, nx_] >= 0.0:
                    nw += 1.0
                    nr += gr[ny_, nx_]
                    ng += gg[ny_, nx_]
                    nb += gb[ny_, nx_]
        if nw > 0.0:
            out_r = nr / nw
            out_g = ng / nw
            out_b = nb / nw
            count = 0.25
    return out_r, out_g, out_b, count, out_v


@gs.kernel
def gi_filter(
    gr: gs.f32["h", "w"], gg: gs.f32["h", "w"], gb: gs.f32["h", "w"], vis: gs.f32["h", "w"], dist: gs.f32["h", "w"],
    face: gs.i32["h", "w"], count: gs.f32["h", "w"], step: gs.i32, prm: gs.f32["c4"],
) -> (gs.f32["h", "w"], gs.f32["h", "w"], gs.f32["h", "w"], gs.f32["h", "w"]):
    """One edge-stopping pass (3 × 3 taps `step` pixels apart, weights 1-2-1); pixels with many frames averaged are
    blurred less. `prm`: 0 relative distance tolerance, 1 frames at which the blur is halved."""
    y, x = gs.index()
    hh = gr.shape[0]
    ww = gr.shape[1]
    f = face[y, x]
    out_r = gr[y, x]
    out_g = gg[y, x]
    out_b = gb[y, x]
    out_v = vis[y, x]
    if f >= 0:
        dc = dist[y, x]
        sv = 0.0
        sw = 0.0
        sr = 0.0
        sg = 0.0
        sb = 0.0
        for n in range(9):
            ox = (n % 3 - 1) * step
            oy = (n // 3 - 1) * step
            qx = x + ox
            qy = y + oy
            if qx >= 0 and qy >= 0 and qx < ww and qy < hh:
                if face[qy, qx] == f and gr[qy, qx] >= 0.0:
                    k = (2.0 if n % 3 == 1 else 1.0) * (2.0 if n // 3 == 1 else 1.0)
                    wd = gs.exp(-gs.abs(dist[qy, qx] - dc) / (prm[0] * dc + 0.02))
                    wgt = k * wd
                    sw += wgt
                    sr += gr[qy, qx] * wgt
                    sg += gg[qy, qx] * wgt
                    sb += gb[qy, qx] * wgt
                    sv += vis[qy, qx] * wgt
        if sw > 0.0 and out_r < 0.0:
            # No sample and no history here: the neighbours' light
            out_r = sr / sw
            out_g = sg / sw
            out_b = sb / sw
            if step == 1:
                out_v = sv / sw
        elif sw > 0.0:
            keep = count[y, x] / (count[y, x] + prm[1])
            out_r = out_r * keep + sr / sw * (1.0 - keep)
            out_g = out_g * keep + sg / sw * (1.0 - keep)
            out_b = out_b * keep + sb / sw * (1.0 - keep)
            # The visibility of the sun: only the first, narrowest pass (crisp shadows stay crisp)
            if step == 1:
                out_v = out_v * keep + sv / sw * (1.0 - keep)
    return out_r, out_g, out_b, out_v


@gs.kernel
def gi_compose(
    r: gs.f32["h", "w"], g: gs.f32["h", "w"], b: gs.f32["h", "w"], mr: gs.f32["h", "w"], mg: gs.f32["h", "w"],
    mb: gs.f32["h", "w"], gr: gs.f32["h", "w"], gg: gs.f32["h", "w"], gb: gs.f32["h", "w"], sunk: gs.f32["h", "w"],
    vis: gs.f32["h", "w"], sun: gs.f32["c4"],
) -> (gs.f32["h", "w"], gs.f32["h", "w"], gs.f32["h", "w"]):
    """Rest of the light plus albedo × occlusion × haze × (bounced light + sun irradiance × `|sunk|` × the averaged
    visibility of the sun)."""
    y, x = gs.index()
    k = gs.abs(sunk[y, x]) * vis[y, x]
    lr = gs.max(gr[y, x], 0.0)
    lg = gs.max(gg[y, x], 0.0)
    lb = gs.max(gb[y, x], 0.0)
    return (r[y, x] + mr[y, x] * (lr + sun[0] * k), g[y, x] + mg[y, x] * (lg + sun[1] * k),
            b[y, x] + mb[y, x] * (lb + sun[2] * k))


@gs.kernel
def gi_visible(sunk: gs.f32["h", "w"]) -> gs.f32["h", "w"]:
    """Visibility of the sun of this frame's sample (the sign of `sunk`)."""
    y, x = gs.index()
    return 1.0 if sunk[y, x] >= 0.0 else 0.0
