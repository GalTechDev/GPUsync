"""Camera glare on an HDR image (three planes): bloom over several scales and the star of the sun.

What spills around very bright light in a photograph: scattering in the lens (a wide soft halo, `glare_bloom`) and
diffraction on the blades of the aperture (the spikes of a star, `glare_compose`)."""

import gpusync as gs


@gs.kernel
def glare_down(
    tpl: gs.f32["h", "w"], r: gs.f32["H", "W"], g: gs.f32["H", "W"], b: gs.f32["H", "W"], threshold: gs.f32, cap: gs.f32
) -> (gs.f32["h", "w"], gs.f32["h", "w"], gs.f32["h", "w"]):
    """Half size (mean of 2 × 2 pixels); `threshold` > 0: only what exceeds it, at most `cap` (first level)."""
    j, i = gs.index()
    sr = 0.0
    sg = 0.0
    sb = 0.0
    for k in range(4):
        y = gs.min(j * 2 + k // 2, r.shape[0] - 1)
        x = gs.min(i * 2 + k % 2, r.shape[1] - 1)
        cr = r[y, x]
        cg = g[y, x]
        cb = b[y, x]
        if threshold > 0.0:
            lum = 0.2126 * cr + 0.7152 * cg + 0.0722 * cb
            keep = gs.min(gs.max(lum - threshold, 0.0), cap) / gs.max(lum, 1e-6)
            cr = cr * keep
            cg = cg * keep
            cb = cb * keep
        sr += cr
        sg += cg
        sb += cb
    return sr * 0.25, sg * 0.25, sb * 0.25


@gs.kernel
def glare_blur(
    r: gs.f32["h", "w"], g: gs.f32["h", "w"], b: gs.f32["h", "w"], axis: gs.i32
) -> (gs.f32["h", "w"], gs.f32["h", "w"], gs.f32["h", "w"]):
    """Gaussian blur along one axis (9 taps, sigma of 2 pixels of the level)."""
    j, i = gs.index()
    sr = 0.0
    sg = 0.0
    sb = 0.0
    for k in range(9):
        o = k - 4
        wk = gs.exp(-0.125 * float(o * o))
        y = j
        x = i
        if axis == 0:
            x = gs.min(gs.max(i + o, 0), r.shape[1] - 1)
        else:
            y = gs.min(gs.max(j + o, 0), r.shape[0] - 1)
        sr += r[y, x] * wk
        sg += g[y, x] * wk
        sb += b[y, x] * wk
    norm = 4.898031  # sum of the nine weights
    return sr / norm, sg / norm, sb / norm


@gs.kernel
def glare_up(
    r: gs.f32["h", "w"], g: gs.f32["h", "w"], b: gs.f32["h", "w"],
    sr: gs.f32["hs", "ws"], sg: gs.f32["hs", "ws"], sb: gs.f32["hs", "ws"], weight: gs.f32,
) -> (gs.f32["h", "w"], gs.f32["h", "w"], gs.f32["h", "w"]):
    """A level plus the smaller one under it (read bilinearly) × `weight`: one step up a bloom pyramid."""
    j, i = gs.index()
    hs = sr.shape[0]
    ws = sr.shape[1]
    u = gs.min(gs.max((float(i) + 0.5) * float(ws) / float(r.shape[1]) - 0.5, 0.0), float(ws) - 1.001)
    v = gs.min(gs.max((float(j) + 0.5) * float(hs) / float(r.shape[0]) - 0.5, 0.0), float(hs) - 1.001)
    x0 = int(u)
    y0 = int(v)
    fu = u - float(x0)
    fv = v - float(y0)
    cr = (sr[y0, x0] * (1.0 - fu) + sr[y0, x0 + 1] * fu) * (1.0 - fv) + (sr[y0 + 1, x0] * (1.0 - fu) + sr[y0 + 1, x0 + 1] * fu) * fv
    cg = (sg[y0, x0] * (1.0 - fu) + sg[y0, x0 + 1] * fu) * (1.0 - fv) + (sg[y0 + 1, x0] * (1.0 - fu) + sg[y0 + 1, x0 + 1] * fu) * fv
    cb = (sb[y0, x0] * (1.0 - fu) + sb[y0, x0 + 1] * fu) * (1.0 - fv) + (sb[y0 + 1, x0] * (1.0 - fu) + sb[y0 + 1, x0 + 1] * fu) * fv
    return r[j, i] + cr * weight, g[j, i] + cg * weight, b[j, i] + cb * weight


@gs.kernel
def glare_compose(
    r: gs.f32["H", "W"],
    g: gs.f32["H", "W"],
    b: gs.f32["H", "W"],
    l1r: gs.f32["a1", "b1"],
    l1g: gs.f32["a1", "b1"],
    l1b: gs.f32["a1", "b1"],
    l2r: gs.f32["a2", "b2"],
    l2g: gs.f32["a2", "b2"],
    l2b: gs.f32["a2", "b2"],
    l3r: gs.f32["a3", "b3"],
    l3g: gs.f32["a3", "b3"],
    l3b: gs.f32["a3", "b3"],
    shafts: gs.f32["a1", "b1"],
    prm: gs.f32["c16"],
) -> (gs.f32["H", "W"], gs.f32["H", "W"], gs.f32["H", "W"]):
    """Image + bloom (three levels, read bilinearly) + star of the sun. `prm`: 0-2 weights of the levels, 3 strength,
    4-5 position of the sun on the screen (pixels), 6 radiance of its bare disc (visibility = radiance read / it), 7-9 its colour × strength of the
    star, 10 length of the spikes (pixels), 11 angle of the first spike (radians), 12-14 colour × strength of the
    crepuscular rays (`shafts`, half size, read bilinearly), 15 their reach from the sun (pixels)."""
    j, i = gs.index()
    hh = r.shape[0]
    ww = r.shape[1]
    out_r = r[j, i]
    out_g = g[j, i]
    out_b = b[j, i]
    for level in range(3):
        lh = l1r.shape[0]
        lw = l1r.shape[1]
        if level == 1:
            lh = l2r.shape[0]
            lw = l2r.shape[1]
        elif level == 2:
            lh = l3r.shape[0]
            lw = l3r.shape[1]
        u = gs.min(gs.max((float(i) + 0.5) * float(lw) / float(ww) - 0.5, 0.0), float(lw) - 1.001)
        v = gs.min(gs.max((float(j) + 0.5) * float(lh) / float(hh) - 0.5, 0.0), float(lh) - 1.001)
        x0 = int(u)
        y0 = int(v)
        fu = u - float(x0)
        fv = v - float(y0)
        cr = 0.0
        cg = 0.0
        cb = 0.0
        if level == 0:
            cr = (l1r[y0, x0] * (1.0 - fu) + l1r[y0, x0 + 1] * fu) * (1.0 - fv) + (l1r[y0 + 1, x0] * (1.0 - fu) + l1r[y0 + 1, x0 + 1] * fu) * fv
            cg = (l1g[y0, x0] * (1.0 - fu) + l1g[y0, x0 + 1] * fu) * (1.0 - fv) + (l1g[y0 + 1, x0] * (1.0 - fu) + l1g[y0 + 1, x0 + 1] * fu) * fv
            cb = (l1b[y0, x0] * (1.0 - fu) + l1b[y0, x0 + 1] * fu) * (1.0 - fv) + (l1b[y0 + 1, x0] * (1.0 - fu) + l1b[y0 + 1, x0 + 1] * fu) * fv
        elif level == 1:
            cr = (l2r[y0, x0] * (1.0 - fu) + l2r[y0, x0 + 1] * fu) * (1.0 - fv) + (l2r[y0 + 1, x0] * (1.0 - fu) + l2r[y0 + 1, x0 + 1] * fu) * fv
            cg = (l2g[y0, x0] * (1.0 - fu) + l2g[y0, x0 + 1] * fu) * (1.0 - fv) + (l2g[y0 + 1, x0] * (1.0 - fu) + l2g[y0 + 1, x0 + 1] * fu) * fv
            cb = (l2b[y0, x0] * (1.0 - fu) + l2b[y0, x0 + 1] * fu) * (1.0 - fv) + (l2b[y0 + 1, x0] * (1.0 - fu) + l2b[y0 + 1, x0 + 1] * fu) * fv
        else:
            cr = (l3r[y0, x0] * (1.0 - fu) + l3r[y0, x0 + 1] * fu) * (1.0 - fv) + (l3r[y0 + 1, x0] * (1.0 - fu) + l3r[y0 + 1, x0 + 1] * fu) * fv
            cg = (l3g[y0, x0] * (1.0 - fu) + l3g[y0, x0 + 1] * fu) * (1.0 - fv) + (l3g[y0 + 1, x0] * (1.0 - fu) + l3g[y0 + 1, x0 + 1] * fu) * fv
            cb = (l3b[y0, x0] * (1.0 - fu) + l3b[y0, x0 + 1] * fu) * (1.0 - fv) + (l3b[y0 + 1, x0] * (1.0 - fu) + l3b[y0 + 1, x0 + 1] * fu) * fv
        wl = prm[level] * prm[3]
        out_r += cr * wl
        out_g += cg * wl
        out_b += cb * wl
    # Crepuscular rays
    if prm[12] + prm[13] + prm[14] > 0.0:
        sh = shafts.shape[0]
        sw = shafts.shape[1]
        su = gs.min(gs.max((float(i) + 0.5) * float(sw) / float(ww) - 0.5, 0.0), float(sw) - 1.001)
        sv = gs.min(gs.max((float(j) + 0.5) * float(sh) / float(hh) - 0.5, 0.0), float(sh) - 1.001)
        qx = int(su)
        qy = int(sv)
        gu = su - float(qx)
        gv = sv - float(qy)
        ray = (shafts[qy, qx] * (1.0 - gu) + shafts[qy, qx + 1] * gu) * (1.0 - gv) + (shafts[qy + 1, qx] * (1.0 - gu) + shafts[qy + 1, qx + 1] * gu) * gv
        # Strongest near the sun, gone far from it (no veil over the whole image)
        ex = float(i) + 0.5 - prm[4]
        ey = float(j) + 0.5 - prm[5]
        ray = ray * gs.exp(-gs.sqrt(ex * ex + ey * ey) / prm[15])
        out_r += prm[12] * ray
        out_g += prm[13] * ray
        out_b += prm[14] * ray
    # Star: six thin spikes from the sun, fading with distance (diffraction on a hexagonal aperture); visibility from
    # the radiance at the sun's pixel (hidden by the ground or a cloud: no star)
    vis = 0.0
    if prm[6] > 0.0:
        sx = int(prm[4])
        sy = int(prm[5])
        if sx >= 0 and sy >= 0 and sx < ww and sy < hh:
            lum = 0.2126 * r[sy, sx] + 0.7152 * g[sy, sx] + 0.0722 * b[sy, sx]
            vis = gs.min(lum / prm[6], 1.0)
    if vis > 0.0:
        dx = float(i) + 0.5 - prm[4]
        dy = float(j) + 0.5 - prm[5]
        dist = gs.sqrt(dx * dx + dy * dy) + 1e-3
        ang = gs.atan2(dy, dx) - prm[11]
        spikes = 0.0
        for k in range(6):
            a = ang - float(k) * 1.0471976
            a = a - 6.2831853 * gs.floor((a + 3.1415927) / 6.2831853)
            width = 1.2 / dist
            spikes += gs.exp(-(a * a) / (width * width))
        fall = gs.exp(-dist / prm[10]) * vis
        out_r += prm[7] * spikes * fall
        out_g += prm[8] * spikes * fall
        out_b += prm[9] * spikes * fall
    return out_r, out_g, out_b


@gs.kernel
def glare_shafts(
    tpl: gs.f32["h", "w"], r: gs.f32["H", "W"], g: gs.f32["H", "W"], b: gs.f32["H", "W"], dist: gs.f32["H", "W"], prm: gs.f32["c8"]
) -> gs.f32["h", "w"]:
    """Crepuscular rays (half size): from each pixel toward the sun on the screen, the bright open sky met on the way,
    fading with the steps (Mitchell, GPU Gems 3, ch. 13). What hides the sky (ground, the dark part of a cloud) leaves a
    shadow in the rays. `prm`: 0-1 sun on the screen (pixels of the full image), 2 luminance of the sky that counts
    fully, 3 decay per step, 4 share of the way covered (1: up to the sun)."""
    j, i = gs.index()
    hh = r.shape[0]
    ww = r.shape[1]
    x = (float(i) + 0.5) * float(ww) / float(tpl.shape[1])
    y = (float(j) + 0.5) * float(hh) / float(tpl.shape[0])
    sx = (prm[0] - x) * prm[4] / 48.0
    sy = (prm[1] - y) * prm[4] / 48.0
    acc = 0.0
    wgt = 1.0
    for k in range(48):
        x += sx
        y += sy
        xi = int(x)
        yi = int(y)
        if xi >= 0 and yi >= 0 and xi < ww and yi < hh:
            if dist[yi, xi] > 1e29:
                lum = 0.2126 * r[yi, xi] + 0.7152 * g[yi, xi] + 0.0722 * b[yi, xi]
                acc += gs.min(lum / prm[2], 4.0) * wgt
        wgt *= prm[3]
    return acc / 48.0
