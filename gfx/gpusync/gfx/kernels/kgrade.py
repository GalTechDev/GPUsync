"""Colour grading of an HDR image to display, in the manner of a film camera rather than a cartoon: exposure, white
balance, saturation and contrast in log space around middle grey (before the curve, where light still adds up), then
Lottes' filmic curve (GDC 2016) per channel in the wide Rec.2020 primaries (highlights whiten as on film, hues
hold), and sRGB encoding; a slight vignette."""

import gpusync as gs


@gs.kernel
def grade(r: gs.f32["h", "w"], g: gs.f32["h", "w"], b: gs.f32["h", "w"], prm: gs.f32["c16"]) -> gs.u32["h", "w"]:
    """`prm`: 0 exposure, 1 saturation (1: as is), 2 contrast around middle grey (1: as is), 3-5 white balance gains
    (RGB), 6 vignette strength, 7-10 the curve `x^a / (x^ad · b + c)` (a, a·d, b, c; see `grade.lottes`), 11 share
    of the curve applied to the brightest channel instead (the hue kept exactly, no whitening), 13 gain after the
    curve, 14 cool tint of the deep shadows (0: none)."""
    y, x = gs.index()
    hh = r.shape[0]
    ww = r.shape[1]
    e = prm[0]
    cr = gs.max(r[y, x] * e * prm[3], 0.0)
    cg = gs.max(g[y, x] * e * prm[4], 0.0)
    cb = gs.max(b[y, x] * e * prm[5], 0.0)
    # Saturation around the luminance (no vibrance: the dull greens are not pushed)
    lum = 0.2126 * cr + 0.7152 * cg + 0.0722 * cb
    cr = gs.max(lum + (cr - lum) * prm[1], 0.0)
    cg = gs.max(lum + (cg - lum) * prm[1], 0.0)
    cb = gs.max(lum + (cb - lum) * prm[1], 0.0)
    # Contrast in log space around 0.18, on the luminance (a scale of the colour: its hue and saturation kept)
    lum = 0.2126 * cr + 0.7152 * cg + 0.0722 * cb
    lk = 0.18 * gs.pow(lum / 0.18 + 1e-7, prm[2]) / gs.max(lum, 1e-7)
    vx = (float(x) + 0.5) / float(ww) * 2.0 - 1.0
    vy = (float(y) + 0.5) / float(hh) * 2.0 - 1.0
    vig = 1.0 - prm[6] * (vx * vx * 0.6 + vy * vy * 0.4)
    cr = cr * lk * vig
    cg = cg * lk * vig
    cb = cb * lk * vig
    # The curve per channel in the wide Rec.2020 primaries (the highlights whiten as on film, without the hue
    # shifts that per-channel curves give in the narrow sRGB ones: a bright orange sky stays orange)
    wr = 0.6274 * cr + 0.3293 * cg + 0.0433 * cb
    wg = 0.0691 * cr + 0.9195 * cg + 0.0114 * cb
    wb = 0.0164 * cr + 0.0880 * cg + 0.8956 * cb
    wr = gs.min(gs.pow(wr, prm[7]) / (gs.pow(wr, prm[8]) * prm[9] + prm[10]), 1.0)
    wg = gs.min(gs.pow(wg, prm[7]) / (gs.pow(wg, prm[8]) * prm[9] + prm[10]), 1.0)
    wb = gs.min(gs.pow(wb, prm[7]) / (gs.pow(wb, prm[8]) * prm[9] + prm[10]), 1.0)
    tr = 1.6605 * wr - 0.5876 * wg - 0.0728 * wb
    tg = -0.1246 * wr + 1.1329 * wg - 0.0083 * wb
    tb = -0.0182 * wr - 0.1006 * wg + 1.1187 * wb
    # A share of the curve on the brightest channel instead, the hue kept exactly (`prm[11]`)
    peak = gs.max(gs.max(gs.max(cr, cg), cb), 1e-7)
    tp = gs.min(gs.pow(peak, prm[7]) / (gs.pow(peak, prm[8]) * prm[9] + prm[10]), 1.0) / peak
    tr = tr + (cr * tp - tr) * prm[11]
    tg = tg + (cg * tp - tg) * prm[11]
    tb = tb + (cb * tp - tb) * prm[11]
    # Cool deep shadows (display-linear: only the darkest tones, a breath of blue)
    tl = 0.2126 * tr + 0.7152 * tg + 0.0722 * tb
    sh = prm[14] * (1.0 - gs.min(tl * 8.0, 1.0))
    packed = gs.u32(4278190080)
    for c in range(3):
        f = tr
        if c == 1:
            f = tg
        elif c == 2:
            f = tb
        if c == 0:
            f = f * (1.0 - sh)
        elif c == 2:
            f = f * (1.0 + sh)
        f = gs.min(gs.max(f * prm[13], 0.0), 1.0)
        s = f * 12.92 if f <= 0.0031308 else 1.055 * gs.pow(f, 0.41666667) - 0.055
        packed = packed | (gs.u32(gs.min(s, 1.0) * 255.0 + 0.5) << gs.u32(8 * c))
    return packed
