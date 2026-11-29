"""Colour grading of an HDR image to display: exposure, white balance, saturation, contrast, an ACES filmic curve
(Narkowicz's fit) and sRGB encoding; a slight vignette."""

import gpusync as gs


@gs.kernel
def grade(r: gs.f32["h", "w"], g: gs.f32["h", "w"], b: gs.f32["h", "w"], prm: gs.f32["c16"]) -> gs.u32["h", "w"]:
    """`prm`: 0 exposure, 1 saturation (1: as is), 2 contrast around middle grey (1: as is), 3-5 white balance gains
    (RGB), 6 vignette strength, 7 vibrance (the dull colours saturated more than the vivid ones), 8 split toning
    (warm lights, cool shadows), 9 glow of the lights (a soft lift of the bright parts)."""
    y, x = gs.index()
    hh = r.shape[0]
    ww = r.shape[1]
    e = prm[0]
    cr = r[y, x] * e * prm[3]
    cg = g[y, x] * e * prm[4]
    cb = b[y, x] * e * prm[5]
    lum = 0.2126 * cr + 0.7152 * cg + 0.0722 * cb
    # Vibrance: how saturated the colour already is, the less the more it gains
    mx = gs.max(gs.max(cr, cg), cb)
    mn = gs.min(gs.min(cr, cg), cb)
    sat0 = (mx - mn) / gs.max(mx, 1e-6)
    sk = prm[1] * (1.0 + prm[7] * (1.0 - sat0) * (1.0 - sat0))
    cr = gs.max(lum + (cr - lum) * sk, 0.0)
    cg = gs.max(lum + (cg - lum) * sk, 0.0)
    cb = gs.max(lum + (cb - lum) * sk, 0.0)
    # Split toning: lights toward gold, shadows toward blue (by the brightness around middle grey)
    tl = gs.min(gs.max(gs.log(gs.max(lum, 1e-6) / 0.18) * 0.35 + 0.5, 0.0), 1.0)
    # (the warm lift fades out in the brightest parts: a bright sky keeps its own colour)
    tw_ = (tl - 0.5) * (1.0 - gs.max(tl - 0.75, 0.0) * 3.0)
    cr = cr * (1.0 + prm[8] * tw_ * 1.0)
    cg = cg * (1.0 + prm[8] * tw_ * 0.35)
    cb = cb * (1.0 - prm[8] * tw_ * 0.9)
    # Contrast in log space around 0.18
    cr = 0.18 * gs.pow(cr / 0.18 + 1e-6, prm[2])
    cg = 0.18 * gs.pow(cg / 0.18 + 1e-6, prm[2])
    cb = 0.18 * gs.pow(cb / 0.18 + 1e-6, prm[2])
    vx = (float(x) + 0.5) / float(ww) * 2.0 - 1.0
    vy = (float(y) + 0.5) / float(hh) * 2.0 - 1.0
    vig = 1.0 - prm[6] * (vx * vx * 0.6 + vy * vy * 0.4)
    # The filmic curve: half per channel (bright colours whiten, as on film), half on the brightest channel with the
    # hue kept (a bright orange sky stays orange instead of turning yellow)
    pm = gs.max(gs.max(cr, cg), cb) * vig
    pf = (pm * (2.51 * pm + 0.03)) / (pm * (2.43 * pm + 0.59) + 0.14)
    pf = gs.min(gs.max(pf, 0.0), 1.0)
    pk = pf / gs.max(pm, 1e-6)
    packed = gs.u32(4278190080)
    for c in range(3):
        v = cr
        if c == 1:
            v = cg
        elif c == 2:
            v = cb
        v = v * vig
        f = (v * (2.51 * v + 0.03)) / (v * (2.43 * v + 0.59) + 0.14)
        f = gs.min(gs.max(f, 0.0), 1.0)
        f = 0.5 * f + 0.5 * gs.min(v * pk, 1.0)
        s = f * 12.92 if f <= 0.0031308 else 1.055 * gs.pow(f, 0.41666667) - 0.055
        packed = packed | (gs.u32(gs.min(s, 1.0) * 255.0 + 0.5) << gs.u32(8 * c))
    return packed
