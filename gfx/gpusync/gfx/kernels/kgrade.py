"""Colour grading of an HDR image to display: exposure, white balance, saturation, contrast, an ACES filmic curve
(Narkowicz's fit) and sRGB encoding; a slight vignette."""

import gpusync as gs


@gs.kernel
def grade(r: gs.f32["h", "w"], g: gs.f32["h", "w"], b: gs.f32["h", "w"], prm: gs.f32["c8"]) -> gs.u32["h", "w"]:
    """`prm`: 0 exposure, 1 saturation (1: as is), 2 contrast around middle grey (1: as is), 3-5 white balance gains
    (RGB), 6 vignette strength."""
    y, x = gs.index()
    hh = r.shape[0]
    ww = r.shape[1]
    e = prm[0]
    cr = r[y, x] * e * prm[3]
    cg = g[y, x] * e * prm[4]
    cb = b[y, x] * e * prm[5]
    lum = 0.2126 * cr + 0.7152 * cg + 0.0722 * cb
    cr = gs.max(lum + (cr - lum) * prm[1], 0.0)
    cg = gs.max(lum + (cg - lum) * prm[1], 0.0)
    cb = gs.max(lum + (cb - lum) * prm[1], 0.0)
    # Contrast in log space around 0.18
    cr = 0.18 * gs.pow(cr / 0.18 + 1e-6, prm[2])
    cg = 0.18 * gs.pow(cg / 0.18 + 1e-6, prm[2])
    cb = 0.18 * gs.pow(cb / 0.18 + 1e-6, prm[2])
    vx = (float(x) + 0.5) / float(ww) * 2.0 - 1.0
    vy = (float(y) + 0.5) / float(hh) * 2.0 - 1.0
    vig = 1.0 - prm[6] * (vx * vx * 0.6 + vy * vy * 0.4)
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
        s = f * 12.92 if f <= 0.0031308 else 1.055 * gs.pow(f, 0.41666667) - 0.055
        packed = packed | (gs.u32(gs.min(s, 1.0) * 255.0 + 0.5) << gs.u32(8 * c))
    return packed
