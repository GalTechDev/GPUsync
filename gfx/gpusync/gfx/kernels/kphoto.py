"""A camera's own blurs on an HDR image (three planes) and its distances: depth of field and motion blur
(`photo.PhotoLens`)."""

import gpusync as gs


@gs.kernel
def photo_dof(
    r: gs.f32["H", "W"], g: gs.f32["H", "W"], b: gs.f32["H", "W"], dist: gs.f32["H", "W"], prm: gs.f32["c8"]
) -> (gs.f32["H", "W"], gs.f32["H", "W"], gs.f32["H", "W"]):
    """Depth of field by gathering, each tap weighted by the share of the disc it stands for: 32 taps on a golden
    spiral inside this pixel's own circle of confusion (its blur), 16 in the ring beyond it out to the largest circle
    `prm[1]` (pixels: what a blurred neighbour spills over it). A tap counts where its own circle reaches this pixel,
    by the inverse of its circle's area (its light spread over it); what lies behind this pixel spreads over it no
    more than this pixel's own circle (a sharp subject keeps its edges against a blurred background; a blurred
    foreground spills over a sharp one). `prm`: 0 focus distance (m), 1 largest circle (radius, pixels), 2 circle at
    infinity (pixels), 3 rotation of the spiral (radians, changes each frame: the noise is averaged)."""
    j, i = gs.index()
    hh = r.shape[0]
    ww = r.shape[1]
    d0 = gs.min(dist[j, i], 1e7)
    c0 = gs.min(prm[2] * gs.abs(1.0 - prm[0] / gs.max(d0, 0.05)), prm[1])
    sr = 0.0
    sg = 0.0
    sb = 0.0
    sw = 0.0
    # The pixel itself (its area: 1)
    w0 = 1.0 / gs.max(c0 * c0, 1.0)
    sr += r[j, i] * w0
    sg += g[j, i] * w0
    sb += b[j, i] * w0
    sw += w0
    a_in = 3.14159265 * c0 * c0 / 32.0
    a_out = 3.14159265 * gs.max(prm[1] * prm[1] - c0 * c0, 0.0) / 16.0
    for k in range(48):
        rho = 0.0
        area = a_in
        if k < 32:
            rho = c0 * gs.sqrt((float(k) + 0.5) / 32.0)
        else:
            rho = gs.sqrt(c0 * c0 + (prm[1] * prm[1] - c0 * c0) * (float(k - 32) + 0.5) / 16.0)
            area = a_out
        ang = float(k) * 2.39996323 + prm[3]
        x = gs.min(gs.max(i + int(gs.floor(rho * gs.cos(ang) + 0.5)), 0), ww - 1)
        y = gs.min(gs.max(j + int(gs.floor(rho * gs.sin(ang) + 0.5)), 0), hh - 1)
        ds = gs.min(dist[y, x], 1e7)
        cs = gs.min(prm[2] * gs.abs(1.0 - prm[0] / gs.max(ds, 0.05)), prm[1])
        if ds > d0:
            cs = gs.min(cs, c0)
        cover = gs.min(gs.max(cs - rho + 1.0, 0.0), 1.0)
        if cover > 0.0 and area > 0.0:
            ws = cover / gs.max(cs * cs, 1.0) * area
            sr += r[y, x] * ws
            sg += g[y, x] * ws
            sb += b[y, x] * ws
            sw += ws
    return sr / sw, sg / sw, sb / sw


@gs.kernel
def photo_motion(
    r: gs.f32["H", "W"], g: gs.f32["H", "W"], b: gs.f32["H", "W"], dist: gs.f32["H", "W"], cam: gs.f32["c16"], prev: gs.f32["c16"],
    prm: gs.f32["c8"],
) -> (gs.f32["H", "W"], gs.f32["H", "W"], gs.f32["H", "W"]):
    """Motion blur of the camera: each pixel's point (its distance along its ray from `cam`) seen from the previous
    frame's camera `prev`; the image averaged along that way over the share `prm[0]` of a frame the shutter is open
    (at most `prm[1]` pixels), 12 taps offset by `prm[2]` (0 to 1, changes each frame). The sky (beyond 1e7 m) moves
    with the turning only."""
    j, i = gs.index()
    hh = r.shape[0]
    ww = r.shape[1]
    asp = float(ww) / float(hh)
    ax = ((float(i) + 0.5) / float(ww) * 2.0 - 1.0) * asp * cam[12]
    ay = (1.0 - (float(j) + 0.5) / float(hh) * 2.0) * cam[12]
    vx = cam[3] + cam[6] * ax + cam[9] * ay
    vy = cam[4] + cam[7] * ax + cam[10] * ay
    vz = cam[5] + cam[8] * ax + cam[11] * ay
    vn = gs.sqrt(vx * vx + vy * vy + vz * vz)
    d = dist[j, i]
    # The point (the sky: a direction, seen from the previous eye as from this one)
    px = vx / vn
    py = vy / vn
    pz = vz / vn
    if d < 1e7:
        px = cam[0] + px * d - prev[0]
        py = cam[1] + py * d - prev[1]
        pz = cam[2] + pz * d - prev[2]
    fw = px * prev[3] + py * prev[4] + pz * prev[5]
    mx = 0.0
    my = 0.0
    if fw > 1e-4:
        qx = (px * prev[6] + py * prev[7] + pz * prev[8]) / fw / (prev[12] * asp)
        qy = (px * prev[9] + py * prev[10] + pz * prev[11]) / fw / prev[12]
        mx = (float(i) + 0.5) - (qx + 1.0) * 0.5 * float(ww)
        my = (float(j) + 0.5) - (1.0 - qy) * 0.5 * float(hh)
    mx = mx * prm[0]
    my = my * prm[0]
    ml = gs.sqrt(mx * mx + my * my)
    if ml > prm[1]:
        mx = mx * prm[1] / ml
        my = my * prm[1] / ml
    sr = 0.0
    sg = 0.0
    sb = 0.0
    if ml < 0.5:
        sr = r[j, i]
        sg = g[j, i]
        sb = b[j, i]
    else:
        for k in range(12):
            t = (float(k) + prm[2]) / 12.0 - 0.5
            x = gs.min(gs.max(int(gs.floor(float(i) + 0.5 - mx * t)), 0), ww - 1)
            y = gs.min(gs.max(int(gs.floor(float(j) + 0.5 - my * t)), 0), hh - 1)
            sr += r[y, x]
            sg += g[y, x]
            sb += b[y, x]
        sr = sr / 12.0
        sg = sg / 12.0
        sb = sb / 12.0
    return sr, sg, sb
