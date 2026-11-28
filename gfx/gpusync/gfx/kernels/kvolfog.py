"""Volumetric light in the air of a voxel world: shafts of sun through the leaves, light beams into a cave mouth,
the glow of a misty morning, the shadow of a hill in the haze.

1. `vf_shadow`: a shadow map of the sun over the voxels around the camera: rays traced from above along the sun
   direction, one per texel of a grid laid across it; each texel keeps how far along the sun direction the first
   blocking voxel is (the height of the shadow caster, so to speak). Redone every few frames.
2. `vf_march`: at a quarter of the resolution, each view ray is marched up to what it sees (60 m at most), with a
   random offset per frame; at each step the shadow map tells whether the sun reaches that point; the light
   scattered toward the eye (Henyey-Greenstein) and the extinction of the air are summed.
3. `vf_compose`: upsampled with care for depth (no halo around trunks), added over the image."""

import gpusync as gs


@gs.kernel
def vf_shadow(
    tpl: gs.f32["sy", "sx"], index: gs.i32["nb"], mat: gs.u32["words"], palette: gs.f32["c256", "c8"], dims: gs.i32["c3"],
    prm: gs.f32["c16"],
) -> gs.f32["sy", "sx"]:
    """Distance (m) along the sun direction, from the plane through `prm[0:3]` (a point high above the area) to the
    first voxel that blocks light, for the texel (u, v) of the grid spanned by `prm[3:6]` and `prm[6:9]` (m per texel)
    around it. `prm`: 9-11 direction toward the sun, 12 voxel size, 13 longest walk (m)."""
    j, i = gs.index()
    sh = tpl.shape[0]
    sw = tpl.shape[1]
    vs = prm[12]
    fu = float(i) - float(sw) * 0.5 + 0.5
    fv = float(j) - float(sh) * 0.5 + 0.5
    # Start of the ray (m) and its direction: away from the sun
    sx = prm[0] + prm[3] * fu + prm[6] * fv
    sy = prm[1] + prm[4] * fu + prm[7] * fv
    sz = prm[2] + prm[5] * fu + prm[8] * fv
    dx = -prm[9]
    dy = -prm[10]
    dz = -prm[11]
    # March in steps of one voxel (simple: the map is coarse, a missed corner costs nothing)
    hit = prm[13]
    t = 0.0
    nxv = dims[0] * 8
    nyv = dims[1] * 8
    nzv = dims[2] * 8
    for it in range(1024):
        if t >= prm[13]:
            break
        px = (sx + dx * t) / vs
        py = (sy + dy * t) / vs
        pz = (sz + dz * t) / vs
        if pz < 0.0:
            break
        ix = int(gs.floor(px))
        iy = int(gs.floor(py))
        iz = int(gs.floor(pz))
        step = vs
        if ix >= 0 and iy >= 0 and iz >= 0 and ix < nxv and iy < nyv and iz < nzv:
            v = index[((iz >> 3) * dims[1] + (iy >> 3)) * dims[0] + (ix >> 3)]
            if v == -1:
                step = vs * 4.0
            else:
                m = 0
                if v <= -2:
                    m = -2 - v
                else:
                    word = mat[v * 128 + ((iz & 7) >> 2) * 64 + (iy & 7) * 8 + (ix & 7)]
                    m = int((word >> gs.u32((iz & 3) * 8)) & gs.u32(255))
                if m != 0 and palette[m, 5] > 0.5:
                    hit = t
                    break
        else:
            step = vs * 4.0
        t += step
    return hit


@gs.kernel
def vf_march(
    tpl: gs.f32["qh", "qw"], dist: gs.f32["h", "w"], shadow: gs.f32["sy", "sx"], cam: gs.f32["c16"], prm: gs.f32["c40"],
) -> (gs.f32["qh", "qw"], gs.f32["qh", "qw"], gs.f32["qh", "qw"], gs.f32["qh", "qw"]):
    """In-scattered light (RGB) and transmittance of the air along the view ray of each quarter-resolution pixel.
    `prm`: 0-15 the shadow map (0-2 its origin point, 3-5 / 6-8 its axes, 9-11 sun direction), 16 density (1/m) at
    the ground level `prm[17]`, 18 its height scale (m), 19-21 sun irradiance, 22-24 sky radiance, 25 anisotropy,
    26 steps, 27 frame (random offset), 28 farthest (m), 29 voxel size, 30 banks of mist (0: even fog, 1: banks with
    clear air between), 31-32 where the frame's origin is in the land drifting with the wind (m)."""
    y, x = gs.index()
    qh = tpl.shape[0]
    qw = tpl.shape[1]
    hh = dist.shape[0]
    ww = dist.shape[1]
    # The nearest of the four full pixels under this one (thin trunks keep their shafts)
    d = 1e30
    for c in range(4):
        sy_ = gs.min(y * (hh // qh) + c // 2, hh - 1)
        sx_ = gs.min(x * (ww // qw) + c % 2, ww - 1)
        d = gs.min(d, dist[sy_, sx_])
    ax = ((float(x) + 0.5) / float(qw) * 2.0 - 1.0) * float(ww) / float(hh) * cam[12]
    ay = (1.0 - (float(y) + 0.5) / float(qh) * 2.0) * cam[12]
    dx = cam[3] + cam[6] * ax + cam[9] * ay
    dy = cam[4] + cam[7] * ax + cam[10] * ay
    dz = cam[5] + cam[8] * ax + cam[11] * ay
    dn = gs.sqrt(dx * dx + dy * dy + dz * dz)
    dx = dx / dn
    dy = dy / dn
    dz = dz / dn
    tmax = gs.min(d, prm[28])
    n = int(prm[26])
    hs = gs.u32(x) * gs.u32(1973) + gs.u32(y) * gs.u32(9277) + gs.u32(int(prm[27])) * gs.u32(26699)
    hs = (hs ^ (hs >> gs.u32(16))) * gs.u32(2246822519)
    hs = hs ^ (hs >> gs.u32(13))
    jit = float(hs & gs.u32(1023)) / 1024.0
    cs = dx * prm[9] + dy * prm[10] + dz * prm[11]
    g = prm[25]
    phase = (1.0 - g * g) / (12.566371 * gs.pow(gs.max(1.0 + g * g - 2.0 * g * cs, 1e-4), 1.5))
    # The two axes of the map, normalised, and their lengths (m per texel)
    la = gs.sqrt(prm[3] * prm[3] + prm[4] * prm[4] + prm[5] * prm[5])
    lb = gs.sqrt(prm[6] * prm[6] + prm[7] * prm[7] + prm[8] * prm[8])
    sh = shadow.shape[0]
    sw = shadow.shape[1]
    trans = 1.0
    acc_r = 0.0
    acc_g = 0.0
    acc_b = 0.0
    seg = tmax / float(n)
    for k in range(64):
        if k >= n:
            break
        t = (float(k) + jit) * seg
        px = cam[0] + dx * t
        py = cam[1] + dy * t
        pz = cam[2] + dz * t
        dens = prm[16] * gs.exp(-gs.max(pz - prm[17], 0.0) / prm[18])
        if prm[30] > 0.0:
            # Banks of mist: value noise of 30 m across and 8 m high, in the coordinates of the land drifting with
            # the wind (`prm[31:33]`: where this frame's origin is in it), denser in the banks, clear air between
            # them as `prm[30]` (0: even) grows
            nx_ = (px + prm[31]) / 30.0
            ny_ = (py + prm[32]) / 30.0
            nz_ = pz / 8.0
            ix_ = int(gs.floor(nx_))
            iy_ = int(gs.floor(ny_))
            iz_ = int(gs.floor(nz_))
            ux_ = nx_ - float(ix_)
            uy_ = ny_ - float(iy_)
            uz_ = nz_ - float(iz_)
            ux_ = ux_ * ux_ * (3.0 - 2.0 * ux_)
            uy_ = uy_ * uy_ * (3.0 - 2.0 * uy_)
            uz_ = uz_ * uz_ * (3.0 - 2.0 * uz_)
            nv = 0.0
            for c in range(8):
                hb_ = gs.u32(ix_ + c % 2) * gs.u32(374761393) + gs.u32(iy_ + (c // 2) % 2) * gs.u32(668265263) + gs.u32(iz_ + c // 4) * gs.u32(2147483647)
                hb_ = (hb_ ^ (hb_ >> gs.u32(13))) * gs.u32(1274126177)
                hb_ = hb_ ^ (hb_ >> gs.u32(16))
                wv_ = (ux_ if c % 2 == 1 else 1.0 - ux_) * (uy_ if (c // 2) % 2 == 1 else 1.0 - uy_) * (uz_ if c // 4 == 1 else 1.0 - uz_)
                nv += float(hb_ & gs.u32(65535)) / 65535.0 * wv_
            patch = gs.min(gs.max(0.5 + (nv - 0.5) * 3.0, 0.0), 1.6)
            dens = dens * (1.0 - prm[30] + prm[30] * patch)
        # Lit by the sun? Position in the map, and distance along the sun from its plane
        rx = px - prm[0]
        ry = py - prm[1]
        rz = pz - prm[2]
        along = -(rx * prm[9] + ry * prm[10] + rz * prm[11])
        u = (rx * prm[3] + ry * prm[4] + rz * prm[5]) / (la * la) + float(sw) * 0.5 - 0.5
        v = (rx * prm[6] + ry * prm[7] + rz * prm[8]) / (lb * lb) + float(sh) * 0.5 - 0.5
        lit = 1.0
        iu = int(gs.floor(u + 0.5))
        iv = int(gs.floor(v + 0.5))
        if iu >= 0 and iv >= 0 and iu < sw and iv < sh:
            if along > shadow[iv, iu] + prm[29]:
                lit = 0.0
        step_t = gs.exp(-dens * seg)
        # Energy-conserving step: what is scattered over this segment
        s_amount = (1.0 - step_t) * trans
        acc_r += s_amount * (prm[19] * phase * lit + prm[22])
        acc_g += s_amount * (prm[20] * phase * lit + prm[23])
        acc_b += s_amount * (prm[21] * phase * lit + prm[24])
        trans = trans * step_t
    return acc_r, acc_g, acc_b, trans


@gs.kernel
def vf_compose(
    r: gs.f32["h", "w"], g: gs.f32["h", "w"], b: gs.f32["h", "w"], dist: gs.f32["h", "w"],
    sr: gs.f32["qh", "qw"], sg: gs.f32["qh", "qw"], sb: gs.f32["qh", "qw"], st: gs.f32["qh", "qw"], qd: gs.f32["qh", "qw"],
) -> (gs.f32["h", "w"], gs.f32["h", "w"], gs.f32["h", "w"]):
    """The image seen through the air: bilinear among the quarter-resolution samples of a similar depth."""
    y, x = gs.index()
    hh = r.shape[0]
    ww = r.shape[1]
    qh = sr.shape[0]
    qw = sr.shape[1]
    u = gs.min(gs.max((float(x) + 0.5) * float(qw) / float(ww) - 0.5, 0.0), float(qw) - 1.001)
    v = gs.min(gs.max((float(y) + 0.5) * float(qh) / float(hh) - 0.5, 0.0), float(qh) - 1.001)
    iu = int(u)
    iv = int(v)
    fu = u - float(iu)
    fv = v - float(iv)
    d = gs.min(dist[y, x], 1e5)
    wsum = 0.0
    ar = 0.0
    ag = 0.0
    ab = 0.0
    at = 0.0
    for c in range(4):
        cu = iu + c % 2
        cv = iv + c // 2
        w = (fu if c % 2 == 1 else 1.0 - fu) * (fv if c // 2 == 1 else 1.0 - fv)
        dq = gs.min(qd[cv, cu], 1e5)
        w = w * gs.exp(-gs.abs(dq - d) / (0.1 * d + 0.3)) + 1e-5
        wsum += w
        ar += sr[cv, cu] * w
        ag += sg[cv, cu] * w
        ab += sb[cv, cu] * w
        at += st[cv, cu] * w
    ar = ar / wsum
    ag = ag / wsum
    ab = ab / wsum
    at = at / wsum
    return r[y, x] * at + ar, g[y, x] * at + ag, b[y, x] * at + ab


@gs.kernel
def vf_depth(tpl: gs.f32["qh", "qw"], dist: gs.f32["h", "w"]) -> gs.f32["qh", "qw"]:
    """The depth of each quarter-resolution sample (the nearest of its four full pixels), for the upsampling."""
    y, x = gs.index()
    qh = tpl.shape[0]
    qw = tpl.shape[1]
    hh = dist.shape[0]
    ww = dist.shape[1]
    d = 1e30
    for c in range(4):
        sy_ = gs.min(y * (hh // qh) + c // 2, hh - 1)
        sx_ = gs.min(x * (ww // qw) + c % 2, ww - 1)
        d = gs.min(d, dist[sy_, sx_])
    return d
