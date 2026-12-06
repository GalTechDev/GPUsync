"""Weather over a voxel world, on the GPU: rain and snow falling around the camera, snow cover and wet ground per
column, and an overcast deck of stratus in the sky.

The falling drops and flakes have no state: drop `i` starts at a hashed point of a box around the camera and moves with
the wind and its fall speed; its position at time `t` is wrapped into the box. A drop below the top of its column (under
a roof, a tree) is not drawn. Rain is drawn as short streaks (the motion blur of 1/50 s), snow as small flakes."""

import gpusync as gs


@gs.kernel
def wx_top(tpl: gs.f32["ny", "nx"], index: gs.i32["nb"], mat: gs.u32["words"], dims: gs.i32["c3"], vs: gs.f32) -> gs.f32["ny", "nx"]:
    """Top of each column of voxels (m): what the sky sees first (roofs, crowns of trees included)."""
    j, i = gs.index()
    z = dims[2] * 8 - 1
    found = 0
    for it in range(600):
        if z < 0 or found != 0:
            break
        v = index[((z >> 3) * dims[1] + (j >> 3)) * dims[0] + (i >> 3)]
        if v == -1:
            z = (z >> 3) * 8 - 1
        elif v <= -2:
            found = 1
        else:
            word = mat[v * 128 + ((z & 7) >> 2) * 64 + (j & 7) * 8 + (i & 7)]
            if ((word >> gs.u32((z & 3) * 8)) & gs.u32(255)) != gs.u32(0):
                found = 1
            else:
                z -= 1
    return float(z + 1) * vs if found != 0 else 0.0


@gs.kernel
def wx_cover(snow: gs.f32["ny", "nx"], wet: gs.f32["ny", "nx"], water: gs.f32["ny", "nx"], prm: gs.f32["c8"]) -> (gs.f32["ny", "nx"], gs.f32["ny", "nx"]):
    """Snow depth (m) and wetness (0 to 1) of the top of each column after `prm[0]` game seconds: snowfall `prm[1]`
    (m of snow per s), melt `prm[2]` (m/s), rain `prm[3]` (wetting per s), drying `prm[4]` (per s). Where there is
    water, no snow and fully wet, marked 2 (under water: the land leaves its gloss and the sun's glint to the water's
    surface)."""
    j, i = gs.index()
    dt = prm[0]
    s = gs.max(snow[j, i] + (prm[1] - prm[2]) * dt, 0.0)
    w = wet[j, i] + prm[3] * dt * (1.0 - wet[j, i]) - prm[4] * dt * wet[j, i]
    # Melt water wets the ground
    if prm[2] > 0.0 and snow[j, i] > 0.0:
        w = w + prm[2] * dt * 200.0
    w = gs.min(gs.max(w, 0.0), 1.0)
    if water[j, i] > 0.004:
        s = 0.0
        w = 2.0
    return gs.min(s, 2.0), w


@gs.kernel(grid="drops")
def wx_precip(
    drops: gs.i32["n"],
    dist: gs.f32["H", "W"],
    top: gs.f32["ny", "nx"],
    cam: gs.f32["c16"],
    prm: gs.f32["c16"],
    acc: gs.Out[gs.f32["h", "w"]],
):
    """Rain streaks or snowflakes added into `acc` (half resolution), in front of the scene (`dist`). `prm`: 0 time
    (s), 1 snow (0 / 1), 2-3 wind (m/s), 4 fall speed (m/s), 5 size of the box around the camera (m), 6 its height,
    7 voxel size (m), 8 streak exposure (s), 9 share of the drops drawn (intensity)."""
    d = gs.index()
    hs = gs.u32(d) * gs.u32(2654435761)
    hs = (hs ^ (hs >> gs.u32(15))) * gs.u32(2246822519)
    hs = hs ^ (hs >> gs.u32(13))
    if float(hs & gs.u32(65535)) / 65536.0 < prm[9]:
        hh = acc.shape[0]
        ww = acc.shape[1]
        side = prm[5]
        tall = prm[6]
        r1 = float((hs >> gs.u32(16)) & gs.u32(1023)) / 1024.0
        h2 = (hs ^ (hs >> gs.u32(7))) * gs.u32(374761393)
        r2 = float(h2 & gs.u32(1023)) / 1024.0
        r3 = float((h2 >> gs.u32(10)) & gs.u32(1023)) / 1024.0
        r4 = float((h2 >> gs.u32(20)) & gs.u32(1023)) / 1024.0
        t = prm[0]
        fall = prm[4] * (0.8 + 0.4 * r4)
        vx = prm[2]
        vy = prm[3]
        vz = -fall
        px = r1 * side + vx * t
        py = r2 * side + vy * t
        pz = r3 * tall + vz * t
        if prm[1] > 0.5:
            # Flakes flutter
            px += 0.25 * gs.sin(t * (1.3 + r4) + r1 * 40.0)
            py += 0.25 * gs.cos(t * (1.1 + r3) + r2 * 40.0)
        # Into the box around the camera
        px = cam[0] - side * 0.5 + (px - (cam[0] - side * 0.5)) - side * gs.floor((px - (cam[0] - side * 0.5)) / side)
        py = cam[1] - side * 0.5 + (py - (cam[1] - side * 0.5)) - side * gs.floor((py - (cam[1] - side * 0.5)) / side)
        pz = cam[2] - tall * 0.4 + (pz - (cam[2] - tall * 0.4)) - tall * gs.floor((pz - (cam[2] - tall * 0.4)) / tall)
        ci = int(px / prm[7])
        cj = int(py / prm[7])
        visible = 1
        if ci >= 0 and cj >= 0 and ci < top.shape[1] and cj < top.shape[0]:
            if pz < top[cj, ci]:
                visible = 0
        if visible != 0:
            # The two ends of the streak, on the screen
            ex = prm[8]
            if prm[1] > 0.5:
                ex = 0.0
            aspect = float(ww) / float(hh)
            fx0 = 0.0
            fy0 = 0.0
            fx1 = 0.0
            fy1 = 0.0
            z0 = 0.0
            ok = 1
            for e in range(2):
                qx = px - cam[0] - vx * ex * float(e)
                qy = py - cam[1] - vy * ex * float(e)
                qz = pz - cam[2] - vz * ex * float(e)
                zf = qx * cam[3] + qy * cam[4] + qz * cam[5]
                if zf < 0.2:
                    ok = 0
                sx = ((qx * cam[6] + qy * cam[7] + qz * cam[8]) / gs.max(zf, 0.2) / (aspect * cam[12]) + 1.0) * 0.5 * float(ww)
                sy = (1.0 - (qx * cam[9] + qy * cam[10] + qz * cam[11]) / gs.max(zf, 0.2) / cam[12]) * 0.5 * float(hh)
                if e == 0:
                    fx0 = sx
                    fy0 = sy
                    z0 = gs.sqrt(qx * qx + qy * qy + qz * qz)
                else:
                    fx1 = sx
                    fy1 = sy
            if ok != 0:
                length = gs.max(gs.abs(fx1 - fx0), gs.abs(fy1 - fy0))
                n = gs.min(int(length) + 1, 24)
                # Nearer drops are brighter and wider (a drop of 2 mm seen at z0 metres)
                weight = gs.min(1.5 / gs.max(z0, 0.5), 1.0) / float(n)
                if prm[1] > 0.5:
                    weight = gs.min(2.5 / gs.max(z0, 0.5), 1.5)
                for k in range(24):
                    if k < n:
                        f = float(k) / float(gs.max(n - 1, 1))
                        x = int(fx0 + (fx1 - fx0) * f)
                        y = int(fy0 + (fy1 - fy0) * f)
                        if x >= 0 and y >= 0 and x < ww and y < hh:
                            if dist[gs.min(y * 2, dist.shape[0] - 1), gs.min(x * 2, dist.shape[1] - 1)] > z0:
                                gs.atomic_add(acc, (y, x), weight)


@gs.kernel
def wx_compose(
    r: gs.f32["H", "W"], g: gs.f32["H", "W"], b: gs.f32["H", "W"], dist: gs.f32["H", "W"], acc: gs.f32["h", "w"],
    cam: gs.f32["c16"], prm: gs.f32["c16"],
) -> (gs.f32["H", "W"], gs.f32["H", "W"], gs.f32["H", "W"]):
    """The image under the weather: the overcast deck in the sky, then the falling rain or snow. `prm`: 0 cover of the
    deck (0 to 1), 1-3 its radiance from below, 4 time (s), 5-6 its drift (m/s), 7 height of its base (m), 8-10 radiance
    of the drops (rain: a little of the sky; snow: lit flakes), 11 snow (0 / 1), 12 dimming of the whole scene by the
    rain veil."""
    py, px = gs.index()
    hh = r.shape[0]
    ww = r.shape[1]
    out_r = r[py, px]
    out_g = g[py, px]
    out_b = b[py, px]
    if prm[0] > 0.0 and dist[py, px] > 1e29:
        # Under a deck the whole sky turns grey, the horizon too
        veil = gs.min(prm[0] * 0.85, 1.0)
        out_r = out_r * (1.0 - veil) + prm[1] * 0.9 * veil
        out_g = out_g * (1.0 - veil) + prm[2] * 0.9 * veil
        out_b = out_b * (1.0 - veil) + prm[3] * 0.9 * veil
        ax = ((float(px) + 0.5) / float(ww) * 2.0 - 1.0) * float(ww) / float(hh) * cam[12]
        ay = (1.0 - (float(py) + 0.5) / float(hh) * 2.0) * cam[12]
        dx = cam[3] + cam[6] * ax + cam[9] * ay
        dy = cam[4] + cam[7] * ax + cam[10] * ay
        dz = cam[5] + cam[8] * ax + cam[11] * ay
        dn = gs.sqrt(dx * dx + dy * dy + dz * dz)
        dz = dz / dn
        if dz > 0.0:
            t = (prm[7] - cam[2]) / dz
            wx = (cam[0] + dx / dn * t + prm[5] * prm[4]) / 900.0
            wy = (cam[1] + dy / dn * t + prm[6] * prm[4]) / 900.0
            # Value noise, five octaves: thick and thin parts of the deck
            nsum = 0.0
            amp = 0.5
            for o in range(5):
                gx = int(gs.floor(wx))
                gy = int(gs.floor(wy))
                fx = wx - float(gx)
                fy = wy - float(gy)
                fx = fx * fx * (3.0 - 2.0 * fx)
                fy = fy * fy * (3.0 - 2.0 * fy)
                v00 = 0.0
                v10 = 0.0
                v01 = 0.0
                v11 = 0.0
                for c in range(4):
                    hq = gs.u32(gx + c % 2) * gs.u32(73856093) ^ gs.u32(gy + c // 2) * gs.u32(19349663) ^ gs.u32(o * 7919)
                    hq = (hq ^ (hq >> gs.u32(13))) * gs.u32(1274126177)
                    val = float((hq >> gs.u32(8)) & gs.u32(1023)) / 1023.0
                    if c == 0:
                        v00 = val
                    elif c == 1:
                        v10 = val
                    elif c == 2:
                        v01 = val
                    else:
                        v11 = val
                nsum += amp * ((v00 * (1.0 - fx) + v10 * fx) * (1.0 - fy) + (v01 * (1.0 - fx) + v11 * fx) * fy)
                wx = wx * 2.1 + 3.7
                wy = wy * 2.1 - 1.3
                amp *= 0.5
            density = gs.min(gs.max((nsum - (1.0 - prm[0]) * 0.9) * 4.0, 0.0), 1.0)
            # Fades into the haze at the horizon
            density = density * gs.min(dz * 6.0, 1.0)
            shade = 0.55 + 0.6 * (1.0 - nsum)
            out_r = out_r * (1.0 - density) + prm[1] * shade * density
            out_g = out_g * (1.0 - density) + prm[2] * shade * density
            out_b = out_b * (1.0 - density) + prm[3] * shade * density
    if prm[12] > 0.0:
        out_r = out_r * (1.0 - prm[12]) + prm[8] * prm[12] * 0.5
        out_g = out_g * (1.0 - prm[12]) + prm[9] * prm[12] * 0.5
        out_b = out_b * (1.0 - prm[12]) + prm[10] * prm[12] * 0.5
    a = acc[gs.min(py // 2, acc.shape[0] - 1), gs.min(px // 2, acc.shape[1] - 1)]
    if a > 0.0:
        k = gs.min(a, 1.0)
        if prm[11] > 0.5:
            out_r = out_r * (1.0 - k) + prm[8] * k
            out_g = out_g * (1.0 - k) + prm[9] * k
            out_b = out_b * (1.0 - k) + prm[10] * k
        else:
            out_r += prm[8] * k
            out_g += prm[9] * k
            out_b += prm[10] * k
    return out_r, out_g, out_b
