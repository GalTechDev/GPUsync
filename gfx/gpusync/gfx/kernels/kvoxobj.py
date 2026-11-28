"""Free voxel objects, on the GPU: small blocks of voxels with their own position and rotation, not tied to the grid
of the world (tufts of grass and flowers that tilt in the wind as rigid stacks of cubes).

Everything lives in one i32 buffer `objs` (fixed point), read by `vox_render`:

    header (8)   W (window, columns), NC (cells per side), K (slots per cell), window corner x, y (voxels),
                 first cell word, first object word, words per object
    cells        NC × NC cells of 4 × 4 columns: count, lowest z, highest z (voxels), then K object ids
    objects      one record per column of the window (id = row · W + column): corner of the block (voxels × 256),
                 rotation block → world (row-major, × 65536), size (voxels), its voxels (one byte each, from the
                 bottom: stacks of one column), foot (voxel z)

A ray walks the cells it crosses (2D, within the heights they hold) and meets the blocks of each in their own frame."""

import gpusync as gs

HEADER = 8
SLOTS = 56
RECORD = 20


@gs.kernel
def obj_extract(
    cols: gs.i32["n"],
    index: gs.i32["nb"],
    mat: gs.u32["words"],
    dims: gs.i32["c3"],
    hdr: gs.i32["c8"],
) -> (gs.i32["n"], gs.i32["n"]):
    """The tuft of each column of the window: the first stack of plant voxels from the top (grass, flowers, ferns,
    clover), as `foot | height << 16` (height 0: none, at most 4) and its materials (one byte each, from the foot)."""
    q = gs.index()
    w = hdr[0]
    x = hdr[3] + q % w
    y = hdr[4] + q // w
    foot = 0
    hgt = 0
    mats = 0
    if x >= 0 and y >= 0 and x < dims[0] * 8 and y < dims[1] * 8:
        z = dims[2] * 8 - 1
        top_p = -1
        done = 0
        for it in range(600):
            if z >= 0 and done == 0:
                v = index[((z >> 3) * dims[1] + (y >> 3)) * dims[0] + (x >> 3)]
                if v == -1:
                    if top_p >= 0:
                        foot = z + 1
                        done = 1
                    else:
                        z = (z >> 3) * 8 - 1
                else:
                    m = 0
                    if v <= -2:
                        m = -2 - v
                    else:
                        word = mat[v * 128 + ((z & 7) >> 2) * 64 + (y & 7) * 8 + (x & 7)]
                        m = int((word >> gs.u32((z & 3) * 8)) & gs.u32(255))
                    if (m >= 30 and m <= 36) or m == 46:
                        if top_p < 0:
                            top_p = z
                    elif top_p >= 0:
                        foot = z + 1
                        done = 1
                    z -= 1
        if top_p >= 0:
            if done == 0:
                foot = 0
            hgt = gs.min(top_p - foot + 1, 4)
            for k in range(4):
                zk = foot + k
                if k < hgt:
                    vk = index[((zk >> 3) * dims[1] + (y >> 3)) * dims[0] + (x >> 3)]
                    mk = 0
                    if vk >= 0:
                        wk = mat[vk * 128 + ((zk & 7) >> 2) * 64 + (y & 7) * 8 + (x & 7)]
                        mk = int((wk >> gs.u32((zk & 3) * 8)) & gs.u32(255))
                    mats = mats | (mk << (8 * k))
    return foot | (hgt << 16), mats


@gs.kernel(grid="cells")
def obj_clear(cells: gs.i32["nc"], hdr: gs.i32["c8"], objs: gs.Out[gs.i32["no"]]):
    """Empties the cells (one thread each); the first also writes the header."""
    c = gs.index()
    if c == 0:
        for h in range(8):
            gs.write(objs, h, hdr[h])
    cb = hdr[5] + c * (3 + hdr[2])
    gs.write(objs, cb, 0)
    gs.write(objs, cb + 1, 1 << 30)
    gs.write(objs, cb + 2, -(1 << 30))


@gs.kernel(grid="tfoot")
def obj_tufts(
    tfoot: gs.i32["n"],
    tmat: gs.i32["n"],
    hdr: gs.i32["c8"],
    prm: gs.f32["c8"],
    objs: gs.Out[gs.i32["no"]],
):
    """Pose of each tuft this frame and its place in the cells. A tuft tilts as one rigid block around the middle of
    its foot, downwind, more in the gusts (its foot dips into the ground on the side it leans); away from the camera
    the tilt fades out (beyond, the plants of the grid stand still). `prm`: 0 time (s), 1-2 wind (m/s), 3 voxel size
    (m), 4-5 camera (m), 6 distance (m) where the tilt is gone."""
    q = gs.index()
    w = hdr[0]
    nc = hdr[1]
    kk = hdr[2]
    i = q % w
    j = q // w
    r = hdr[6] + q * hdr[7]
    fh = tfoot[q]
    hgt = fh >> 16
    foot = fh & 65535
    gs.write(objs, r + 14, hgt)
    gs.write(objs, r + 16, foot)
    if hgt > 0:
        vs = prm[3]
        wsp = gs.sqrt(prm[1] * prm[1] + prm[2] * prm[2]) + 1e-3
        wux = prm[1] / wsp
        wuy = prm[2] / wsp
        qx = hdr[3] + i
        qy = hdr[4] + j
        gx = (float(qx) + 0.5) * vs
        gy = (float(qy) + 0.5) * vs
        # Gusts: bands of wind running downwind; each tuft its own phase of flutter
        along = gx * wux + gy * wuy - prm[0] * (1.5 + 0.6 * wsp)
        across = -gx * wuy + gy * wux
        gust = gs.sin(along * 0.9 + gs.sin(across * 0.37) * 1.7) * 0.6 + 0.4 * gs.sin(along * 2.3 - across * 0.8 + prm[0] * 1.3)
        hq = gs.u32(qx) * gs.u32(73856093) ^ gs.u32(qy) * gs.u32(19349663)
        hq = (hq ^ (hq >> gs.u32(13))) * gs.u32(1274126177)
        ph = float((hq >> gs.u32(8)) & gs.u32(255)) * 0.0245
        amp = 0.12 + 0.3 * gs.min(wsp / 10.0, 1.0)
        ang = amp * (0.3 + 0.7 * gs.max(gust, 0.0)) + 0.07 * gs.sin(prm[0] * 3.5 + ph)
        if (tmat[q] & 255) == 46:
            ang = ang * 0.4
        ang = gs.min(gs.max(ang, -0.6), 0.6)
        if float(hgt) * gs.sin(gs.abs(ang)) > 1.5:
            sl = 1.5 / float(hgt)
            ang = gs.atan2(sl, gs.sqrt(1.0 - sl * sl)) * (1.0 if ang > 0.0 else -1.0)
        # Fading out with the distance from the camera (not from the edge of the window, which moves by steps)
        ex = gx - prm[4]
        ey = gy - prm[5]
        ang = ang * gs.min(gs.max((prm[6] - gs.sqrt(ex * ex + ey * ey)) / 4.0, 0.0), 1.0)
        # Rotation about the horizontal axis across the wind (Rodrigues): the top goes downwind
        kx = -wuy
        ky = wux
        sa = gs.sin(ang)
        c1 = 1.0 - gs.cos(ang)
        r00 = 1.0 - c1 * ky * ky
        r01 = c1 * kx * ky
        r02 = sa * ky
        r10 = c1 * kx * ky
        r11 = 1.0 - c1 * kx * kx
        r12 = -sa * kx
        r20 = -sa * ky
        r21 = sa * kx
        r22 = 1.0 - c1
        # Corner of the block: the pivot (middle of the foot) minus the rotated half width
        cx = float(qx) + 0.5 - 0.5 * (r00 + r01)
        cy = float(qy) + 0.5 - 0.5 * (r10 + r11)
        cz = float(foot) - 0.5 * (r20 + r21)
        gs.write(objs, r, int(gs.floor(cx * 256.0 + 0.5)))
        gs.write(objs, r + 1, int(gs.floor(cy * 256.0 + 0.5)))
        gs.write(objs, r + 2, int(gs.floor(cz * 256.0 + 0.5)))
        gs.write(objs, r + 3, int(gs.floor(r00 * 65536.0 + 0.5)))
        gs.write(objs, r + 4, int(gs.floor(r01 * 65536.0 + 0.5)))
        gs.write(objs, r + 5, int(gs.floor(r02 * 65536.0 + 0.5)))
        gs.write(objs, r + 6, int(gs.floor(r10 * 65536.0 + 0.5)))
        gs.write(objs, r + 7, int(gs.floor(r11 * 65536.0 + 0.5)))
        gs.write(objs, r + 8, int(gs.floor(r12 * 65536.0 + 0.5)))
        gs.write(objs, r + 9, int(gs.floor(r20 * 65536.0 + 0.5)))
        gs.write(objs, r + 10, int(gs.floor(r21 * 65536.0 + 0.5)))
        gs.write(objs, r + 11, int(gs.floor(r22 * 65536.0 + 0.5)))
        gs.write(objs, r + 12, 1)
        gs.write(objs, r + 13, 1)
        gs.write(objs, r + 15, tmat[q])
        # Bounds of the tilted block (its eight corners)
        lx = 1e30
        ly = 1e30
        lz = 1e30
        hx = -1e30
        hy = -1e30
        hz = -1e30
        for k in range(8):
            ea = float(k & 1)
            eb = float((k >> 1) & 1)
            ec = float(hgt) if (k & 4) != 0 else 0.0
            px = cx + r00 * ea + r01 * eb + r02 * ec
            py = cy + r10 * ea + r11 * eb + r12 * ec
            pz = cz + r20 * ea + r21 * eb + r22 * ec
            lx = gs.min(lx, px)
            ly = gs.min(ly, py)
            lz = gs.min(lz, pz)
            hx = gs.max(hx, px)
            hy = gs.max(hy, py)
            hz = gs.max(hz, pz)
        # Into the cells it overlaps (a block is narrower than a cell: two at most along each axis)
        c0x = int(gs.floor((lx - float(hdr[3])) * 0.25))
        c1x = int(gs.floor((hx - float(hdr[3])) * 0.25))
        c0y = int(gs.floor((ly - float(hdr[4])) * 0.25))
        c1y = int(gs.floor((hy - float(hdr[4])) * 0.25))
        zlo = int(gs.floor(lz))
        zhi = int(gs.ceil(hz))
        for k in range(4):
            ci = c0x + (k & 1)
            cj = c0y + (k >> 1)
            if ci <= c1x and cj <= c1y and ci >= 0 and cj >= 0 and ci < nc and cj < nc:
                cb = hdr[5] + (cj * nc + ci) * (3 + kk)
                slot = gs.atomic_add(objs, cb, 1)
                if slot < kk:
                    gs.write(objs, cb + 3 + slot, q)
                gs.atomic_min(objs, cb + 1, zlo)
                gs.atomic_max(objs, cb + 2, zhi)
