"""Light volume of a voxel world, on the GPU: the light of glowing voxels (lamps, lava, fire) and how open each place
is to the sky (caves and the floor of a forest get darker).

A window of cells of 4 × 4 × 4 voxels follows the camera (the whole height of the world). Each frame: what each
cell emits and how much it blocks (`vl_gather`, read from the voxels), then a few steps of propagation
(`vl_spread`): a cell takes the brightest of its neighbours, dimmed by the distance and by what fills it (the light
of Minecraft, in colour and smooth); the sky light goes down without loss through open cells and sideways with a
loss. The values persist from frame to frame (the light settles over a few frames, and follows moving fire); when
the window moves, the old values are read shifted."""

import gpusync as gs


@gs.kernel
def vl_gather(
    tpl: gs.f32["lz", "ly", "lx"],
    index: gs.i32["nb"],
    mat: gs.u32["words"],
    palette: gs.f32["c256", "c8"],
    dims: gs.i32["c3"],
    origin: gs.i32["c3"],
) -> (gs.f32["lz", "ly", "lx"], gs.f32["lz", "ly", "lx"], gs.f32["lz", "ly", "lx"], gs.f32["lz", "ly", "lx"], gs.f32["lz", "ly", "lx"], gs.f32["lz", "ly", "lx"]):
    """Emission (RGB, mean over the 64 voxels of the cell of emission × hue), and how much of the cell blocks light
    crossing it along x, y and z (share of the 16 lines of 4 voxels along that axis that hold a blocking voxel: a
    wall or a roof one voxel thick blocks fully; leaves and glass count by their share). `origin`: first cell."""
    k, j, i = gs.index()
    cx = origin[0] + i
    cy = origin[1] + j
    cz = origin[2] + k
    er = 0.0
    eg = 0.0
    eb = 0.0
    bx = 0.0
    by = 0.0
    bz = 0.0
    if cx >= 0 and cy >= 0 and cz >= 0 and cx < dims[0] * 2 and cy < dims[1] * 2 and cz < dims[2] * 2:
        b = ((cz >> 1) * dims[1] + (cy >> 1)) * dims[0] + (cx >> 1)
        v = index[b]
        if v <= -2:
            m = -2 - v
            bx = palette[m, 5]
            by = palette[m, 5]
            bz = palette[m, 5]
            top = gs.max(gs.max(palette[m, 0], palette[m, 1]), gs.max(palette[m, 2], 1e-3))
            er = palette[m, 3] * palette[m, 0] / top
            eg = palette[m, 3] * palette[m, 1] / top
            eb = palette[m, 3] * palette[m, 2] / top
        elif v >= 0:
            # The cell is one octant of the brick: 4 × 4 columns of one word (4 voxels up) each
            rowx = gs.local(gs.f32, 16)
            rowy = gs.local(gs.f32, 16)
            lx0 = (cx & 1) * 4
            ly0 = (cy & 1) * 4
            half = cz & 1
            for c in range(16):
                word = mat[v * 128 + half * 64 + (ly0 + c // 4) * 8 + lx0 + c % 4]
                if word != gs.u32(0):
                    colz = 0.0
                    for q in range(4):
                        m = int((word >> gs.u32(q * 8)) & gs.u32(255))
                        if m != 0:
                            w = palette[m, 5]
                            colz = gs.max(colz, w)
                            rowx[(c // 4) * 4 + q] = gs.max(rowx[(c // 4) * 4 + q], w)
                            rowy[(c % 4) * 4 + q] = gs.max(rowy[(c % 4) * 4 + q], w)
                            if palette[m, 3] > 0.0:
                                # The colour of the glow: the hue of the material at full strength (embers are dark
                                # as a surface, bright as a light)
                                ptop = gs.max(gs.max(palette[m, 0], palette[m, 1]), gs.max(palette[m, 2], 1e-3))
                                er += palette[m, 3] * palette[m, 0] / ptop
                                eg += palette[m, 3] * palette[m, 1] / ptop
                                eb += palette[m, 3] * palette[m, 2] / ptop
                    bz += colz
            for c in range(16):
                bx += rowx[c]
                by += rowy[c]
            bx = bx / 16.0
            by = by / 16.0
            bz = bz / 16.0
            er = er / 64.0
            eg = eg / 64.0
            eb = eb / 64.0
    return er, eg, eb, bx, by, bz


@gs.kernel
def vl_spread(
    er: gs.f32["lz", "ly", "lx"],
    eg: gs.f32["lz", "ly", "lx"],
    eb: gs.f32["lz", "ly", "lx"],
    bx: gs.f32["lz", "ly", "lx"],
    by: gs.f32["lz", "ly", "lx"],
    bz: gs.f32["lz", "ly", "lx"],
    lr: gs.f32["lz", "ly", "lx"],
    lg: gs.f32["lz", "ly", "lx"],
    lb: gs.f32["lz", "ly", "lx"],
    ls: gs.f32["lz", "ly", "lx"],
    roof: gs.f32["ly", "lx"],
    shift: gs.i32["c3"],
    prm: gs.f32["c8"],
) -> (gs.f32["lz", "ly", "lx"], gs.f32["lz", "ly", "lx"], gs.f32["lz", "ly", "lx"], gs.f32["lz", "ly", "lx"]):
    """One step of propagation of the light reaching each cell (not what is left after crossing it: a face reads the
    light of the cell in front of it whole). A neighbour passes on its light times what its cells let through along
    that axis. `shift`: how far (cells) the window moved since `lr…ls` were computed. `prm`: 0 loss per cell of the
    glow, 1 sideways loss of the sky light, 2 gain of emission, 3 brightness of a lantern (0: none) at the cell `prm[4:7]`
    (x, y, z in the window), warm. `roof`: the sky light coming down into each column
    from above the window (1: open sky, 0: under the ground there)."""
    k, j, i = gs.index()
    nz = er.shape[0]
    ny = er.shape[1]
    nx = er.shape[2]
    br = 0.0
    bg = 0.0
    bb = 0.0
    sky_side = 0.0
    sky_top = 1.0
    for n in range(6):
        qi = i + shift[0]
        qj = j + shift[1]
        qk = k + shift[2]
        oi = i
        oj = j
        ok_ = k
        if n == 0:
            qi -= 1
            oi -= 1
        elif n == 1:
            qi += 1
            oi += 1
        elif n == 2:
            qj -= 1
            oj -= 1
        elif n == 3:
            qj += 1
            oj += 1
        elif n == 4:
            qk -= 1
            ok_ -= 1
        else:
            qk += 1
            ok_ += 1
        # What the neighbour lets through toward this cell (its blocking along the axis between them, this frame)
        through = 1.0
        if oi >= 0 and oj >= 0 and ok_ >= 0 and oi < nx and oj < ny and ok_ < nz:
            if n < 2:
                through = 1.0 - gs.min(bx[ok_, oj, oi], 1.0)
            elif n < 4:
                through = 1.0 - gs.min(by[ok_, oj, oi], 1.0)
            else:
                through = 1.0 - gs.min(bz[ok_, oj, oi], 1.0)
        if qi >= 0 and qj >= 0 and qk >= 0 and qi < nx and qj < ny and qk < nz:
            br = gs.max(br, lr[qk, qj, qi] * through)
            bg = gs.max(bg, lg[qk, qj, qi] * through)
            bb = gs.max(bb, lb[qk, qj, qi] * through)
            if n == 5:
                sky_top = ls[qk, qj, qi] * through
            elif n < 4:
                sky_side = gs.max(sky_side, ls[qk, qj, qi] * through)
        elif n == 5:
            sky_top = roof[j, i]
        elif n < 4:
            # Beyond the sides of the window: the sky light of the last cell seen there
            pi = gs.min(gs.max(qi, 0), nx - 1)
            pj = gs.min(gs.max(qj, 0), ny - 1)
            pk = gs.min(gs.max(qk, 0), nz - 1)
            sky_side = gs.max(sky_side, ls[pk, pj, pi] * through)
    lan = 0.0
    if prm[3] > 0.0 and i == int(prm[4]) and j == int(prm[5]) and k == int(prm[6]):
        lan = prm[3]
    out_r = gs.max(gs.max(er[k, j, i] * prm[2], br * prm[0]), lan)
    out_g = gs.max(gs.max(eg[k, j, i] * prm[2], bg * prm[0]), lan * 0.72)
    out_b = gs.max(gs.max(eb[k, j, i] * prm[2], bb * prm[0]), lan * 0.42)
    sky = gs.max(sky_top, sky_side * prm[1])
    return out_r, out_g, out_b, sky
