"""Physics of the voxels, on the GPU, inside active boxes (around edits): sand and gravel fall and slide, unsupported
blocks collapse, fire spreads and burns out.

Each box is a block of whole bricks, all stored for the time it lives (a voxel may fall into a brick that was air).
A step: copy the box (`vs_snapshot`, one byte per voxel read once), propagate the support (`vs_support`, a few
iterations), then move voxels (`vs_fall`, one thread per column, writing the world in place), then burn (`vs_fire`).

Rules per material (`rules[m]`): 0 kind (0 air, 1 solid, 2 granular, 3 burning), 1 span (how many voxels it can
reach sideways from a support: 3 m of stone, 60 cm of dirt), 2 material it becomes when it catches fire (0: not
flammable), 3 material left when it has burnt (0: air), 4 rank (0 foliage, 1 the rest).

Support (`sup`): a distance to the ground. Resting on a voxel costs nothing (a column is as well held as its foot);
holding to a neighbour sideways, or hanging from the one above, costs one; beyond the span of its material, 255:
unsupported, it falls. A floating chunk only holds to itself: around such a loop the values climb at each iteration. Started at 0
everywhere, the iterations only raise it (shortest paths from below), so nothing falls before the support is known."""

import gpusync as gs

AIR, SOLID, GRANULAR, BURNING = 0, 1, 2, 3
UNSUPPORTED = 255


@gs.kernel
def vs_snapshot(
    tpl: gs.i32["sz", "sy", "sx"], index: gs.i32["nb"], mat: gs.u32["words"], dims: gs.i32["c3"], lo: gs.i32["c3"]
) -> gs.i32["sz", "sy", "sx"]:
    """Materials of the box (voxel `lo` + (x, y, z)); outside the world: 0."""
    k, j, i = gs.index()
    x = lo[0] + i
    y = lo[1] + j
    z = lo[2] + k
    m = 0
    if x >= 0 and y >= 0 and z >= 0 and x < dims[0] * 8 and y < dims[1] * 8 and z < dims[2] * 8:
        v = index[((z >> 3) * dims[1] + (y >> 3)) * dims[0] + (x >> 3)]
        if v <= -2:
            m = -2 - v
        elif v >= 0:
            word = mat[v * 128 + ((z & 7) >> 2) * 64 + (y & 7) * 8 + (x & 7)]
            m = int((word >> gs.u32((z & 3) * 8)) & gs.u32(255))
    return m


@gs.kernel
def vs_support(snap: gs.i32["sz", "sy", "sx"], sup: gs.i32["sz", "sy", "sx"], rules: gs.i32["c256", "c8"], lo: gs.i32["c3"]) -> gs.i32["sz", "sy", "sx"]:
    """One iteration of the support (see the module). A voxel holds only to voxels of its rank or above
    (`rules[m, 4]`: foliage 0, the rest 1): leaves hang from wood, never wood from leaves. Foliage also holds by an
    edge or a corner (crowns are not always joined face to face). Outside the box, the world is taken as standing for
    the rank 1 (a cave roof, a bridge going on), not for foliage (a crown cut by the box)."""
    k, j, i = gs.index()
    sz = snap.shape[0]
    sy = snap.shape[1]
    sx = snap.shape[2]
    m = snap[k, j, i]
    s = 0
    if m != 0:
        kind = rules[m, 0]
        rank = rules[m, 4]
        # Resting on something of its rank or above: its support, at no cost (a column is as well held as its foot)
        best = UNSUPPORTED
        if lo[2] + k == 0 or k == 0:
            best = 0
        else:
            mb = snap[k - 1, j, i]
            # Resting on anything solid holds (a log on a bush stays); holding sideways needs the same rank
            if mb != 0 and rules[mb, 0] != GRANULAR:
                best = sup[k - 1, j, i]
        if kind != GRANULAR and best > 0:
            # Sideways or hanging: one more than the neighbour (faces; for foliage, edges and corners too)
            count = 27 if rank == 0 else 5
            for n in range(27):
                if n >= count:
                    break
                # Rank 1: the four sides and above; foliage: the 26 around (minus below, already seen)
                oi = n % 3 - 1
                oj = (n // 3) % 3 - 1
                ok_ = n // 9 - 1
                if rank != 0:
                    oi = -1 if n == 0 else (1 if n == 1 else 0)
                    oj = -1 if n == 2 else (1 if n == 3 else 0)
                    ok_ = 1 if n == 4 else 0
                faces = gs.abs(oi) + gs.abs(oj) + gs.abs(ok_)
                if faces > 0 and not (faces == 1 and ok_ < 0):
                    qi = i + oi
                    qj = j + oj
                    qk = k + ok_
                    if qi < 0 or qj < 0 or qk < 0 or qi >= sx or qj >= sy or qk >= sz:
                        if rank > 0:
                            best = gs.min(best, 1)
                    else:
                        mn = snap[qk, qj, qi]
                        if mn != 0 and rules[mn, 0] != GRANULAR and rules[mn, 4] >= rank:
                            best = gs.min(best, sup[qk, qj, qi] + 1)
        s = best
        if s > rules[m, 1] and kind != GRANULAR:
            s = UNSUPPORTED
        s = gs.min(s, UNSUPPORTED)
    return s


@gs.kernel(grid="cols")
def vs_fall(
    cols: gs.i32["sy", "sx"],
    snap: gs.i32["sz", "sy", "sx"],
    index: gs.i32["nb"],
    dims: gs.i32["c3"],
    lo: gs.i32["c3"],
    rules: gs.i32["c256", "c8"],
    prm: gs.i32["c8"],
    mat: gs.Out[gs.u32["words"]],
    sup: gs.Out[gs.i32["sz", "sy", "sx"]],
    moved: gs.Out[gs.i32[1]],
):
    """One pass of falls or of slides, one thread per column of the box (`prm[0]`: axis 0 / 1 and direction ±1 of the
    slides, in `prm[1]`; `prm[4]`: 0 falls, 1 slides). From the
    bottom up: a granular voxel or an unsupported one with air below falls one voxel; a granular voxel resting on
    something slides down one step toward the neighbour column when that side is open (repose angle of 45°).
    `prm[2]`: random seed, `prm[3]`: parity of the source columns. `moved[0]`: voxels moved."""
    j, i = gs.index()
    sz = snap.shape[0]
    sy = snap.shape[1]
    sx = snap.shape[2]
    axis = prm[0]
    step = prm[1]
    coord = i if axis == 0 else j
    # Falls (`prm[4]` = 0): every column, each moving only its own voxels. Slides (1): one column in two, the parity
    # changing from pass to pass (`prm[3]`), so that a column receiving a slide is not moving itself
    side = 1 - (coord + prm[3]) % 2
    if prm[4] == 0:
        side = 1
    if side != 0:
        ti = i + (step if axis == 0 else 0)
        tj = j + (step if axis == 1 else 0)
        x = lo[0] + i
        y = lo[1] + j
        open_side = 1 if ti >= 0 and tj >= 0 and ti < sx and tj < sy else 0
        below_now = 1  # material now below the voxel looked at, after this pass's moves
        for k in range(512):
            if k >= sz:
                break
            m = snap[k, j, i]
            here = m
            if m != 0 and k > 0:
                kind = rules[m, 0]
                falls = 0
                if below_now == 0 and prm[4] == 0:
                    if kind == GRANULAR:
                        falls = 1
                    elif prm[5] == 0:
                        # Read through an atomic: `sup` is changed in place by this pass (with rigid bodies, `prm[5]`
                        # = 1, unsupported solids leave as a whole instead)
                        cur = gs.atomic_or(sup, (k, j, i), 0)
                        if cur == UNSUPPORTED:
                            falls = 1
                if falls != 0:
                    # Down one voxel, in the same column (the words of a column belong to this thread)
                    z = lo[2] + k
                    b0 = ((z >> 3) * dims[1] + (y >> 3)) * dims[0] + (x >> 3)
                    b1 = (((z - 1) >> 3) * dims[1] + (y >> 3)) * dims[0] + (x >> 3)
                    w0 = index[b0] * 128 + ((z & 7) >> 2) * 64 + (y & 7) * 8 + (x & 7)
                    w1 = index[b1] * 128 + (((z - 1) & 7) >> 2) * 64 + (y & 7) * 8 + (x & 7)
                    gs.atomic_and(mat, w0, ~(gs.u32(255) << gs.u32((z & 3) * 8)))
                    gs.atomic_and(mat, w1, ~(gs.u32(255) << gs.u32(((z - 1) & 3) * 8)))
                    gs.atomic_or(mat, w1, gs.u32(m) << gs.u32(((z - 1) & 3) * 8))
                    gs.write(sup, (k - 1, j, i), UNSUPPORTED if kind != GRANULAR else 0)
                    gs.write(sup, (k, j, i), 0)
                    gs.atomic_add(moved, 0, 1)
                    here = 0
                elif kind == GRANULAR and open_side != 0 and prm[4] == 1:
                    if snap[k, tj, ti] == 0 and snap[k - 1, tj, ti] == 0:
                        hs = gs.u32(x * 7919 + k) * gs.u32(2654435761) ^ gs.u32(y) * gs.u32(2246822519) ^ gs.u32(prm[2])
                        hs = (hs ^ (hs >> gs.u32(15))) * gs.u32(2246822519)
                        hs = hs ^ (hs >> gs.u32(13))
                        if (hs & gs.u32(255)) < gs.u32(150):
                            z = lo[2] + k
                            tx = lo[0] + ti
                            ty = lo[1] + tj
                            b0 = ((z >> 3) * dims[1] + (y >> 3)) * dims[0] + (x >> 3)
                            b1 = (((z - 1) >> 3) * dims[1] + (ty >> 3)) * dims[0] + (tx >> 3)
                            w0 = index[b0] * 128 + ((z & 7) >> 2) * 64 + (y & 7) * 8 + (x & 7)
                            w1 = index[b1] * 128 + (((z - 1) & 7) >> 2) * 64 + (ty & 7) * 8 + (tx & 7)
                            gs.atomic_and(mat, w0, ~(gs.u32(255) << gs.u32((z & 3) * 8)))
                            gs.atomic_or(mat, w1, gs.u32(m) << gs.u32(((z - 1) & 3) * 8))
                            gs.write(sup, (k, j, i), 0)
                            gs.atomic_add(moved, 0, 1)
                            here = 0
            below_now = here


@gs.kernel(grid="snap")
def vs_fire(
    snap: gs.i32["sz", "sy", "sx"],
    index: gs.i32["nb"],
    dims: gs.i32["c3"],
    lo: gs.i32["c3"],
    rules: gs.i32["c256", "c8"],
    prm: gs.f32["c8"],
    mat: gs.Out[gs.u32["words"]],
    moved: gs.Out[gs.i32[2]],
    parts: gs.Out[gs.f32["np", "c8"]],
    counter: gs.Out[gs.i32[1]],
):
    """Fire, one thread per voxel of the box: a burning voxel burns out (`prm[1]` per step: it leaves `rules[m, 3]`),
    lights its flammable neighbours (`prm[2]` per step, upward three times as often), and throws flames and smoke
    (particles of kind −250 and −251 in the water pool). `prm`: 0 seed, 3 voxel size, 4 pool size, 5 spark chance."""
    k, j, i = gs.index()
    m = snap[k, j, i]
    if m != 0 and rules[m, 0] == BURNING:
        sz = snap.shape[0]
        sy = snap.shape[1]
        sx = snap.shape[2]
        # Something burns (bit 0); bits 1-6: it burns within two voxels of a face of the box (-x, +x, -y, +y, -z, +z),
        # so that the host opens the box beyond (fire does not stop at the edge of a box)
        flags = 1
        if i < 2:
            flags = flags | 2
        if i >= sx - 2:
            flags = flags | 4
        if j < 2:
            flags = flags | 8
        if j >= sy - 2:
            flags = flags | 16
        if k < 2:
            flags = flags | 32
        if k >= sz - 2:
            flags = flags | 64
        gs.atomic_or(moved, 1, flags)
        x = lo[0] + i
        y = lo[1] + j
        z = lo[2] + k
        hs = gs.u32(x * 7919 + z) * gs.u32(2654435761) ^ gs.u32(y) * gs.u32(2246822519) ^ gs.u32(int(prm[0]))
        hs = (hs ^ (hs >> gs.u32(15))) * gs.u32(2246822519)
        hs = hs ^ (hs >> gs.u32(13))
        r0 = float(hs & gs.u32(65535)) / 65536.0
        if r0 < prm[1]:
            w = index[((z >> 3) * dims[1] + (y >> 3)) * dims[0] + (x >> 3)] * 128 + ((z & 7) >> 2) * 64 + (y & 7) * 8 + (x & 7)
            gs.atomic_and(mat, w, ~(gs.u32(255) << gs.u32((z & 3) * 8)))
            gs.atomic_or(mat, w, gs.u32(rules[m, 3]) << gs.u32((z & 3) * 8))
            gs.atomic_add(moved, 0, 1)
        for n in range(6):
            hs = (hs ^ (hs >> gs.u32(16))) * gs.u32(2246822519) + gs.u32(n * 374761393)
            hs = hs ^ (hs >> gs.u32(13))
            rn = float(hs & gs.u32(65535)) / 65536.0
            qi = i
            qj = j
            qk = k
            chance = prm[2]
            if n == 0:
                qi = i - 1
            elif n == 1:
                qi = i + 1
            elif n == 2:
                qj = j - 1
            elif n == 3:
                qj = j + 1
            elif n == 4:
                qk = k - 1
                chance = prm[2] * 0.5
            else:
                qk = k + 1
                chance = prm[2] * 3.0
            if rn < chance and qi >= 0 and qj >= 0 and qk >= 0 and qi < sx and qj < sy and qk < sz:
                mn = snap[qk, qj, qi]
                if mn != 0 and rules[mn, 2] != 0:
                    nx_ = lo[0] + qi
                    ny_ = lo[1] + qj
                    nz_ = lo[2] + qk
                    wn = index[((nz_ >> 3) * dims[1] + (ny_ >> 3)) * dims[0] + (nx_ >> 3)] * 128 + ((nz_ & 7) >> 2) * 64 + (ny_ & 7) * 8 + (nx_ & 7)
                    gs.atomic_and(mat, wn, ~(gs.u32(255) << gs.u32((nz_ & 3) * 8)))
                    gs.atomic_or(mat, wn, gs.u32(rules[mn, 2]) << gs.u32((nz_ & 3) * 8))
        # Flames and smoke from a burning voxel open above
        above = 1
        if k + 1 < sz:
            above = snap[k + 1, j, i]
        else:
            above = 0
        hs = (hs ^ (hs >> gs.u32(15))) * gs.u32(2654435761)
        rs = float(hs & gs.u32(65535)) / 65536.0
        if above == 0 and rs < prm[5]:
            ticket = gs.atomic_add(counter, 0, 1)
            slot = ticket & (int(prm[4]) - 1)
            vs = prm[3]
            r1 = float((hs >> gs.u32(16)) & gs.u32(255)) / 255.0 - 0.5
            r2 = float((hs >> gs.u32(24)) & gs.u32(255)) / 255.0 - 0.5
            smoke = rs < prm[5] * 0.3
            gs.write(parts, (slot, 0), (float(x) + 0.5 + r1) * vs)
            gs.write(parts, (slot, 1), (float(y) + 0.5 + r2) * vs)
            gs.write(parts, (slot, 2), (float(z) + 1.0) * vs)
            gs.write(parts, (slot, 3), r1 * 0.3)
            gs.write(parts, (slot, 4), r2 * 0.3)
            gs.write(parts, (slot, 5), 0.4 if smoke else 0.8)
            gs.write(parts, (slot, 6), 4.0 if smoke else 0.5 + 0.4 * (r1 + 0.5))
            gs.write(parts, (slot, 7), -251.0 if smoke else -250.0)


@gs.kernel(grid="snap")
def vs_ignite(
    snap: gs.i32["sz", "sy", "sx"],
    index: gs.i32["nb"],
    dims: gs.i32["c3"],
    lo: gs.i32["c3"],
    rules: gs.i32["c256", "c8"],
    prm: gs.f32["c8"],
    mat: gs.Out[gs.u32["words"]],
):
    """Sets fire to the flammable voxels within the sphere `prm[0:3]` (voxels), radius `prm[3]`, each with the chance
    `prm[4]` (seed `prm[5]`)."""
    k, j, i = gs.index()
    m = snap[k, j, i]
    if m != 0 and rules[m, 2] != 0:
        x = lo[0] + i
        y = lo[1] + j
        z = lo[2] + k
        ex = float(x) + 0.5 - prm[0]
        ey = float(y) + 0.5 - prm[1]
        ez = float(z) + 0.5 - prm[2]
        if ex * ex + ey * ey + ez * ez <= prm[3] * prm[3]:
            hs = gs.u32(x * 7919 + z) * gs.u32(2654435761) ^ gs.u32(y) * gs.u32(2246822519) ^ gs.u32(int(prm[5]))
            hs = (hs ^ (hs >> gs.u32(15))) * gs.u32(2246822519)
            hs = hs ^ (hs >> gs.u32(13))
            if float(hs & gs.u32(65535)) / 65536.0 < prm[4]:
                w = index[((z >> 3) * dims[1] + (y >> 3)) * dims[0] + (x >> 3)] * 128 + ((z & 7) >> 2) * 64 + (y & 7) * 8 + (x & 7)
                gs.atomic_and(mat, w, ~(gs.u32(255) << gs.u32((z & 3) * 8)))
                gs.atomic_or(mat, w, gs.u32(rules[m, 2]) << gs.u32((z & 3) * 8))


@gs.kernel(grid="snap")
def vs_loose(snap: gs.i32["sz", "sy", "sx"], sup: gs.i32["sz", "sy", "sx"], rules: gs.i32["c256", "c8"], count: gs.Out[gs.i32[1]]):
    """Solid voxels (not granular) found unsupported: they will leave as rigid bodies."""
    k, j, i = gs.index()
    m = snap[k, j, i]
    if m != 0 and rules[m, 0] != GRANULAR and sup[k, j, i] >= UNSUPPORTED:
        gs.atomic_add(count, 0, 1)


@gs.kernel(grid="cells")
def vb_raster(
    cells: gs.i32["az", "ay", "ax"],
    grid: gs.i32["gz", "gy", "gx"],
    index: gs.i32["nb"],
    dims: gs.i32["c3"],
    lo: gs.i32["c3"],
    prm: gs.f32["c16"],
    mat: gs.Out[gs.u32["words"]],
    written: gs.Out[gs.i32["nw"]],
    wcount: gs.Out[gs.i32[1]],
):
    """A rigid body written into the world (or cleared from it: `prm[15]` = 1), one thread per voxel of its bounding
    box in the world (corner `lo`): the centre of the voxel taken back into the body (`prm`: 0-8 rotation body →
    world, row-major, 9-11 centre of mass in the world (m), 12-14 centre of mass in the body's grid (voxels), 15 voxel
    size (m), negative to clear) and the body's voxel there, if any, written (or air). Bricks must be stored."""
    k, j, i = gs.index()
    x = lo[0] + i
    y = lo[1] + j
    z = lo[2] + k
    if x >= 0 and y >= 0 and z >= 0 and x < dims[0] * 8 and y < dims[1] * 8 and z < dims[2] * 8:
        vs = prm[15] if prm[15] > 0.0 else -prm[15]
        px = (float(x) + 0.5) * vs - prm[9]
        py = (float(y) + 0.5) * vs - prm[10]
        pz = (float(z) + 0.5) * vs - prm[11]
        # Rᵀ (p − c): into the body
        qx = (prm[0] * px + prm[3] * py + prm[6] * pz) / vs + prm[12]
        qy = (prm[1] * px + prm[4] * py + prm[7] * pz) / vs + prm[13]
        qz = (prm[2] * px + prm[5] * py + prm[8] * pz) / vs + prm[14]
        gx = int(gs.floor(qx))
        gy = int(gs.floor(qy))
        gz = int(gs.floor(qz))
        if gx >= 0 and gy >= 0 and gz >= 0 and gx < grid.shape[2] and gy < grid.shape[1] and gz < grid.shape[0]:
            m = grid[gz, gy, gx]
            if m != 0:
                slot = index[((z >> 3) * dims[1] + (y >> 3)) * dims[0] + (x >> 3)]
                if slot >= 0:
                    w = slot * 128 + ((z & 7) >> 2) * 64 + (y & 7) * 8 + (x & 7)
                    old = gs.atomic_or(mat, w, gs.u32(0))
                    cur = int((old >> gs.u32((z & 3) * 8)) & gs.u32(255))
                    # Written only into air (where the body sank into the ground, the ground stays), and listed:
                    # the body is cleared from exactly those voxels
                    if cur == 0:
                        gs.atomic_or(mat, w, gs.u32(m) << gs.u32((z & 3) * 8))
                        ticket = gs.atomic_add(wcount, 0, 1)
                        if ticket < written.shape[0]:
                            gs.write(written, ticket, w * 4 + (z & 3))


@gs.kernel(grid="written")
def vb_unwrite(written: gs.i32["nw"], mat: gs.Out[gs.u32["words"]]):
    """Clears the voxels a body wrote (`written`: word × 4 + byte, −1 unused)."""
    i = gs.index()
    e = written[i]
    if e >= 0:
        gs.atomic_and(mat, e // 4, ~(gs.u32(255) << gs.u32((e % 4) * 8)))
