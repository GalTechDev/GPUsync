"""Physics of the voxels, on the GPU, inside active boxes (around edits): sand and gravel fall and slide, unsupported
blocks collapse, fire spreads and burns out.

Each box is a block of whole bricks, all stored for the time it lives (a voxel may fall into a brick that was air).
A step: copy the box (`vs_snapshot`, one byte per voxel read once), propagate the support (`vs_support`, a few
iterations), then move voxels (`vs_fall`, one thread per column, writing the world in place), then burn (`vs_fire`).

Rules per material (`rules[m]`): 0 kind (0 air, 1 solid, 2 granular, 3 burning), 1 span (how many voxels it can
reach sideways from a support: 3 m of stone, 60 cm of dirt), 2 material it becomes when it catches fire (0: not
flammable), 3 material left when it has burnt (0: air).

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
def vs_support(snap: gs.i32["sz", "sy", "sx"], sup: gs.i32["sz", "sy", "sx"], rules: gs.i32["c256", "c4"], lo: gs.i32["c3"]) -> gs.i32["sz", "sy", "sx"]:
    """One iteration of the support (see the module). A neighbour outside the box counts as supported if solid."""
    k, j, i = gs.index()
    sz = snap.shape[0]
    sy = snap.shape[1]
    sx = snap.shape[2]
    m = snap[k, j, i]
    s = 0
    if m != 0:
        kind = rules[m, 0]
        # Resting on something: its support, at no cost (a column is as well held as its foot)
        best = UNSUPPORTED
        if lo[2] + k == 0 or k == 0:
            best = 0
        else:
            mb = snap[k - 1, j, i]
            if mb != 0:
                best = sup[k - 1, j, i]
        if kind != GRANULAR and best > 0:
            # Sideways or hanging: one more than the neighbour
            for n in range(5):
                qi = i
                qj = j
                qk = k
                if n == 0:
                    qi = i - 1
                elif n == 1:
                    qi = i + 1
                elif n == 2:
                    qj = j - 1
                elif n == 3:
                    qj = j + 1
                else:
                    qk = k + 1
                if qi < 0 or qj < 0 or qk < 0 or qi >= sx or qj >= sy or qk >= sz:
                    # Outside the box: the world there is taken as standing
                    best = gs.min(best, 1)
                else:
                    mn = snap[qk, qj, qi]
                    if mn != 0 and rules[mn, 0] != GRANULAR:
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
    rules: gs.i32["c256", "c4"],
    prm: gs.i32["c4"],
    mat: gs.Out[gs.u32["words"]],
    sup: gs.Out[gs.i32["sz", "sy", "sx"]],
    moved: gs.Out[gs.i32[1]],
):
    """One pass of falls and slides, one thread per column of the box; half the columns work (`prm[0]`: axis 0 / 1
    and direction ±1 of the slides, in `prm[1]`), so that a column receiving a slide is never moving itself. From the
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
    # Sources: one column in two, the parity changing from pass to pass (`prm[3]`)
    side = 1 - (coord + prm[3]) % 2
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
                if below_now == 0:
                    if kind == GRANULAR:
                        falls = 1
                    else:
                        # Read through an atomic: `sup` is changed in place by this pass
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
                elif kind == GRANULAR and open_side != 0:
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
    rules: gs.i32["c256", "c4"],
    prm: gs.f32["c8"],
    mat: gs.Out[gs.u32["words"]],
    moved: gs.Out[gs.i32[1]],
    parts: gs.Out[gs.f32["np", "c8"]],
    counter: gs.Out[gs.i32[1]],
):
    """Fire, one thread per voxel of the box: a burning voxel burns out (`prm[1]` per step: it leaves `rules[m, 3]`),
    lights its flammable neighbours (`prm[2]` per step, upward three times as often), and throws flames and smoke
    (particles of kind −250 and −251 in the water pool). `prm`: 0 seed, 3 voxel size, 4 pool size, 5 spark chance."""
    k, j, i = gs.index()
    m = snap[k, j, i]
    if m != 0 and rules[m, 0] == BURNING:
        gs.atomic_add(moved, 0, 1)
        sz = snap.shape[0]
        sy = snap.shape[1]
        sx = snap.shape[2]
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
    rules: gs.i32["c256", "c4"],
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
