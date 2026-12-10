"""Water of a voxel world, on the GPU: a shallow-water layer over the terrain, spray particles, and the optics of a
smooth surface.

The water is a depth `h` per column of voxels (`ny × nx`, one cell per voxel column) resting on the ground `g` (top
of the highest voxel that stops water; trunks and foliage let it through). It flows by the virtual pipe model
(O'Brien & Hodgins 1995, Mei et al. 2007): each cell keeps four outflows, driven by the difference of water level with
its neighbours. Falls over a ledge and poured water are particles (`vw_particles`), which give their volume back to
the layer where they land. The surface is drawn smooth (bilinear between cells), with ripples, Fresnel reflection of
the sky and the sun, refraction toward the terrain already rendered, absorption, caustics and foam."""

import gpusync as gs

# Materials water flows through: air, wood (trunks), leaves, pine needles, plants (30-36)
WOOD, LEAVES, PINE = 6, 7, 22


@gs.kernel
def vw_ground(
    tpl: gs.f32["ny", "nx"],
    index: gs.i32["nb"],
    mat: gs.u32["words"],
    dims: gs.i32["c3"],
    ground: gs.f32["ny", "nx"],
    depth: gs.f32["ny", "nx"],
    ceiling: gs.f32["ny", "nx"],
    prm: gs.f32["c4"],
) -> gs.f32["ny", "nx"]:
    """Ground under the water (m): top of a voxel that stops water. `prm`: 0 voxel size (m), 1 full (1: the highest one,
    searched from the top of the world, at generation; 0: an update), 2 margin above the water searched (m), 3 wet
    depth. In an update, a wet cell (or a dry one with no water beside it) keeps its ground but for voxels dug from
    it or piled on it: the bed of a lake stays the bed, whatever caves run under it, and the floor of a flooded tunnel
    stays the floor under its roof. A dry cell beside water is searched from the level of that water down; when that
    meets rock at once, its ground is the floor of the hollow open to the water under it, if there is one: water
    enters tunnels and caves, one cell per pass (and a bridge over a lake is not its bottom). A cell that has just
    come into a moved world (depth -1) is searched from the top. `ceiling`: `vw_ceiling` (water under pressure in a
    full tunnel stands no higher than its roof)."""
    j, i = gs.index()
    ny = ground.shape[0]
    nx = ground.shape[1]
    vs = prm[0]
    nzv = dims[2] * 8
    z = nzv - 1
    up = 0
    floor_near = 1e9
    wet_near = -1e9
    if prm[1] < 0.5 and depth[j, i] > -0.5:
        if depth[j, i] <= prm[3]:
            for n in range(9):
                qi = gs.min(gs.max(i + n % 3 - 1, 0), nx - 1)
                qj = gs.min(gs.max(j + n // 3 - 1, 0), ny - 1)
                if depth[qj, qi] > prm[3]:
                    wet_near = gs.max(wet_near, gs.min(ground[qj, qi] + depth[qj, qi], ceiling[qj, qi]))
                    floor_near = gs.min(floor_near, ground[qj, qi])
        if wet_near > -1e8:
            z = gs.min(int((wet_near + prm[2]) / vs), nzv - 1)
        else:
            # From its own ground: up through what was piled on it, or down where it was dug
            z = int(ground[j, i] / vs + 0.5)
            up = 1
            if z > nzv - 1:
                z = nzv - 1
                up = 0
    found = 0
    for it in range(1200):
        if z < 0 or found != 0:
            break
        b = ((z >> 3) * dims[1] + (j >> 3)) * dims[0] + (i >> 3)
        v = index[b]
        m = 0
        if v <= -2:
            m = -2 - v
        elif v >= 0:
            word = mat[v * 128 + ((z & 7) >> 2) * 64 + (j & 7) * 8 + (i & 7)]
            m = int((word >> gs.u32((z & 3) * 8)) & gs.u32(255))
        stops = 0
        if m != 0 and m != WOOD and m != LEAVES and m != PINE and (m < 30 or m > 50 or m == 47):
            stops = 1
        if up == 1:
            if stops == 0:
                up = 0
                z -= 1
            else:
                z = ((z >> 3) + 1) * 8 if v < 0 else z + 1
                if z > nzv - 1:
                    z = nzv - 1
                    found = 1
        elif stops == 1:
            found = 1
        elif v < 0:
            z = (z >> 3) * 8 - 1
        else:
            z -= 1
    # A dry cell whose ground stands above the water beside it: is it open at that water's floor (a tunnel or a cave
    # mouth under a roof, maybe under water)? Then its ground is the floor of that opening. (Ground under the water's
    # level is reached from above: what may run under it is not open there)
    if found != 0 and floor_near < 1e8 and float(z + 1) * vs > gs.max(wet_near, floor_near + 0.15):
        zf = int((floor_near + 0.05) / vs)
        if zf >= 0 and zf < nzv:
            bf = ((zf >> 3) * dims[1] + (j >> 3)) * dims[0] + (i >> 3)
            vf = index[bf]
            mf = 0
            if vf <= -2:
                mf = -2 - vf
            elif vf >= 0:
                wf = mat[vf * 128 + ((zf & 7) >> 2) * 64 + (j & 7) * 8 + (i & 7)]
                mf = int((wf >> gs.u32((zf & 3) * 8)) & gs.u32(255))
            if mf == 0 or mf == WOOD or mf == LEAVES or mf == PINE or (mf >= 30 and mf <= 50 and mf != 47):
                z = zf
                found = 0
    for it in range(600):
        if z < 0 or found != 0:
            break
        b = ((z >> 3) * dims[1] + (j >> 3)) * dims[0] + (i >> 3)
        v = index[b]
        if v == -1:
            z = (z >> 3) * 8 - 1
        elif v <= -2:
            m = -2 - v
            if m != WOOD and m != LEAVES and m != PINE and (m < 30 or m > 50 or m == 47):
                found = 1
            else:
                z = (z >> 3) * 8 - 1
        else:
            word = mat[v * 128 + ((z & 7) >> 2) * 64 + (j & 7) * 8 + (i & 7)]
            m = int((word >> gs.u32((z & 3) * 8)) & gs.u32(255))
            if m != 0 and m != WOOD and m != LEAVES and m != PINE and (m < 30 or m > 50 or m == 47):
                found = 1
            else:
                z -= 1
    return float(z + 1) * vs if found != 0 else 0.0


@gs.kernel
def vw_ceiling(
    ground: gs.f32["ny", "nx"], depth: gs.f32["ny", "nx"], index: gs.i32["nb"], mat: gs.u32["words"], dims: gs.i32["c3"], prm: gs.f32["c4"]
) -> gs.f32["ny", "nx"]:
    """Bottom (m) of the first voxel that stops water above the ground of each wet cell and of those beside one: the
    roof of a tunnel or a cave; 1e4 in the open (nothing within 12 m) and away from the water. `prm`: 0 voxel size
    (m), 3 wet depth."""
    j, i = gs.index()
    ny = ground.shape[0]
    nx = ground.shape[1]
    nzv = dims[2] * 8
    near = 0
    for n in range(9):
        qi = gs.min(gs.max(i + n % 3 - 1, 0), nx - 1)
        qj = gs.min(gs.max(j + n // 3 - 1, 0), ny - 1)
        if depth[qj, qi] > prm[3]:
            near = 1
    c = 1e4
    if near == 1:
        z0 = int(ground[j, i] / prm[0] + 0.5)
        z = z0
        for it in range(121):
            if z > nzv - 1 or z > z0 + 120:
                break
            v = index[((z >> 3) * dims[1] + (j >> 3)) * dims[0] + (i >> 3)]
            m = 0
            if v <= -2:
                m = -2 - v
            elif v >= 0:
                word = mat[v * 128 + ((z & 7) >> 2) * 64 + (j & 7) * 8 + (i & 7)]
                m = int((word >> gs.u32((z & 3) * 8)) & gs.u32(255))
            if m != 0 and m != WOOD and m != LEAVES and m != PINE and (m < 30 or m > 50 or m == 47):
                c = float(z) * prm[0]
                break
            z = ((z >> 3) + 1) * 8 if v < 0 else z + 1
    return c


@gs.kernel
def vw_flux(
    h: gs.f32["ny", "nx"],
    g: gs.f32["ny", "nx"],
    fl: gs.f32["ny", "nx"],
    fr: gs.f32["ny", "nx"],
    fd: gs.f32["ny", "nx"],
    fu: gs.f32["ny", "nx"],
    ceiling: gs.f32["ny", "nx"],
    prm: gs.f32["c8"],
) -> (gs.f32["ny", "nx"], gs.f32["ny", "nx"], gs.f32["ny", "nx"], gs.f32["ny", "nx"]):
    """Outflows (m³/s) toward x-1, x+1, y-1, y+1: accelerated by the difference of level, scaled down so that a cell
    never gives more than it holds. Walls at the edges of the world, and between two cells whose open heights (from the
    ground to `ceiling`) do not meet: rock lies between a cave and the lake over it. `prm`: 0 time step, 1 gravity, 2 cell size,
    3 damping per step."""
    j, i = gs.index()
    ny = h.shape[0]
    nx = h.shape[1]
    dt = prm[0]
    l = prm[2]
    k = dt * prm[1] * l
    s = g[j, i] + h[j, i]
    # (half a centimetre: the rounding of the levels)
    lo = g[j, i] + 0.005
    hi = ceiling[j, i] - 0.005
    a = 0.0
    b = 0.0
    c = 0.0
    d = 0.0
    if i > 0 and g[j, i - 1] < hi and ceiling[j, i - 1] > lo:
        a = gs.max(fl[j, i] * prm[3] + k * (s - g[j, i - 1] - h[j, i - 1]), 0.0)
    if i < nx - 1 and g[j, i + 1] < hi and ceiling[j, i + 1] > lo:
        b = gs.max(fr[j, i] * prm[3] + k * (s - g[j, i + 1] - h[j, i + 1]), 0.0)
    if j > 0 and g[j - 1, i] < hi and ceiling[j - 1, i] > lo:
        c = gs.max(fd[j, i] * prm[3] + k * (s - g[j - 1, i] - h[j - 1, i]), 0.0)
    if j < ny - 1 and g[j + 1, i] < hi and ceiling[j + 1, i] > lo:
        d = gs.max(fu[j, i] * prm[3] + k * (s - g[j + 1, i] - h[j + 1, i]), 0.0)
    total = (a + b + c + d) * dt
    scale = 1.0
    if total > 0.0:
        scale = gs.min(h[j, i] * l * l / total, 1.0)
    return a * scale, b * scale, c * scale, d * scale


@gs.kernel
def vw_depth(
    h: gs.f32["ny", "nx"],
    fl: gs.f32["ny", "nx"],
    fr: gs.f32["ny", "nx"],
    fd: gs.f32["ny", "nx"],
    fu: gs.f32["ny", "nx"],
    dv: gs.f32["ny", "nx"],
    g: gs.f32["ny", "nx"],
    src: gs.f32["ny", "nx"],
    prm: gs.f32["c16"],
) -> (gs.f32["ny", "nx"], gs.f32["ny", "nx"], gs.f32["ny", "nx"]):
    """New depth (inflows − outflows, plus the volume `dv` × `prm[4]` brought by particles) and the velocity of the
    water (m/s, x and y). `prm`: 0 time step, 2 cell size, 4 share of `dv` to add, 6 rain (m/s), 7 infiltration of
    thin films (m/s), 8 evaporation of deeper water (m/s), 9 sea level (m) held at the edges of the world. `src`:
    springs (m³/s per cell)."""
    j, i = gs.index()
    ny = h.shape[0]
    nx = h.shape[1]
    dt = prm[0]
    l = prm[2]
    inflow = 0.0
    from_left = 0.0
    from_right = 0.0
    from_down = 0.0
    from_up = 0.0
    if i > 0:
        from_left = fr[j, i - 1]
    if i < nx - 1:
        from_right = fl[j, i + 1]
    if j > 0:
        from_down = fu[j - 1, i]
    if j < ny - 1:
        from_up = fd[j + 1, i]
    inflow = from_left + from_right + from_down + from_up
    outflow = fl[j, i] + fr[j, i] + fd[j, i] + fu[j, i]
    old = h[j, i]
    nh = gs.max(old + dt * (inflow - outflow + src[j, i]) / (l * l) + dv[j, i] * prm[4] / (l * l) + prm[6] * dt, 0.0)
    # A thin film soaks into the ground (lakes keep their water)
    if nh < 0.03:
        nh = gs.max(nh - prm[7] * dt, 0.0)
    else:
        nh = gs.max(nh - prm[8] * dt, 0.0)
    # The edge of the world opens on the sea: above its level, water runs out there
    if (i == 0 or j == 0 or i == nx - 1 or j == ny - 1) and g[j, i] < prm[9]:
        nh = gs.min(nh, prm[9] - g[j, i])
    mean = gs.max(0.5 * (old + nh), 0.02)
    vx = 0.5 * (from_left - fl[j, i] + fr[j, i] - from_right) / (l * mean)
    vy = 0.5 * (from_down - fd[j, i] + fu[j, i] - from_up) / (l * mean)
    vx = gs.min(gs.max(vx, -6.0), 6.0)
    vy = gs.min(gs.max(vy, -6.0), 6.0)
    return nh, vx, vy


@gs.kernel
def vw_surface(h: gs.f32["ny", "nx"], g: gs.f32["ny", "nx"], ceiling: gs.f32["ny", "nx"], prm: gs.f32["c8"]) -> gs.f32["ny", "nx"]:
    """Level of the surface to draw (m): ground + depth where there is water (more than `prm[5]`); a dry cell next to
    the water takes the highest level of its wet neighbours (the shore is then cut by the terrain, not by the grid);
    -1e4 elsewhere. Never above the roof of a full tunnel (`ceiling`)."""
    j, i = gs.index()
    ny = h.shape[0]
    nx = h.shape[1]
    wet = prm[5]
    s = -1e4
    if h[j, i] > wet:
        s = gs.min(g[j, i] + h[j, i], ceiling[j, i])
    else:
        for k in range(8):
            oi = -1
            oj = -1
            if k == 1:
                oi = 0
            elif k == 2:
                oi = 1
            elif k == 3:
                oj = 0
            elif k == 4:
                oi = 1
                oj = 0
            elif k == 5:
                oj = 1
            elif k == 6:
                oi = 0
                oj = 1
            elif k == 7:
                oi = 1
                oj = 1
            qi = i + oi
            qj = j + oj
            if qi >= 0 and qj >= 0 and qi < nx and qj < ny:
                if h[qj, qi] > wet:
                    s = gs.max(s, gs.min(g[qj, qi] + h[qj, qi], ceiling[qj, qi]))
        if s > -1e3:
            # Never above the cell's own ground when that is lower (a pit beside the lake: no hanging lip)
            s = gs.min(s, g[j, i])
    return s


@gs.kernel
def vw_tiles(tpl: gs.f32["ty", "tx"], srf: gs.f32["ny", "nx"], size: gs.i32) -> gs.f32["ty", "tx"]:
    """Highest surface of each tile of `size` × `size` cells, one more cell around (the surface between two cells
    belongs to both): rays skip the tiles they pass over."""
    j, i = gs.index()
    ny = srf.shape[0]
    nx = srf.shape[1]
    top = -1e4
    for b in range(18):
        y = gs.min(gs.max(j * size + b - 1, 0), ny - 1)
        for a in range(18):
            x = gs.min(gs.max(i * size + a - 1, 0), nx - 1)
            top = gs.max(top, srf[y, x])
    return top


@gs.kernel(grid=("n",))
def vw_particles(
    state: gs.f32["n", "c8"],
    h: gs.f32["ny", "nx"],
    g: gs.f32["ny", "nx"],
    srf: gs.f32["ny", "nx"],
    index: gs.i32["nb"],
    mat: gs.u32["words"],
    dims: gs.i32["c3"],
    prm: gs.f32["c8"],
    new: gs.Out[gs.f32["n", "c8"]],
    dv: gs.Out[gs.f32["ny", "nx"]],
):
    """One step of the water particles (x, y, z, vx, vy, vz, life, volume): gravity, air drag; a particle that meets
    the water or the ground gives its volume to the cell above which it was. `prm`: 0 time step, 1 cell size, 2 voxel
    size, 3 gravity, 4 drag (1/s), 5 wet depth."""
    p = gs.index()
    life = state[p, 6]
    if life > 0.0:
        dt = prm[0]
        l = prm[1]
        vs = prm[2]
        ny = h.shape[0]
        nx = h.shape[1]
        x = state[p, 0]
        y = state[p, 1]
        z = state[p, 2]
        # Kind: water (volume ≥ 0), debris of material −volume, flame (−250), smoke (−251)
        kind = 0
        if state[p, 7] < 0.0:
            kind = int(-state[p, 7] + 0.5)
        lift = -prm[3]
        dragk = prm[4]
        if kind == 250:
            lift = 5.0
            dragk = 2.5
        elif kind == 251:
            lift = 2.0 * (0.9 - state[p, 5])
            dragk = 0.6
        drag = gs.max(1.0 - dragk * dt, 0.0)
        vx = state[p, 3] * drag
        vy = state[p, 4] * drag
        vz = (state[p, 5] + lift * dt) * drag
        oi = gs.min(gs.max(int(x / l), 0), nx - 1)
        oj = gs.min(gs.max(int(y / l), 0), ny - 1)
        x += vx * dt
        y += vy * dt
        z += vz * dt
        life -= dt
        landed = 0
        ci = int(gs.floor(x / l))
        cj = int(gs.floor(y / l))
        if ci < 0 or cj < 0 or ci >= nx or cj >= ny:
            landed = 1
        elif kind >= 250:
            landed = 0
        else:
            if h[cj, ci] > prm[5] and z < srf[cj, ci]:
                landed = 1
                oi = ci
                oj = cj
            elif z < g[cj, ci]:
                landed = 1
            else:
                xi = int(gs.floor(x / vs))
                yi = int(gs.floor(y / vs))
                zi = int(gs.floor(z / vs))
                if zi >= 0 and zi < dims[2] * 8:
                    v = index[((zi >> 3) * dims[1] + (yi >> 3)) * dims[0] + (xi >> 3)]
                    m = 0
                    if v <= -2:
                        m = -2 - v
                    elif v >= 0:
                        word = mat[v * 128 + ((zi & 7) >> 2) * 64 + (yi & 7) * 8 + (xi & 7)]
                        m = int((word >> gs.u32((zi & 3) * 8)) & gs.u32(255))
                    if m != 0 and m != WOOD and m != LEAVES and m != PINE and (m < 30 or m > 50 or m == 47):
                        landed = 1
        if landed == 0 and life <= 0.0:
            landed = 1
        if landed == 1 and state[p, 7] > 0.0:
            gs.atomic_add(dv, (oj, oi), state[p, 7])
        if landed != 0:
            life = 0.0
        gs.write(new, (p, 0), x)
        gs.write(new, (p, 1), y)
        gs.write(new, (p, 2), z)
        gs.write(new, (p, 3), vx)
        gs.write(new, (p, 4), vy)
        gs.write(new, (p, 5), vz)
        gs.write(new, (p, 6), life)
        gs.write(new, (p, 7), state[p, 7])
    else:
        gs.write(new, (p, 6), 0.0)


@gs.kernel(grid=("ny", "nx"))
def vw_spawn(
    h: gs.f32["ny", "nx"],
    g: gs.f32["ny", "nx"],
    fl: gs.f32["ny", "nx"],
    fr: gs.f32["ny", "nx"],
    fd: gs.f32["ny", "nx"],
    fu: gs.f32["ny", "nx"],
    prm: gs.f32["c8"],
    new: gs.Out[gs.f32["np", "c8"]],
    counter: gs.Out[gs.i32[1]],
):
    """Spray where water pours over a ledge (outflow toward a neighbour more than `prm[2]` lower): particles without
    volume (the layer still carries the water), thrown with the flow. `prm`: 0 cell size, 1 frame seed, 2 least drop
    (m), 3 particles per m³/s, 4 pool size, 5 wet depth."""
    j, i = gs.index()
    ny = h.shape[0]
    nx = h.shape[1]
    if h[j, i] > prm[5]:
        l = prm[0]
        for k in range(4):
            f = fl[j, i]
            oi = -1
            oj = 0
            if k == 1:
                f = fr[j, i]
                oi = 1
            elif k == 2:
                f = fd[j, i]
                oi = 0
                oj = -1
            elif k == 3:
                f = fu[j, i]
                oi = 0
                oj = 1
            qi = i + oi
            qj = j + oj
            if f > 1e-5 and qi >= 0 and qj >= 0 and qi < nx and qj < ny:
                drop = g[j, i] + h[j, i] - g[qj, qi] - h[qj, qi]
                if drop > prm[2]:
                    hs = gs.u32(i * 7919 + k) * gs.u32(2654435761) ^ gs.u32(j) * gs.u32(2246822519) ^ gs.u32(int(prm[1]))
                    hs = (hs ^ (hs >> gs.u32(15))) * gs.u32(2246822519)
                    hs = hs ^ (hs >> gs.u32(13))
                    chance = float(hs & gs.u32(65535)) / 65536.0
                    if chance < gs.min(f * prm[3], 0.6):
                        ticket = gs.atomic_add(counter, 0, 1)
                        slot = ticket & (int(prm[4]) - 1)
                        r1 = float((hs >> gs.u32(16)) & gs.u32(255)) / 255.0 - 0.5
                        r2 = float((hs >> gs.u32(24)) & gs.u32(255)) / 255.0 - 0.5
                        speed = f / (l * gs.max(h[j, i], 0.02))
                        speed = gs.min(gs.max(speed, 0.3), 4.0)
                        gs.write(new, (slot, 0), (float(i) + 0.5 + 0.5 * float(oi) + r1 * float(1 - gs.abs(oi))) * l)
                        gs.write(new, (slot, 1), (float(j) + 0.5 + 0.5 * float(oj) + r2 * float(1 - gs.abs(oj))) * l)
                        gs.write(new, (slot, 2), g[j, i] + h[j, i] - 0.01)
                        gs.write(new, (slot, 3), float(oi) * speed + r2 * 0.4)
                        gs.write(new, (slot, 4), float(oj) * speed + r1 * 0.4)
                        gs.write(new, (slot, 5), 0.3 * r1)
                        gs.write(new, (slot, 6), 3.0)
                        gs.write(new, (slot, 7), 0.0)


@gs.kernel(grid=("m",))
def vw_emit(rows: gs.f32["m", "c8"], pool: gs.i32, new: gs.Out[gs.f32["np", "c8"]], counter: gs.Out[gs.i32[1]]):
    """Particles made on the CPU (poured water, splashes), put into the ring of the pool."""
    r = gs.index()
    ticket = gs.atomic_add(counter, 0, 1)
    slot = ticket & (pool - 1)
    for c in range(8):
        gs.write(new, (slot, c), rows[r, c])


@gs.kernel(grid=("n",))
def vw_splat(
    state: gs.f32["n", "c8"],
    tpl: gs.f32["h", "w"],
    cam: gs.f32["c16"],
    prm: gs.f32["c4"],
    zb: gs.Out[gs.u32["h", "w"], 4294967295],
    cover: gs.Out[gs.f32["h", "w"]],
):
    """Particles drawn as small soft discs: nearest distance (mm) and coverage per pixel. `prm`: 0 size of a drop
    cluster (m)."""
    p = gs.index()
    if state[p, 6] > 0.0:
        hh = tpl.shape[0]
        ww = tpl.shape[1]
        rx = state[p, 0] - cam[0]
        ry = state[p, 1] - cam[1]
        rz = state[p, 2] - cam[2]
        zf = rx * cam[3] + ry * cam[4] + rz * cam[5]
        if zf > 0.1:
            sx = (rx * cam[6] + ry * cam[7] + rz * cam[8]) / zf
            sy = (rx * cam[9] + ry * cam[10] + rz * cam[11]) / zf
            aspect = float(ww) / float(hh)
            fx = (sx / (aspect * cam[12]) + 1.0) * 0.5 * float(ww)
            fy = (1.0 - sy / cam[12]) * 0.5 * float(hh)
            kind = 0
            if state[p, 7] < 0.0:
                kind = int(-state[p, 7] + 0.5)
            size = prm[0]
            if kind == 250:
                size = prm[0] * 2.2
            elif kind == 251:
                size = prm[0] * (3.0 + 4.0 * gs.max(4.0 - state[p, 6], 0.0))
            elif kind > 0:
                size = prm[0] * 1.5
            rad = size / (zf * cam[12]) * 0.5 * float(hh)
            rad = gs.min(gs.max(rad, 0.7), 7.0)
            dist = gs.sqrt(rx * rx + ry * ry + rz * rz)
            # Nearest first: distance in mm (24 bits) above the kind (8 bits)
            mm = (gs.u32(gs.min(int(dist * 1000.0), 16777215)) << gs.u32(8)) | gs.u32(kind)
            fade = gs.min(state[p, 6] * 2.0, 1.0)
            if kind == 251:
                fade = gs.min(state[p, 6] * 0.5, 1.0) * 0.35
            reach = int(rad) + 1
            for b in range(15):
                y = int(fy) + b - 7
                for a in range(15):
                    x = int(fx) + a - 7
                    if gs.abs(a - 7) <= reach and gs.abs(b - 7) <= reach and x >= 0 and y >= 0 and x < ww and y < hh:
                        ex = float(x) + 0.5 - fx
                        ey = float(y) + 0.5 - fy
                        d2 = (ex * ex + ey * ey) / (rad * rad)
                        if d2 < 1.0:
                            gs.atomic_min(zb, (y, x), mm)
                            gs.atomic_add(cover, (y, x), (1.0 - d2) * fade)


@gs.kernel
def vw_render(
    r: gs.f32["h", "w"],
    g: gs.f32["h", "w"],
    b: gs.f32["h", "w"],
    dist: gs.f32["h", "w"],
    srf: gs.f32["ny", "nx"],
    tiles: gs.f32["ty", "tx"],
    depth: gs.f32["ny", "nx"],
    velx: gs.f32["ny", "nx"],
    vely: gs.f32["ny", "nx"],
    zb: gs.u32["zh", "zw"],
    cover: gs.f32["zh", "zw"],
    palette: gs.f32["c256", "c8"],
    sky: gs.f32["sr", "sc", "c3"],
    cam: gs.f32["c16"],
    prm: gs.f32["c80"],
    ls: gs.f32["lz", "ly", "lx"],
    sea_d: gs.f32["ny", "nx"],
    fmap: gs.f32["fy", "fx", "fc"],
) -> (gs.f32["h", "w"], gs.f32["h", "w"], gs.f32["h", "w"], gs.f32["h", "w"]):
    """The image with the water: radiance (RGB) and distance (m) of what each pixel sees first.

    The view ray marches the surface (tiles skipped when the ray passes above them, then cell by cell) to its first
    crossing, from above, or from below when the camera is under water. At the crossing: normal of the smooth surface
    and of the ripples, Fresnel reflection of the sky and of the sun, refraction toward the terrain image (offset by
    the normal), absorption and scattering by the water on the way, caustics on the bottom, foam on the shallows and
    the fast water; spray on top. `prm`: 0 cell size (m), 1 tile size (cells), 2 wet depth, 3 time (s), 4-6 direction of
    the main light, 7-9 its irradiance, 10-12 sky radiance from above, 13 haze distance, 14 scale of the sky table,
    15-17 night sky, 18-20 extinction of the water (1/m, RGB), 21-23 albedo of the water body (scattering), 24 ripple
    strength, 25 farthest water (m), 26 caustic strength, 27 foam strength, 28 particles drawn (0 / 1), 29 radiance of the flames, 30 weight of the reflections of the terrain (screen space), 31 rain on the surface (rings, 0 to 1), 32-34 first cell of
    the light volume `ls` (sky openness), 35 its cell size (m; 0: none): in a tunnel or a cave the surface mirrors
    no sky and gets no sun; 36 sea level (m), 37 open sea beyond the grid (1), 38 waves of the sea (0: calm; 1: a swell, breakers on its shores),
    39-41 tint of the haze, 42 its scale height (m), 43 mist low down.

    Reflections: the terrain image along the reflected ray (screen space, some 40 m); beyond, what the image shows in
    the reflected direction (far away a mirror shows the land as the eye sees it, the parallax of the water point
    corrected in three passes); off the image, the reflected ray marched over the far relief's maps (`fmap`, see
    `VoxelWorld.far_terrain`: 48-50 corner and cell of the coarse map (m; 0: none), 51 its first row, 52 its side,
    53-55 the vast map's corner and cell, 56 its first row, 57 its side, 58 the maps' heights to this frame (m), 59
    their highest summit), its ground shaded by its albedo and the sun (60: side of the clouds' shadow map in `fmap`
    beside the vast map, 0: none; 61 its plane, 62-64 its corner and cell, m), hazed over the way."""
    py, px = gs.index()
    hh = r.shape[0]
    ww = r.shape[1]
    ny = srf.shape[0]
    nx = srf.shape[1]
    ntx = tiles.shape[1]
    nty = tiles.shape[0]
    l = prm[0]
    tl = prm[1] * l
    out_r = r[py, px]
    out_g = g[py, px]
    out_b = b[py, px]
    scene = dist[py, px]
    out_d = scene
    ax = ((float(px) + 0.5) / float(ww) * 2.0 - 1.0) * float(ww) / float(hh) * cam[12]
    ay = (1.0 - (float(py) + 0.5) / float(hh) * 2.0) * cam[12]
    dx = cam[3] + cam[6] * ax + cam[9] * ay
    dy = cam[4] + cam[7] * ax + cam[10] * ay
    dz = cam[5] + cam[8] * ax + cam[11] * ay
    dn = gs.sqrt(dx * dx + dy * dy + dz * dz)
    dx = dx / dn
    dy = dy / dn
    dz = dz / dn
    ox = cam[0]
    oy = cam[1]
    oz = cam[2]
    # Camera under water?
    under = 0
    ci0 = int(gs.floor(ox / l))
    cj0 = int(gs.floor(oy / l))
    if ci0 >= 0 and cj0 >= 0 and ci0 < nx and cj0 < ny:
        if depth[cj0, ci0] > prm[2]:
            # Level of the drawn (bilinear) surface above the eye, as the march sees it
            cu = gs.min(gs.max(ox / l - 0.5, 0.0), float(nx) - 1.001)
            cv = gs.min(gs.max(oy / l - 0.5, 0.0), float(ny) - 1.001)
            cu0 = int(cu)
            cv0 = int(cv)
            cfu = cu - float(cu0)
            cfv = cv - float(cv0)
            level = srf[cj0, ci0]
            if srf[cv0, cu0] > -1e3 and srf[cv0, cu0 + 1] > -1e3 and srf[cv0 + 1, cu0] > -1e3 and srf[cv0 + 1, cu0 + 1] > -1e3:
                level = (srf[cv0, cu0] * (1.0 - cfu) + srf[cv0, cu0 + 1] * cfu) * (1.0 - cfv) + (srf[cv0 + 1, cu0] * (1.0 - cfu) + srf[cv0 + 1, cu0 + 1] * cfu) * cfv
            if oz < level:
                under = 1
    # Part of the ray over the grid of the water
    t0 = 0.0
    t1 = gs.min(scene, prm[25])
    if under != 0:
        t1 = gs.min(t1, 80.0)  # nothing is seen farther under water (blue transmission 0.25 %)
    for a in range(2):
        o = ox
        d = dx
        size = float(nx) * l
        if a == 1:
            o = oy
            d = dy
            size = float(ny) * l
        if gs.abs(d) < 1e-7:
            if o < 0.0 or o > size:
                t1 = -1.0
        else:
            ta = (0.0 - o) / d
            tb = (size - o) / d
            t0 = gs.max(t0, gs.min(ta, tb))
            t1 = gs.min(t1, gs.max(ta, tb))
    hit = 0
    tw = 1e30
    gsx = 0.0
    gsy = 0.0
    edge = 0.0
    if t1 > t0:
        t = t0
        for it in range(200):
            if t >= t1 or hit != 0:
                break
            xm = ox + dx * (t + 1e-4)
            ym = oy + dy * (t + 1e-4)
            tx = gs.min(gs.max(int(gs.floor(xm / tl)), 0), ntx - 1)
            ty = gs.min(gs.max(int(gs.floor(ym / tl)), 0), nty - 1)
            ex = 1e30
            ey = 1e30
            if gs.abs(dx) > 1e-7:
                ex = (float(tx + (1 if dx > 0.0 else 0)) * tl - ox) / dx
            if gs.abs(dy) > 1e-7:
                ey = (float(ty + (1 if dy > 0.0 else 0)) * tl - oy) / dy
            te = gs.min(gs.min(ex, ey), t1)
            te = gs.max(te, t + 1e-4)
            zlow = gs.min(oz + dz * t, oz + dz * te)
            if zlow <= tiles[ty, tx] or under != 0:
                # Cell by cell: level of the ray minus level of the surface, sampled at each crossing of a cell edge
                ta = t
                fprev = 0.0
                tprev = t
                first = 1
                for k in range(48):
                    px_ = ox + dx * ta
                    py_ = oy + dy * ta
                    u = gs.min(gs.max(px_ / l - 0.5, 0.0), float(nx) - 1.001)
                    v = gs.min(gs.max(py_ / l - 0.5, 0.0), float(ny) - 1.001)
                    iu = int(u)
                    iv = int(v)
                    fu = u - float(iu)
                    fv = v - float(iv)
                    s00 = srf[iv, iu]
                    s10 = srf[iv, iu + 1]
                    s01 = srf[iv + 1, iu]
                    s11 = srf[iv + 1, iu + 1]
                    # Missing corners (no water) take the mean of the others: the patch stays continuous
                    nval = 0.0
                    sval = 0.0
                    if s00 > -1e3:
                        nval += 1.0
                        sval += s00
                    if s10 > -1e3:
                        nval += 1.0
                        sval += s10
                    if s01 > -1e3:
                        nval += 1.0
                        sval += s01
                    if s11 > -1e3:
                        nval += 1.0
                        sval += s11
                    f = 1e9
                    if nval > 0.0:
                        mean = sval / nval
                        s00 = s00 if s00 > -1e3 else mean
                        s10 = s10 if s10 > -1e3 else mean
                        s01 = s01 if s01 > -1e3 else mean
                        s11 = s11 if s11 > -1e3 else mean
                        sv = (s00 * (1.0 - fu) + s10 * fu) * (1.0 - fv) + (s01 * (1.0 - fu) + s11 * fu) * fv
                        f = oz + dz * ta - sv
                        gsx = ((1.0 - fv) * (s10 - s00) + fv * (s11 - s01)) / l
                        gsy = ((1.0 - fu) * (s01 - s00) + fu * (s11 - s10)) / l
                        edge = 4.0 - nval
                    if first == 0:
                        cross = 0
                        if under == 0 and fprev > 0.0 and f <= 0.0:
                            cross = 1
                        if under != 0 and fprev < 0.0 and f >= 0.0:
                            cross = 1
                        if cross != 0:
                            denom = fprev - f
                            tw = ta
                            if gs.abs(denom) > 1e-9:
                                tw = tprev + (ta - tprev) * fprev / denom
                            hit = 1
                            break
                    first = 0
                    fprev = f
                    tprev = ta
                    if ta >= te:
                        break
                    # Next edge of a cell
                    cx = ox + dx * (ta + 1e-4)
                    cy = oy + dy * (ta + 1e-4)
                    qx = 1e30
                    qy = 1e30
                    if gs.abs(dx) > 1e-7:
                        qx = ((gs.floor(cx / l + 0.5) + (0.5 if dx > 0.0 else -0.5)) * l - ox) / dx
                    if gs.abs(dy) > 1e-7:
                        qy = ((gs.floor(cy / l + 0.5) + (0.5 if dy > 0.0 else -0.5)) * l - oy) / dy
                    ta = gs.min(gs.max(gs.min(qx, qy), ta + 1e-4), te)
            t = te
    # Sky along the view (haze) and along the reflection, from the table
    sky_vr = 0.0
    sky_vg = 0.0
    sky_vb = 0.0
    sky_rr = 0.0
    sky_rg = 0.0
    sky_rb = 0.0
    surf = 0.0
    # Beyond the grid of the layer: the open sea at its level (`prm[36]`), the same water (no current, no foam of
    # the layer): the coarse land around has no sea of its own
    open_sea = 0
    if hit == 0 and under == 0 and prm[37] > 0.5 and dz < -1e-4 and oz > prm[36]:
        ts = (prm[36] - oz) / dz
        if ts < scene:
            sxo = ox + dx * ts
            syo = oy + dy * ts
            if sxo < 0.0 or syo < 0.0 or sxo > float(nx) * l or syo > float(ny) * l:
                hit = 1
                tw = ts
                gsx = 0.0
                gsy = 0.0
                edge = 0.0
                open_sea = 1
    if hit != 0 or under != 0:
        nrm_x = 0.0
        nrm_y = 0.0
        nrm_z = 1.0
        hx = ox + dx * tw
        hy = oy + dy * tw
        hz = oz + dz * tw
        bu = gs.min(gs.max(hx / l - 0.5, 0.0), float(nx) - 1.001)
        bv = gs.min(gs.max(hy / l - 0.5, 0.0), float(ny) - 1.001)
        bu0 = int(bu)
        bv0 = int(bv)
        bfu = bu - float(bu0)
        bfv = bv - float(bv0)
        wdepth = (depth[bv0, bu0] * (1.0 - bfu) + depth[bv0, bu0 + 1] * bfu) * (1.0 - bfv) + (depth[bv0 + 1, bu0] * (1.0 - bfu) + depth[bv0 + 1, bu0 + 1] * bfu) * bfv
        wvx = (velx[bv0, bu0] * (1.0 - bfu) + velx[bv0, bu0 + 1] * bfu) * (1.0 - bfv) + (velx[bv0 + 1, bu0] * (1.0 - bfu) + velx[bv0 + 1, bu0 + 1] * bfu) * bfv
        wvy = (vely[bv0, bu0] * (1.0 - bfu) + vely[bv0, bu0 + 1] * bfu) * (1.0 - bfv) + (vely[bv0 + 1, bu0] * (1.0 - bfu) + vely[bv0 + 1, bu0 + 1] * bfu) * bfv
        if open_sea != 0:
            # Depth under the surface along the vertical, from where the ray meets the bottom
            wdepth = gs.min(gs.max((scene - tw) * (-dz), 0.0), 60.0)
            wvx = 0.0
            wvy = 0.0
        # Flow map: two layers carried by the current over a cycle of 1.5 s, each restarting while the other is
        # at full weight (the pattern moves with the water without stretching forever)
        cyc = prm[3] / 1.5
        pha = cyc - gs.floor(cyc)
        phb = pha + 0.5 - gs.floor(pha + 0.5)
        wla = 1.0 - gs.abs(2.0 * pha - 1.0)
        pix = tw * 2.0 * cam[12] / float(hh)
        speed = gs.sqrt(wvx * wvx + wvy * wvy)
        if hit != 0:
            # Ripples: four trains of short waves (gravity-capillary: celerity √(g / k)), carried by the current,
            # stronger on fast water, fading with distance (no shimmer of the far lake)
            rgx = 0.0
            rgy = 0.0
            for wv in range(10):
                layer = wv // 5
                lag = pha * 1.5 if layer == 0 else phb * 1.5
                wgt = wla if layer == 0 else 1.0 - wla
                kx = 9.0
                ky = 3.0
                if wv % 5 == 1:
                    kx = -5.2
                    ky = 11.4
                elif wv % 5 == 2:
                    kx = 17.0
                    ky = -13.0
                elif wv % 5 == 3:
                    kx = -24.0
                    ky = -19.0
                elif wv % 5 == 4:
                    kx = 4.1
                    ky = -2.3
                kk = gs.sqrt(kx * kx + ky * ky)
                omega = gs.sqrt(9.81 * kk)
                phase = kx * (hx - wvx * lag) + ky * (hy - wvy * lag) - omega * prm[3] + float(layer) * 1.7
                # Fades out when a wave gets shorter than four pixels (no shimmer far away)
                amp = 0.012 / kk * (1.0 + 2.5 * gs.min(speed, 2.0)) * wgt * gs.min(gs.max(6.2831853 / kk / (4.0 * pix), 0.0), 1.0)
                rgx += amp * kx * gs.cos(phase)
                rgy += amp * ky * gs.cos(phase)
            # Rain: rings spreading from drops, one drop at a time in each cell of 40 cm
            if prm[31] > 0.0:
                rbx = int(gs.floor(hx / 0.4 - 0.5))
                rby = int(gs.floor(hy / 0.4 - 0.5))
                for rc in range(4):
                    rgxi = rbx + rc % 2
                    rgyi = rby + rc // 2
                    hr = gs.u32(rgxi) * gs.u32(73856093) ^ gs.u32(rgyi) * gs.u32(19349663)
                    hr = (hr ^ (hr >> gs.u32(13))) * gs.u32(1274126177)
                    ra = float(hr & gs.u32(255)) / 255.0
                    rb = float((hr >> gs.u32(8)) & gs.u32(255)) / 255.0
                    rcp = float((hr >> gs.u32(16)) & gs.u32(255)) / 255.0
                    rd_ = float((hr >> gs.u32(24)) & gs.u32(255)) / 255.0
                    period = 0.6 + 0.8 * rcp
                    ph = prm[3] / period + rd_
                    ph = ph - gs.floor(ph)
                    ddx = hx - (float(rgxi) + 0.2 + 0.6 * ra) * 0.4
                    ddy = hy - (float(rgyi) + 0.2 + 0.6 * rb) * 0.4
                    dd = gs.sqrt(ddx * ddx + ddy * ddy) + 1e-4
                    xr = dd - ph * 0.35
                    ring = prm[31] * (1.0 - ph) * (1.0 - ph) * gs.exp(-xr * xr * 900.0) * gs.cos(xr * 70.0) * 0.5
                    rgx += ring * ddx / dd
                    rgy += ring * ddy / dd
            fade = prm[24] * gs.min(wdepth / 0.05, 1.0)
            # The sea (its surface at the sea level; not the lakes): a long swell offshore, and near the shore waves
            # running in along the lines of equal depth (the bottom slows them), steeper and breaking in the shallows
            wvx_ = 0.0
            wvy_ = 0.0
            if gs.abs(hz - prm[36]) < 0.15 and prm[38] > 0.0:
                sw_ph = (hx * 0.55 + hy * 0.22) * 0.9 - prm[3] * 1.1
                sw_a = 0.035 * prm[38] * gs.min(wdepth / 3.0, 1.0)
                wvx_ = sw_a * 0.55 * 0.9 * gs.cos(sw_ph)
                wvy_ = sw_a * 0.22 * 0.9 * gs.cos(sw_ph)
                # (`sea_d`: the depth of the sea smoothed over a few metres: the waves follow it, not the steps of
                # the voxels of the bottom)
                sdep = (sea_d[bv0, bu0] * (1.0 - bfu) + sea_d[bv0, bu0 + 1] * bfu) * (1.0 - bfv) + (sea_d[bv0 + 1, bu0] * (1.0 - bfu) + sea_d[bv0 + 1, bu0 + 1] * bfu) * bfv
                if open_sea == 0 and sdep < 4.0 and sdep > 0.0:
                    gdx_ = ((sea_d[bv0, bu0 + 1] - sea_d[bv0, bu0]) * (1.0 - bfv) + (sea_d[bv0 + 1, bu0 + 1] - sea_d[bv0 + 1, bu0]) * bfv) / l
                    gdy_ = ((sea_d[bv0 + 1, bu0] - sea_d[bv0, bu0]) * (1.0 - bfu) + (sea_d[bv0 + 1, bu0 + 1] - sea_d[bv0, bu0 + 1]) * bfu) / l
                    gl_ = gs.sqrt(gdx_ * gdx_ + gdy_ * gdy_)
                    if gl_ > 1e-4:
                        # Phase in distance from the shore (depth over slope): crests 8 m apart, running in at 2 m/s
                        sh_ph = sdep / gs.max(gl_, 0.012) * 0.785 + prm[3] * 1.6
                        # Where the bottom rises toward a beach (a flat lagoon stays calm)
                        rise = gs.min(gs.max((gl_ - 0.015) / 0.05, 0.0), 1.0)
                        sh_a = 0.12 * prm[38] * gs.min(sdep / 1.2, 1.0) * gs.min((4.0 - sdep) / 1.5, 1.0) * rise
                        # Slope of the wave along the depth's gradient (its height: sh_a sin(phase))
                        wvx_ += sh_a * 0.785 * gs.cos(sh_ph) * gdx_ / gl_
                        wvy_ += sh_a * 0.785 * gs.cos(sh_ph) * gdy_ / gl_
                        # Breaking crests in the shallows
                        crest = gs.min(gs.max((gs.sin(sh_ph) - 0.86) / 0.14, 0.0), 1.0)
                        surf = crest * rise * gs.min(gs.max((1.4 - sdep) / 0.9, 0.0), 1.0) * gs.min(wdepth / 0.06, 1.0)
            nrm_x = -(gsx + rgx * fade + wvx_)
            nrm_y = -(gsy + rgy * fade + wvy_)
            nn = gs.sqrt(nrm_x * nrm_x + nrm_y * nrm_y + 1.0)
            nrm_x = nrm_x / nn
            nrm_y = nrm_y / nn
            nrm_z = 1.0 / nn
        cosv = -(dx * nrm_x + dy * nrm_y + dz * nrm_z)
        if under != 0:
            cosv = gs.abs(cosv)
        cosv = gs.min(gs.max(cosv, 0.0), 1.0)
        rx = dx + 2.0 * cosv * nrm_x
        ry = dy + 2.0 * cosv * nrm_y
        rz = gs.max(dz + 2.0 * cosv * nrm_z, 0.02)
        window = 0.0
        if under != 0:
            # From below: the ray leaves into the air bent away from the normal (sin θa = 1.333 sin θw)
            sin_a = 1.333 * gs.sqrt(gs.max(1.0 - cosv * cosv, 0.0))
            if sin_a < 1.0:
                cos_a = gs.sqrt(1.0 - sin_a * sin_a)
                rx = (dx - cosv * nrm_x) * 1.333 + cos_a * nrm_x
                ry = (dy - cosv * nrm_y) * 1.333 + cos_a * nrm_y
                rz = gs.max((dz - cosv * nrm_z) * 1.333 + cos_a * nrm_z, 0.02)
                # Transmission (1 − Fresnel), falling to nothing at the edge of the window
                window = (1.0 - gs.pow(1.0 - cos_a, 5.0)) * gs.min((1.0 - sin_a) * 8.0, 1.0)
        for q in range(2):
            sx = dx
            sy = dy
            sz = gs.max(dz, 0.0)
            if q == 1:
                sx = rx
                sy = ry
                sz = rz
            sn = gs.sqrt(sx * sx + sy * sy + sz * sz)
            sel = gs.min(gs.sqrt(gs.max(sz / sn, 0.0)) * float(sky.shape[0] - 1), float(sky.shape[0]) - 1.001)
            saz = (gs.atan2(sy, sx) / 6.2831853 + 0.5) * float(sky.shape[1]) - 0.5
            srow = int(sel)
            frw = sel - float(srow)
            scol = int(gs.floor(saz))
            fc = saz - float(scol)
            c0 = ((scol % sky.shape[1]) + sky.shape[1]) % sky.shape[1]
            c1 = (c0 + 1) % sky.shape[1]
            cr = (sky[srow, c0, 0] * (1.0 - fc) + sky[srow, c1, 0] * fc) * (1.0 - frw) + (sky[srow + 1, c0, 0] * (1.0 - fc) + sky[srow + 1, c1, 0] * fc) * frw
            cg = (sky[srow, c0, 1] * (1.0 - fc) + sky[srow, c1, 1] * fc) * (1.0 - frw) + (sky[srow + 1, c0, 1] * (1.0 - fc) + sky[srow + 1, c1, 1] * fc) * frw
            cb = (sky[srow, c0, 2] * (1.0 - fc) + sky[srow, c1, 2] * fc) * (1.0 - frw) + (sky[srow + 1, c0, 2] * (1.0 - fc) + sky[srow + 1, c1, 2] * fc) * frw
            if q == 0:
                sky_vr = cr * prm[14] + prm[15]
                sky_vg = cg * prm[14] + prm[16]
                sky_vb = cb * prm[14] + prm[17]
            else:
                sky_rr = cr * prm[14] + prm[15]
                sky_rg = cg * prm[14] + prm[16]
                sky_rb = cb * prm[14] + prm[17]
        # How open the surface is to the sky (light volume): a tunnel, a cave, a roof
        openness = 1.0
        if prm[35] > 0.0:
            lu_ = int(gs.floor(hx / prm[35] - prm[32]))
            lv_ = int(gs.floor(hy / prm[35] - prm[33]))
            lw_ = int(gs.floor((hz + 0.15) / prm[35] - prm[34]))
            if lu_ >= 0 and lv_ >= 0 and lw_ >= 0 and lu_ < ls.shape[2] and lv_ < ls.shape[1] and lw_ < ls.shape[0]:
                openness = gs.min(ls[lw_, lv_, lu_], 1.0)
        sky_rr = sky_rr * openness
        sky_rg = sky_rg * openness
        sky_rb = sky_rb * openness
        # Light inside the water body: sun and sky scattered by the water (its own colour, seen in the depths)
        lz = gs.max(prm[6], 0.0) * openness
        e_r = (prm[7] * lz + 3.14159265 * prm[10]) * openness
        e_g = (prm[8] * lz + 3.14159265 * prm[11]) * openness
        e_b = (prm[9] * lz + 3.14159265 * prm[12]) * openness
        deep_r = prm[21] * e_r / 3.14159265
        deep_g = prm[22] * e_g / 3.14159265
        deep_b = prm[23] * e_b / 3.14159265
        if hit != 0 and under == 0:
            # Fresnel (Schlick, water: F0 = 0.02)
            fres = 0.02 + 0.98 * gs.pow(1.0 - cosv, 5.0)
            # Reflection of the terrain: march the reflected ray in the image (screen space), steps growing; where it
            # passes just behind what the image shows (above the water), that is what the water mirrors
            if prm[30] > 0.0:
                aspect = float(ww) / float(hh)
                rn = gs.sqrt(rx * rx + ry * ry + rz * rz)
                ux = rx / rn
                uy = ry / rn
                uz = rz / rn
                step = 0.12
                tr = 0.05
                before = 0
                lo_r = 0.0
                got = 0
                for sr in range(28):
                    tr += step
                    step = gs.min(step * 1.15, 4.0)
                    qx3 = hx + ux * tr - ox
                    qy3 = hy + uy * tr - oy
                    qz3 = hz + uz * tr - oz
                    zf = qx3 * cam[3] + qy3 * cam[4] + qz3 * cam[5]
                    if zf < 0.1:
                        break
                    fxs = ((qx3 * cam[6] + qy3 * cam[7] + qz3 * cam[8]) / zf / (aspect * cam[12]) + 1.0) * 0.5 * float(ww)
                    fys = (1.0 - (qx3 * cam[9] + qy3 * cam[10] + qz3 * cam[11]) / zf / cam[12]) * 0.5 * float(hh)
                    if fxs < 0.0 or fys < 0.0 or fxs >= float(ww) or fys >= float(hh):
                        break
                    seen = dist[int(fys), int(fxs)]
                    far_r = gs.sqrt(qx3 * qx3 + qy3 * qy3 + qz3 * qz3)
                    behind = 1 if (seen < 1e29 and seen < far_r) else 0
                    # A crossing: in front of the image at the last step, behind it now, and not by much
                    if behind != 0 and before == 0 and far_r - seen < gs.max(0.25, 0.04 * seen) + step:
                        # Halvings between the two steps
                        a_t = lo_r
                        b_t = tr
                        for rf in range(5):
                            m_t = 0.5 * (a_t + b_t)
                            mx3 = hx + ux * m_t - ox
                            my3 = hy + uy * m_t - oy
                            mz3 = hz + uz * m_t - oz
                            mzf = gs.max(mx3 * cam[3] + my3 * cam[4] + mz3 * cam[5], 0.1)
                            mfx = gs.min(gs.max(((mx3 * cam[6] + my3 * cam[7] + mz3 * cam[8]) / mzf / (aspect * cam[12]) + 1.0) * 0.5 * float(ww), 0.0), float(ww) - 1.0)
                            mfy = gs.min(gs.max((1.0 - (mx3 * cam[9] + my3 * cam[10] + mz3 * cam[11]) / mzf / cam[12]) * 0.5 * float(hh), 0.0), float(hh) - 1.0)
                            if dist[int(mfy), int(mfx)] < gs.sqrt(mx3 * mx3 + my3 * my3 + mz3 * mz3):
                                b_t = m_t
                                fxs = mfx
                                fys = mfy
                            else:
                                a_t = m_t
                        sxp = int(fxs)
                        syp = int(fys)
                        seen = dist[syp, sxp]
                        # The point seen there must stand above the water (not the bottom of the lake)
                        sax = ((float(sxp) + 0.5) / float(ww) * 2.0 - 1.0) * aspect * cam[12]
                        say = (1.0 - (float(syp) + 0.5) / float(hh) * 2.0) * cam[12]
                        svx = cam[3] + cam[6] * sax + cam[9] * say
                        svy = cam[4] + cam[7] * sax + cam[10] * say
                        svz = cam[5] + cam[8] * sax + cam[11] * say
                        svn = gs.sqrt(svx * svx + svy * svy + svz * svz)
                        if oz + svz / svn * seen > hz - 0.05:
                            border = gs.min(gs.min(fxs, float(ww) - fxs), gs.min(fys, float(hh) - fys)) / (0.08 * float(hh))
                            conf = gs.min(border, 1.0) * prm[30]
                            sky_rr = sky_rr * (1.0 - conf) + r[syp, sxp] * conf
                            sky_rg = sky_rg * (1.0 - conf) + g[syp, sxp] * conf
                            sky_rb = sky_rb * (1.0 - conf) + b[syp, sxp] * conf
                            got = 1
                            break
                    before = behind
                    lo_r = tr
                # Farther: what the image shows in the reflected direction (far away, the mirror shows the land as the
                # eye sees it), the parallax of the water point corrected: the direction from the eye to where the
                # reflected ray would be at the distance seen there, three times
                if got == 0 and uz > 0.0:
                    mdx = ux
                    mdy = uy
                    mdz = uz
                    mfx = -1.0
                    mfy = -1.0
                    mseen = 0.0
                    for mk in range(3):
                        mzf = mdx * cam[3] + mdy * cam[4] + mdz * cam[5]
                        if mzf < 0.05:
                            mfx = -1.0
                            break
                        mfx = ((mdx * cam[6] + mdy * cam[7] + mdz * cam[8]) / mzf / (aspect * cam[12]) + 1.0) * 0.5 * float(ww)
                        mfy = (1.0 - (mdx * cam[9] + mdy * cam[10] + mdz * cam[11]) / mzf / cam[12]) * 0.5 * float(hh)
                        if mfx < 0.0 or mfy < 0.0 or mfx >= float(ww) or mfy >= float(hh):
                            mfx = -1.0
                            break
                        mseen = dist[int(mfy), int(mfx)]
                        if mseen >= 1e29:
                            break
                        mpx = hx + ux * mseen - ox
                        mpy = hy + uy * mseen - oy
                        mpz = hz + uz * mseen - oz
                        mpn = gs.sqrt(mpx * mpx + mpy * mpy + mpz * mpz)
                        mdx = mpx / mpn
                        mdy = mpy / mpn
                        mdz = mpz / mpn
                    if mfx >= 0.0:
                        got = 1
                        if mseen > 30.0 and mseen < 1e29:
                            mbd = gs.min(gs.min(mfx, float(ww) - mfx), gs.min(mfy, float(hh) - mfy)) / (0.08 * float(hh))
                            mconf = gs.min(mbd, 1.0) * gs.min((mseen - 30.0) / 30.0, 1.0) * prm[30]
                            sky_rr = sky_rr * (1.0 - mconf) + r[int(mfy), int(mfx)] * mconf
                            sky_rg = sky_rg * (1.0 - mconf) + g[int(mfy), int(mfx)] * mconf
                            sky_rb = sky_rb * (1.0 - mconf) + b[int(mfy), int(mfx)] * mconf
                # Off the image: the reflected ray marched over the far relief's maps (coarse, then vast); the ground
                # met lit by the sun and the sky, by its mean albedo (a wood: its crowns), hazed over the way
                if got == 0 and uz > 0.0 and prm[50] > 0.0:
                    rf_t = 30.0
                    for rf_k in range(48):
                        rf_x = hx + ux * rf_t
                        rf_y = hy + uy * rf_t
                        rf_z = hz + uz * rf_t
                        if rf_z > prm[59] or rf_t > 40000.0:
                            break
                        rf_x0 = prm[48]
                        rf_y0 = prm[49]
                        rf_c = prm[50]
                        rf_off = int(prm[51])
                        rf_n = prm[52]
                        rf_u = (rf_x - rf_x0) / rf_c - 0.5
                        rf_v = (rf_y - rf_y0) / rf_c - 0.5
                        if rf_u < 0.0 or rf_v < 0.0 or rf_u >= rf_n - 1.0 or rf_v >= rf_n - 1.0:
                            rf_x0 = prm[53]
                            rf_y0 = prm[54]
                            rf_c = prm[55]
                            rf_off = int(prm[56])
                            rf_n = prm[57]
                            rf_u = (rf_x - rf_x0) / rf_c - 0.5
                            rf_v = (rf_y - rf_y0) / rf_c - 0.5
                            if rf_c <= 0.0 or rf_u < 0.0 or rf_v < 0.0 or rf_u >= rf_n - 1.0 or rf_v >= rf_n - 1.0:
                                break
                        rf_iu = int(rf_u)
                        rf_iv = int(rf_v)
                        rf_fu = rf_u - float(rf_iu)
                        rf_fv = rf_v - float(rf_iv)
                        rf_row = rf_iv + rf_off
                        rf_h = (fmap[rf_row, rf_iu, 0] * (1.0 - rf_fu) + fmap[rf_row, rf_iu + 1, 0] * rf_fu) * (1.0 - rf_fv) + (fmap[rf_row + 1, rf_iu, 0] * (1.0 - rf_fu) + fmap[rf_row + 1, rf_iu + 1, 0] * rf_fu) * rf_fv + prm[58]
                        if rf_z < rf_h:
                            rf_sl = (fmap[rf_row, rf_iu + 1, 0] - fmap[rf_row, rf_iu, 0]) / rf_c
                            rf_sk = (fmap[rf_row + 1, rf_iu, 0] - fmap[rf_row, rf_iu, 0]) / rf_c
                            rf_nz = 1.0 / gs.sqrt(rf_sl * rf_sl + rf_sk * rf_sk + 1.0)
                            rf_ju = rf_iu + (1 if rf_fu > 0.5 else 0)
                            rf_jv = rf_row + (1 if rf_fv > 0.5 else 0)
                            rf_pk = int(fmap[rf_jv, rf_ju, 3])
                            rf_ar = float(rf_pk % 256) / 255.0
                            rf_ag = float((rf_pk // 256) % 256) / 255.0
                            rf_ab = float(rf_pk // 65536) / 255.0
                            rf_ar = rf_ar * rf_ar
                            rf_ag = rf_ag * rf_ag
                            rf_ab = rf_ab * rf_ab
                            rf_code = int(fmap[rf_jv, rf_ju, 1])
                            if (rf_code // 16) % 2 == 1:
                                # A wood: its crowns (conifers dark, broadleaves lighter: the voxels' leaves)
                                rf_sp = (rf_code // 8192) % 8
                                rf_m = 7 if rf_sp == 1 else (42 if rf_sp == 2 else (43 if rf_sp == 3 else (22 if rf_sp == 4 else (45 if rf_sp == 5 else (44 if rf_sp == 6 else 7)))))
                                rf_ar = palette[rf_m, 0]
                                rf_ag = palette[rf_m, 1]
                                rf_ab = palette[rf_m, 2]
                            rf_sun = gs.max(-rf_sl * rf_nz * prm[4] - rf_sk * rf_nz * prm[5] + rf_nz * prm[6], 0.0) / 3.14159265
                            if prm[60] > 0.0 and prm[6] > 0.02:
                                rf_cd = (prm[61] - rf_z) / prm[6]
                                rf_cu = (rf_x + prm[4] * rf_cd - prm[62]) / prm[64]
                                rf_cv = (rf_y + prm[5] * rf_cd - prm[63]) / prm[64]
                                if rf_cu >= 0.0 and rf_cv >= 0.0 and rf_cu < prm[60] - 1.0 and rf_cv < prm[60] - 1.0:
                                    rf_sun = rf_sun / (1.0 + 0.1125 * fmap[int(prm[56]) + int(rf_cv), int(prm[57]) + int(rf_cu), 0])
                            rf_sky = 0.5 + 0.5 * rf_nz
                            rf_fd = gs.exp(-rf_t * (gs.exp(-gs.max(rf_z - prm[36], 0.0) / gs.max(prm[42], 1.0)) / prm[13] + prm[43] / 1200.0))
                            sky_rr = rf_ar * (prm[7] * rf_sun + prm[10] * rf_sky) * rf_fd + sky_rr * prm[39] * (1.0 - rf_fd)
                            sky_rg = rf_ag * (prm[8] * rf_sun + prm[11] * rf_sky) * rf_fd + sky_rg * prm[40] * (1.0 - rf_fd)
                            sky_rb = rf_ab * (prm[9] * rf_sun + prm[12] * rf_sky) * rf_fd + sky_rb * prm[41] * (1.0 - rf_fd)
                            break
                        rf_t += gs.max((rf_z - rf_h) * 0.5, 0.02 * rf_t + rf_c * 0.5)
            # Refraction: the terrain image looked up beside the pixel, along the slope of the surface
            push = gs.min(gs.max(scene - tw, 0.0), 1.5) * 0.25 * 0.5 * float(hh) / (gs.max(tw, 0.5) * cam[12])
            # Bent toward the inside: against the tilt of the surface (zero on calm water)
            ox_ = -(nrm_x * cam[6] + nrm_y * cam[7]) * push
            oy_ = (nrm_x * cam[9] + nrm_y * cam[10]) * push
            qxp = gs.min(gs.max(px + int(gs.min(gs.max(ox_, -40.0), 40.0)), 0), ww - 1)
            qyp = gs.min(gs.max(py + int(gs.min(gs.max(oy_, -40.0), 40.0)), 0), hh - 1)
            bottom = dist[qyp, qxp]
            if bottom < tw + 0.02 or oz + dz * bottom > hz:
                qxp = px
                qyp = py
                bottom = scene
            path = gs.min(bottom - tw, 60.0)
            if bottom > 1e29:
                path = 60.0
            # A wet bottom is darker (water fills the pores: less light scattered back)
            under_r = r[qyp, qxp] * 0.7
            under_g = g[qyp, qxp] * 0.7
            under_b = b[qyp, qxp] * 0.72
            # The light that lit the bottom came down through the water too
            if bottom < 1e29:
                wd0 = gs.max(hz - (oz + dz * bottom), 0.0) / gs.max(prm[6], 0.2)
                under_r = under_r * gs.exp(-prm[18] * wd0)
                under_g = under_g * gs.exp(-prm[19] * wd0)
                under_b = under_b * gs.exp(-prm[20] * wd0)
            # Caustics on the lit bottom: the light focused by the waves (iterated warp, a classic of real time)
            if prm[26] > 0.0 and bottom < 1e29:
                bx = ox + dx * bottom
                by = oy + dy * bottom
                wd = gs.max(hz - (oz + dz * bottom), 0.0)
                # The pattern repeats every 1.1 m (its argument wraps on 2π, as the original)
                cpx = 6.2831853 * (bx * 0.9 - gs.floor(bx * 0.9)) - 250.0
                cpy = 6.2831853 * (by * 0.9 - gs.floor(by * 0.9)) - 250.0
                ix_ = cpx
                iy_ = cpy
                cacc = 1.0
                for n in range(4):
                    tt = prm[3] * 0.6 * (1.0 - 3.5 / float(n + 1))
                    nix = cpx + gs.cos(tt - ix_) + gs.sin(tt + iy_)
                    niy = cpy + gs.sin(tt - iy_) + gs.cos(tt + ix_)
                    ix_ = nix
                    iy_ = niy
                    qa = cpx / (gs.sin(ix_ + tt) / 0.005)
                    qb = cpy / (gs.cos(iy_ + tt) / 0.005)
                    cacc += 1.0 / gs.max(gs.sqrt(qa * qa + qb * qb), 1e-4)
                cacc = cacc / 4.0
                cl = gs.min(gs.pow(gs.abs(1.17 - gs.pow(cacc, 1.4)), 8.0), 2.0)
                strength = prm[26] * gs.min(wd / 0.15, 1.0) * gs.exp(-wd / 3.0) * gs.min(lz * 3.0, 1.0)
                gain = 1.0 + strength * (cl * 2.2 - 0.45)
                under_r = under_r * gs.max(gain, 0.2)
                under_g = under_g * gs.max(gain, 0.2)
                under_b = under_b * gs.max(gain, 0.2)
            tr_r = gs.exp(-prm[18] * path)
            tr_g = gs.exp(-prm[19] * path)
            tr_b = gs.exp(-prm[20] * path)
            body_r = under_r * tr_r + deep_r * (1.0 - tr_r)
            body_g = under_g * tr_g + deep_g * (1.0 - tr_g)
            body_b = under_b * tr_b + deep_b * (1.0 - tr_b)
            # Sun on the waves: the slopes of the ripples too small for the pixel are Gaussian (Cox-Munk), so a Beckmann
            # lobe (more of them far away), its variance plus the sun disc's (a Gaussian's blur of a Gaussian: energy
            # kept); height-correlated Smith, Schlick's Fresnel at the half vector. Out in the mountains' shadow (a walk
            # toward the sun over the far relief's maps, only where the glint shows) and the clouds' (feeds the bloom)
            lhx = prm[4] - dx
            lhy = prm[5] - dy
            lhz = prm[6] - dz
            lhn = gs.sqrt(lhx * lhx + lhy * lhy + lhz * lhz) + 1e-9
            ndh = gs.max((lhx * nrm_x + lhy * nrm_y + lhz * nrm_z) / lhn, 1e-3)
            ndl = gs.max(prm[4] * nrm_x + prm[5] * nrm_y + prm[6] * nrm_z, 0.0)
            vdh = gs.max(-(dx * lhx + dy * lhy + dz * lhz) / lhn, 0.0)
            gg_a = gs.min(gs.sqrt(2.0 / (900.0 / (1.0 + tw / 30.0) + 2.0)), 0.08)
            gg_a2 = gg_a * gg_a + 0.0001
            gg_c2 = ndh * ndh
            gg_d = gs.exp(-(1.0 - gg_c2) / (gg_c2 * gg_a2)) / (3.14159265 * gg_a2 * gg_c2 * gg_c2)
            gg_v = 0.5 / (ndl * gs.sqrt(cosv * cosv * (1.0 - gg_a2) + gg_a2) + cosv * gs.sqrt(ndl * ndl * (1.0 - gg_a2) + gg_a2) + 1e-6)
            gg_f = 0.02 + 0.98 * gs.pow(1.0 - vdh, 5.0)
            glint = gs.min(gg_d * gg_v * gg_f * ndl, 60.0) * openness
            if glint * prm[8] > 0.05 and prm[6] > 0.0:
                # The clouds' shadow over the point
                if prm[60] > 0.0:
                    gc_d = (prm[61] - hz) / gs.max(prm[6], 0.02)
                    gc_u = (hx + prm[4] * gc_d - prm[62]) / prm[64]
                    gc_v = (hy + prm[5] * gc_d - prm[63]) / prm[64]
                    if gc_u >= 0.0 and gc_v >= 0.0 and gc_u < prm[60] - 1.0 and gc_v < prm[60] - 1.0:
                        glint = glint / (1.0 + 0.1125 * fmap[int(prm[56]) + int(gc_v), int(prm[57]) + int(gc_u), 0])
                # The mountains' (soft at their edge, as on the land)
                if prm[50] > 0.0:
                    gm_vis = 1.0
                    gm_t = 20.0
                    for gm_k in range(40):
                        gm_x = hx + prm[4] * gm_t
                        gm_y = hy + prm[5] * gm_t
                        gm_z = hz + prm[6] * gm_t
                        if gm_z > prm[59] or gm_t > 30000.0:
                            break
                        gm_x0 = prm[48]
                        gm_y0 = prm[49]
                        gm_c = prm[50]
                        gm_off = int(prm[51])
                        gm_n = prm[52]
                        gm_u = (gm_x - gm_x0) / gm_c - 0.5
                        gm_v = (gm_y - gm_y0) / gm_c - 0.5
                        if gm_u < 0.0 or gm_v < 0.0 or gm_u >= gm_n - 1.0 or gm_v >= gm_n - 1.0:
                            gm_x0 = prm[53]
                            gm_y0 = prm[54]
                            gm_c = prm[55]
                            gm_off = int(prm[56])
                            gm_n = prm[57]
                            gm_u = (gm_x - gm_x0) / gm_c - 0.5
                            gm_v = (gm_y - gm_y0) / gm_c - 0.5
                            if gm_c <= 0.0 or gm_u < 0.0 or gm_v < 0.0 or gm_u >= gm_n - 1.0 or gm_v >= gm_n - 1.0:
                                break
                        gm_iu = int(gm_u)
                        gm_iv = int(gm_v)
                        gm_fu = gm_u - float(gm_iu)
                        gm_fv = gm_v - float(gm_iv)
                        gm_row = gm_iv + gm_off
                        gm_h = (fmap[gm_row, gm_iu, 0] * (1.0 - gm_fu) + fmap[gm_row, gm_iu + 1, 0] * gm_fu) * (1.0 - gm_fv) + (fmap[gm_row + 1, gm_iu, 0] * (1.0 - gm_fu) + fmap[gm_row + 1, gm_iu + 1, 0] * gm_fu) * gm_fv + prm[58]
                        gm_gap = gm_z - gm_h + 16.0 + 0.004 * gm_t
                        gm_vis = gs.min(gm_vis, gs.min(gs.max(gm_gap / (0.02 * gm_t + 2.0), 0.0), 1.0))
                        if gm_vis <= 0.0:
                            break
                        gm_t += gs.max(gm_gap * 0.5, 0.02 * gm_t + gm_c * 0.5)
                    glint = glint * gm_vis
            col_r = body_r * (1.0 - fres) + sky_rr * fres + prm[7] * glint
            col_g = body_g * (1.0 - fres) + sky_rg * fres + prm[8] * glint
            col_b = body_b * (1.0 - fres) + sky_rb * fres + prm[9] * glint
            # Foam on the shallows of the shore and on fast water, broken up by a moving noise
            if prm[27] > 0.0:
                nsum = 0.0
                fxp = 0.0
                fyp = 0.0
                amp_n = 0.0
                for o2 in range(6):
                    if o2 % 3 == 0:
                        lag2 = pha * 1.5 if o2 == 0 else phb * 1.5
                        fxp = (hx - wvx * lag2) * 6.0 + float(o2) * 3.1
                        fyp = (hy - wvy * lag2) * 6.0 - float(o2) * 1.3
                        amp_n = 0.5 * (wla if o2 == 0 else 1.0 - wla)
                    gxi = int(gs.floor(fxp))
                    gyi = int(gs.floor(fyp))
                    gfx_ = fxp - float(gxi)
                    gfy_ = fyp - float(gyi)
                    gfx_ = gfx_ * gfx_ * (3.0 - 2.0 * gfx_)
                    gfy_ = gfy_ * gfy_ * (3.0 - 2.0 * gfy_)
                    n00 = 0.0
                    n10 = 0.0
                    n01 = 0.0
                    n11 = 0.0
                    for cc in range(4):
                        hq = gs.u32(gxi + cc % 2) * gs.u32(73856093) ^ gs.u32(gyi + cc // 2) * gs.u32(19349663) ^ gs.u32((o2 % 3) * 101)
                        hq = (hq ^ (hq >> gs.u32(13))) * gs.u32(1274126177)
                        val = float((hq >> gs.u32(8)) & gs.u32(1023)) / 1023.0
                        if cc == 0:
                            n00 = val
                        elif cc == 1:
                            n10 = val
                        elif cc == 2:
                            n01 = val
                        else:
                            n11 = val
                    nsum += amp_n * ((n00 * (1.0 - gfx_) + n10 * gfx_) * (1.0 - gfy_) + (n01 * (1.0 - gfx_) + n11 * gfx_) * gfy_)
                    fxp = fxp * 2.03 + 1.7
                    fyp = fyp * 2.03 - 0.9
                    amp_n = amp_n * 0.5
                # Shore: the cells next to dry ground (missing corners of the surface patch), where waves break
                shore = gs.min(edge, 1.0) * gs.min(gs.max(1.0 - wdepth / 0.12, 0.0), 1.0)
                rush = gs.min(gs.max((speed - 1.2) / 2.0, 0.0), 1.0)
                foam = gs.min(gs.max((gs.max(shore, rush) * 1.2 - (1.0 - nsum) * 1.2), 0.0), 1.0) * 0.8 * prm[27]
                # Not on a film of a few millimetres over the sand (speckled outlines)
                foam = foam * gs.min(gs.max((wdepth - 0.01) / 0.03, 0.0), 1.0)
                # The breaking waves of the sea on its shores
                foam = gs.max(foam, gs.min(surf * (0.6 + 0.8 * nsum), 1.0) * prm[27])
                light_r = (prm[7] * ndl + 3.14159265 * prm[10]) * 0.75 / 3.14159265
                light_g = (prm[8] * ndl + 3.14159265 * prm[11]) * 0.75 / 3.14159265
                light_b = (prm[9] * ndl + 3.14159265 * prm[12]) * 0.75 / 3.14159265
                col_r = col_r * (1.0 - foam) + light_r * foam
                col_g = col_g * (1.0 - foam) + light_g * foam
                col_b = col_b * (1.0 - foam) + light_b * foam
            # Haze thinning with the height (scale `prm[42]` m above the sea), fading to the sky tinted `prm[39:42]`
            # (as the land: `vox_render`)
            hz_h0 = gs.max(oz - prm[36], 0.0)
            hz_e0 = gs.exp(-hz_h0 / gs.max(prm[42], 1.0))
            hz_avg = hz_e0
            if hz_h0 > 1.0:
                hz_avg = prm[42] * (1.0 - hz_e0) / hz_h0
            # (and the mist low down, `prm[43]`, as on the land)
            hz_m0 = gs.exp(-hz_h0 / 180.0)
            hz_mavg = hz_m0
            if hz_h0 > 1.0:
                hz_mavg = 180.0 * (1.0 - hz_m0) / hz_h0
            haze = gs.exp(-tw * (hz_avg / prm[13] + prm[43] * hz_mavg / 1200.0))
            out_r = col_r * haze + sky_vr * prm[39] * (1.0 - haze)
            out_g = col_g * haze + sky_vg * prm[40] * (1.0 - haze)
            out_b = col_b * haze + sky_vb * prm[41] * (1.0 - haze)
            out_d = tw
        else:
            # Under water: the scene fades into the colour of the water; the surface seen from below shows the sky
            # inside Snell's window (48.6°), the mirrored depths outside it
            far = scene
            if hit != 0:
                far = tw
            path = gs.min(far, 80.0)
            tr_r = gs.exp(-prm[18] * path)
            tr_g = gs.exp(-prm[19] * path)
            tr_b = gs.exp(-prm[20] * path)
            lvl = srf[gs.min(gs.max(cj0, 0), ny - 1), gs.min(gs.max(ci0, 0), nx - 1)]
            wd1 = gs.max(lvl - (oz + dz * far), 0.0) / gs.max(prm[6], 0.2)
            src_r = out_r * gs.exp(-prm[18] * wd1)
            src_g = out_g * gs.exp(-prm[19] * wd1)
            src_b = out_b * gs.exp(-prm[20] * wd1)
            if hit != 0:
                src_r = sky_rr * window + deep_r * (1.0 - window)
                src_g = sky_rg * window + deep_g * (1.0 - window)
                src_b = sky_rb * window + deep_b * (1.0 - window)
                out_d = tw
            out_r = src_r * tr_r + deep_r * (1.0 - tr_r)
            out_g = src_g * tr_g + deep_g * (1.0 - tr_g)
            out_b = src_b * tr_b + deep_b * (1.0 - tr_b)
    # Particles in front of everything else: spray, debris, flames, smoke
    if prm[28] > 0.0:
        zy = gs.min(py * zb.shape[0] // hh, zb.shape[0] - 1)
        zx = gs.min(px * zb.shape[1] // ww, zb.shape[1] - 1)
        key = zb[zy, zx]
        if key != gs.u32(4294967295):
            zs = float(key >> gs.u32(8)) * 0.001
            kind = int(key & gs.u32(255))
            if zs < out_d:
                lz2 = gs.max(prm[6], 0.0)
                amb_r = 3.14159265 * prm[10]
                amb_g = 3.14159265 * prm[11]
                amb_b = 3.14159265 * prm[12]
                cov = cover[zy, zx]
                if kind == 250:
                    # Flame: light of its own (black-body around 1300 K), added
                    glow = gs.min(cov, 2.0) * prm[29]
                    out_r += 1.00 * glow
                    out_g += 0.42 * glow
                    out_b += 0.10 * glow
                else:
                    alpha = gs.min(cov * 0.55, 0.85)
                    sp_r = (prm[7] * lz2 * 0.6 + amb_r) * 0.6 / 3.14159265
                    sp_g = (prm[8] * lz2 * 0.6 + amb_g) * 0.6 / 3.14159265
                    sp_b = (prm[9] * lz2 * 0.6 + amb_b) * 0.6 / 3.14159265
                    if kind == 251:
                        alpha = gs.min(cov, 0.8)
                        sp_r = (prm[7] * lz2 + amb_r) * 0.25 / 3.14159265
                        sp_g = (prm[8] * lz2 + amb_g) * 0.25 / 3.14159265
                        sp_b = (prm[9] * lz2 + amb_b) * 0.26 / 3.14159265
                    elif kind > 0:
                        alpha = 1.0
                        sp_r = palette[kind, 0] * (prm[7] * lz2 * 0.7 + amb_r) / 3.14159265
                        sp_g = palette[kind, 1] * (prm[8] * lz2 * 0.7 + amb_g) / 3.14159265
                        sp_b = palette[kind, 2] * (prm[9] * lz2 * 0.7 + amb_b) / 3.14159265
                    out_r = out_r * (1.0 - alpha) + sp_r * alpha
                    out_g = out_g * (1.0 - alpha) + sp_g * alpha
                    out_b = out_b * (1.0 - alpha) + sp_b * alpha
    return out_r, out_g, out_b, out_d


@gs.kernel
def vw_probe(tpl: gs.f32["c2"], h: gs.f32["ny", "nx"], g: gs.f32["ny", "nx"], cell: gs.i32["c2"]) -> gs.f32["c2"]:
    """Depth and ground (m) of one cell: what the player stands in."""
    k = gs.index()
    i = gs.min(gs.max(cell[0], 0), h.shape[1] - 1)
    j = gs.min(gs.max(cell[1], 0), h.shape[0] - 1)
    return h[j, i] if k == 0 else g[j, i]


@gs.kernel
def vw_displace(h: gs.f32["ny", "nx"], old: gs.f32["ny", "nx"], new: gs.f32["ny", "nx"]) -> gs.f32["ny", "nx"]:
    """Depth once the ground changed: where it rose (blocks built in the water), the level stays and the water above
    the blocks is gone (pushed away; not lifted on top of a wall); where it sank, the water stays (and flows in)."""
    j, i = gs.index()
    d = h[j, i]
    if new[j, i] > old[j, i]:
        d = gs.max(old[j, i] + h[j, i] - new[j, i], 0.0)
    return d


@gs.kernel
def vw_refill(h: gs.f32["ny", "nx"], ground: gs.f32["ny", "nx"], river: gs.f32["ny", "nx"], prm: gs.f32["c4"]) -> gs.f32["ny", "nx"]:
    """Depth of the water of a strip that came into a world moved through the land (marked −1 by `vox_move_map`): the
    sea up to `prm[0]` (m), the rivers up to their level `river` (m; 0: none); elsewhere as it was."""
    j, i = gs.index()
    d = h[j, i]
    if d < 0.0:
        d = gs.max(prm[0] - ground[j, i], 0.0)
        if river[j, i] > 0.0:
            d = gs.max(d, river[j, i] - ground[j, i])
    return d


@gs.kernel
def vw_shore(src: gs.f32["ny", "nx"], prm: gs.f32["c4"]) -> gs.f32["ny", "nx"]:
    """A pass of the shore map (`VoxelWater.shore`): the mean of `src` over 31 cells along the columns (`prm[1]` = 0:
    along y) or the rows (1: along x), the edges repeated. With `prm[2]` = 1, `src` is the ground and what is averaged
    is the depth of the sea over it (`prm[0]`: its level, m), up to 4 m."""
    j, i = gs.index()
    ny = src.shape[0]
    nx = src.shape[1]
    s = 0.0
    for k in range(31):
        y = j
        x = i
        if prm[1] < 0.5:
            y = gs.min(gs.max(j + k - 15, 0), ny - 1)
        else:
            x = gs.min(gs.max(i + k - 15, 0), nx - 1)
        v = src[y, x]
        if prm[2] > 0.5:
            v = gs.min(gs.max(prm[0] - v, 0.0), 4.0)
        s += v
    return s / 31.0
