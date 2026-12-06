"""World generation for `VoxelWorld`: a map of the columns, then the bricks, then the voxels.

1. `vox_columns`: per column, the height of the ground (voxels), the biome and the moisture, from value-noise fBm
   (continents, hills, ridged mountains, moisture).
2. `vox_classify_map`: per brick, air, uniform stone or stored, from the column map, the caves and the trees.
3. `vox_fill_map`: the 512 voxels of each stored brick: layers by biome, caves (3D noise), ore veins, trees.

`prm` (f32[32]): 0-2 brick counts, 3 seed, 4 sea level (voxels), 5 base height, 6 hill amplitude, 7 mountain
amplitude, 8 horizontal scale of the hills (voxels), 9 scale of the continents, 10 scale of the moisture,
11 snow line, 12 cave threshold, 13 scale of the caves, 14 minimum depth of the caves, 15 dirt depth, 16-17 offset of
the columns and 18 their step (voxels; `vox_columns` only, 0: the world itself), 19 voxels per 10 cm (the sizes of
details: shore, ore clusters, trunks, are given at 10 cm), 20 span of the slope across the world (voxels), 21-22 its
centre (voxels, in the frame of the columns: a world placed elsewhere shares the slope of the first one)."""

import gpusync as gs

AIR, GRASS, DIRT, STONE, SAND, SNOW, WOOD, LEAVES, BRICK = 0, 1, 2, 3, 4, 5, 6, 7, 8
GRAVEL, CLAY, COAL, IRON, GOLD, GRANITE, BASALT, GLASS, LAMP, LAVA, PLANKS, COBBLE, ICE, PINE, DRY_GRASS, MOSS = range(9, 25)
# Plants (see `voxels.MATERIALS`): 30 tall grass, 31 dry tall grass, 32-35 flowers, 36 fern, 37 bush leaves
PLAINS, FOREST, DRY, SHORE, MOUNTAIN, TAIGA = range(6)
# Underground (appended to `voxels.MATERIALS`, which checks these numbers)
GLOWSHROOM, CRYSTAL = 75, 76
LAKE = 78  # the surface of a lake in a coarse world


@gs.kernel
def vox_columns(tpl: gs.f32["ny", "nx"], prm: gs.f32["c32"]) -> (gs.f32["ny", "nx"], gs.i32["ny", "nx"], gs.f32["ny", "nx"], gs.f32["ny", "nx"]):
    """Height of the ground (voxels, float), biome, moisture (0 to 1) and the surface of a river (voxels; 0: none) of
    each column. A pure function of the position (`prm[16:18]`: the world's corner in voxels; `prm[18]`: step, the far
    terrain samples the same noise more coarsely): any piece of an endless world comes out the same, whenever made.

    Continents (land and sea over hundreds of metres), hills and mountain ranges in fBm whose octaves fade where the
    slope is steep (the shapes erosion leaves: smooth valleys, sharp ridges, without simulating rain), valleys of
    rivers along the zero line of a warped noise, dunes in deserts. Biomes from the climate: temperature (cooler with
    altitude) and moisture. 0 plains, 1 forest, 2 dry land, 3 shore, 4 mountain, 5 taiga, 6 river bed, 7 desert,
    8 tundra. `prm`: 3 seed, 4 sea level, 5 height of the land, 6 hills, 7 mountains, 8 size of the hills, 9 of the
    continents, 10 of the moisture, 11 snow line, 19 voxels per 10 cm, 20 size of the river network (0: no river),
    21 size of the climate, 23 size of the mountain ranges, 24 of the mountains (all in voxels)."""
    j, i = gs.index()
    step = prm[18] if prm[18] > 0.0 else 1.0
    x = prm[16] + (float(i) + 0.5) * step
    y = prm[17] + (float(j) + 0.5) * step
    k10 = prm[19]
    # Fields, in this order: 0-1 warp of the domain, then 2 continents, 3 hills (eroded), 4 mountains (ridged,
    # eroded), 5 where the ranges rise, 6 moisture, 7 temperature, 8 rivers, 9 dunes, 10 spires (ridged, sharp)
    val = gs.local(gs.f32, 11)
    corner = gs.local(gs.f32, 4)
    climate = prm[21] if prm[21] > 0.0 else prm[9]
    rivsz = prm[20] if prm[20] > 0.0 else prm[9]
    for f in range(11):
        scale = prm[8]
        octaves = 2
        if f < 2:
            scale = prm[8] * 2.5
        elif f == 2:
            scale = prm[9]
            octaves = 4
        elif f == 3:
            octaves = 6
        elif f == 4:
            scale = prm[24] if prm[24] > 0.0 else prm[8] * 4.0
            octaves = 8
        elif f == 5:
            scale = prm[23] if prm[23] > 0.0 else prm[9] * 0.55
        elif f == 6:
            scale = prm[10]
            octaves = 3
        elif f == 7:
            scale = climate
            octaves = 3
        elif f == 8:
            scale = rivsz
            octaves = 3
        elif f == 9:
            scale = 70.0 * k10
            octaves = 3
        elif f == 10:
            scale = (prm[24] if prm[24] > 0.0 else prm[8] * 4.0) * 0.22
            octaves = 4
        px = x
        py = y
        if f >= 2:
            # Warped: no straight edges, coasts and rivers meander
            px = x + (val[0] - 0.5) * prm[8] * 1.6
            py = y + (val[1] - 0.5) * prm[8] * 1.6
            if f == 8:
                px = x + (val[0] - 0.5) * rivsz * 0.35
                py = y + (val[1] - 0.5) * rivsz * 0.35
        acc = 0.0
        amp = 1.0
        freq = 1.0 / scale
        norm = 0.0
        gdx = 0.0
        gdy = 0.0
        for o in range(8):
            if o < octaves:
                u = px * freq + float(f) * 17.3 + float(o) * 3.71
                v = py * freq - float(f) * 9.1 - float(o) * 5.13
                iu = int(gs.floor(u))
                iv = int(gs.floor(v))
                fu = u - float(iu)
                fv = v - float(iv)
                su = fu * fu * (3.0 - 2.0 * fu)
                sv = fv * fv * (3.0 - 2.0 * fv)
                du = 6.0 * fu * (1.0 - fu)
                dv = 6.0 * fv * (1.0 - fv)
                for c in range(4):
                    hh = gs.u32(iu + c % 2) * gs.u32(374761393) + gs.u32(iv + c // 2) * gs.u32(668265263) + gs.u32(int(prm[3]) * 31 + f * 101 + o * 7919)
                    hh = (hh ^ (hh >> gs.u32(13))) * gs.u32(1274126177)
                    hh = hh ^ (hh >> gs.u32(16))
                    corner[c] = float(hh & gs.u32(65535)) / 65535.0
                ka = corner[1] - corner[0]
                kb = corner[2] - corner[0]
                kc = corner[0] - corner[1] - corner[2] + corner[3]
                n = corner[0] + ka * su + kb * sv + kc * su * sv
                if f == 10:
                    # Spires: ridged, sharpened (thin crests and needles)
                    n = 1.0 - gs.abs(n * 2.0 - 1.0)
                    n = n * n * n
                    acc += amp * n
                elif f == 3 or f == 4:
                    # Erosion-like: an octave counts less where the slope so far is steep (for the mountains, the slope
                    # of the ground itself: each octave's by its frequency, so the fine ones fade on the faces and stay
                    # on the crests and the floors of the valleys)
                    fq = 1.0 if f == 3 else gs.pow(2.03, float(o)) * 0.5
                    gdx += amp * du * (ka + kc * sv) * fq
                    gdy += amp * dv * (kb + kc * su) * fq
                    damp = 1.0 / (1.0 + (1.4 if f == 3 else 3.0) * (gdx * gdx + gdy * gdy))
                    if f == 4:
                        n = 1.0 - gs.abs(n * 2.0 - 1.0)
                        n = n * n
                    acc += amp * n * damp
                else:
                    acc += amp * n
                norm += amp
                amp *= 0.5 if f != 4 else 0.45
                freq *= 2.03
        val[f] = acc / norm
    sea = prm[4]
    # Land and sea: fBm of value noise stays near 0.5, stretched
    cont = gs.min(gs.max((val[2] - 0.44) * 3.2, -1.0), 1.0)
    land = gs.min(gs.max((cont + 0.08) / 0.3, 0.0), 1.0)
    land = land * land * (3.0 - 2.0 * land)
    base = sea - 70.0 * k10 * gs.max(-cont, 0.0) + (prm[5] - sea) * land + gs.max(cont, 0.0) * prm[6] * 0.8
    hills = (val[3] - 0.45) * 2.0 * prm[6] * (0.35 + 0.65 * land)
    ranges = gs.min(gs.max((val[5] - 0.48) * 3.4, 0.0), 1.0) * gs.min(gs.max(cont * 3.0, 0.0), 1.0)
    ranges = ranges * ranges * (3.0 - 2.0 * ranges)
    # Peaks: the ridged field sharpened (high summits, long slopes below them), crowned by spires and sharp crests
    # where it is already high (the jagged tops of great ranges)
    peak = val[4] * val[4] * 1.6
    crown = gs.min(gs.max((peak - 0.35) / 0.5, 0.0), 1.0)
    spire = val[10] * crown * crown * 0.3
    height = base + hills + (peak + spire) * prm[7] * ranges
    # Climate: cooler up high
    temp = gs.min(gs.max((val[7] - 0.5) * 2.6 + 0.5, 0.0), 1.0) - gs.max(height - sea, 0.0) / gs.max(prm[11] - sea, 1.0) * 0.22
    moisture = gs.min(gs.max((val[6] - 0.5) * 2.6 + 0.5, 0.0), 1.0)
    # Deserts: dunes
    desert = gs.min(gs.max((temp - 0.56) * 8.0, 0.0), 1.0) * gs.min(gs.max((0.42 - moisture) * 8.0, 0.0), 1.0) * land
    height += (val[9] - 0.5) * 2.0 * 9.0 * k10 * desert
    # Rivers: a valley along the zero line of the river noise, its bed a little below the smooth land around (it
    # follows the slope of the land, not the bumps of the hills); not in the sea, fading in the ranges
    water = 0.0
    riv = 0
    if prm[20] > 0.0 and land > 0.3:
        rd = gs.abs(val[8] * 2.0 - 1.0)
        wid = 0.022
        bed = gs.min(base - 6.0 * k10, height - 3.0 * k10)
        bed = gs.max(bed, sea + 2.0 * k10)
        valley = gs.min(gs.max((rd - wid) / (wid * 7.0), 0.0), 1.0)
        valley = valley * valley * (3.0 - 2.0 * valley)
        reach = land * gs.max(1.0 - ranges * 3.0, 0.0)
        carved = bed + (height - bed) * valley
        height = height + (gs.min(carved, height) - height) * reach
        # Water where the channel is cut down to its bed (in the ranges, where it is not, a dry gully)
        if rd < wid * 1.15 and height < bed + 3.0 * k10:
            water = bed + 5.0 * k10
            riv = 1
    biome = 0
    if riv != 0:
        biome = 6
    elif height < sea + 4.0 * k10:
        biome = 3
    elif ranges > 0.35 and height > sea + (prm[11] - sea) * 0.5:
        biome = 4
    elif temp < 0.07:
        biome = 8
    elif temp < 0.24:
        biome = 5
    elif desert > 0.5:
        biome = 7
    elif moisture < 0.36:
        biome = 2
    elif moisture > 0.6:
        biome = 1
    return height, biome, moisture, water


@gs.kernel(grid="bricks")
def vox_classify_map(
    bricks: gs.i32["nb"],
    height: gs.f32["ny", "nx"],
    treetop: gs.f32["by", "bx"],
    prm: gs.f32["c32"],
    index: gs.Out[gs.i32["nb"]],
    counter: gs.Out[gs.i32[1]],
    owner: gs.Out[gs.i32["nb"]],
):
    """Air, uniform stone or stored brick; stored bricks get a slot (fetch-and-add)."""
    b = gs.index()
    bxn = int(prm[0])
    byn = int(prm[1])
    bx = b % bxn
    by = (b // bxn) % byn
    bz = b // (bxn * byn)
    lo = 1e9
    hi = -1e9
    for s in range(64):
        hg = height[by * 8 + s // 8, bx * 8 + s % 8]
        lo = gs.min(lo, hg)
        hi = gs.max(hi, hg)
    z0 = float(bz * 8)
    # Room for the grass (up to about 50 cm) and the props of the column
    top = gs.max(hi + 2.0 + 5.5 * prm[19], treetop[by, bx])
    if z0 >= top:
        gs.write(index, b, -1)
    else:
        stored = 1
        if z0 + 8.0 <= lo - prm[15] - 3.0:
            stored = 0
            # Caves: the same 3D noise as the fill, at the eight corners and the centre of the brick
            if z0 + 8.0 < lo - prm[14] and z0 + prm[22] > 2.0:
                corner = gs.local(gs.f32, 8)
                for q in range(9):
                    px = float(bx * 8 + int(prm[16])) + (8.0 if (q & 1) != 0 else 0.0)
                    py = float(by * 8 + int(prm[17])) + (8.0 if (q & 2) != 0 else 0.0)
                    pz = z0 + prm[22] + (8.0 if (q & 4) != 0 else 0.0)
                    if q == 8:
                        px = float(bx * 8 + int(prm[16])) + 4.0
                        py = float(by * 8 + int(prm[17])) + 4.0
                        pz = z0 + prm[22] + 4.0
                    cave = 0.0
                    for f in range(2):
                        u = px / prm[13] + float(f) * 31.7
                        v = py / prm[13] - float(f) * 12.9
                        w = pz / (prm[13] * 0.6) + float(f) * 5.3
                        iu = int(gs.floor(u))
                        iv = int(gs.floor(v))
                        iw = int(gs.floor(w))
                        fu = u - float(iu)
                        fv = v - float(iv)
                        fw = w - float(iw)
                        fu = fu * fu * (3.0 - 2.0 * fu)
                        fv = fv * fv * (3.0 - 2.0 * fv)
                        fw = fw * fw * (3.0 - 2.0 * fw)
                        for c in range(8):
                            hh = gs.u32(iu + c % 2) * gs.u32(374761393) + gs.u32(iv + (c // 2) % 2) * gs.u32(668265263) + gs.u32(iw + c // 4) * gs.u32(2147483647) + gs.u32(int(prm[3]) * 13 + f * 977)
                            hh = (hh ^ (hh >> gs.u32(13))) * gs.u32(1274126177)
                            hh = hh ^ (hh >> gs.u32(16))
                            corner[c] = float(hh & gs.u32(65535)) / 65535.0 * 2.0 - 1.0
                        n = ((corner[0] * (1.0 - fu) + corner[1] * fu) * (1.0 - fv) + (corner[2] * (1.0 - fu) + corner[3] * fu) * fv) * (1.0 - fw) + ((corner[4] * (1.0 - fu) + corner[5] * fu) * (1.0 - fv) + (corner[6] * (1.0 - fu) + corner[7] * fu) * fv) * fw
                        cave += n * n
                    # Margin: the noise varies within the brick
                    if cave < prm[12] * 2.5:
                        stored = 1
                    # Caverns, deeper (the same coarse noise as the fill)
                    if stored == 0 and lo - z0 - 8.0 > 120.0 * prm[19]:
                        cv = 0.0
                        for f in range(2):
                            csc = prm[13] * (5.0 if f == 0 else 2.2)
                            u = px / csc + float(f) * 17.1
                            v = py / csc - float(f) * 8.3
                            w = pz / (csc * 0.45) + float(f) * 2.9
                            iu = int(gs.floor(u))
                            iv = int(gs.floor(v))
                            iw = int(gs.floor(w))
                            fu = u - float(iu)
                            fv = v - float(iv)
                            fw = w - float(iw)
                            fu = fu * fu * (3.0 - 2.0 * fu)
                            fv = fv * fv * (3.0 - 2.0 * fv)
                            fw = fw * fw * (3.0 - 2.0 * fw)
                            for c in range(8):
                                hh = gs.u32(iu + c % 2) * gs.u32(374761393) + gs.u32(iv + (c // 2) % 2) * gs.u32(668265263) + gs.u32(iw + c // 4) * gs.u32(2147483647) + gs.u32(int(prm[3]) * 29 + 5003 + f * 311)
                                hh = (hh ^ (hh >> gs.u32(13))) * gs.u32(1274126177)
                                hh = hh ^ (hh >> gs.u32(16))
                                corner[c] = float(hh & gs.u32(65535)) / 65535.0 * 2.0 - 1.0
                            n = ((corner[0] * (1.0 - fu) + corner[1] * fu) * (1.0 - fv) + (corner[2] * (1.0 - fu) + corner[3] * fu) * fv) * (1.0 - fw) + ((corner[4] * (1.0 - fu) + corner[5] * fu) * (1.0 - fv) + (corner[6] * (1.0 - fu) + corner[7] * fu) * fv) * fw
                            cv += n * (0.7 if f == 0 else 0.3)
                        if cv > 0.34:
                            stored = 1
        if stored == 0:
            gs.write(index, b, -2 - 3)
        else:
            slot = gs.atomic_add(counter, 0, 1)
            gs.write(index, b, slot)
            gs.write(owner, slot, b)


@gs.kernel(grid="owner")
def vox_fill_map(
    owner: gs.i32["nb"],
    count: gs.i32,
    height: gs.f32["ny", "nx"],
    biome: gs.i32["ny", "nx"],
    trees: gs.f32["nt", "c8"],
    treecell: gs.i32["by", "bx", "c8"],
    prm: gs.f32["c32"],
    mat: gs.Out[gs.u32["words"]],
):
    """The 512 voxels of each stored brick. Props (`trees`: x, y, base z, trunk height, trunk radius, crown radius,
    crown height, kind 0 broadleaf / 1 conifer / 2 boulder / 3 bush + 4 (leaf material + 256 bark material), in voxels) are those listed for the brick column
    in `treecell`; grass and flowers grow on grass from a hash of the column (no list)."""
    s = gs.index()
    if s < count:
        b = owner[s]
        bxn = int(prm[0])
        byn = int(prm[1])
        bx = b % bxn
        by = (b // bxn) % byn
        bz = b // (bxn * byn)
        corner = gs.local(gs.f32, 8)
        for col in range(64):
            lx = col % 8
            ly = col // 8
            x = bx * 8 + lx
            y = by * 8 + ly
            # Position in the endless land (hashes and noise): the same voxels whichever world holds them
            wx = x + int(prm[16])
            wy = y + int(prm[17])
            zfl = int(prm[22])  # the world's floor in the land (voxels): altitude of its first layer
            hg = height[y, x]
            top = int(gs.floor(hg))
            kind = biome[y, x]
            # Steep ground (cliffs, the walls of gullies): bare rock, in strata
            xa = gs.min(x + 1, height.shape[1] - 1)
            xb = gs.max(x - 1, 0)
            ya = gs.min(y + 1, height.shape[0] - 1)
            yb = gs.max(y - 1, 0)
            slope = gs.max(gs.abs(height[y, xa] - height[y, xb]), gs.abs(height[ya, x] - height[yb, x])) * 0.5
            # ── surface rules: begin (shared with `vox_far_surface`: the far relief's ground from the same rules) ──
            cliff = 1 if slope > 2.0 and kind != 3 and kind != 6 else 0
            # How steep for what grows (0 up to some 29°, 1 from 45°): flowers and tall grass thin out, and from some
            # 40° the ground breaks into patches of rock, scree and bare earth, more and more toward the cliffs
            steepf = gs.min(gs.max((slope - 0.55) / 0.45, 0.0), 1.0)
            # (the patches from smooth noise of 4 m and 1.5 m: rounded outcrops and tongues of scree, not squares)
            stv = 0.0
            for st_o in range(2):
                scs = (40.0 if st_o == 0 else 15.0) * prm[19]
                sxf = float(wx) / scs
                syf = float(wy) / scs
                six = int(gs.floor(sxf))
                siy = int(gs.floor(syf))
                sux = sxf - float(six)
                suy = syf - float(siy)
                sux = sux * sux * (3.0 - 2.0 * sux)
                suy = suy * suy * (3.0 - 2.0 * suy)
                for st_c in range(4):
                    sth = gs.u32(six + st_c % 2) * gs.u32(83492791) ^ gs.u32(siy + st_c // 2) * gs.u32(2654435761) ^ gs.u32(int(prm[3]) + 313 + st_o * 17)
                    sth = (sth ^ (sth >> gs.u32(13))) * gs.u32(1274126177)
                    stv += (0.65 if st_o == 0 else 0.35) * float((sth >> gs.u32(8)) & gs.u32(1023)) / 1023.0 * (sux if st_c % 2 == 1 else 1.0 - sux) * (suy if st_c // 2 == 1 else 1.0 - suy)
            stv = gs.min(gs.max((stv - 0.5) * 2.2 + 0.5, 0.0), 1.0)
            bare = 1 if cliff == 0 and kind != 3 and kind != 6 and kind != 10 and stv < (slope - 0.85) / 0.75 else 0
            # Mountains: a smooth field (value noise of 8 m and 2.4 m) shares the ground between alpine meadow, bare
            # rock, scree and patches of old snow, by altitude; the plants of the meadow use it too
            a4v = 0.0
            if kind == 4:
                for a4o in range(2):
                    a4s = (80.0 if a4o == 0 else 24.0) * prm[19]
                    a4x = float(wx) / a4s
                    a4y = float(wy) / a4s
                    a4i = int(gs.floor(a4x))
                    a4j = int(gs.floor(a4y))
                    a4u = a4x - float(a4i)
                    a4w = a4y - float(a4j)
                    a4u = a4u * a4u * (3.0 - 2.0 * a4u)
                    a4w = a4w * a4w * (3.0 - 2.0 * a4w)
                    for a4c in range(4):
                        a4h = gs.u32(a4i + a4c % 2) * gs.u32(83492791) ^ gs.u32(a4j + a4c // 2) * gs.u32(2654435761) ^ gs.u32(int(prm[3]) * 5 + a4o * 613)
                        a4h = (a4h ^ (a4h >> gs.u32(13))) * gs.u32(1274126177)
                        a4v += float((a4h >> gs.u32(8)) & gs.u32(1023)) / 1023.0 * (a4u if a4c % 2 == 1 else 1.0 - a4u) * (a4w if a4c // 2 == 1 else 1.0 - a4w) * (0.7 if a4o == 0 else 0.3)
            # (how far up toward the snow line: 0 at the sea, 1 at the line)
            a4up = (hg - prm[4]) / gs.max(prm[11] - prm[4], 1.0) if kind == 4 else 0.0
            # Meadow where the field is above a threshold rising with the altitude (none from a little below the
            # snow line), scree where it is low, old snow in hollows near the line, rock between
            a4mead = 1 if kind == 4 and a4v > 0.1 + a4up * a4up * a4up * 0.6 + steepf * 0.3 and cliff == 0 and bare == 0 else 0
            # ── surface rules: end ──
            for half in range(2):
                word = gs.u32(0)
                for k in range(4):
                    z = bz * 8 + half * 4 + k
                    m = 0
                    if z <= top:
                        depth = top - z
                        dirt = int(prm[15])
                        # Surface and layers by biome
                        if depth == 0:
                            # ── surface top: begin (the top voxel's material; also run alone by `vox_far_surface`) ──
                            m = 1
                            if kind == 1 or kind == 5:
                                # Forest floor: leaf litter, moss and grass in patches
                                hf = gs.u32(wx // gs.max(int(6.0 * prm[19]), 1)) * gs.u32(73856093) ^ gs.u32(wy // gs.max(int(6.0 * prm[19]), 1)) * gs.u32(19349663) ^ gs.u32(int(prm[3]) + 77)
                                hf = (hf ^ (hf >> gs.u32(13))) * gs.u32(1274126177)
                                pick = float((hf >> gs.u32(8)) & gs.u32(255)) / 255.0
                                if pick < 0.4:
                                    m = 47
                                elif pick < 0.55:
                                    m = 24
                                if kind == 5 and pick < 0.4:
                                    m = 22
                            if kind == 10:
                                # A lake drawn by a coarse world: its surface, water-coloured (`voxlakes.py`)
                                m = LAKE
                            elif kind == 6:
                                # River bed: pebbles, sand in the slow parts
                                m = 9 if ((wx * 7 + wy * 13) // gs.max(int(4.0 * prm[19]), 1)) % 5 != 0 else 4
                            elif cliff != 0:
                                m = 3 if ((z + zfl) // gs.max(int(3.0 * prm[19]), 1)) % 4 != 0 else 14
                            elif bare != 0 and float(z) <= prm[11]:
                                # A steep slope: rock showing through, scree, bare earth (by patches)
                                # (rock in the heart of a patch, scree around it, bare earth at its edge)
                                bthr = gs.max((slope - 0.85) / 0.75, 1e-3)
                                m = 3 if stv < bthr * 0.55 else (9 if stv < bthr * 0.85 else 2)
                            elif kind == 2:
                                m = 23
                            elif kind == 3:
                                m = 4
                                if float(z) < prm[4] - 6.0 * prm[19]:
                                    m = 9
                            elif kind == 4:
                                # Mountain: alpine meadow, bare rock, scree, old snow in hollows, snow on top
                                m = 3
                                if a4mead != 0:
                                    m = 1 if a4up < 0.82 or a4v > 0.8 else 25  # (moss high up)
                                elif a4v < 0.3:
                                    m = 9
                                    if a4up > 0.8 and a4v < 0.3 - (1.0 - a4up) * 1.2:
                                        m = 5
                                if float(z) > prm[11]:
                                    m = 5
                            elif kind == 5:
                                m = 1
                                if float(z) > prm[11] - 10.0 * prm[19]:
                                    m = 5
                            elif kind == 7:
                                m = 4
                            elif kind == 8:
                                # Tundra: snow, dry grass where the wind bares it
                                m = 5
                                hs8 = gs.u32(wx // gs.max(int(5.0 * prm[19]), 1)) * gs.u32(2246822519) ^ gs.u32(wy // gs.max(int(5.0 * prm[19]), 1)) * gs.u32(3266489917)
                                hs8 = (hs8 ^ (hs8 >> gs.u32(13))) * gs.u32(1274126177)
                                if float((hs8 >> gs.u32(8)) & gs.u32(255)) / 255.0 < 0.22:
                                    m = 23
                            # A coarse world (voxels larger than the plants): its top takes the colour of what covers the
                            # ground near by, from the same fields (meadows of flowers in patches of one colour, clover,
                            # dry grass): the land looks the same from afar as up close
                            if prm[19] < 0.99 and m == 1 and cliff == 0 and bare == 0 and (kind == 0 or kind == 2) and float(top) > prm[4] + 2.0 * prm[19] and float(top) < prm[11] - 12.0 * prm[19]:
                                cs5 = 50.0 * prm[19]
                                bx5 = float(wx) / cs5
                                by5 = float(wy) / cs5
                                ib5 = int(gs.floor(bx5))
                                jb5 = int(gs.floor(by5))
                                ub5 = bx5 - float(ib5)
                                vb5 = by5 - float(jb5)
                                ub5 = ub5 * ub5 * (3.0 - 2.0 * ub5)
                                vb5 = vb5 * vb5 * (3.0 - 2.0 * vb5)
                                bloom5 = 0.0
                                for c5 in range(4):
                                    hq5 = gs.u32(ib5 + c5 % 2) * gs.u32(73856093) ^ gs.u32(jb5 + c5 // 2) * gs.u32(19349663) ^ gs.u32(int(prm[3]) * 7 + 911)
                                    hq5 = (hq5 ^ (hq5 >> gs.u32(13))) * gs.u32(1274126177)
                                    bloom5 += float((hq5 >> gs.u32(8)) & gs.u32(1023)) / 1023.0 * (ub5 if c5 % 2 == 1 else 1.0 - ub5) * (vb5 if c5 // 2 == 1 else 1.0 - vb5)
                                # (the colour of the patch as near: the nearest of the scattered points, warped)
                                hw5x = bx5 + (bloom5 - 0.5) * 1.2
                                hw5y = by5 - (bloom5 - 0.5) * 1.2
                                hw5i = int(gs.floor(hw5x))
                                hw5j = int(gs.floor(hw5y))
                                hw5best = 1e9
                                hue5 = 0
                                for hw5k in range(9):
                                    hw5a = hw5i + hw5k % 3 - 1
                                    hw5b = hw5j + hw5k // 3 - 1
                                    hw5h = gs.u32(hw5a) * gs.u32(83492791) ^ gs.u32(hw5b) * gs.u32(2654435761)
                                    hw5h = (hw5h ^ (hw5h >> gs.u32(15))) * gs.u32(2246822519)
                                    hw5h = hw5h ^ (hw5h >> gs.u32(13))
                                    hw5px = float(hw5a) + 0.1 + 0.8 * float(hw5h & gs.u32(1023)) / 1023.0
                                    hw5py = float(hw5b) + 0.1 + 0.8 * float((hw5h >> gs.u32(10)) & gs.u32(1023)) / 1023.0
                                    hw5d = (hw5x - hw5px) * (hw5x - hw5px) + (hw5y - hw5py) * (hw5y - hw5py)
                                    if hw5d < hw5best:
                                        hw5best = hw5d
                                        hue5 = int((hw5h >> gs.u32(20)) % gs.u32(5))
                                gc5 = gs.u32(wx) * gs.u32(2246822519) ^ gs.u32(wy) * gs.u32(3266489917) ^ gs.u32(int(prm[3]) * 101)
                                gc5 = (gc5 ^ (gc5 >> gs.u32(15))) * gs.u32(2654435761)
                                gc5 = gc5 ^ (gc5 >> gs.u32(13))
                                r5 = float((gc5 >> gs.u32(20)) & gs.u32(1023)) / 1023.0
                                m = 46 if kind == 0 else 31
                                if kind == 0 and bloom5 - steepf * 0.6 > 0.5 and r5 < (bloom5 - steepf * 0.6 - 0.5) * 2.6:
                                    m = 34 if hue5 == 4 else 32 + hue5 % 4
                            # ── surface top: end ──
                        elif depth <= dirt:
                            m = 2
                            if cliff != 0:
                                m = 3 if ((z + zfl) // gs.max(int(3.0 * prm[19]), 1)) % 4 != 0 else 14
                            elif kind == 6:
                                m = 9 if depth < 2 else 10
                            elif kind == 3:
                                m = 4
                                if float(depth) > 3.0 * prm[19] and float(z) < prm[4] - 6.0 * prm[19]:
                                    m = 10
                            elif kind == 4:
                                m = 3
                            elif kind == 7:
                                m = 4
                        else:
                            m = 3
                            # Ore veins: clusters of 40 cm, rarer and richer with depth
                            ore = gs.max(int(4.0 * prm[19]), 1)
                            hv = gs.u32(wx // ore) * gs.u32(73856093) ^ gs.u32(wy // ore) * gs.u32(19349663) ^ gs.u32((z + zfl) // ore) * gs.u32(83492791) ^ gs.u32(int(prm[3]))
                            hv = (hv ^ (hv >> gs.u32(13))) * gs.u32(1274126177)
                            hv = hv ^ (hv >> gs.u32(16))
                            roll = int(hv % gs.u32(1000))
                            if roll < 6:
                                m = 11
                            elif roll < 9 and float(depth) > 30.0 * prm[19]:
                                m = 12
                            elif roll < 10 and float(depth) > 60.0 * prm[19]:
                                m = 13
                            elif roll > 960:
                                m = 14
                        # Caves: worms where two 3D noises are both near zero; deeper, caverns (rooms of tens of
                        # metres) where a coarse noise is high. `fz` < 1: air; 1 to 1.3: the skin of a cave. The voxel
                        # above is looked at for the skin (a floor: air over it)
                        if depth > int(prm[14]) and z + zfl > 2:
                            dm = float(depth) / (10.0 * prm[19])
                            f0 = 9.0
                            f1 = 9.0
                            cv = 0.0
                            for zo in range(2):
                                zcv = z + zfl + zo
                                cave = 0.0
                                for f in range(2):
                                    u = float(wx) / prm[13] + float(f) * 31.7
                                    v = float(wy) / prm[13] - float(f) * 12.9
                                    w = float(zcv) / (prm[13] * 0.6) + float(f) * 5.3
                                    iu = int(gs.floor(u))
                                    iv = int(gs.floor(v))
                                    iw = int(gs.floor(w))
                                    fu = u - float(iu)
                                    fv = v - float(iv)
                                    fw = w - float(iw)
                                    fu = fu * fu * (3.0 - 2.0 * fu)
                                    fv = fv * fv * (3.0 - 2.0 * fv)
                                    fw = fw * fw * (3.0 - 2.0 * fw)
                                    for c in range(8):
                                        hh = gs.u32(iu + c % 2) * gs.u32(374761393) + gs.u32(iv + (c // 2) % 2) * gs.u32(668265263) + gs.u32(iw + c // 4) * gs.u32(2147483647) + gs.u32(int(prm[3]) * 13 + f * 977)
                                        hh = (hh ^ (hh >> gs.u32(13))) * gs.u32(1274126177)
                                        hh = hh ^ (hh >> gs.u32(16))
                                        corner[c] = float(hh & gs.u32(65535)) / 65535.0 * 2.0 - 1.0
                                    n = ((corner[0] * (1.0 - fu) + corner[1] * fu) * (1.0 - fv) + (corner[2] * (1.0 - fu) + corner[3] * fu) * fv) * (1.0 - fw) + ((corner[4] * (1.0 - fu) + corner[5] * fu) * (1.0 - fv) + (corner[6] * (1.0 - fu) + corner[7] * fu) * fv) * fw
                                    cave += n * n
                                fz = cave / prm[12]
                                if dm > 12.0:
                                    cv = 0.0
                                    for f in range(2):
                                        csc = prm[13] * (5.0 if f == 0 else 2.2)
                                        u = float(wx) / csc + float(f) * 17.1
                                        v = float(wy) / csc - float(f) * 8.3
                                        w = float(zcv) / (csc * 0.45) + float(f) * 2.9
                                        iu = int(gs.floor(u))
                                        iv = int(gs.floor(v))
                                        iw = int(gs.floor(w))
                                        fu = u - float(iu)
                                        fv = v - float(iv)
                                        fw = w - float(iw)
                                        fu = fu * fu * (3.0 - 2.0 * fu)
                                        fv = fv * fv * (3.0 - 2.0 * fv)
                                        fw = fw * fw * (3.0 - 2.0 * fw)
                                        for c in range(8):
                                            hh = gs.u32(iu + c % 2) * gs.u32(374761393) + gs.u32(iv + (c // 2) % 2) * gs.u32(668265263) + gs.u32(iw + c // 4) * gs.u32(2147483647) + gs.u32(int(prm[3]) * 29 + 5003 + f * 311)
                                            hh = (hh ^ (hh >> gs.u32(13))) * gs.u32(1274126177)
                                            hh = hh ^ (hh >> gs.u32(16))
                                            corner[c] = float(hh & gs.u32(65535)) / 65535.0 * 2.0 - 1.0
                                        n = ((corner[0] * (1.0 - fu) + corner[1] * fu) * (1.0 - fv) + (corner[2] * (1.0 - fu) + corner[3] * fu) * fv) * (1.0 - fw) + ((corner[4] * (1.0 - fu) + corner[5] * fu) * (1.0 - fv) + (corner[6] * (1.0 - fu) + corner[7] * fu) * fv) * fw
                                        cv += n * (0.7 if f == 0 else 0.3)
                                    # (they close up toward 12 m under the ground)
                                    fz = gs.min(fz, 1.0 + (0.4 + gs.max(18.0 - dm, 0.0) * 0.04 - cv) / 0.08)
                                if zo == 0:
                                    f0 = fz
                                    if f0 >= 1.3:
                                        break
                                else:
                                    f1 = fz
                            if f0 < 1.0:
                                m = 0
                            elif f0 < 1.3:
                                # The skin of a cave: a floor of gravel, clay and moss with patches of glowing fungi,
                                # pools of lava far down; on the walls, rare clusters of crystals (40 cm) and fungi
                                cl = gs.max(int(2.0 * prm[19]), 1)
                                hcv = gs.u32(wx // cl) * gs.u32(73856093) ^ gs.u32(wy // cl) * gs.u32(19349663) ^ gs.u32((z + zfl) // cl) * gs.u32(83492791) ^ gs.u32(int(prm[3]) * 7 + 41)
                                hcv = (hcv ^ (hcv >> gs.u32(13))) * gs.u32(1274126177)
                                hcv = hcv ^ (hcv >> gs.u32(16))
                                rc = int(hcv % gs.u32(1000))
                                hk = gs.u32(wx // (2 * cl)) * gs.u32(83492791) ^ gs.u32(wy // (2 * cl)) * gs.u32(73856093) ^ gs.u32((z + zfl) // (2 * cl)) * gs.u32(19349663) ^ gs.u32(int(prm[3]) * 3 + 977)
                                hk = (hk ^ (hk >> gs.u32(13))) * gs.u32(1274126177)
                                hk = hk ^ (hk >> gs.u32(16))
                                rk = int(hk % gs.u32(1000))
                                if f1 < 1.0:
                                    if dm > 60.0 and rk < 8:
                                        m = LAVA
                                    elif rc < 380:
                                        m = GRAVEL
                                    elif rc < 520:
                                        m = CLAY
                                    elif rc < 700 and dm < 40.0:
                                        m = MOSS
                                    elif rk < 12:
                                        m = GLOWSHROOM
                                elif rk < 5 and dm > 10.0:
                                    m = CRYSTAL
                                elif rk >= 995:
                                    m = GLOWSHROOM
                    else:
                        # Props of this brick column: trees (trunk, branches, crown), boulders, bushes
                        k10 = prm[19]
                        for t in range(8):
                            ti = treecell[by, bx, t]
                            if ti >= 0 and m == 0:
                                dx = float(x) + 0.5 - trees[ti, 0]
                                dy = float(y) + 0.5 - trees[ti, 1]
                                dz = float(z) + 0.5 - trees[ti, 2]
                                r2 = dx * dx + dy * dy
                                # Kind (0 broadleaf, 1 conifer, 2 boulder, 3 bush) and the materials of a tree (bark, leaves:
                                # 0 for the plain wood and leaves), packed: kind + 4 (leaves + 256 bark)
                                code = int(trees[ti, 7] + 0.5)
                                pk = float(code % 4)
                                leafm = (code // 4) % 256
                                barkm = code // 1024
                                if barkm == 0:
                                    barkm = 6
                                if leafm == 0:
                                    leafm = 7 if pk < 0.5 else 22
                                hv = gs.u32(wx) * gs.u32(2654435761) ^ gs.u32(wy) * gs.u32(2246822519) ^ gs.u32(z + zfl) * gs.u32(3266489917)
                                hv = (hv ^ (hv >> gs.u32(15))) * gs.u32(2246822519)
                                gap = float(hv & gs.u32(255)) / 255.0
                                # Clumps of 3 × 3 × 3 voxels (at 10 cm): leaves gather in tufts, rock in lumps
                                cl = gs.max(int(3.0 * k10), 1)
                                hcl = gs.u32(wx // cl + (int(trees[ti, 0]) + int(prm[16])) * 7) * gs.u32(73856093) ^ gs.u32(wy // cl) * gs.u32(19349663) ^ gs.u32((z + zfl) // cl) * gs.u32(83492791)
                                hcl = (hcl ^ (hcl >> gs.u32(13))) * gs.u32(1274126177)
                                clump = float((hcl >> gs.u32(8)) & gs.u32(255)) / 255.0
                                if pk > 1.5:
                                    # Boulder (2) or bush (3): a lumpy ellipsoid
                                    rr = trees[ti, 5]
                                    hh2 = trees[ti, 6]
                                    e = r2 / (rr * rr) + (dz - hh2 * 0.35) * (dz - hh2 * 0.35) / (hh2 * hh2 * 0.42)
                                    if pk < 2.5:
                                        if e < 0.82 + 0.3 * clump:
                                            m = 14 if ((int(trees[ti, 0]) + int(prm[16]) + int(trees[ti, 1]) + int(prm[17])) % 3 + 3) % 3 == 0 else 3
                                            if dz > hh2 * 0.45 and clump > 0.45:
                                                m = 24
                                    elif e < 0.7 + 0.35 * clump and gap > 0.18:
                                        m = 37
                                        if gap > 0.985 and e > 0.5:
                                            m = 32 + ((int(trees[ti, 1]) + int(prm[17])) % 2 + 2) % 2 * 2
                                else:
                                    # Trunk tapering to 60 % at the top, a little wider at the foot
                                    tr = trees[ti, 4] * (1.0 - 0.4 * gs.min(gs.max(dz / trees[ti, 3], 0.0), 1.0)) + 0.8 * k10 * gs.max(1.0 - dz / (4.0 * k10), 0.0)
                                    if dz >= -k10 and dz < trees[ti, 3] and r2 < tr * tr:
                                        m = barkm
                                    else:
                                        cr = trees[ti, 5]
                                        ch = trees[ti, 6]
                                        zc = dz - (trees[ti, 3] - ch * 0.35)
                                        if pk < 0.5:
                                            # Crown of five masses of foliage at the ends of branches from the trunk
                                            best = 9.0
                                            for blob in range(5):
                                                hb = gs.u32(ti * 5 + blob) * gs.u32(2654435761)
                                                hb = (hb ^ (hb >> gs.u32(15))) * gs.u32(2246822519)
                                                ang = float(hb & gs.u32(1023)) / 1023.0 * 6.2831853
                                                off = 0.0 if blob == 0 else 0.5 * cr
                                                bxo = gs.cos(ang) * off
                                                byo = gs.sin(ang) * off
                                                bzo = (0.0 if blob == 0 else -0.15 * ch + float((hb >> gs.u32(10)) & gs.u32(255)) / 255.0 * 0.3 * ch)
                                                sc = 1.0 if blob == 0 else 0.62
                                                ex = dx - bxo
                                                ey = dy - byo
                                                ez = zc - ch * 0.5 - bzo
                                                e = (ex * ex + ey * ey) / (cr * cr * sc * sc) + ez * ez / (ch * ch * 0.25 * sc * sc)
                                                best = gs.min(best, e)
                                                # Branch: from the trunk at 70 % of its height to the centre of the mass
                                                if blob > 0 and m == 0:
                                                    ax0 = 0.0
                                                    ay0 = 0.0
                                                    az0 = trees[ti, 3] * 0.7
                                                    ax1 = bxo
                                                    ay1 = byo
                                                    az1 = trees[ti, 3] - ch * 0.35 + ch * 0.5 + bzo
                                                    sx_ = ax1 - ax0
                                                    sy_ = ay1 - ay0
                                                    sz_ = az1 - az0
                                                    sl = sx_ * sx_ + sy_ * sy_ + sz_ * sz_
                                                    tt = gs.min(gs.max((dx * sx_ + dy * sy_ + (dz - az0) * sz_) / gs.max(sl, 1e-3), 0.0), 1.0)
                                                    qx_ = dx - sx_ * tt
                                                    qy_ = dy - sy_ * tt
                                                    qz_ = dz - az0 - sz_ * tt
                                                    br = trees[ti, 4] * (0.55 - 0.3 * tt)
                                                    if qx_ * qx_ + qy_ * qy_ + qz_ * qz_ < br * br:
                                                        m = barkm
                                            # Leaves in tufts, thinner toward the edge, with holes the light comes through
                                            if m == 0 and best < 1.0 and clump > 0.22 + 0.55 * gs.max(best - 0.45, 0.0) and gap > 0.12:
                                                m = leafm
                                        else:
                                            zz = dz - trees[ti, 3] * 0.25
                                            hc = trees[ti, 3] * 0.85
                                            if zz > 0.0 and zz < hc:
                                                rad = cr * (1.0 - zz / hc)
                                                # Layered branches: wider every 60 cm
                                                rad = rad * (0.7 + 0.3 * (1.0 - ((zz / (6.0 * k10)) - gs.floor(zz / (6.0 * k10)))))
                                                if r2 < rad * rad and gap > 0.12 and clump > 0.15:
                                                    m = leafm
                        # Ground cover on grass and forest floors (below the snow): a low carpet of clover, blades of
                        # grass taller in lush places, meadows of flowers in patches of one colour, ferns in forests.
                        # Smooth fields from value noise (3 m: lushness, 5 m: blooming), a hash per column.
                        gcol = gs.u32(wx) * gs.u32(2246822519) ^ gs.u32(wy) * gs.u32(3266489917) ^ gs.u32(int(prm[3]) * 101)
                        gcol = (gcol ^ (gcol >> gs.u32(15))) * gs.u32(2654435761)
                        gcol = gcol ^ (gcol >> gs.u32(13))
                        if m == 0 and cliff == 0 and bare == 0 and (kind == 0 or kind == 1 or kind == 5 or kind == 2 or (a4mead != 0 and a4up < 0.82)) and float(top) > prm[4] + 2.0 * k10 and float(top) < prm[11] - 12.0 * k10:
                            lush = 0.0
                            bloom = 0.0
                            hue = 0
                            for fld in range(2):
                                csz = 30.0 * k10 if fld == 0 else 50.0 * k10
                                fx = float(wx) / csz
                                fy = float(wy) / csz
                                ix_ = int(gs.floor(fx))
                                iy_ = int(gs.floor(fy))
                                ux = fx - float(ix_)
                                uy = fy - float(iy_)
                                ux = ux * ux * (3.0 - 2.0 * ux)
                                uy = uy * uy * (3.0 - 2.0 * uy)
                                acc = 0.0
                                for c in range(4):
                                    hq = gs.u32(ix_ + c % 2) * gs.u32(73856093) ^ gs.u32(iy_ + c // 2) * gs.u32(19349663) ^ gs.u32(int(prm[3]) * 7 + fld * 911)
                                    hq = (hq ^ (hq >> gs.u32(13))) * gs.u32(1274126177)
                                    val = float((hq >> gs.u32(8)) & gs.u32(1023)) / 1023.0
                                    acc += val * (ux if c % 2 == 1 else 1.0 - ux) * (uy if c // 2 == 1 else 1.0 - uy)
                                if fld == 0:
                                    lush = acc
                                else:
                                    bloom = acc
                            # The colour of the patch: that of the nearest of points scattered one per cell of 5 m, the
                            # position warped a little by the blooming: patches of rounded, irregular outline, not squares
                            hwx = float(wx) / (50.0 * k10) + (bloom - 0.5) * 1.2
                            hwy = float(wy) / (50.0 * k10) - (bloom - 0.5) * 1.2
                            hwi = int(gs.floor(hwx))
                            hwj = int(gs.floor(hwy))
                            hwbest = 1e9
                            for hwk in range(9):
                                hwa = hwi + hwk % 3 - 1
                                hwb = hwj + hwk // 3 - 1
                                hwh = gs.u32(hwa) * gs.u32(83492791) ^ gs.u32(hwb) * gs.u32(2654435761)
                                hwh = (hwh ^ (hwh >> gs.u32(15))) * gs.u32(2246822519)
                                hwh = hwh ^ (hwh >> gs.u32(13))
                                hwpx = float(hwa) + 0.1 + 0.8 * float(hwh & gs.u32(1023)) / 1023.0
                                hwpy = float(hwb) + 0.1 + 0.8 * float((hwh >> gs.u32(10)) & gs.u32(1023)) / 1023.0
                                hwd = (hwx - hwpx) * (hwx - hwpx) + (hwy - hwpy) * (hwy - hwpy)
                                if hwd < hwbest:
                                    hwbest = hwd
                                    hue = int((hwh >> gs.u32(20)) % gs.u32(5))
                            forest_floor = kind == 1 or kind == 5
                            dzg = float(z - top)
                            r1 = float(gcol & gs.u32(1023)) / 1023.0
                            r2 = float((gcol >> gs.u32(10)) & gs.u32(1023)) / 1023.0
                            r3 = float((gcol >> gs.u32(20)) & gs.u32(1023)) / 1023.0
                            # Blades: sparse, taller where lush
                            # Blades: sparse, mostly one voxel over the carpet, the tall ones only where very lush
                            blade = (0.06 + 0.22 * lush) * (1.0 - 0.7 * steepf)
                            if forest_floor:
                                blade = blade * 0.4
                            if kind == 4:
                                # Alpine meadow: short sparse grass, blooming in patches
                                blade = blade * 0.55
                                lush = lush * 0.4
                            gh = 0.0
                            if r1 < blade:
                                gh = (1.0 + gs.floor(r2 * r2 * r2 * (1.0 + 4.0 * lush * lush))) * k10
                            # Flowers: in blooming patches (meadows), one colour per patch, a few others mixed in
                            fh = 0.0
                            # (fewer on a steep slope, none from some 45°)
                            bloom = bloom - steepf * 0.6
                            if not forest_floor and kind != 2 and bloom > 0.5 and r3 < (bloom - 0.5) * 1.3:
                                fh = (1.0 + gs.floor(r2 * 2.0)) * k10 + k10
                            # Ferns in forests: clumps
                            fern = 0.0
                            if forest_floor and lush > 0.55 and r3 < (lush - 0.55) * 1.6:
                                fern = (2.0 + gs.floor(r2 * 3.0)) * k10
                            if dzg >= 1.0:
                                if dzg <= fh:
                                    m = 30
                                    if dzg > fh - k10:
                                        flower = hue if r1 > 0.2 else int(r1 * 25.0) % 5
                                        m = 32 + flower % 4
                                        if flower == 4:
                                            m = 34
                                elif dzg <= fern:
                                    m = 36
                                elif dzg <= gh:
                                    m = 31 if kind == 2 else 30
                                elif dzg <= k10 and kind != 2:
                                    # The carpet: clover over most of the ground, less in forests (litter there)
                                    carpet = (0.45 + 0.45 * lush) * (1.0 - 0.6 * steepf)
                                    if forest_floor:
                                        carpet = (0.25 + 0.35 * lush) * (1.0 - 0.6 * steepf)
                                    if r2 < carpet:
                                        m = 46
                    word = word | (gs.u32(m) << gs.u32(k * 8))
                gs.write(mat, s * 128 + half * 64 + col, word)


# ───────────────────────── Erosion ─────────────────────────


@gs.kernel(grid=("n",))
def ero_droplets(
    seeds: gs.i32["n"],
    height: gs.f32["gy", "gx"],
    prm: gs.f32["c16"],
    delta: gs.Out[gs.f32["gy", "gx"]],
    flow: gs.Out[gs.f32["gy", "gx"]],
):
    """Hydraulic erosion by droplets (Beyer 2015): each thread a raindrop that runs down the height field, picks up
    sediment where it speeds up and can carry more, drops it where it slows down or climbs; `delta` gathers the
    changes of height, `flow` where the water went (the channels of the rivers). Heights in cells. `prm`: 0 inertia,
    1 capacity, 2 erosion rate, 3 deposition rate, 4 evaporation, 5 gravity, 6 least slope, 7 steps, 8 seed."""
    d = gs.index()
    gy = height.shape[0]
    gx = height.shape[1]
    hs = gs.u32(seeds[d]) * gs.u32(2654435761) ^ gs.u32(int(prm[8]))
    hs = (hs ^ (hs >> gs.u32(16))) * gs.u32(2246822519)
    hs = hs ^ (hs >> gs.u32(13))
    px = float(hs & gs.u32(65535)) / 65536.0 * float(gx - 2) + 0.5
    hs = (hs ^ (hs >> gs.u32(16))) * gs.u32(3266489917)
    py = float(hs & gs.u32(65535)) / 65536.0 * float(gy - 2) + 0.5
    dx = 0.0
    dy = 0.0
    speed = 1.0
    water = 1.0
    sediment = 0.0
    for step in range(96):
        if step >= int(prm[7]):
            break
        ix = int(px)
        iy = int(py)
        if ix < 0 or iy < 0 or ix >= gx - 1 or iy >= gy - 1:
            break
        fx = px - float(ix)
        fy = py - float(iy)
        h00 = height[iy, ix]
        h10 = height[iy, ix + 1]
        h01 = height[iy + 1, ix]
        h11 = height[iy + 1, ix + 1]
        gxd = (h10 - h00) * (1.0 - fy) + (h11 - h01) * fy
        gyd = (h01 - h00) * (1.0 - fx) + (h11 - h10) * fx
        hold = h00 * (1.0 - fx) * (1.0 - fy) + h10 * fx * (1.0 - fy) + h01 * (1.0 - fx) * fy + h11 * fx * fy
        dx = dx * prm[0] - gxd * (1.0 - prm[0])
        dy = dy * prm[0] - gyd * (1.0 - prm[0])
        ln = gs.sqrt(dx * dx + dy * dy)
        if ln < 1e-6:
            break
        dx = dx / ln
        dy = dy / ln
        nx_ = px + dx
        ny_ = py + dy
        jx = int(nx_)
        jy = int(ny_)
        if jx < 0 or jy < 0 or jx >= gx - 1 or jy >= gy - 1:
            break
        gfx_ = nx_ - float(jx)
        gfy_ = ny_ - float(jy)
        hnew = height[jy, jx] * (1.0 - gfx_) * (1.0 - gfy_) + height[jy, jx + 1] * gfx_ * (1.0 - gfy_) + height[jy + 1, jx] * (1.0 - gfx_) * gfy_ + height[jy + 1, jx + 1] * gfx_ * gfy_
        dh = hnew - hold
        cap = gs.max(-dh, prm[6]) * speed * water * prm[1]
        if sediment > cap or dh > 0.0:
            amount = gs.min(dh, sediment) if dh > 0.0 else (sediment - cap) * prm[3]
            sediment -= amount
            gs.atomic_add(delta, (iy, ix), amount * (1.0 - fx) * (1.0 - fy))
            gs.atomic_add(delta, (iy, ix + 1), amount * fx * (1.0 - fy))
            gs.atomic_add(delta, (iy + 1, ix), amount * (1.0 - fx) * fy)
            gs.atomic_add(delta, (iy + 1, ix + 1), amount * fx * fy)
        else:
            amount = gs.min((cap - sediment) * prm[2], -dh)
            # Taken from the 3 × 3 cells around (a wider bed than one cell)
            for c in range(9):
                cx = gs.min(gs.max(ix + c % 3 - 1, 0), gx - 1)
                cy = gs.min(gs.max(iy + c // 3 - 1, 0), gy - 1)
                wgt = 0.25 if c == 4 else (0.125 if (c % 2) == 1 else 0.0625)
                gs.atomic_add(delta, (cy, cx), -amount * wgt)
            sediment += amount
        gs.atomic_add(flow, (iy, ix), water)
        speed = gs.sqrt(gs.max(speed * speed - dh * prm[5], 0.0))
        water = water * (1.0 - prm[4])
        px = nx_
        py = ny_


@gs.kernel
def ero_apply(height: gs.f32["gy", "gx"], delta: gs.f32["gy", "gx"]) -> gs.f32["gy", "gx"]:
    """The height after a batch of droplets, the change of one batch limited (thousands of drops run at once on the
    same heights: unbounded, their sum would dig pits that grow from batch to batch)."""
    j, i = gs.index()
    return height[j, i] + gs.min(gs.max(delta[j, i], -0.25), 0.25)


# ───────────────────────── Trees stamped into the world ─────────────────────────


@gs.kernel(grid=("n", "p"))
def vox_stamp_tufts(
    tufts: gs.f32["n", "c8"], index: gs.i32["nb"], dims: gs.i32["c3"], prm: gs.f32["c4"], parts: gs.i32["p"],
    mat: gs.Out[gs.u32["words"]],
):
    """Tufts of leaves into the air (never over ground or bark): `tufts` (x, y, z, radius in voxels, vertical
    flattening, density, material, seed), one thread per tuft. A tuft is a lumpy blob, star-shaped around its centre
    (how far it reaches depends on the direction only, from a few waves of the seed): every leaf sees the centre
    through leaves, so no piece of a tuft floats apart. Lower density, deeper lumps. All tufts of a call have the same
    material (no mixed bytes). `prm` is unused (kept for the call). Each tuft is shared by the threads of `parts`
    (16: every 16th voxel of its box each)."""
    t, part = gs.index()
    cx = tufts[t, 0]
    cy = tufts[t, 1]
    cz = tufts[t, 2]
    r = gs.max(tufts[t, 3], 0.6)
    fl = tufts[t, 4]
    m = int(tufts[t, 6])
    sd = gs.u32(int(tufts[t, 7]))
    n = int(gs.ceil(r)) * 2 + 1
    x0 = int(gs.floor(cx)) - n // 2
    y0 = int(gs.floor(cy)) - n // 2
    z0 = int(gs.floor(cz)) - n // 2
    # Waves of the reach over the directions: three random directions and phases from the seed
    hs = (sd ^ (sd >> gs.u32(15))) * gs.u32(2246822519)
    wv = gs.local(gs.f32, 12)
    for q in range(12):
        hs = (hs ^ (hs >> gs.u32(13))) * gs.u32(3266489917) + gs.u32(q * 7919)
        wv[q] = float((hs >> gs.u32(8)) & gs.u32(65535)) / 65535.0 * 2.0 - 1.0
    depth = 0.25 + 0.4 * (1.0 - gs.min(tufts[t, 5], 1.0))
    for kk in range(579):
        k = kk * 16 + part
        if k >= n * n * n:
            break
        x = x0 + k % n
        y = y0 + (k // n) % n
        z = z0 + k // (n * n)
        ex = (float(x) + 0.5 - cx) / r
        ey = (float(y) + 0.5 - cy) / r
        ez = (float(z) + 0.5 - cz) / (r * fl)
        e = ex * ex + ey * ey + ez * ez
        if e < 1.0 and x >= 0 and y >= 0 and z >= 0 and x < dims[0] * 8 and y < dims[1] * 8 and z < dims[2] * 8:
            el = gs.sqrt(e) + 1e-6
            ux = ex / el
            uy = ey / el
            uz = ez / el
            wave = 0.0
            for q in range(3):
                wave += gs.sin((wv[q * 4] * ux + wv[q * 4 + 1] * uy + wv[q * 4 + 2] * uz) * (2.5 + 2.0 * float(q)) + wv[q * 4 + 3] * 3.14159) / (1.0 + float(q))
            reach = 1.0 - depth * (0.5 + 0.35 * wave)
            if el < reach or el < 0.45:
                slot = index[((z >> 3) * dims[1] + (y >> 3)) * dims[0] + (x >> 3)]
                if slot >= 0:
                    w = slot * 128 + ((z & 7) >> 2) * 64 + (y & 7) * 8 + (x & 7)
                    old = gs.atomic_or(mat, w, gs.u32(0))
                    cur = int((old >> gs.u32((z & 3) * 8)) & gs.u32(255))
                    # Into air, or over the low plants of the ground (clover, grass)
                    if cur == 0 or cur == 30 or cur == 31 or cur == 46:
                        gs.atomic_and(mat, w, ~(gs.u32(255) << gs.u32((z & 3) * 8)))
                        gs.atomic_or(mat, w, gs.u32(m) << gs.u32((z & 3) * 8))


@gs.kernel(grid=("n", "p"))
def vox_stamp_segments(
    segs: gs.f32["n", "c9"], index: gs.i32["nb"], dims: gs.i32["c3"], prm: gs.f32["c4"], parts: gs.i32["p"],
    mat: gs.Out[gs.u32["words"]],
):
    """Bark: tapered capsules `segs` (x0, y0, z0, x1, y1, z1, r0, r1 in voxels, material), one thread per segment,
    written over air, leaves and plants (not over the ground: roots go into it unseen). A branch thinner than
    `prm[0]` voxels is skipped (coarse worlds); one thinner than a voxel is the line of voxels it crosses, face to face. All segments of a
    call have the same material. A capsule is shared by the threads of `parts` (16: every 16th voxel of its box
    each); a twig's line is walked by the first."""
    s, part = gs.index()
    ax = segs[s, 0]
    ay = segs[s, 1]
    az = segs[s, 2]
    bx = segs[s, 3]
    by = segs[s, 4]
    bz = segs[s, 5]
    ra = segs[s, 6]
    rb = segs[s, 7]
    m = int(segs[s, 8])
    if gs.max(ra, rb) >= prm[0] and gs.max(ra, rb) < 0.87 and part == 0:
        # A twig thinner than a voxel: the voxels the line crosses, one after the other through their faces (a
        # sphere test would leave gaps and corner-only contacts along a diagonal)
        gx = int(gs.floor(ax))
        gy = int(gs.floor(ay))
        gz = int(gs.floor(az))
        ex = int(gs.floor(bx))
        ey = int(gs.floor(by))
        ez = int(gs.floor(bz))
        ddx = bx - ax
        ddy = by - ay
        ddz = bz - az
        stx = 1 if ddx > 0.0 else -1
        sty = 1 if ddy > 0.0 else -1
        stz = 1 if ddz > 0.0 else -1
        tmx = (float(gx + (1 if stx > 0 else 0)) - ax) / ddx if gs.abs(ddx) > 1e-7 else 1e30
        tmy = (float(gy + (1 if sty > 0 else 0)) - ay) / ddy if gs.abs(ddy) > 1e-7 else 1e30
        tmz = (float(gz + (1 if stz > 0 else 0)) - az) / ddz if gs.abs(ddz) > 1e-7 else 1e30
        tdx = 1.0 / gs.max(gs.abs(ddx), 1e-7)
        tdy = 1.0 / gs.max(gs.abs(ddy), 1e-7)
        tdz = 1.0 / gs.max(gs.abs(ddz), 1e-7)
        for k in range(512):
            if gx >= 0 and gy >= 0 and gz >= 0 and gx < dims[0] * 8 and gy < dims[1] * 8 and gz < dims[2] * 8:
                slot_t = index[((gz >> 3) * dims[1] + (gy >> 3)) * dims[0] + (gx >> 3)]
                if slot_t >= 0:
                    w_t = slot_t * 128 + ((gz & 7) >> 2) * 64 + (gy & 7) * 8 + (gx & 7)
                    old_t = gs.atomic_or(mat, w_t, gs.u32(0))
                    cur_t = int((old_t >> gs.u32((gz & 3) * 8)) & gs.u32(255))
                    if cur_t == 0 or cur_t == 6 or cur_t == 7 or cur_t == 22 or (cur_t >= 30 and cur_t <= 46) or cur_t >= 48:
                        gs.atomic_and(mat, w_t, ~(gs.u32(255) << gs.u32((gz & 3) * 8)))
                        gs.atomic_or(mat, w_t, gs.u32(m) << gs.u32((gz & 3) * 8))
            if gx == ex and gy == ey and gz == ez:
                break
            if tmx > 1.0 and tmy > 1.0 and tmz > 1.0:
                break
            if tmx < tmy and tmx < tmz:
                tmx += tdx
                gx += stx
            elif tmy < tmz:
                tmy += tdy
                gy += sty
            else:
                tmz += tdz
                gz += stz
    elif gs.max(ra, rb) >= prm[0] and gs.max(ra, rb) >= 0.87:
        rmax = gs.max(gs.max(ra, rb), 0.55)
        x0 = int(gs.floor(gs.min(ax, bx) - rmax))
        y0 = int(gs.floor(gs.min(ay, by) - rmax))
        z0 = int(gs.floor(gs.min(az, bz) - rmax))
        nx = int(gs.floor(gs.max(ax, bx) + rmax)) - x0 + 1
        ny = int(gs.floor(gs.max(ay, by) + rmax)) - y0 + 1
        nz = int(gs.floor(gs.max(az, bz) + rmax)) - z0 + 1
        dx = bx - ax
        dy = by - ay
        dz = bz - az
        ll = gs.max(dx * dx + dy * dy + dz * dz, 1e-6)
        for kk in range(1024):
            k = kk * 16 + part
            if k >= nx * ny * nz:
                break
            x = x0 + k % nx
            y = y0 + (k // nx) % ny
            z = z0 + k // (nx * ny)
            px = float(x) + 0.5 - ax
            py = float(y) + 0.5 - ay
            pz = float(z) + 0.5 - az
            t = gs.min(gs.max((px * dx + py * dy + pz * dz) / ll, 0.0), 1.0)
            qx = px - dx * t
            qy = py - dy * t
            qz = pz - dz * t
            rr = gs.max(ra + (rb - ra) * t, 0.5)
            if qx * qx + qy * qy + qz * qz <= rr * rr and x >= 0 and y >= 0 and z >= 0 and x < dims[0] * 8 and y < dims[1] * 8 and z < dims[2] * 8:
                slot = index[((z >> 3) * dims[1] + (y >> 3)) * dims[0] + (x >> 3)]
                if slot >= 0:
                    w = slot * 128 + ((z & 7) >> 2) * 64 + (y & 7) * 8 + (x & 7)
                    old = gs.atomic_or(mat, w, gs.u32(0))
                    cur = int((old >> gs.u32((z & 3) * 8)) & gs.u32(255))
                    # Over air, leaves, needles, plants and other bark; not over the ground
                    if cur == 0 or cur == 6 or cur == 7 or cur == 22 or (cur >= 30 and cur <= 46) or cur >= 48:
                        gs.atomic_and(mat, w, ~(gs.u32(255) << gs.u32((z & 3) * 8)))
                        gs.atomic_or(mat, w, gs.u32(m) << gs.u32((z & 3) * 8))


# ── The far relief's ground, from the generator's own rules ──

_FAR_SURFACE = None


def vox_far_surface():
    """Kernel `(hc, hxp, hxm, hyp, hym, kind, lakes, prm) -> material`: the material `vox_fill_map` puts on top of the
    ground at points of a grid (`prm[16:18]` its corner, `prm[18]` its step, in voxels): `hc` the ground there (voxels),
    `hxp`..`hym` one voxel off along ±x and ±y (the slope), `kind` the biome (10 where `lakes` is: a lake dug there). Its body is the code of `vox_fill_map`
    between its `surface rules` and `surface top` marks, taken from this file: the far relief's ground is chosen by the
    very rules that make the voxels (as a far LOD downsampled from them), not by rules of its own."""
    global _FAR_SURFACE
    if _FAR_SURFACE is not None:
        return _FAR_SURFACE
    import inspect
    import itertools
    import linecache
    import textwrap

    lines = inspect.getsource(vox_fill_map).split("\n")

    def block(name: str) -> str:
        a = next(i for i, s in enumerate(lines) if f"── {name}: begin" in s)
        b = next(i for i, s in enumerate(lines) if f"── {name}: end" in s)
        return textwrap.indent(textwrap.dedent("\n".join(lines[a + 1 : b])), " " * 8)

    src = f'''LAKE = {LAKE}


def vox_far_surface(hc: gs.f32["ny", "nx"], hxp: gs.f32["ny", "nx"], hxm: gs.f32["ny", "nx"], hyp: gs.f32["ny", "nx"],
                    hym: gs.f32["ny", "nx"], biome: gs.i32["ny", "nx"], lakes: gs.i32["ny", "nx"],
                    prm: gs.f32["c32"]) -> gs.i32["ny", "nx"]:
    j, i = gs.index()
    m = 0
    if j < hc.shape[0] and i < hc.shape[1]:
        wx = int(gs.floor(prm[16] + float(i) * prm[18]))
        wy = int(gs.floor(prm[17] + float(j) * prm[18]))
        zfl = int(prm[22])
        hg = hc[j, i]
        top = int(gs.floor(hg))
        kind = biome[j, i]
        if lakes[j, i] == 10:
            kind = 10
        slope = gs.max(gs.abs(hxp[j, i] - hxm[j, i]), gs.abs(hyp[j, i] - hym[j, i])) * 0.5
{block("surface rules")}
        z = top
{block("surface top")}
    return m
'''
    fname = f"<kvoxgen-far-surface-{next(itertools.count())}>"
    linecache.cache[fname] = (len(src), None, src.splitlines(True), fname)
    ns = {"gs": gs, "__name__": __name__}
    exec(compile(src, fname, "exec"), ns)
    _FAR_SURFACE = gs.kernel(ns["vox_far_surface"])
    return _FAR_SURFACE


@gs.kernel
def far_albedo(m0: gs.i32["ny", "nx"], m1: gs.i32["ny", "nx"], m2: gs.i32["ny", "nx"], m3: gs.i32["ny", "nx"],
               pal: gs.f32["np", "c3"], prm: gs.f32["c4"]) -> (gs.f32["ny", "nx"], gs.f32["ny", "nx"], gs.f32["ny", "nx"], gs.i32["ny", "nx"]):
    """The mean albedo (r, g, b) of the materials at four points of each cell (`m0`..`m3`, `pal` the palette), and one
    of them drawn by a hash of the cell (`prm[0:2]` the corner of the grid in cells of the land, `prm[2]` the seed)."""
    j, i = gs.index()
    r = 0.0
    g = 0.0
    b = 0.0
    mc = 0
    if j < m0.shape[0] and i < m0.shape[1]:
        r = (pal[m0[j, i], 0] + pal[m1[j, i], 0] + pal[m2[j, i], 0] + pal[m3[j, i], 0]) * 0.25
        g = (pal[m0[j, i], 1] + pal[m1[j, i], 1] + pal[m2[j, i], 1] + pal[m3[j, i], 1]) * 0.25
        b = (pal[m0[j, i], 2] + pal[m1[j, i], 2] + pal[m2[j, i], 2] + pal[m3[j, i], 2]) * 0.25
        ph = gs.u32(int(prm[0]) + i) * gs.u32(2654435761) ^ gs.u32(int(prm[1]) + j) * gs.u32(40503) ^ gs.u32(int(prm[2]) * 97531)
        ph = (ph ^ (ph >> gs.u32(15))) * gs.u32(2246822519)
        pk = int((ph >> gs.u32(11)) & gs.u32(3))
        mc = m0[j, i] if pk == 0 else (m1[j, i] if pk == 1 else (m2[j, i] if pk == 2 else m3[j, i]))
    return r, g, b, mc


@gs.kernel
def far_blur(r: gs.f32["ny", "nx"], g: gs.f32["ny", "nx"], b: gs.f32["ny", "nx"], prm: gs.f32["c4"]) -> (gs.f32["ny", "nx"], gs.f32["ny", "nx"], gs.f32["ny", "nx"]):
    """One pass of a box blur (`prm[3]`: 0 along x, 1 along y) as wide as a cube of the far relief there: `prm[1]` m
    per m away from the middle of the grid, `prm[0]` the side of its cells (m); at most 8 cells on each side."""
    j, i = gs.index()
    sr = 0.0
    sg = 0.0
    sb = 0.0
    if j < r.shape[0] and i < r.shape[1]:
        bx = (float(i) + 0.5) * prm[0] - float(r.shape[1]) * prm[0] * 0.5
        by = (float(j) + 0.5) * prm[0] - float(r.shape[0]) * prm[0] * 0.5
        half = int(gs.min(gs.floor(0.5 * prm[1] * gs.sqrt(bx * bx + by * by) / prm[0]), 8.0))
        cnt = 0.0
        for k in range(17):
            o = k - 8
            if o >= -half and o <= half:
                ii = i + (o if prm[3] < 0.5 else 0)
                jj = j + (o if prm[3] > 0.5 else 0)
                if ii >= 0 and jj >= 0 and ii < r.shape[1] and jj < r.shape[0]:
                    sr += r[jj, ii]
                    sg += g[jj, ii]
                    sb += b[jj, ii]
                    cnt += 1.0
        sr = sr / cnt
        sg = sg / cnt
        sb = sb / cnt
    return sr, sg, sb
