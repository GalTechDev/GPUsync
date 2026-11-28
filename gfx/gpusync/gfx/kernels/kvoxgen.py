"""World generation for `VoxelWorld`: a map of the columns, then the bricks, then the voxels.

1. `vox_columns`: per column, the height of the ground (voxels), the biome and the moisture, from value-noise fBm
   (continents, hills, ridged mountains, moisture).
2. `vox_classify_map`: per brick, air, uniform stone or stored, from the column map, the caves and the trees.
3. `vox_fill_map`: the 512 voxels of each stored brick: layers by biome, caves (3D noise), ore veins, trees.

`prm` (f32[32]): 0-2 brick counts, 3 seed, 4 sea level (voxels), 5 base height, 6 hill amplitude, 7 mountain
amplitude, 8 horizontal scale of the hills (voxels), 9 scale of the continents, 10 scale of the moisture,
11 snow line, 12 cave threshold, 13 scale of the caves, 14 minimum depth of the caves, 15 dirt depth, 16-17 offset of
the columns and 18 their step (voxels; `vox_columns` only, 0: the world itself), 19 voxels per 10 cm (the sizes of
details: shore, ore clusters, trunks, are given at 10 cm)."""

import gpusync as gs

AIR, GRASS, DIRT, STONE, SAND, SNOW, WOOD, LEAVES, BRICK = 0, 1, 2, 3, 4, 5, 6, 7, 8
GRAVEL, CLAY, COAL, IRON, GOLD, GRANITE, BASALT, GLASS, LAMP, LAVA, PLANKS, COBBLE, ICE, PINE, DRY_GRASS, MOSS = range(9, 25)
PLAINS, FOREST, DRY, SHORE, MOUNTAIN, TAIGA = range(6)


@gs.kernel
def vox_columns(tpl: gs.f32["ny", "nx"], prm: gs.f32["c32"]) -> (gs.f32["ny", "nx"], gs.i32["ny", "nx"], gs.f32["ny", "nx"]):
    """Height of the ground (voxels, float), biome and moisture (0 to 1) of each column."""
    j, i = gs.index()
    # Column (voxels): `prm[16:18]` offset and `prm[18]` step (the far terrain samples the same noise more coarsely)
    step = prm[18] if prm[18] > 0.0 else 1.0
    x = prm[16] + (float(i) + 0.5) * step
    y = prm[17] + (float(j) + 0.5) * step
    # Four fBm fields: 0 continents, 1 hills, 2 mountains (ridged), 3 moisture
    val = gs.local(gs.f32, 4)
    corner = gs.local(gs.f32, 4)
    for f in range(4):
        scale = prm[8]
        octaves = 5
        if f == 0:
            scale = prm[9]
            octaves = 3
        elif f == 2:
            scale = prm[8] * 1.6
        elif f == 3:
            scale = prm[10]
            octaves = 3
        hgt = 0.0
        amp = 1.0
        freq = 1.0 / scale
        norm = 0.0
        for o in range(5):
            if o < octaves:
                u = x * freq + float(f) * 17.3
                v = y * freq - float(f) * 9.1
                iu = int(gs.floor(u))
                iv = int(gs.floor(v))
                fu = u - float(iu)
                fv = v - float(iv)
                fu = fu * fu * (3.0 - 2.0 * fu)
                fv = fv * fv * (3.0 - 2.0 * fv)
                for c in range(4):
                    hh = gs.u32(iu + c % 2) * gs.u32(374761393) + gs.u32(iv + c // 2) * gs.u32(668265263) + gs.u32(int(prm[3]) * 31 + f * 101 + o * 7919)
                    hh = (hh ^ (hh >> gs.u32(13))) * gs.u32(1274126177)
                    hh = hh ^ (hh >> gs.u32(16))
                    corner[c] = float(hh & gs.u32(65535)) / 65535.0
                n = (corner[0] * (1.0 - fu) + corner[1] * fu) * (1.0 - fv) + (corner[2] * (1.0 - fu) + corner[3] * fu) * fv
                if f == 2:
                    n = 1.0 - gs.abs(n * 2.0 - 1.0)  # ridges
                    n = n * n
                hgt += amp * n
                norm += amp
                amp *= 0.5
                freq *= 2.0
        val[f] = hgt / norm
    # A slope across the world in a direction drawn from the seed: every world has a low side (lake, beach) and a
    # high side (mountains); the noise of the continents comes on top. fBm of value noise stays near 0.5: stretched.
    hd = gs.u32(int(prm[3])) * gs.u32(2654435761)
    hd = (hd ^ (hd >> gs.u32(15))) * gs.u32(2246822519)
    tilt = float(hd & gs.u32(65535)) / 65535.0 * 6.2831853
    ramp = ((x / (prm[0] * 8.0) - 0.5) * gs.cos(tilt) + (y / (prm[1] * 8.0) - 0.5) * gs.sin(tilt)) * 2.0
    continent = gs.min(gs.max(0.8 * ramp + (val[0] - 0.5) * 2.5, -1.0), 1.0)
    hills = gs.min(gs.max((val[1] - 0.5) * 3.0, -1.0), 1.0)
    mountain_mask = gs.min(gs.max((continent - 0.25) * 2.5, 0.0), 1.0)
    height = prm[5] + continent * prm[6] * 1.2 + hills * prm[6] * 0.6 + mountain_mask * val[2] * prm[7]
    moisture = gs.min(gs.max((val[3] - 0.5) * 2.5 + 0.5, 0.0), 1.0)
    biome = 0
    if height < prm[4] + 4.0 * prm[19]:
        biome = 3
    elif mountain_mask > 0.35 and height > prm[11] - 25.0 * prm[19]:
        biome = 4
    elif mountain_mask > 0.2:
        biome = 5
    elif moisture > 0.56:
        biome = 1
    elif moisture < 0.36:
        biome = 2
    return height, biome, moisture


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
    top = gs.max(hi + 2.0, treetop[by, bx])
    if z0 >= top:
        gs.write(index, b, -1)
    else:
        stored = 1
        if z0 + 8.0 <= lo - prm[15] - 3.0:
            stored = 0
            # Caves: the same 3D noise as the fill, at the eight corners and the centre of the brick
            if z0 + 8.0 < lo - prm[14] and z0 > 2.0:
                corner = gs.local(gs.f32, 8)
                for q in range(9):
                    px = float(bx * 8) + (8.0 if (q & 1) != 0 else 0.0)
                    py = float(by * 8) + (8.0 if (q & 2) != 0 else 0.0)
                    pz = z0 + (8.0 if (q & 4) != 0 else 0.0)
                    if q == 8:
                        px = float(bx * 8) + 4.0
                        py = float(by * 8) + 4.0
                        pz = z0 + 4.0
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
    treecell: gs.i32["by", "bx", "c4"],
    prm: gs.f32["c32"],
    mat: gs.Out[gs.u32["words"]],
):
    """The 512 voxels of each stored brick. Trees (`trees`: x, y, base z, trunk height, trunk radius, crown radius,
    crown height, kind 0 broadleaf / 1 conifer, in voxels) are those listed for the brick column in `treecell`."""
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
            hg = height[y, x]
            top = int(gs.floor(hg))
            kind = biome[y, x]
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
                            m = 1
                            if kind == 2:
                                m = 23
                            elif kind == 3:
                                m = 4
                                if float(z) < prm[4] - 6.0 * prm[19]:
                                    m = 9
                            elif kind == 4:
                                m = 3
                                if float(z) > prm[11]:
                                    m = 5
                            elif kind == 5:
                                m = 1
                                if float(z) > prm[11] - 10.0 * prm[19]:
                                    m = 5
                        elif depth <= dirt:
                            m = 2
                            if kind == 3:
                                m = 4
                                if float(depth) > 3.0 * prm[19] and float(z) < prm[4] - 6.0 * prm[19]:
                                    m = 10
                            elif kind == 4:
                                m = 3
                        else:
                            m = 3
                            # Ore veins: clusters of 40 cm, rarer and richer with depth
                            ore = gs.max(int(4.0 * prm[19]), 1)
                            hv = gs.u32(x // ore) * gs.u32(73856093) ^ gs.u32(y // ore) * gs.u32(19349663) ^ gs.u32(z // ore) * gs.u32(83492791) ^ gs.u32(int(prm[3]))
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
                        # Caves: worms where two 3D noises are both near zero
                        if depth > int(prm[14]) and z > 2:
                            cave = 0.0
                            for f in range(2):
                                u = float(x) / prm[13] + float(f) * 31.7
                                v = float(y) / prm[13] - float(f) * 12.9
                                w = float(z) / (prm[13] * 0.6) + float(f) * 5.3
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
                            if cave < prm[12]:
                                m = 0
                    else:
                        # Trees of this brick column: trunk, then crown (broadleaf: ellipsoid; conifer: cone)
                        for t in range(4):
                            ti = treecell[by, bx, t]
                            if ti >= 0 and m == 0:
                                dx = float(x) + 0.5 - trees[ti, 0]
                                dy = float(y) + 0.5 - trees[ti, 1]
                                dz = float(z) + 0.5 - trees[ti, 2]
                                r2 = dx * dx + dy * dy
                                # Trunk tapering to 60 % at the top, a little wider at the foot
                                tr = trees[ti, 4] * (1.0 - 0.4 * gs.min(gs.max(dz / trees[ti, 3], 0.0), 1.0)) + 0.8 * prm[19] * gs.max(1.0 - dz / (4.0 * prm[19]), 0.0)
                                if dz >= -prm[19] and dz < trees[ti, 3] and r2 < tr * tr:
                                    m = 6
                                else:
                                    cr = trees[ti, 5]
                                    ch = trees[ti, 6]
                                    zc = dz - (trees[ti, 3] - ch * 0.35)
                                    hv = gs.u32(x) * gs.u32(2654435761) ^ gs.u32(y) * gs.u32(2246822519) ^ gs.u32(z) * gs.u32(3266489917)
                                    hv = (hv ^ (hv >> gs.u32(15))) * gs.u32(2246822519)
                                    gap = float(hv & gs.u32(255)) / 255.0
                                    if trees[ti, 7] < 0.5:
                                        # Crown of five masses of foliage around the top of the trunk (offsets from
                                        # the tree number), each an ellipsoid
                                        best = 9.0
                                        for blob in range(5):
                                            hb = gs.u32(ti * 5 + blob) * gs.u32(2654435761)
                                            hb = (hb ^ (hb >> gs.u32(15))) * gs.u32(2246822519)
                                            ang = float(hb & gs.u32(1023)) / 1023.0 * 6.2831853
                                            off = 0.0 if blob == 0 else 0.45 * cr
                                            bxo = gs.cos(ang) * off
                                            byo = gs.sin(ang) * off
                                            bzo = (0.0 if blob == 0 else -0.15 * ch + float((hb >> gs.u32(10)) & gs.u32(255)) / 255.0 * 0.3 * ch)
                                            sc = 1.0 if blob == 0 else 0.62
                                            ex = dx - bxo
                                            ey = dy - byo
                                            ez = zc - ch * 0.5 - bzo
                                            e = (ex * ex + ey * ey) / (cr * cr * sc * sc) + ez * ez / (ch * ch * 0.25 * sc * sc)
                                            best = gs.min(best, e)
                                        if best < 1.0 and gap > 0.15 + 0.6 * gs.max(best - 0.55, 0.0):
                                            m = 7
                                    else:
                                        zz = dz - trees[ti, 3] * 0.25
                                        hc = trees[ti, 3] * 0.85
                                        if zz > 0.0 and zz < hc:
                                            rad = cr * (1.0 - zz / hc)
                                            # Layered branches: wider every 60 cm
                                            rad = rad * (0.75 + 0.25 * (1.0 - ((zz / (6.0 * prm[19])) - gs.floor(zz / (6.0 * prm[19])))))
                                            if r2 < rad * rad and gap > 0.12:
                                                m = 22
                    word = word | (gs.u32(m) << gs.u32(k * 8))
                gs.write(mat, s * 128 + half * 64 + col, word)
