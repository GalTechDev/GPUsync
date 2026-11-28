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
    ramp = ((x - prm[21]) / prm[20] * gs.cos(tilt) + (y - prm[22]) / prm[20] * gs.sin(tilt)) * 2.0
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
    # Room for the grass (up to about 50 cm) and the props of the column
    top = gs.max(hi + 2.0 + 5.5 * prm[19], treetop[by, bx])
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
    treecell: gs.i32["by", "bx", "c8"],
    prm: gs.f32["c32"],
    mat: gs.Out[gs.u32["words"]],
):
    """The 512 voxels of each stored brick. Props (`trees`: x, y, base z, trunk height, trunk radius, crown radius,
    crown height, kind 0 broadleaf / 1 conifer / 2 boulder / 3 bush, in voxels) are those listed for the brick column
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
            hg = height[y, x]
            top = int(gs.floor(hg))
            kind = biome[y, x]
            # Steep ground (cliffs, the walls of gullies): bare rock, in strata
            xa = gs.min(x + 1, height.shape[1] - 1)
            xb = gs.max(x - 1, 0)
            ya = gs.min(y + 1, height.shape[0] - 1)
            yb = gs.max(y - 1, 0)
            slope = gs.max(gs.abs(height[y, xa] - height[y, xb]), gs.abs(height[ya, x] - height[yb, x])) * 0.5
            cliff = 1 if slope > 1.4 and kind != 3 and kind != 6 else 0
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
                            if kind == 6:
                                # River bed: pebbles, sand in the slow parts
                                m = 9 if ((x * 7 + y * 13) // gs.max(int(4.0 * prm[19]), 1)) % 5 != 0 else 4
                            elif cliff != 0:
                                m = 3 if (z // gs.max(int(3.0 * prm[19]), 1)) % 4 != 0 else 14
                            elif kind == 2:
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
                            if cliff != 0:
                                m = 3 if (z // gs.max(int(3.0 * prm[19]), 1)) % 4 != 0 else 14
                            elif kind == 6:
                                m = 9 if depth < 2 else 10
                            elif kind == 3:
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
                        # Props of this brick column: trees (trunk, branches, crown), boulders, bushes
                        k10 = prm[19]
                        for t in range(8):
                            ti = treecell[by, bx, t]
                            if ti >= 0 and m == 0:
                                dx = float(x) + 0.5 - trees[ti, 0]
                                dy = float(y) + 0.5 - trees[ti, 1]
                                dz = float(z) + 0.5 - trees[ti, 2]
                                r2 = dx * dx + dy * dy
                                pk = trees[ti, 7]
                                hv = gs.u32(x) * gs.u32(2654435761) ^ gs.u32(y) * gs.u32(2246822519) ^ gs.u32(z) * gs.u32(3266489917)
                                hv = (hv ^ (hv >> gs.u32(15))) * gs.u32(2246822519)
                                gap = float(hv & gs.u32(255)) / 255.0
                                # Clumps of 3 × 3 × 3 voxels (at 10 cm): leaves gather in tufts, rock in lumps
                                cl = gs.max(int(3.0 * k10), 1)
                                hcl = gs.u32(x // cl + ti * 7) * gs.u32(73856093) ^ gs.u32(y // cl) * gs.u32(19349663) ^ gs.u32(z // cl) * gs.u32(83492791)
                                hcl = (hcl ^ (hcl >> gs.u32(13))) * gs.u32(1274126177)
                                clump = float((hcl >> gs.u32(8)) & gs.u32(255)) / 255.0
                                if pk > 1.5:
                                    # Boulder (2) or bush (3): a lumpy ellipsoid
                                    rr = trees[ti, 5]
                                    hh2 = trees[ti, 6]
                                    e = r2 / (rr * rr) + (dz - hh2 * 0.35) * (dz - hh2 * 0.35) / (hh2 * hh2 * 0.42)
                                    if pk < 2.5:
                                        if e < 0.82 + 0.3 * clump:
                                            m = 14 if (ti % 3) == 0 else 3
                                            if dz > hh2 * 0.45 and clump > 0.45:
                                                m = 24
                                    elif e < 0.7 + 0.35 * clump and gap > 0.18:
                                        m = 37
                                        if gap > 0.985 and e > 0.5:
                                            m = 32 + ti % 2 * 2
                                else:
                                    # Trunk tapering to 60 % at the top, a little wider at the foot
                                    tr = trees[ti, 4] * (1.0 - 0.4 * gs.min(gs.max(dz / trees[ti, 3], 0.0), 1.0)) + 0.8 * k10 * gs.max(1.0 - dz / (4.0 * k10), 0.0)
                                    if dz >= -k10 and dz < trees[ti, 3] and r2 < tr * tr:
                                        m = 6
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
                                                        m = 6
                                            # Leaves in tufts, thinner toward the edge, with holes the light comes through
                                            if m == 0 and best < 1.0 and clump > 0.22 + 0.55 * gs.max(best - 0.45, 0.0) and gap > 0.12:
                                                m = 7
                                        else:
                                            zz = dz - trees[ti, 3] * 0.25
                                            hc = trees[ti, 3] * 0.85
                                            if zz > 0.0 and zz < hc:
                                                rad = cr * (1.0 - zz / hc)
                                                # Layered branches: wider every 60 cm
                                                rad = rad * (0.7 + 0.3 * (1.0 - ((zz / (6.0 * k10)) - gs.floor(zz / (6.0 * k10)))))
                                                if r2 < rad * rad and gap > 0.12 and clump > 0.15:
                                                    m = 22
                        # Grass, flowers and ferns on grass (plains, forest, taiga below the snow), a hash per column
                        gcol = gs.u32(x) * gs.u32(2246822519) ^ gs.u32(y) * gs.u32(3266489917) ^ gs.u32(int(prm[3]) * 101)
                        gcol = (gcol ^ (gcol >> gs.u32(15))) * gs.u32(2654435761)
                        gcol = gcol ^ (gcol >> gs.u32(13))
                        if m == 0 and cliff == 0 and (kind == 0 or kind == 1 or kind == 5 or kind == 2) and float(top) > prm[4] + 2.0 * k10 and float(top) < prm[11] - 12.0 * k10:
                            groll = float(gcol & gs.u32(1023)) / 1023.0
                            gh = 0.0
                            # Patches: denser in meadows (value of a coarse hash of 1.6 m cells)
                            pc = gs.max(int(16.0 * k10), 1)
                            hp = gs.u32(x // pc) * gs.u32(73856093) ^ gs.u32(y // pc) * gs.u32(19349663) ^ gs.u32(int(prm[3]))
                            hp = (hp ^ (hp >> gs.u32(13))) * gs.u32(1274126177)
                            patch = float((hp >> gs.u32(8)) & gs.u32(255)) / 255.0
                            density = 0.25 + 0.45 * patch
                            if kind == 1:
                                density = density * 0.55
                            if groll < density:
                                # Mostly short (10-20 cm), tall in the lush patches
                                hr_ = float((gcol >> gs.u32(10)) & gs.u32(255)) / 255.0
                                gh = (1.0 + gs.floor(hr_ * hr_ * (1.5 + 2.5 * patch) + 0.3)) * k10
                            dzg = float(z - top)
                            if dzg >= 1.0 and dzg <= gh:
                                m = 31 if kind == 2 else 30
                                fr = float((gcol >> gs.u32(18)) & gs.u32(1023)) / 1023.0
                                if fr < 0.035 * patch and dzg > gh - 1.0 and kind != 2:
                                    # A flower at the tip
                                    m = 32 + int(gs.floor(fr / (0.035 * patch + 1e-6) * 4.0)) % 4
                                elif fr > 0.985 and kind == 1:
                                    m = 36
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
