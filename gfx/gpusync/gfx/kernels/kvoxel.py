"""Micro-voxel world: editing and ray traversal, on the GPU (generation: `kvoxgen.py`).

Layout. The world is `nx × ny × nz` voxels (multiples of 8), cut into bricks of 8³. `index[b]` (brick
`b = (bz · by_count + by) · bx_count + bx`) is -1 for air, `-2 - m` for a brick filled with material `m` alone, or
the slot of a stored brick. A stored brick is 128 words of `mat`: word `(lz // 4) · 64 + ly · 8 + lx` holds the four
voxels `lz = 4 (lz // 4) … +3` of that column, one byte each (0 = air)."""

import gpusync as gs

GRASS, DIRT, STONE, SAND, SNOW, WOOD, LEAVES, BRICK = 1, 2, 3, 4, 5, 6, 7, 8


# ───────────────────────── Editing ─────────────────────────


@gs.kernel(grid="bricks")
def vox_edit_alloc(
    bricks: gs.i32["n"],
    lo: gs.i32["c3"],
    span: gs.i32["c3"],
    dims: gs.i32["c3"],
    adding: gs.i32,
    index: gs.Out[gs.i32["nb"]],
    counter: gs.Out[gs.i32[1]],
    fresh: gs.Out[gs.i32["n2"]],
):
    """First pass of an edit, one thread per brick of the box: a brick that will change and is not stored yet
    (air when adding, uniform when removing or adding) gets a slot. `fresh[2 i]`: its slot, `fresh[2 i + 1]`: the
    material to fill it with first (0 for air), or -1 if nothing to do."""
    i = gs.index()
    bx = lo[0] + i % span[0]
    by = lo[1] + (i // span[0]) % span[1]
    bz = lo[2] + i // (span[0] * span[1])
    gs.write(fresh, 2 * i, -1)
    gs.write(fresh, 2 * i + 1, -1)
    if bx >= 0 and by >= 0 and bz >= 0 and bx < dims[0] and by < dims[1] and bz < dims[2]:
        b = (bz * dims[1] + by) * dims[0] + bx
        old = gs.atomic_max(index, b, -2147483647)  # reads the cell without changing it
        fill = -1
        if old == -1 and adding != 0:
            fill = 0
        elif old <= -2:
            fill = -2 - old
        if fill >= 0:
            slot = gs.atomic_add(counter, 0, 1)
            gs.write(index, b, slot)
            gs.write(fresh, 2 * i, slot)
            gs.write(fresh, 2 * i + 1, fill)


@gs.kernel(grid="fresh")
def vox_edit_fill(fresh: gs.i32["n2"], capacity: gs.i32, mat: gs.Out[gs.u32["words"]]):
    """Second pass: the newly stored bricks take their former content (air or their single material)."""
    j = gs.index()
    if j % 2 == 0:
        slot = fresh[j]
        m = fresh[j + 1]
        if slot >= 0 and slot < capacity:
            word = gs.u32(m) | (gs.u32(m) << gs.u32(8)) | (gs.u32(m) << gs.u32(16)) | (gs.u32(m) << gs.u32(24))
            for w in range(128):
                gs.write(mat, slot * 128 + w, word)


@gs.kernel(grid="cells")
def vox_edit_sphere(
    cells: gs.i32["n"],
    index: gs.i32["nb"],
    lo: gs.i32["c3"],
    span: gs.i32["c3"],
    dims: gs.i32["c3"],
    shape: gs.f32["c8"],
    material: gs.i32,
    mat: gs.Out[gs.u32["words"]],
):
    """Third pass, one thread per voxel word (4 voxels) of the box: voxels inside the shape take `material`. `shape`:
    0-2 centre, 3-5 half sizes (voxels), 6 kind (0 sphere or ellipsoid, 1 box, 2 cylinder standing on z), 7 mode
    (0 every voxel, 1 paint: only solid voxels, 2 fill: only air). Bricks still not stored are skipped."""
    i = gs.index()
    words_x = span[0] * 8
    words_y = span[1] * 8
    wx = i % words_x
    wy = (i // words_x) % words_y
    wz = i // (words_x * words_y)
    x = lo[0] * 8 + wx
    y = lo[1] * 8 + wy
    z0 = lo[2] * 8 + wz * 4
    if x >= 0 and y >= 0 and z0 >= 0 and x < dims[0] * 8 and y < dims[1] * 8 and z0 < dims[2] * 8:
        b = ((z0 >> 3) * dims[1] + (y >> 3)) * dims[0] + (x >> 3)
        slot = index[b]
        if slot >= 0:
            w = slot * 128 + ((z0 & 7) >> 2) * 64 + (y & 7) * 8 + (x & 7)
            ex = (float(x) + 0.5 - shape[0]) / gs.max(shape[3], 1e-3)
            ey = (float(y) + 0.5 - shape[1]) / gs.max(shape[4], 1e-3)
            for k in range(4):
                ez = (float(z0 + k) + 0.5 - shape[2]) / gs.max(shape[5], 1e-3)
                inside = 0
                if shape[6] < 0.5:
                    inside = 1 if ex * ex + ey * ey + ez * ez <= 1.0 else 0
                elif shape[6] < 1.5:
                    inside = 1 if gs.abs(ex) <= 1.0 and gs.abs(ey) <= 1.0 and gs.abs(ez) <= 1.0 else 0
                else:
                    inside = 1 if ex * ex + ey * ey <= 1.0 and gs.abs(ez) <= 1.0 else 0
                if inside != 0:
                    keep = ~(gs.u32(255) << gs.u32(k * 8))
                    if shape[7] < 0.5:
                        gs.atomic_and(mat, w, keep)
                        gs.atomic_or(mat, w, gs.u32(material) << gs.u32(k * 8))
                    else:
                        # Paint or fill: look at the voxel first (read through an atomic)
                        old = gs.atomic_or(mat, w, gs.u32(0))
                        cur = (old >> gs.u32(k * 8)) & gs.u32(255)
                        if (shape[7] < 1.5 and cur != gs.u32(0)) or (shape[7] >= 1.5 and cur == gs.u32(0)):
                            gs.atomic_and(mat, w, keep)
                            gs.atomic_or(mat, w, gs.u32(material) << gs.u32(k * 8))


@gs.kernel(grid="block")
def vox_write(
    block: gs.i32["bz", "by", "bx"], index: gs.i32["nb"], origin: gs.i32["c3"], dims: gs.i32["c3"], air: gs.i32,
    mat: gs.Out[gs.u32["words"]],
):
    """Writes a block of materials at voxel `origin` (pasting); air in the block is written only if `air` is 1. The
    bricks must be stored (`vox_edit_alloc` first)."""
    k, j, i = gs.index()
    m = block[k, j, i]
    x = origin[0] + i
    y = origin[1] + j
    z = origin[2] + k
    if (m != 0 or air != 0) and x >= 0 and y >= 0 and z >= 0 and x < dims[0] * 8 and y < dims[1] * 8 and z < dims[2] * 8:
        slot = index[((z >> 3) * dims[1] + (y >> 3)) * dims[0] + (x >> 3)]
        if slot >= 0:
            w = slot * 128 + ((z & 7) >> 2) * 64 + (y & 7) * 8 + (x & 7)
            gs.atomic_and(mat, w, ~(gs.u32(255) << gs.u32((z & 3) * 8)))
            gs.atomic_or(mat, w, gs.u32(m) << gs.u32((z & 3) * 8))


@gs.kernel
def vox_probe(
    tpl: gs.i32["pz", "py", "px"], index: gs.i32["nb"], mat: gs.u32["words"], origin: gs.i32["c3"], dims: gs.i32["c3"]
) -> gs.i32["pz", "py", "px"]:
    """Materials of a block of voxels starting at `origin` (0 outside the world): collisions of the player."""
    k, j, i = gs.index()
    x = origin[0] + i
    y = origin[1] + j
    z = origin[2] + k
    m = 0
    if x >= 0 and y >= 0 and z >= 0 and x < dims[0] * 8 and y < dims[1] * 8 and z < dims[2] * 8:
        v = index[((z >> 3) * dims[1] + (y >> 3)) * dims[0] + (x >> 3)]
        if v <= -2:
            m = -2 - v
        elif v >= 0:
            word = mat[v * 128 + ((z & 7) >> 2) * 64 + (y & 7) * 8 + (x & 7)]
            m = int((word >> gs.u32((z & 3) * 8)) & gs.u32(255))
    return m


# ───────────────────────── Rendering ─────────────────────────


@gs.kernel
def vox_coarse(tpl: gs.i32["n"], index: gs.i32["nb"], dims: gs.i32["c3"]) -> gs.i32["n"]:
    """The index of the bricks followed by its coarse level (what `vox_render` reads as its index): per block of 8 × 8
    × 8 bricks (64 voxels a side), 1 if any of them holds something (stored or uniform), 0 if all are air: the rays
    cross an empty block in one jump."""
    j = gs.index()
    nb = dims[0] * dims[1] * dims[2]
    if j < nb:
        return index[j]
    c = j - nb
    sbx = (dims[0] + 7) // 8
    sby = (dims[1] + 7) // 8
    cx = c % sbx
    cy = (c // sbx) % sby
    cz = c // (sbx * sby)
    full = 0
    for k in range(512):
        bx = cx * 8 + k % 8
        by = cy * 8 + (k // 8) % 8
        bz = cz * 8 + k // 64
        if full == 0 and bx < dims[0] and by < dims[1] and bz < dims[2]:
            if index[(bz * dims[1] + by) * dims[0] + bx] != -1:
                full = 1
    return full


@gs.kernel
def vox_render(
    tpl: gs.f32["h", "w"],
    index: gs.i32["nb"],
    mat: gs.u32["words"],
    palette: gs.f32["c256", "c8"],
    sky: gs.f32["sr", "sc", "c3"],
    prm: gs.f32["c128"],
    lr: gs.f32["lz", "ly", "lx"],
    lg: gs.f32["lz", "ly", "lx"],
    lb: gs.f32["lz", "ly", "lx"],
    ls: gs.f32["lz", "ly", "lx"],
    snow: gs.f32["wy", "wx"],
    wet: gs.f32["wy", "wx"],
    top: gs.f32["wy", "wx"],
    far: gs.f32["fy", "fx", "c2"],
    objs: gs.i32["no"],
) -> (
    gs.f32["h", "w"], gs.f32["h", "w"], gs.f32["h", "w"], gs.i32["h", "w"], gs.f32["h", "w"],
    gs.f32["h", "w"], gs.f32["h", "w"], gs.f32["h", "w"], gs.f32["h", "w"], gs.f32["h", "w"], gs.f32["h", "w"], gs.i32["h", "w"],
    gs.f32["h", "w"],
):
    """Radiance (RGB) of each pixel, the voxel it sees (`x | y << 10 | z << 20`, or -1) and its distance (m; 1e30
    for the sky: what is drawn later, such as clouds, stops there).

    One ray per pixel walks the bricks: an empty brick is crossed in one jump, a stored one voxel by voxel. At the
    hit: sunlight with a shadow ray (same walk toward the sun), light of the sky by the orientation of the face,
    ambient occlusion from the voxels around the face, aerial perspective. `prm`: 0-2 brick counts, 3 voxel size (m),
    4-6 direction toward the main light (sun, or moon at night), 7-9 its irradiance, 10-12 sky radiance from above,
    13-15 from the ground, 16 distance of the haze (m: 1 / the extinction of its aerosols at sea level), 17 radiance of the sun disc / its irradiance, 18 scale of the sky table (daylight),
    19-21 night-sky radiance, 22 night (stars), 23-25 direction of the sun, 26-28 its irradiance, 29-31 moon, 32 time (s),
    33 radiance of an emission of 1 (materials that glow: lamps, lava, fire; flickering from an emission of 1),
    34-36 first cell of the light volume (`lr…ls`, cells of 4 voxels, `kernels/kvoxlight.py`), 37 gain of its glow,
    38 weight of its sky light on the ambient light (0: no volume), 39 weather maps in use (`snow` depth in m, `wet`
    0 to 1, 2 under water, `top` of each column in m: only the top of a column gets snow and rain), 40 autumn (leaves turn yellow,
    orange and red, tree by tree), 41 dry grass (summer drought, winter), 42-43 where in its pixel the ray passes
    (0.5: the centre; temporal reconstruction moves it), 44-45 corner of the far terrain (m), 46 its cell (m; 0: none),
    47 sea level (m), 63 floor of the hole + 1000 (m; 0: none, see 55-58), 64-79 the camera (position, forward, right, up, tangent of half the field of view), 80 snow line (m), 81 top of the highest brick holding anything (voxels): rays going up stop there, 82 the sea of the far relief left to
    the water layer (1: its bottom is drawn, the layer draws the open sea over it), 83 cross-fade band of this world
    toward a coarser one around it (m; 0: none), 84 frame of the dither, 78 reach of the band around the
    eye (m), 79 the coarser one is made of voxels (1: the band in blocks), 85 band of the hole toward the finer world
    in it (m), 86 top of the hole (m: the finer world's top; above it, this world is drawn), 87 the far relief's heights to this
    frame (m: it was made with another floor), 88 its highest summit in this frame (m), 89-91 the corner and cell of its fine map near (m; 0: none), 92 the
    first row of the coarse map, 93 the side of the fine map, 94 of the coarse one (cells), 103-105 tint of the haze
    over mirrored relief, 106 scale height of the haze's aerosols (m), 116 mist low down, 117 reach of the far relief
    (m), 118 the view ray stops where a finer world in front met something (1: `tpl` its distances), 120 the
    molecules' share of the haze (1: the real air), 121 forward lobe of the aerosols' phase (g), 122 the sun at the
    eye past the mountains (0 to 1: `VoxelWorld.eye_sun`), 123-124 the sky's light whitened (0: as the table) and
    its gain (`VoxelWorld.render`: `down` already is; the bounce rays that reach the sky apply them), 95 side of
    the clouds' shadow map (cells; 0: none): their optical depth toward the sun on a plane at height 119, corner
    125-126, cell 127 (m), in `far` beside the vast map (`kernels/kclouds.py: cloud_shadow_put`).

    48 bounced light traced (1: one diffuse ray per pixel and the shadow ray of its hit, returned apart for
    denoising; 0: the sky light of the light volume instead), 49 frame number (random numbers), 50 angular radius
    of the sun for its soft shadows (radians), 51 longest bounce ray (steps), 52 bounce rays in one pixel of four
    per frame (1), in all (0), or traced apart by `kernels/kbounce.py` (2), 53 brightest bounce sample (luminance), 54 sea plane at the sea level (1), 55-58 the
    rectangle (x0, y0, x1, y1, m) where it is not drawn, 59-60 wind (m/s), 61 how much it shows on grass and leaves, 62 free voxel objects in `objs` (1: `kernels/kvoxobj.py`; the plants of the grid they stand for are not drawn).

    Outputs: radiance (RGB, with the bounced light already added when 48 is 0, without it otherwise), voxel seen,
    distance; then the bounced light (the radiance arriving, to multiply by the albedo; noisy, one sample), what it
    is multiplied by (albedo × occlusion × haze), the face seen (axis × 2 + side, -1: none) for the denoiser, and
    with 48 the sunlight the face would get unshadowed, as a factor of `mod` × the sun's irradiance, negative when this
    frame's ray toward a point of the sun's disc is blocked (the denoiser averages the visibility: soft shadows).

    Beyond the voxel world, the far terrain (`far[..., 0]` heights in m, `far[..., 1]` codes of biome, material and trees, `far[..., 2]` the ground under the trees, `far[..., 3]` its albedo; see `VoxelWorld._far_map`) is ray marched as a height field
    and shaded by biome, with the sea at its level: the world has no edge.

    Transparent voxels (glass, ice) let the ray through, tinted, with the reflection of the sky on their first face."""
    py, px = gs.index()
    hh = tpl.shape[0]
    ww = tpl.shape[1]
    bxn = int(prm[0])
    byn = int(prm[1])
    bzn = int(prm[2])
    vs = prm[3]
    ax = ((float(px) + prm[42]) / float(ww) * 2.0 - 1.0) * float(ww) / float(hh) * prm[76]
    ay = (1.0 - (float(py) + prm[43]) / float(hh) * 2.0) * prm[76]
    vdx = prm[67] + prm[70] * ax + prm[73] * ay
    vdy = prm[68] + prm[71] * ax + prm[74] * ay
    vdz = prm[69] + prm[72] * ax + prm[75] * ay
    vn = gs.sqrt(vdx * vdx + vdy * vdy + vdz * vdz)
    vdx = vdx / vn
    vdy = vdy / vn
    vdz = vdz / vn
    # Sky seen along the view (also the colour of the haze)
    # Bilinear in the table (rows: sin(elevation) = (row / (n - 1))², columns: azimuth, periodic)
    sel = gs.min(gs.sqrt(gs.max(vdz, 0.0)) * float(sky.shape[0] - 1), float(sky.shape[0]) - 1.001)
    saz = (gs.atan2(vdy, vdx) / 6.2831853 + 0.5) * float(sky.shape[1]) - 0.5
    srow = int(sel)
    fr = sel - float(srow)
    scol = int(gs.floor(saz))
    fc = saz - float(scol)
    c0 = ((scol % sky.shape[1]) + sky.shape[1]) % sky.shape[1]
    c1 = (c0 + 1) % sky.shape[1]
    sky_r = (sky[srow, c0, 0] * (1.0 - fc) + sky[srow, c1, 0] * fc) * (1.0 - fr) + (sky[srow + 1, c0, 0] * (1.0 - fc) + sky[srow + 1, c1, 0] * fc) * fr
    sky_g = (sky[srow, c0, 1] * (1.0 - fc) + sky[srow, c1, 1] * fc) * (1.0 - fr) + (sky[srow + 1, c0, 1] * (1.0 - fc) + sky[srow + 1, c1, 1] * fc) * fr
    sky_b = (sky[srow, c0, 2] * (1.0 - fc) + sky[srow, c1, 2] * fc) * (1.0 - fr) + (sky[srow + 1, c0, 2] * (1.0 - fc) + sky[srow + 1, c1, 2] * fc) * fr
    sky_r = sky_r * prm[18] + prm[19]
    sky_g = sky_g * prm[18] + prm[20]
    sky_b = sky_b * prm[18] + prm[21]
    hit_cell = -1
    out_r = sky_r
    out_g = sky_g
    out_b = sky_b
    if vdz < 0.0:
        # Below the horizon, beyond the world: the haze of the horizon
        out_r = (sky[0, c0, 0] * (1.0 - fc) + sky[0, c1, 0] * fc) * prm[18] + prm[19]
        out_g = (sky[0, c0, 1] * (1.0 - fc) + sky[0, c1, 1] * fc) * prm[18] + prm[20]
        out_b = (sky[0, c0, 2] * (1.0 - fc) + sky[0, c1, 2] * fc) * prm[18] + prm[21]
        # (toward a low sun the horizon glows: the air between here and the far land holds less of that glow than the
        # whole sky does, or the land would shine brighter than the sky over it)
        hz_lum = 0.2126 * out_r + 0.7152 * out_g + 0.0722 * out_b
        hz_cap = 2.5 * (0.2126 * prm[10] + 0.7152 * prm[11] + 0.0722 * prm[12]) / prm[124] + 1e-6
        hz_sun = gs.min(hz_cap / gs.max(hz_lum, 1e-6), 1.0)
        out_r = out_r * hz_sun
        out_g = out_g * hz_sun
        out_b = out_b * hz_sun
        sky_r = out_r
        sky_g = out_g
        sky_b = out_b
    else:
        # Sun: disc of 3° of radius (about eleven times the real one, as games do), soft edge, aureole; moon: disc of
        # 2.5° lit by the night; stars
        cs = vdx * prm[23] + vdy * prm[24] + vdz * prm[25]
        # Small dazzling core (0.6° of radius, about twice the real sun), slightly warm; the glare around it comes from
        # the camera (`Glare`: bloom and star). Here only the aureole of the sky (forward scattering by aerosols).
        disc = gs.min(gs.max((cs - 0.999930) / (0.999945 - 0.999930), 0.0), 1.0)
        bloom = gs.exp((cs - 1.0) * 40.0) * 0.006
        out_r += prm[26] * (bloom + prm[17] * disc)
        out_g += prm[27] * (bloom + prm[17] * disc * 0.97)
        out_b += prm[28] * (bloom + prm[17] * disc * 0.90)
        cm = vdx * prm[29] + vdy * prm[30] + vdz * prm[31]
        moon = gs.min(gs.max((cm - 0.99905) / (0.99916 - 0.99905), 0.0), 1.0) * prm[22]
        # Pale grey-blue, not blown out like the sun (night exposure is about 12 times the day's)
        out_r += 0.055 * moon
        out_g += 0.058 * moon
        out_b += 0.066 * moon
        if prm[22] > 0.0:
            su = int(gs.floor((saz + 0.5) / float(sky.shape[1]) * 2400.0))
            sv = int(gs.floor(gs.atan2(vdz, gs.sqrt(vdx * vdx + vdy * vdy)) * 760.0))
            hs = gs.u32(su) * gs.u32(2654435761) ^ gs.u32(sv) * gs.u32(2246822519)
            hs = (hs ^ (hs >> gs.u32(15))) * gs.u32(2246822519)
            hs = hs ^ (hs >> gs.u32(13))
            if (hs & gs.u32(4095)) < gs.u32(9):
                star = float((hs >> gs.u32(12)) & gs.u32(255)) / 255.0
                twinkle = 0.02 * star * star * prm[22]
                out_r += twinkle
                out_g += twinkle
                out_b += twinkle * 1.1
    # The light the air scatters toward the eye, per unit of optical depth (it depends only on the view direction):
    # the sun through the phase of the molecules (Rayleigh, blue) and of the haze (Mie, forward lobe + a little back),
    # a share for the light scattered more than once, plus the sky and the ground lighting the air from all around.
    # Capped at the sky seen this way (the distant land never shines brighter than the sky over it: the sky table
    # holds the same air, its aureole smoothed), the glow of a low sun held as for the horizon below (the same cap
    # above and below it: no seam along the horizon)
    hz_mu = vdx * prm[4] + vdy * prm[5] + vdz * prm[6]
    hz_pr = 0.0597 * (1.0 + hz_mu * hz_mu) * 1.3
    hz_g = prm[121]
    hz_pm = 0.7 * (1.0 - hz_g * hz_g) / (12.566371 * gs.pow(1.0 + hz_g * hz_g - 2.0 * hz_g * hz_mu, 1.5))
    hz_pm += 0.3 * 0.96 / (12.566371 * gs.pow(1.04 + 0.4 * hz_mu, 1.5))
    hz_g2 = hz_g * 0.5
    hz_pm += 0.5 * (1.0 - hz_g2 * hz_g2) / (12.566371 * gs.pow(1.0 + hz_g2 * hz_g2 - 2.0 * hz_g2 * hz_mu, 1.5))
    hz_ar = 0.5 * (prm[10] + prm[13])
    hz_ag = 0.5 * (prm[11] + prm[14])
    hz_ab = 0.5 * (prm[12] + prm[15])
    hz_cap = 1.15 * gs.min(0.2126 * sky_r + 0.7152 * sky_g + 0.0722 * sky_b, 2.5 * (0.2126 * prm[10] + 0.7152 * prm[11] + 0.0722 * prm[12]) / prm[124]) + 1e-6
    # (the sun's part apart: the air in the shadow of the mountains gets little of it: `_v` in each haze below)
    hz_kr = gs.min(hz_cap / gs.max(0.2126 * (prm[7] * hz_pr + hz_ar) + 0.7152 * (prm[8] * hz_pr + hz_ag) + 0.0722 * (prm[9] * hz_pr + hz_ab), 1e-6), 1.0)
    hz_km = gs.min(hz_cap / gs.max(0.9 * (0.2126 * (prm[7] * hz_pm + hz_ar) + 0.7152 * (prm[8] * hz_pm + hz_ag) + 0.0722 * (prm[9] * hz_pm + hz_ab)), 1e-6), 1.0)
    hz_pr = hz_pr * hz_kr
    hz_pm = hz_pm * hz_km * 0.9
    hz_km = hz_km * 0.9
    # Two walks: the view ray, then the shadow ray from the hit toward the sun
    ox = prm[64] / vs
    oy = prm[65] / vs
    oz = prm[66] / vs
    dx = vdx
    dy = vdy
    dz = vdz
    lim = gs.local(gs.f32, 3)
    lim[0] = float(bxn * 8)
    lim[1] = float(byn * 8)
    lim[2] = float(bzn * 8)
    hit_t = 0.0
    hit_m = 0
    nax = 2
    nsg = 1.0
    hx = 0
    hy = 0
    hz = 0
    lit = 1.0
    bl_on = 0
    far_t = 0.0
    # Primary hit (kept: the later rays overwrite the walk variables) and the bounce
    p_m = 0
    p_x = 0
    p_y = 0
    p_z = 0
    b_found = 0
    b_m = 0
    b_nax = 2
    b_nsg = 1.0
    b_lit = 1.0
    b_dx = 0.0
    b_dy = 0.0
    b_dz = 1.0
    b_x = 0.0
    b_y = 0.0
    b_z = 0.0
    gi_on = prm[48] > 0.5
    # The bounce ray: in one pixel of each 2 × 2 block per frame when `prm[52]` is 1 (the denoiser fills the others)
    bounce = gi_on
    if prm[52] > 1.5:
        # Traced apart (`kernels/kbounce.py`): every pixel marked for it here
        bounce = False
    elif prm[52] > 0.5:
        bounce = gi_on and ((px & 1) + 2 * (py & 1)) == int(prm[49]) % 4
    # Random numbers of this pixel and frame
    hr = gs.u32(px) * gs.u32(1973) + gs.u32(py) * gs.u32(9277) + gs.u32(int(prm[49])) * gs.u32(26699)
    hr = (hr ^ (hr >> gs.u32(16))) * gs.u32(2246822519)
    hr = (hr ^ (hr >> gs.u32(13))) * gs.u32(3266489917)
    hr = hr ^ (hr >> gs.u32(16))
    rn1 = float(hr & gs.u32(65535)) / 65536.0
    rn2 = float(hr >> gs.u32(16)) / 65536.0
    hr = (hr ^ gs.u32(0x9E3779B9)) * gs.u32(2654435761)
    hr = hr ^ (hr >> gs.u32(15))
    rn3 = float(hr & gs.u32(65535)) / 65536.0
    rn4 = float(hr >> gs.u32(16)) / 65536.0
    glass_n = 0
    glass_axis = 2
    tint_r = 1.0
    tint_g = 1.0
    tint_b = 1.0
    # Free voxel objects (tufts near the camera): the window, its cells and records (`kernels/kvoxobj.py`)
    # A hole: the footprint `prm[55:59]` (m) of a finer world drawn apart, where this world's voxels above `prm[63]`
    # − 1000 (m) are not drawn (0: no hole)
    hole_on = prm[63] != 0.0
    hole_z = prm[63] - 1000.0
    # Cross-fade between a finer world and the coarser one around it, over a band along the edge of the finer one:
    # each block of the land (a voxel of the coarser one) is drawn by one or the other, more and more by the coarser
    # one toward the edge, by a noise of the land some 3 m wide, its border ragged (a dither of the pixels showed as
    # dots wherever the two outlines of a tree differ against the sky). The band runs around the eye (`prm[78]`: its
    # outer edge, m to each side) and stops at the edge of the finer world. `prm[83]`: band of this world as the finer
    # one (m), `prm[85]`: band of the hole as the coarser one (m); `prm[79]`: 1, this world is the finer one of two
    # voxel worlds (blocks of 4 × 4 × 4 of its voxels); 0: the far relief is the coarser one, and the view ray leaves
    # this world for it at the first voxel left to it, by columns of the land some 8 m wide.
    # `prm[84]`: the frame, for what is still dithered by the pixel (the far relief's maps, the haze)
    hd_ = gs.u32(px) * gs.u32(2654435761) ^ gs.u32(py) * gs.u32(2246822519) ^ gs.u32(int(prm[84])) * gs.u32(3266489917)
    hd_ = (hd_ ^ (hd_ >> gs.u32(15))) * gs.u32(2246822519)
    hd_ = hd_ ^ (hd_ >> gs.u32(13))
    dith = float(hd_ & gs.u32(65535)) / 65536.0
    cr_j = float((hd_ >> gs.u32(16)) & gs.u32(65535)) / 65536.0
    wsz_x = float(bxn * 8) * vs
    wsz_y = float(byn * 8) * vs
    ob_on = prm[62] > 0.5 and objs[0] > 0
    ob_w = objs[0]
    ob_nc = objs[1]
    ob_kk = objs[2]
    ob_wox = objs[3]
    ob_woy = objs[4]
    ob_cb = objs[5]
    ob_ib = objs[6]
    ob_rec = objs[7]
    # The object met by the view ray (-1: none), the normal of its face, its occlusion
    p_obj = -1
    on_x = 0.0
    on_y = 0.0
    on_z = 1.0
    ob_ao = 1.0
    for walk in range(4):
        found = 0
        steps = 768 if walk < 2 else int(prm[51])
        # Entry into the world box
        t0 = 0.0
        t1 = 1e30
        eax = 2
        for a in range(3):
            o = ox
            d = dx
            if a == 1:
                o = oy
                d = dy
            elif a == 2:
                o = oz
                d = dz
            if gs.abs(d) < 1e-9:
                if o < 0.0 or o > lim[a]:
                    t1 = -1.0
            else:
                ta = (0.0 - o) / d
                tb = (lim[a] - o) / d
                if gs.min(ta, tb) > t0:
                    t0 = gs.min(ta, tb)
                    eax = a
                t1 = gs.min(t1, gs.max(ta, tb))
        # (the view ray of a coarser world stops where a finer one in front already met something: `prm[118]`)
        if walk == 0 and prm[118] > 0.5:
            t1 = gs.min(t1, tpl[py, px] / vs + 2.0)
        # (that of the finer one, where nothing more is left to it)
        if walk == 0 and prm[79] > 0.0:
            t1 = gs.min(t1, (prm[78] / vs + 4.0) / gs.max(gs.max(gs.abs(dx), gs.abs(dy)), 1e-6))
        t = t0
        walk_t0 = t0
        last = eax
        # Integer cell carried from one step to the next: in f32, recomputing it from t can fall back into the
        # cell just left (far from the origin, a step of 1e-3 along a grazing axis is below the precision)
        carry = 0
        ccx = 0
        ccy = 0
        ccz = 0
        # Left to the coarser world by the cross-fade band (the view ray stops there: no hit)
        band_cut = 0
        if t1 > t0:
            for it in range(768):
                if t >= t1 or found != 0 or it >= steps or band_cut != 0:
                    break
                # Above the highest brick that holds anything, going up: nothing more to meet
                if dz > 0.0 and oz + dz * t > prm[81]:
                    break
                cx = ccx
                cy = ccy
                cz = ccz
                if carry == 0:
                    cx = int(gs.floor(ox + dx * (t + 1e-3)))
                    cy = int(gs.floor(oy + dy * (t + 1e-3)))
                    cz = int(gs.floor(oz + dz * (t + 1e-3)))
                carry = 0
                if cx < 0 or cy < 0 or cz < 0 or cx >= bxn * 8 or cy >= byn * 8 or cz >= bzn * 8:
                    break
                bi = ((cz >> 3) * byn + (cy >> 3)) * bxn + (cx >> 3)
                v = index[bi]
                # A uniform brick reaching into the hole is walked voxel by voxel (below)
                hole_b = 0
                if hole_on and v <= -2:
                    hbx = float(cx >> 3) * 8.0 * vs
                    hby = float(cy >> 3) * 8.0 * vs
                    if hbx + 8.0 * vs > prm[55] and hby + 8.0 * vs > prm[56] and hbx < prm[57] and hby < prm[58] and float((cz >> 3) * 8 + 8) * vs > hole_z and float((cz >> 3) * 8) * vs < prm[86]:
                        hole_b = 1
                if v <= -2 and hole_b == 0:
                    found = 1
                    hit_m = -2 - v
                    hx = cx
                    hy = cy
                    hz = cz
                    if prm[83] > 0.0 and prm[79] == 0.0 and walk == 0:
                        fvx = (float(cx) + 0.5) * vs
                        fvy = (float(cy) + 0.5) * vs
                        fde = gs.min(gs.min(fvx, fvy), gs.min(wsz_x - fvx, wsz_y - fvy))
                        if fde < prm[83]:
                            # (by columns of the land some 8 m wide: a tree is one or the other)
                            bw_u = float((int(prm[100]) - 2097152 + cx) & 4095)
                            bw_v = float((int(prm[101]) - 2097152 + cy) & 4095)
                            bw_n = 0.5 + 0.24 * (gs.sin(0.21 * bw_u + 1.9 * gs.sin(0.12 * bw_v)) + gs.sin(0.23 * bw_v + 1.9 * gs.sin(0.1 * bw_u)))
                            if bw_n <= 1.0 - fde / prm[83]:
                                found = 0
                                band_cut = 1
                elif v == -1:
                    # Empty brick: jump to its exit, or to the exit of its block of 8 × 8 × 8 bricks when the whole
                    # block is air (the coarse level: open air crossed 64 voxels at a time)
                    esz = 8
                    # (`index` holds the coarse level after the bricks: `vox_coarse`)
                    if index[bxn * byn * bzn + ((cz >> 6) * ((byn + 7) >> 3) + (cy >> 6)) * ((bxn + 7) >> 3) + (cx >> 6)] == 0:
                        esz = 64
                    ebx = (cx // esz) * esz
                    eby = (cy // esz) * esz
                    ebz = (cz // esz) * esz
                    texit = 1e30
                    for a in range(3):
                        d = dx
                        o = ox
                        c = ebx
                        if a == 1:
                            d = dy
                            o = oy
                            c = eby
                        elif a == 2:
                            d = dz
                            o = oz
                            c = ebz
                        if gs.abs(d) > 1e-9:
                            edge = float(c + esz) if d > 0.0 else float(c)
                            te = (edge - o) / d
                            if te < texit:
                                texit = te
                                last = a
                    # Next cell: across the face of exit; along the other axes, the exit point, which lies within the
                    # block (clamped: in f32 it could round to the far side of a face already crossed)
                    t = gs.max(texit, t)
                    ccx = gs.min(gs.max(int(gs.floor(ox + dx * t)), ebx), ebx + esz - 1)
                    ccy = gs.min(gs.max(int(gs.floor(oy + dy * t)), eby), eby + esz - 1)
                    ccz = gs.min(gs.max(int(gs.floor(oz + dz * t)), ebz), ebz + esz - 1)
                    if last == 0:
                        ccx = ebx + esz if dx > 0.0 else ebx - 1
                    elif last == 1:
                        ccy = eby + esz if dy > 0.0 else eby - 1
                    else:
                        ccz = ebz + esz if dz > 0.0 else ebz - 1
                    carry = 1
                else:
                    # Stored brick: voxel by voxel until a solid voxel or the exit of the brick
                    sx = 1 if dx > 0.0 else -1
                    sy = 1 if dy > 0.0 else -1
                    sz = 1 if dz > 0.0 else -1
                    tdx = 1.0 / gs.max(gs.abs(dx), 1e-9)
                    tdy = 1.0 / gs.max(gs.abs(dy), 1e-9)
                    tdz = 1.0 / gs.max(gs.abs(dz), 1e-9)
                    tmx = (float(cx + (1 if sx > 0 else 0)) - ox) / dx if gs.abs(dx) > 1e-9 else 1e30
                    tmy = (float(cy + (1 if sy > 0 else 0)) - oy) / dy if gs.abs(dy) > 1e-9 else 1e30
                    tmz = (float(cz + (1 if sz > 0 else 0)) - oz) / dz if gs.abs(dz) > 1e-9 else 1e30
                    bxb = cx >> 3
                    byb = cy >> 3
                    bzb = cz >> 3
                    for k in range(25):
                        m = -2 - v
                        if v >= 0:
                            word = mat[v * 128 + ((cz & 7) >> 2) * 64 + (cy & 7) * 8 + (cx & 7)]
                            m = int((word >> gs.u32((cz & 3) * 8)) & gs.u32(255))
                        if hole_on and m != 0:
                            hvx = (float(cx) + 0.5) * vs
                            hvy = (float(cy) + 0.5) * vs
                            if hvx > prm[55] and hvy > prm[56] and hvx < prm[57] and hvy < prm[58] and float(cz) * vs >= hole_z and float(cz) * vs < prm[86]:
                                m_keep = m
                                m = 0
                                if prm[85] > 0.0 and walk == 0:
                                    # In the band along the edge of the finer world: drawn where it is not
                                    hde = gs.min(gs.min(hvx - prm[55], hvy - prm[56]), gs.min(prm[57] - hvx, prm[58] - hvy))
                                    hde = gs.min(hde, prm[78] - gs.max(gs.abs(hvx - prm[64]), gs.abs(hvy - prm[65])))
                                    if hde < prm[85]:
                                        bw_i = int(prm[100]) - 2097152 + cx
                                        bw_j = int(prm[101]) - 2097152 + cy
                                        bw_h = gs.u32(bw_i) * gs.u32(73856093) ^ gs.u32(bw_j) * gs.u32(19349663) ^ gs.u32(int(prm[102]) - 2097152 + cz) * gs.u32(83492791)
                                        bw_u = float(bw_i & 4095)
                                        bw_v = float(bw_j & 4095)
                                        bw_n = 0.5 + 0.2 * (gs.sin(0.55 * bw_u + 1.9 * gs.sin(0.31 * bw_v)) + gs.sin(0.61 * bw_v + 1.9 * gs.sin(0.27 * bw_u)))
                                        bw_n += 0.18 * (float(((bw_h ^ (bw_h >> gs.u32(13))) * gs.u32(1274126177)) >> gs.u32(22)) / 1023.0 - 0.5)
                                        if bw_n <= 1.0 - hde / prm[85]:
                                            m = m_keep
                        if prm[83] > 0.0 and prm[79] == 0.0 and m != 0 and walk == 0:
                            # This world as the finer one: toward its edge, left to the coarser one around it
                            fvx = (float(cx) + 0.5) * vs
                            fvy = (float(cy) + 0.5) * vs
                            fde = gs.min(gs.min(fvx, fvy), gs.min(wsz_x - fvx, wsz_y - fvy))
                            if fde < prm[83]:
                                bw_u = float((int(prm[100]) - 2097152 + cx) & 4095)
                                bw_v = float((int(prm[101]) - 2097152 + cy) & 4095)
                                bw_n = 0.5 + 0.24 * (gs.sin(0.21 * bw_u + 1.9 * gs.sin(0.12 * bw_v)) + gs.sin(0.23 * bw_v + 1.9 * gs.sin(0.1 * bw_u)))
                                if bw_n <= 1.0 - fde / prm[83]:
                                    m = 0
                                    band_cut = 1
                                    break
                        if ob_on and ((m >= 30 and m <= 36) or m == 46) and (walk == 0 or hit_t * vs < 8.0):
                            # A plant that is a free object in the window: drawn as that object, not here (for a
                            # shadow ray from beyond 8 m, the plant of the grid itself: the same shadow, cheaper)
                            ob_ci = cx - ob_wox
                            ob_cj = cy - ob_woy
                            if ob_ci >= 0 and ob_cj >= 0 and ob_ci < ob_w and ob_cj < ob_w:
                                ob_r0 = ob_ib + (ob_cj * ob_w + ob_ci) * ob_rec
                                ob_hh = objs[ob_r0 + 14]
                                ob_ff = objs[ob_r0 + 16]
                                if ob_hh > 0 and cz >= ob_ff and cz < ob_ff + ob_hh:
                                    m = 0
                        elif walk > 0 and t - walk_t0 < 1.5 and ((m >= 30 and m <= 36) or m == 46):
                            # A ray leaving a swaying plant does not meet the plants it may have left
                            m = 0
                        if m != 0 and palette[m, 4] > 0.5:
                            # Glass, ice: through, tinted a little at each voxel; the face of entry reflects
                            if walk == 0:
                                if glass_n == 0:
                                    glass_axis = last
                                glass_n += 1
                                tint_r = tint_r * (1.0 - 0.45 * (1.0 - palette[m, 0]))
                                tint_g = tint_g * (1.0 - 0.45 * (1.0 - palette[m, 1]))
                                tint_b = tint_b * (1.0 - 0.45 * (1.0 - palette[m, 2]))
                        elif m != 0 and walk == 0 and t * vs < 0.2:
                            # Nearer than 20 cm to the eye (its head in a branch): not drawn (a near plane)
                            m = 0
                        elif m != 0 and walk == 0 and t * vs < 0.5 and (m == 7 or m == 22 or m == 37 or (m >= 42 and m <= 45)):
                            # Leaves within half a metre of the eye (walking through a bush, a crown): not drawn, they
                            # would fill the view with a few huge blocks (those beyond, lit through, are seen)
                            m = 0
                        elif m != 0:
                            found = 1
                            hit_m = m
                            hx = cx
                            hy = cy
                            hz = cz
                            break
                        if tmx < tmy and tmx < tmz:
                            t = tmx
                            tmx += tdx
                            cx += sx
                            last = 0
                        elif tmy < tmz:
                            t = tmy
                            tmy += tdy
                            cy += sy
                            last = 1
                        else:
                            t = tmz
                            tmz += tdz
                            cz += sz
                            last = 2
                        if (cx >> 3) != bxb or (cy >> 3) != byb or (cz >> 3) != bzb:
                            ccx = cx
                            ccy = cy
                            ccz = cz
                            carry = 1
                            break
                if found != 0 and walk == 0 and prm[79] > 0.0:
                    # This world as the finer one: is the block of the land (4 × 4 × 4 voxels) it met left to the coarser
                    # one? Then on from its far side. (Here, once per voxel met: in the walk itself it costs every ray)
                    bw_x = (float(hx >> 2) * 4.0 + 2.0) * vs
                    bw_y = (float(hy >> 2) * 4.0 + 2.0) * vs
                    bw_d = gs.min(gs.min(gs.min(bw_x, bw_y), gs.min(wsz_x - bw_x, wsz_y - bw_y)), prm[78] - gs.max(gs.abs(bw_x - prm[64]), gs.abs(bw_y - prm[65])))
                    if bw_d < prm[83]:
                        bw_i = (int(prm[100]) - 2097152 + hx) >> 2
                        bw_j = (int(prm[101]) - 2097152 + hy) >> 2
                        bw_h = gs.u32(bw_i) * gs.u32(73856093) ^ gs.u32(bw_j) * gs.u32(19349663) ^ gs.u32((int(prm[102]) - 2097152 + hz) >> 2) * gs.u32(83492791)
                        bw_u = float(bw_i & 4095)
                        bw_v = float(bw_j & 4095)
                        bw_n = 0.5 + 0.2 * (gs.sin(0.55 * bw_u + 1.9 * gs.sin(0.31 * bw_v)) + gs.sin(0.61 * bw_v + 1.9 * gs.sin(0.27 * bw_u)))
                        bw_n += 0.18 * (float(((bw_h ^ (bw_h >> gs.u32(13))) * gs.u32(1274126177)) >> gs.u32(22)) / 1023.0 - 0.5)
                        if bw_n <= 1.0 - bw_d / prm[83]:
                            found = 0
                            bw_tx = (float((hx >> 2) * 4 + (4 if dx > 0.0 else 0)) - ox) / dx if gs.abs(dx) > 1e-9 else 1e30
                            bw_ty = (float((hy >> 2) * 4 + (4 if dy > 0.0 else 0)) - oy) / dy if gs.abs(dy) > 1e-9 else 1e30
                            bw_tz = (float((hz >> 2) * 4 + (4 if dz > 0.0 else 0)) - oz) / dz if gs.abs(dz) > 1e-9 else 1e30
                            t = gs.max(t, gs.min(bw_tx, gs.min(bw_ty, bw_tz)))
                            last = 0 if (bw_tx <= bw_ty and bw_tx <= bw_tz) else (1 if bw_ty <= bw_tz else 2)
                            ccx = gs.min(gs.max(int(gs.floor(ox + dx * t)), (hx >> 2) * 4), (hx >> 2) * 4 + 3)
                            ccy = gs.min(gs.max(int(gs.floor(oy + dy * t)), (hy >> 2) * 4), (hy >> 2) * 4 + 3)
                            ccz = gs.min(gs.max(int(gs.floor(oz + dz * t)), (hz >> 2) * 4), (hz >> 2) * 4 + 3)
                            if last == 0:
                                ccx = (hx >> 2) * 4 + (4 if dx > 0.0 else -1)
                            elif last == 1:
                                ccy = (hy >> 2) * 4 + (4 if dy > 0.0 else -1)
                            else:
                                ccz = (hz >> 2) * 4 + (4 if dz > 0.0 else -1)
                            carry = 1
        # (their shadows within 8 m of the camera, where they sway visibly; beyond, the shadow rays meet the plants of
        # the grid instead, at rest: the same shadows, a fraction of the cost)
        if ob_on and walk < 2 and t1 > t0 and (walk == 0 or hit_t * vs < 8.0):
            # Free voxel objects, up to the hit in the grid: the cells of the window the ray crosses (2D, within the
            # heights they hold), and in each the blocks it lists, met in their own frame
            oc_skip = p_obj if walk == 1 else -1
            oc_best = t if found != 0 else t1
            oc_id = -1
            oc_mm = 0
            oc_ax = 2
            oc_nx = 0.0
            oc_ny = 0.0
            oc_nz = 1.0
            oc_hx = 0
            oc_hy = 0
            oc_hz = 0
            oc_zl = 0.0
            # Two grids of cells: the tufts' window (cells of 4 voxels), then the models' (wider, coarser cells)
            for oc_pass in range(2):
                oc_gx = float(ob_wox) if oc_pass == 0 else float(objs[10])
                oc_gy = float(ob_woy) if oc_pass == 0 else float(objs[11])
                oc_gnc = ob_nc if oc_pass == 0 else objs[12]
                oc_gcs = 4.0 if oc_pass == 0 else float(objs[14])
                oc_gw = float(ob_w) if oc_pass == 0 else float(objs[12] * objs[14])
                oc_gcb = ob_cb if oc_pass == 0 else objs[13]
                oc_gkk = ob_kk if oc_pass == 0 else objs[15]
                # (the models' grid only when some are placed)
                oc_ta = walk_t0 if (oc_pass == 0 or objs[9] > 0) else 1e30
                oc_tend = t if found != 0 else t1
                oc_wx0 = oc_gx
                oc_wy0 = oc_gy
                oc_wx1 = oc_wx0 + oc_gw
                oc_wy1 = oc_wy0 + oc_gw
                if gs.abs(dx) > 1e-9:
                    oc_ta = gs.max(oc_ta, gs.min((oc_wx0 - ox) / dx, (oc_wx1 - ox) / dx))
                    oc_tend = gs.min(oc_tend, gs.max((oc_wx0 - ox) / dx, (oc_wx1 - ox) / dx))
                elif ox < oc_wx0 or ox >= oc_wx1:
                    oc_ta = 1e30
                if gs.abs(dy) > 1e-9:
                    oc_ta = gs.max(oc_ta, gs.min((oc_wy0 - oy) / dy, (oc_wy1 - oy) / dy))
                    oc_tend = gs.min(oc_tend, gs.max((oc_wy0 - oy) / dy, (oc_wy1 - oy) / dy))
                elif oy < oc_wy0 or oy >= oc_wy1:
                    oc_ta = 1e30
                if oc_pass == 1:
                    # Only through the box holding all the models (`objs[16:22]`: x0 y0 x1 y1 z0 z1)
                    for oc_a in range(3):
                        oc_o = ox if oc_a == 0 else (oy if oc_a == 1 else oz)
                        oc_d = dx if oc_a == 0 else (dy if oc_a == 1 else dz)
                        oc_b0 = float(objs[16 + oc_a]) if oc_a < 2 else float(objs[20])
                        oc_b1 = float(objs[18 + oc_a]) if oc_a < 2 else float(objs[21])
                        if gs.abs(oc_d) > 1e-9:
                            oc_ta = gs.max(oc_ta, gs.min((oc_b0 - oc_o) / oc_d, (oc_b1 - oc_o) / oc_d))
                            oc_tend = gs.min(oc_tend, gs.max((oc_b0 - oc_o) / oc_d, (oc_b1 - oc_o) / oc_d))
                        elif oc_o < oc_b0 or oc_o > oc_b1:
                            oc_ta = 1e30
                if oc_ta < oc_tend:
                    oc_px = ox - oc_wx0
                    oc_py = oy - oc_wy0
                    oc_cx = gs.min(gs.max(int(gs.floor((oc_px + dx * (oc_ta + 1e-4)) / oc_gcs)), 0), oc_gnc - 1)
                    oc_cy = gs.min(gs.max(int(gs.floor((oc_py + dy * (oc_ta + 1e-4)) / oc_gcs)), 0), oc_gnc - 1)
                    oc_sx = 1 if dx > 0.0 else -1
                    oc_sy = 1 if dy > 0.0 else -1
                    oc_tmx = (float(oc_cx + (1 if oc_sx > 0 else 0)) * oc_gcs - oc_px) / dx if gs.abs(dx) > 1e-9 else 1e30
                    oc_tmy = (float(oc_cy + (1 if oc_sy > 0 else 0)) * oc_gcs - oc_py) / dy if gs.abs(dy) > 1e-9 else 1e30
                    oc_tdx = oc_gcs / gs.max(gs.abs(dx), 1e-9)
                    oc_tdy = oc_gcs / gs.max(gs.abs(dy), 1e-9)
                    oc_t = oc_ta
                    for oc_it in range(200):
                        if oc_t >= oc_tend or oc_t >= oc_best:
                            break
                        oc_tn = gs.min(gs.min(oc_tmx, oc_tmy), oc_tend)
                        oc_c = oc_gcb + (oc_cy * oc_gnc + oc_cx) * (3 + oc_gkk)
                        oc_cnt = gs.min(objs[oc_c], oc_gkk)
                        if oc_cnt > 0:
                            oc_z0 = oz + dz * oc_t
                            oc_z1 = oz + dz * oc_tn
                            if gs.min(oc_z0, oc_z1) <= float(objs[oc_c + 2]) and gs.max(oc_z0, oc_z1) >= float(objs[oc_c + 1]):
                                for oc_k in range(56):
                                    if oc_k >= oc_cnt:
                                        break
                                    oc_q = objs[oc_c + 3 + oc_k]
                                    if oc_q != oc_skip:
                                        oc_r = ob_ib + oc_q * ob_rec
                                        oc_rx = ox - float(objs[oc_r]) / 256.0
                                        oc_ry = oy - float(objs[oc_r + 1]) / 256.0
                                        oc_rz = oz - float(objs[oc_r + 2]) / 256.0
                                        oc_m00 = float(objs[oc_r + 3]) / 65536.0
                                        oc_m01 = float(objs[oc_r + 4]) / 65536.0
                                        oc_m02 = float(objs[oc_r + 5]) / 65536.0
                                        oc_m10 = float(objs[oc_r + 6]) / 65536.0
                                        oc_m11 = float(objs[oc_r + 7]) / 65536.0
                                        oc_m12 = float(objs[oc_r + 8]) / 65536.0
                                        oc_m20 = float(objs[oc_r + 9]) / 65536.0
                                        oc_m21 = float(objs[oc_r + 10]) / 65536.0
                                        oc_m22 = float(objs[oc_r + 11]) / 65536.0
                                        # Into the block: Rᵀ (o − corner), Rᵀ d
                                        oc_lo = gs.local(gs.f32, 3)
                                        oc_ld = gs.local(gs.f32, 3)
                                        oc_ext = gs.local(gs.f32, 3)
                                        oc_lo[0] = oc_m00 * oc_rx + oc_m10 * oc_ry + oc_m20 * oc_rz
                                        oc_lo[1] = oc_m01 * oc_rx + oc_m11 * oc_ry + oc_m21 * oc_rz
                                        oc_lo[2] = oc_m02 * oc_rx + oc_m12 * oc_ry + oc_m22 * oc_rz
                                        oc_ld[0] = oc_m00 * dx + oc_m10 * dy + oc_m20 * dz
                                        oc_ld[1] = oc_m01 * dx + oc_m11 * dy + oc_m21 * dz
                                        oc_ld[2] = oc_m02 * dx + oc_m12 * dy + oc_m22 * dz
                                        if objs[oc_r + 15] < 0 and objs[oc_r + 17] > 0:
                                            # A model of finer voxels: into its own units
                                            oc_isc = 65536.0 / float(objs[oc_r + 17])
                                            for oc_a in range(3):
                                                oc_lo[oc_a] = oc_lo[oc_a] * oc_isc
                                                oc_ld[oc_a] = oc_ld[oc_a] * oc_isc
                                        oc_ext[0] = float(objs[oc_r + 12])
                                        oc_ext[1] = float(objs[oc_r + 13])
                                        oc_ext[2] = float(objs[oc_r + 14])
                                        oc_tin = -1e30
                                        oc_tout = 1e30
                                        oc_ea = 2
                                        for oc_a in range(3):
                                            if gs.abs(oc_ld[oc_a]) < 1e-9:
                                                if oc_lo[oc_a] < 0.0 or oc_lo[oc_a] > oc_ext[oc_a]:
                                                    oc_tout = -1e30
                                            else:
                                                oc_t0 = (0.0 - oc_lo[oc_a]) / oc_ld[oc_a]
                                                oc_t1 = (oc_ext[oc_a] - oc_lo[oc_a]) / oc_ld[oc_a]
                                                if gs.min(oc_t0, oc_t1) > oc_tin:
                                                    oc_tin = gs.min(oc_t0, oc_t1)
                                                    oc_ea = oc_a
                                                oc_tout = gs.min(oc_tout, gs.max(oc_t0, oc_t1))
                                        # A ray starting inside a block (a shadow ray from a neighbour) is in it at once
                                        oc_th = gs.max(oc_tin, oc_ta)
                                        if oc_tout > oc_th and oc_th < oc_best:
                                            if objs[oc_r + 15] < 0:
                                                # A model (an animal's body, a leg): walked voxel by voxel inside its box
                                                oc_mo = objs[8] - 1 - objs[oc_r + 15]
                                                oc_mc = gs.local(gs.i32, 3)
                                                oc_mst = gs.local(gs.i32, 3)
                                                oc_mtm = gs.local(gs.f32, 3)
                                                oc_mtd = gs.local(gs.f32, 3)
                                                oc_tt = oc_th + 1e-4
                                                for oc_a in range(3):
                                                    oc_mc[oc_a] = gs.min(gs.max(int(gs.floor(oc_lo[oc_a] + oc_ld[oc_a] * oc_tt)), 0), int(oc_ext[oc_a]) - 1)
                                                    oc_mst[oc_a] = 1 if oc_ld[oc_a] > 0.0 else -1
                                                    oc_mtd[oc_a] = 1.0 / gs.max(gs.abs(oc_ld[oc_a]), 1e-9)
                                                    oc_mtm[oc_a] = (float(oc_mc[oc_a] + (1 if oc_ld[oc_a] > 0.0 else 0)) - oc_lo[oc_a]) / oc_ld[oc_a] if gs.abs(oc_ld[oc_a]) > 1e-9 else 1e30
                                                oc_ax_ = oc_ea
                                                oc_tc = oc_th
                                                for oc_k2 in range(160):
                                                    if oc_tc >= oc_tout or oc_tc >= oc_best:
                                                        break
                                                    oc_vi = (oc_mc[2] * objs[oc_r + 13] + oc_mc[1]) * objs[oc_r + 12] + oc_mc[0]
                                                    oc_m = (objs[oc_mo + oc_vi // 4] >> (8 * (oc_vi % 4))) & 255
                                                    if oc_m != 0:
                                                        oc_best = oc_tc
                                                        oc_id = oc_q
                                                        oc_mm = oc_m
                                                        oc_zl = 2.4
                                                        oc_sg = -1.0 if oc_ld[oc_ax_] > 0.0 else 1.0
                                                        if oc_ax_ == 0:
                                                            oc_nx = oc_m00 * oc_sg
                                                            oc_ny = oc_m10 * oc_sg
                                                            oc_nz = oc_m20 * oc_sg
                                                        elif oc_ax_ == 1:
                                                            oc_nx = oc_m01 * oc_sg
                                                            oc_ny = oc_m11 * oc_sg
                                                            oc_nz = oc_m21 * oc_sg
                                                        else:
                                                            oc_nx = oc_m02 * oc_sg
                                                            oc_ny = oc_m12 * oc_sg
                                                            oc_nz = oc_m22 * oc_sg
                                                        oc_hx = int(gs.floor(ox + dx * oc_tc))
                                                        oc_hy = int(gs.floor(oy + dy * oc_tc))
                                                        oc_hz = int(gs.floor(oz + dz * oc_tc))
                                                        break
                                                    oc_ax_ = 0 if (oc_mtm[0] < oc_mtm[1] and oc_mtm[0] < oc_mtm[2]) else (1 if oc_mtm[1] < oc_mtm[2] else 2)
                                                    oc_tc = oc_mtm[oc_ax_]
                                                    oc_mtm[oc_ax_] += oc_mtd[oc_ax_]
                                                    oc_mc[oc_ax_] += oc_mst[oc_ax_]
                                                    if oc_mc[oc_ax_] < 0 or oc_mc[oc_ax_] >= int(oc_ext[oc_ax_]):
                                                        break
                                            else:
                                                oc_lz = oc_lo[2] + oc_ld[2] * oc_th
                                                oc_lev = gs.min(gs.max(int(oc_lz), 0), objs[oc_r + 14] - 1)
                                                oc_m = (objs[oc_r + 15] >> (8 * oc_lev)) & 255
                                                if oc_m != 0:
                                                    oc_best = oc_th
                                                    oc_id = oc_q
                                                    oc_mm = oc_m
                                                    oc_zl = oc_lz
                                                    # Normal: the face of entry, back into the world
                                                    oc_sg = -1.0 if oc_ld[oc_ea] > 0.0 else 1.0
                                                    if oc_ea == 0:
                                                        oc_nx = oc_m00 * oc_sg
                                                        oc_ny = oc_m10 * oc_sg
                                                        oc_nz = oc_m20 * oc_sg
                                                    elif oc_ea == 1:
                                                        oc_nx = oc_m01 * oc_sg
                                                        oc_ny = oc_m11 * oc_sg
                                                        oc_nz = oc_m21 * oc_sg
                                                    else:
                                                        oc_nx = oc_m02 * oc_sg
                                                        oc_ny = oc_m12 * oc_sg
                                                        oc_nz = oc_m22 * oc_sg
                                                    oc_hx = ob_wox + oc_q % ob_w
                                                    oc_hy = ob_woy + oc_q // ob_w
                                                    oc_hz = objs[oc_r + 16] + oc_lev
                        if oc_tmx < oc_tmy:
                            oc_t = oc_tmx
                            oc_tmx += oc_tdx
                            oc_cx += oc_sx
                        else:
                            oc_t = oc_tmy
                            oc_tmy += oc_tdy
                            oc_cy += oc_sy
                        if oc_cx < 0 or oc_cy < 0 or oc_cx >= oc_gnc or oc_cy >= oc_gnc:
                            break
            if oc_id >= 0:
                found = 1
                t = oc_best
                hit_m = oc_mm
                hx = oc_hx
                hy = oc_hy
                hz = oc_hz
                oc_ax = 0 if (gs.abs(oc_nx) >= gs.abs(oc_ny) and gs.abs(oc_nx) >= gs.abs(oc_nz)) else (1 if gs.abs(oc_ny) >= gs.abs(oc_nz) else 2)
                last = oc_ax
                if walk == 0:
                    p_obj = oc_id
                    on_x = oc_nx
                    on_y = oc_ny
                    on_z = oc_nz
                    # Darker toward the foot, inside the tuft
                    ob_ao = 0.5 + 0.5 * gs.min(gs.max(oc_zl / 3.0, 0.0), 1.0)
        if walk == 0:
            far_t = 0.0
            if t1 > t0:
                far_t = gs.max(t1, 0.0)
            if band_cut != 0:
                # (left to the far relief by the cross-fade band: it takes over from there, inside the box too)
                far_t = gs.max(t, 0.0)
            if found == 0:
                break
            hit_t = t
            nax = last
            d = dx
            if nax == 1:
                d = dy
            elif nax == 2:
                d = dz
            nsg = -1.0 if d > 0.0 else 1.0
            if p_obj >= 0:
                nsg = (on_x if nax == 0 else (on_y if nax == 1 else on_z))
                nsg = 1.0 if nsg > 0.0 else -1.0
            # (heights past 2047 wrap: only worlds up to 2048 voxels tall can be picked)
            hit_cell = hx | (hy << 10) | ((hz & 2047) << 20)
            p_m = hit_m
            p_x = hx
            p_y = hy
            p_z = hz
            # Shadow ray: from the hit point, slightly off the face, toward a point of the sun's disc (soft edges once
            # the frames are averaged)
            ox = ox + dx * hit_t + (nsg * 0.01 if nax == 0 else 0.0)
            oy = oy + dy * hit_t + (nsg * 0.01 if nax == 1 else 0.0)
            oz = oz + dz * hit_t + (nsg * 0.01 if nax == 2 else 0.0)
            if p_obj >= 0:
                ox += on_x * 0.02
                oy += on_y * 0.02
                oz += on_z * 0.02
            # A leaves' voxel lit from behind: its shadow ray leaves from the voxel's far side (what the crown lets
            # through to it: the thin edges of a crown glow, its thick heart stays dark)
            if p_obj < 0 and (p_m == 7 or p_m == 22 or p_m == 37 or (p_m >= 42 and p_m <= 45)):
                if nsg * (prm[4] if nax == 0 else (prm[5] if nax == 1 else prm[6])) < 0.0:
                    bl_on = 1
                    ox = float(hx) + 0.5 + prm[4] * 0.9
                    oy = float(hy) + 0.5 + prm[5] * 0.9
                    oz = float(hz) + 0.5 + prm[6] * 0.9
            sr = prm[50] * gs.sqrt(rn3)
            sa = 6.2831853 * rn4
            # Two directions across the sun
            ux_ = -prm[5]
            uy_ = prm[4]
            un = gs.sqrt(ux_ * ux_ + uy_ * uy_) + 1e-6
            ux_ = ux_ / un
            uy_ = uy_ / un
            vx_ = -prm[6] * uy_
            vy_ = prm[6] * ux_
            vz_ = prm[4] * uy_ - prm[5] * ux_
            dx = prm[4] + (ux_ * gs.cos(sa) + vx_ * gs.sin(sa)) * sr
            dy = prm[5] + (uy_ * gs.cos(sa) + vy_ * gs.sin(sa)) * sr
            dz = prm[6] + vz_ * gs.sin(sa) * sr
        elif walk == 1:
            if found != 0:
                lit = 0.0
            if not bounce:
                break
            # Bounce ray: cosine-weighted around the normal of the face, from the primary hit
            ox = prm[64] / vs + vdx * hit_t + (nsg * 0.01 if nax == 0 else 0.0)
            oy = prm[65] / vs + vdy * hit_t + (nsg * 0.01 if nax == 1 else 0.0)
            oz = prm[66] / vs + vdz * hit_t + (nsg * 0.01 if nax == 2 else 0.0)
            cr_ = gs.sqrt(rn1)
            ca_ = 6.2831853 * rn2
            ta_ = cr_ * gs.cos(ca_)
            tb_ = cr_ * gs.sin(ca_)
            tn_ = gs.sqrt(gs.max(1.0 - rn1, 0.0)) * nsg
            dx = tn_ if nax == 0 else ta_
            dy = tn_ if nax == 1 else (tb_ if nax == 2 else ta_)
            dz = tn_ if nax == 2 else tb_
            b_dx = dx
            b_dy = dy
            b_dz = dz
        elif walk == 2:
            if found == 0:
                break
            b_found = 1
            b_m = hit_m
            b_nax = last
            d = dx
            if b_nax == 1:
                d = dy
            elif b_nax == 2:
                d = dz
            b_nsg = -1.0 if d > 0.0 else 1.0
            ox = ox + dx * t + (b_nsg * 0.01 if b_nax == 0 else 0.0)
            oy = oy + dy * t + (b_nsg * 0.01 if b_nax == 1 else 0.0)
            oz = oz + dz * t + (b_nsg * 0.01 if b_nax == 2 else 0.0)
            b_x = ox
            b_y = oy
            b_z = oz
            dx = prm[4]
            dy = prm[5]
            dz = prm[6]
        else:
            if found != 0:
                b_lit = 0.0
    gi_r = 0.0
    gi_g = 0.0
    gi_b = 0.0
    mod_r = 0.0
    mod_g = 0.0
    mod_b = 0.0
    face = -1
    sun_r = 0.0
    sun_g = 0.0
    sun_b = 0.0
    if hit_cell >= 0:
        # Back to the primary hit
        hx = p_x
        hy = p_y
        hz = p_z
        hit_m = p_m
        face = nax * 2 + (1 if nsg > 0.0 else 0)
        if gi_on and not bounce:
            # No bounce ray here this frame: marked for the denoiser
            gi_r = -1.0
        if bounce:
            # Light arriving along the bounce ray: what its hit sends back (sun, sky), or the sky itself
            if b_found != 0:
                bnz = b_nsg if b_nax == 2 else 0.0
                bcos = gs.max((b_nsg if b_nax == 0 else 0.0) * prm[4] + (b_nsg if b_nax == 1 else 0.0) * prm[5] + bnz * prm[6], 0.0) * b_lit
                bup = 0.5 + 0.5 * bnz
                # How open that point is to the sky (light volume, in front of its face): a closed room gets none
                bopen = 1.0
                if prm[38] > 0.0:
                    # Two voxels in front of the face: the cell of the air there, not the one of the wall
                    bu = int(gs.floor((b_x + (2.0 * b_nsg if b_nax == 0 else 0.0)) * 0.25 - prm[34]))
                    bv = int(gs.floor((b_y + (2.0 * b_nsg if b_nax == 1 else 0.0)) * 0.25 - prm[35]))
                    bw = int(gs.floor((b_z + (2.0 * b_nsg if b_nax == 2 else 0.0)) * 0.25 - prm[36]))
                    if bu >= 0 and bv >= 0 and bw >= 0 and bu < ls.shape[2] and bv < ls.shape[1] and bw < ls.shape[0]:
                        bopen = gs.min(ls[bw, bv, bu], 1.0)
                # Its own ambient: a share of the sky (a second bounce, roughly)
                gi_r = palette[b_m, 0] * (prm[7] * bcos / 3.14159265 + 0.45 * bopen * (prm[10] * bup + prm[13] * (1.0 - bup)))
                gi_g = palette[b_m, 1] * (prm[8] * bcos / 3.14159265 + 0.45 * bopen * (prm[11] * bup + prm[14] * (1.0 - bup)))
                gi_b = palette[b_m, 2] * (prm[9] * bcos / 3.14159265 + 0.45 * bopen * (prm[12] * bup + prm[15] * (1.0 - bup)))
                # Glowing voxels met by the ray light what sees them
                if palette[b_m, 3] > 0.0:
                    gtop = gs.max(gs.max(palette[b_m, 0], palette[b_m, 1]), gs.max(palette[b_m, 2], 1e-3))
                    gi_r += palette[b_m, 3] * prm[33] * palette[b_m, 0] / gtop
                    gi_g += palette[b_m, 3] * prm[33] * palette[b_m, 1] / gtop
                    gi_b += palette[b_m, 3] * prm[33] * palette[b_m, 2] / gtop
            elif b_dz < 0.0:
                # Out of the world downward: the light of the ground around
                gi_r = prm[13]
                gi_g = prm[14]
                gi_b = prm[15]
            else:
                # The sky toward the ray, from the table (as the view rays)
                gsel = gs.min(gs.sqrt(gs.max(b_dz, 0.0)) * float(sky.shape[0] - 1), float(sky.shape[0]) - 1.001)
                gsaz = (gs.atan2(b_dy, b_dx) / 6.2831853 + 0.5) * float(sky.shape[1]) - 0.5
                gsrow = int(gsel)
                gfr = gsel - float(gsrow)
                gscol = int(gs.floor(gsaz))
                gfc = gsaz - float(gscol)
                gc0 = ((gscol % sky.shape[1]) + sky.shape[1]) % sky.shape[1]
                gc1 = (gc0 + 1) % sky.shape[1]
                gi_r = ((sky[gsrow, gc0, 0] * (1.0 - gfc) + sky[gsrow, gc1, 0] * gfc) * (1.0 - gfr) + (sky[gsrow + 1, gc0, 0] * (1.0 - gfc) + sky[gsrow + 1, gc1, 0] * gfc) * gfr) * prm[18] + prm[19]
                gi_g = ((sky[gsrow, gc0, 1] * (1.0 - gfc) + sky[gsrow, gc1, 1] * gfc) * (1.0 - gfr) + (sky[gsrow + 1, gc0, 1] * (1.0 - gfc) + sky[gsrow + 1, gc1, 1] * gfc) * gfr) * prm[18] + prm[20]
                gi_b = ((sky[gsrow, gc0, 2] * (1.0 - gfc) + sky[gsrow, gc1, 2] * gfc) * (1.0 - gfr) + (sky[gsrow + 1, gc0, 2] * (1.0 - gfc) + sky[gsrow + 1, gc1, 2] * gfc) * gfr) * prm[18] + prm[21]
                # The sky as it lights things (`prm[123]` whiter, `prm[124]` brighter, as `down` is: see `VoxelWorld.render`)
                gsl = 0.2126 * gi_r + 0.7152 * gi_g + 0.0722 * gi_b
                gi_r = prm[124] * (gsl + (gi_r - gsl) * (1.0 - prm[123]))
                gi_g = prm[124] * (gsl + (gi_g - gsl) * (1.0 - prm[123]))
                gi_b = prm[124] * (gsl + (gi_b - gsl) * (1.0 - prm[123]))
            # Fireflies (a rare ray meeting a sunlit patch or the bright sky) clamped: they would be smeared into blots
            glum = 0.2126 * gi_r + 0.7152 * gi_g + 0.0722 * gi_b
            gcap = prm[53] / gs.max(glum, prm[53])
            gi_r = gi_r * gcap
            gi_g = gi_g * gcap
            gi_b = gi_b * gcap
        # Normal of the face
        nx = nsg if nax == 0 else 0.0
        ny = nsg if nax == 1 else 0.0
        nz = nsg if nax == 2 else 0.0
        if p_obj >= 0:
            nx = on_x
            ny = on_y
            nz = on_z
        # Ambient occlusion: the eight voxels around the face, one layer out
        occ = 0
        for s in range(8):
            # (-1, -1) (0, -1) (1, -1) (-1, 0) (1, 0) (-1, 1) (0, 1) (1, 1)
            oa = s - 1
            ob = -1
            if s == 3:
                oa = -1
                ob = 0
            elif s == 4:
                oa = 1
                ob = 0
            elif s >= 5:
                oa = s - 6
                ob = 1
            qx = hx + (int(nsg) if nax == 0 else 0)
            qy = hy + (int(nsg) if nax == 1 else 0)
            qz = hz + (int(nsg) if nax == 2 else 0)
            if nax == 0:
                qy += oa
                qz += ob
            elif nax == 1:
                qx += oa
                qz += ob
            else:
                qx += oa
                qy += ob
            if qx >= 0 and qy >= 0 and qz >= 0 and qx < bxn * 8 and qy < byn * 8 and qz < bzn * 8:
                vq = index[((qz >> 3) * byn + (qy >> 3)) * bxn + (qx >> 3)]
                if vq <= -2:
                    occ += 1
                elif vq >= 0:
                    wq = mat[vq * 128 + ((qz & 7) >> 2) * 64 + (qy & 7) * 8 + (qx & 7)]
                    mq = int((wq >> gs.u32((qz & 3) * 8)) & gs.u32(255))
                    # Thin plants hardly hide the sky
                    if mq != 0 and not ((mq >= 30 and mq <= 36) or mq == 46):
                        occ += 1
        ao = 1.0 - 0.09 * float(occ)
        if p_obj >= 0:
            ao = ob_ao
        cosine = gs.max(nx * prm[4] + ny * prm[5] + nz * prm[6], 0.0) * lit
        up = 0.5 + 0.5 * nz
        # The voxel in the land (`prm[100:103]`: the world's corner in the land, voxels, plus a margin keeping them
        # positive): its texture and shades are drawn from there, the same wherever the streamed world lies (from the
        # world's own coordinates, they all changed at each of its moves)
        lgx = hx + int(prm[100])
        lgy = hy + int(prm[101])
        lgz = hz + int(prm[102])
        # Slight variation from voxel to voxel (as real materials)
        hv = gs.u32(lgx) * gs.u32(73856093) ^ gs.u32(lgy) * gs.u32(19349663) ^ gs.u32(lgz) * gs.u32(83492791)
        hv = (hv ^ (hv >> gs.u32(13))) * gs.u32(1274126177)
        jitter = 0.92 + 0.16 * float((hv >> gs.u32(8)) & gs.u32(255)) / 255.0
        if (hit_m >= 30 and hit_m <= 31) or hit_m == 46:
            # Blades of grass: each its own shade, the young ones lighter
            jitter = 0.65 + 0.75 * float((hv >> gs.u32(8)) & gs.u32(255)) / 255.0
        alb_r = palette[hit_m, 0] * jitter
        alb_g = palette[hit_m, 1] * jitter
        alb_b = palette[hit_m, 2] * jitter
        # Texture of the material, in metres of the world (the same at any voxel size): value noise of two octaves
        # at the scale `palette[m, 6]`, its strength `palette[m, 7]`, a hue shift by kind
        if palette[hit_m, 7] > 0.0:
            tsc = palette[hit_m, 6]
            wpx = (float(lgx % 65536) + 0.5) * vs / tsc
            wpy = (float(lgy % 65536) + 0.5) * vs / tsc
            wpz = (float(lgz % 65536) + 0.5) * vs / tsc
            # Stone and rock: strata, flattened along z
            if hit_m == 3 or hit_m == 14 or hit_m == 15 or hit_m == 20:
                wpz = wpz * 3.0
                wpx = wpx * 0.5
                wpy = wpy * 0.5
            # Birch bark: dark marks drawn out around the trunk (long across, thin up and down)
            if hit_m == 39:
                wpz = wpz * 2.2
                wpx = wpx * 0.35
                wpy = wpy * 0.35
            tex = 0.0
            tamp = 0.62
            for to in range(2):
                tix = int(gs.floor(wpx))
                tiy = int(gs.floor(wpy))
                tiz = int(gs.floor(wpz))
                tfx = wpx - float(tix)
                tfy = wpy - float(tiy)
                tfz = wpz - float(tiz)
                tfx = tfx * tfx * (3.0 - 2.0 * tfx)
                tfy = tfy * tfy * (3.0 - 2.0 * tfy)
                tfz = tfz * tfz * (3.0 - 2.0 * tfz)
                tacc = 0.0
                for tc in range(8):
                    th = gs.u32(tix + tc % 2) * gs.u32(73856093) ^ gs.u32(tiy + (tc // 2) % 2) * gs.u32(19349663) ^ gs.u32(tiz + tc // 4) * gs.u32(83492791) ^ gs.u32(hit_m * 977 + to * 131)
                    th = (th ^ (th >> gs.u32(13))) * gs.u32(1274126177)
                    tval = float((th >> gs.u32(8)) & gs.u32(1023)) / 1023.0
                    tw_ = (tfx if tc % 2 == 1 else 1.0 - tfx) * (tfy if (tc // 2) % 2 == 1 else 1.0 - tfy) * (tfz if tc // 4 == 1 else 1.0 - tfz)
                    tacc += tval * tw_
                tex += tamp * tacc
                wpx = wpx * 2.7 + 5.3
                wpy = wpy * 2.7 - 2.1
                wpz = wpz * 2.7 + 1.7
                tamp = tamp * 0.38
            tex = (tex / 0.855 - 0.5) * 2.0 * palette[hit_m, 7]
            if hit_m == 39:
                # White bark, a little variation, and dark marks where the noise is low: the same pattern near and
                # far (a random shade per voxel read as blotches near, as stripes far)
                tn = tex / gs.max(palette[hit_m, 7], 1e-3)
                tex = tn * 0.12
                if tn < -0.36:
                    # A mark: dark brown-black (not through the shift below: the darkest would turn blue)
                    alb_r = alb_r * 0.2
                    alb_g = alb_g * 0.17
                    alb_b = alb_b * 0.14
                    tex = 0.0
            # Lighter and darker, and a little warmer where lighter (dry) and cooler where darker (damp)
            alb_r = alb_r * (1.0 + tex * 1.1)
            alb_g = alb_g * (1.0 + tex)
            alb_b = alb_b * (1.0 + tex * 0.85)
            # Grass: patches of yellower and darker grass
            if hit_m == 1 or hit_m == 23:
                alb_r = alb_r * (1.0 + tex * 0.9)
                alb_b = alb_b * (1.0 - tex * 0.5)
        # Wind: gusts running over the grass and the crowns (lighter where the blades bend and the leaves turn over),
        # along the wind `prm[59:61]` (m/s), their strength growing with it
        if prm[61] > 0.0 and (hit_m == 7 or hit_m == 22 or (hit_m >= 30 and hit_m <= 37) or (hit_m >= 42 and hit_m <= 46)):
            wpx_ = (float(lgx % 65536) + 0.5) * vs
            wpy_ = (float(lgy % 65536) + 0.5) * vs
            wsp = gs.sqrt(prm[59] * prm[59] + prm[60] * prm[60]) + 1e-3
            ux_ = prm[59] / wsp
            uy_ = prm[60] / wsp
            along = wpx_ * ux_ + wpy_ * uy_ - prm[32] * (2.0 + 0.8 * wsp)
            across = -wpx_ * uy_ + wpy_ * ux_
            gust = gs.sin(along * 0.45 + gs.sin(across * 0.21) * 1.7) * 0.6 + gs.sin(along * 1.3 - across * 0.4) * 0.4
            flick = 0.0
            if hit_m == 7 or hit_m == 22 or hit_m == 37 or hit_m >= 42:
                # Leaves: each tuft its own flutter
                flick = gs.sin(prm[32] * (6.0 + float((hv >> gs.u32(3)) & gs.u32(7))) + float((hv >> gs.u32(11)) & gs.u32(255)) * 0.1) * 0.5
            sway = prm[61] * (gs.max(gust, 0.0) * 0.8 + flick * 0.35)
            alb_r = alb_r * (1.0 + sway * 0.9)
            alb_g = alb_g * (1.0 + sway * 0.7)
            alb_b = alb_b * (1.0 + sway * 0.4)
        # Seasons: the leaves of each tree turn their own colour in autumn; grass dries
        if (hit_m == 7 or (hit_m >= 42 and hit_m <= 44)) and prm[40] > 0.0:
            tree_cell = gs.max(int(3.2 / vs), 1)
            ht = gs.u32(lgx // tree_cell) * gs.u32(2654435761) ^ gs.u32(lgy // tree_cell) * gs.u32(2246822519)
            ht = (ht ^ (ht >> gs.u32(15))) * gs.u32(2246822519)
            hue = float((ht >> gs.u32(8)) & gs.u32(255)) / 255.0
            tr = 0.30 if hue < 0.33 else (0.36 if hue < 0.7 else 0.24)
            tg = 0.10 if hue < 0.33 else (0.24 if hue < 0.7 else 0.05)
            tb = 0.02
            turn = prm[40] * (0.55 + 0.45 * float((ht >> gs.u32(16)) & gs.u32(255)) / 255.0)
            alb_r = alb_r * (1.0 - turn) + tr * jitter * turn
            alb_g = alb_g * (1.0 - turn) + tg * jitter * turn
            alb_b = alb_b * (1.0 - turn) + tb * jitter * turn
        if hit_m == 1 and prm[41] > 0.0:
            alb_r = alb_r * (1.0 - prm[41]) + 0.22 * jitter * prm[41]
            alb_g = alb_g * (1.0 - prm[41]) + 0.20 * jitter * prm[41]
            alb_b = alb_b * (1.0 - prm[41]) + 0.09 * jitter * prm[41]
        # Weather on the top of the column: snow cover, wet surfaces (darker, glossy)
        gloss = 0.0
        sp_wet = 0.0
        sp_sub = 0.0
        sp_snow = 1.0 if hit_m == 5 else 0.0
        if prm[39] > 0.0:
            if float(hz + 1) * vs >= top[hy, hx] - 0.05:
                sn = snow[hy, hx]
                wt = gs.min(wet[hy, hx], 1.0)
                sp_sub = 1.0 if wet[hy, hx] > 1.5 else 0.0
                cover = 0.0
                if nz > 0.5:
                    cover = gs.min(sn / 0.03, 1.0)
                elif sn > 0.02:
                    cover = gs.min(sn / 0.05, 1.0) * 0.9
                alb_r = alb_r * (1.0 - cover) + 0.80 * jitter * cover
                alb_g = alb_g * (1.0 - cover) + 0.83 * jitter * cover
                alb_b = alb_b * (1.0 - cover) + 0.88 * jitter * cover
                dark = 1.0 - 0.6 * wt * (1.0 - cover)
                alb_r = alb_r * dark
                alb_g = alb_g * dark
                alb_b = alb_b * dark
                gloss = wt * (1.0 - cover) * (0.08 if nz > 0.5 else 0.03) * (1.0 - sp_sub)
                sp_wet = wt * (1.0 - cover) * (1.0 - sp_sub)
                sp_snow = gs.max(sp_snow, cover)
        amb_r = (prm[10] * up + prm[13] * (1.0 - up)) * ao
        amb_g = (prm[11] * up + prm[14] * (1.0 - up)) * ao
        amb_b = (prm[12] * up + prm[15] * (1.0 - up)) * ao
        glow_r = 0.0
        glow_g = 0.0
        glow_b = 0.0
        # Light volume, read in front of the face: glow of lamps and fire, and how open the place is to the sky
        if prm[38] > 0.0:
            lu = (float(hx) + 0.5 + nx * 1.5) * 0.25 - prm[34] - 0.5
            lv = (float(hy) + 0.5 + ny * 1.5) * 0.25 - prm[35] - 0.5
            lw = (float(hz) + 0.5 + nz * 1.5) * 0.25 - prm[36] - 0.5
            # Beyond the window: neutral light (open sky, no glow), reached over two cells
            outside = gs.max(gs.max(-lu, lu - float(lr.shape[2] - 1)), gs.max(-lv, lv - float(lr.shape[1] - 1)))
            outside = gs.max(outside, gs.max(-lw, lw - float(lr.shape[0] - 1)))
            wout = gs.min(gs.max(outside * 0.5, 0.0), 1.0)
            lu = gs.min(gs.max(lu, 0.0), float(lr.shape[2]) - 1.001)
            lv = gs.min(gs.max(lv, 0.0), float(lr.shape[1]) - 1.001)
            lw = gs.min(gs.max(lw, 0.0), float(lr.shape[0]) - 1.001)
            iu = int(lu)
            iv = int(lv)
            iw = int(lw)
            fu = lu - float(iu)
            fv = lv - float(iv)
            fw = lw - float(iw)
            gr = 0.0
            gg = 0.0
            gb = 0.0
            gsk = 0.0
            for c in range(8):
                du = c % 2
                dv = (c // 2) % 2
                dw = c // 4
                wgt = (fu if du == 1 else 1.0 - fu) * (fv if dv == 1 else 1.0 - fv) * (fw if dw == 1 else 1.0 - fw)
                gr += lr[iw + dw, iv + dv, iu + du] * wgt
                gg += lg[iw + dw, iv + dv, iu + du] * wgt
                gb += lb[iw + dw, iv + dv, iu + du] * wgt
                gsk += ls[iw + dw, iv + dv, iu + du] * wgt
            # (beyond the window: open sky, unless the face lies under the top of its column: a cave, a mine)
            sky_out = 1.0
            if prm[39] > 0.0 and hx >= 0 and hy >= 0 and hx < top.shape[1] and hy < top.shape[0]:
                sky_out = gs.min(gs.max(1.0 - (top[hy, hx] - float(hz + 1) * vs) / 3.0, 0.0), 1.0)
            gsk = gsk * (1.0 - wout) + wout * sky_out
            gr = gr * (1.0 - wout)
            gg = gg * (1.0 - wout)
            gb = gb * (1.0 - wout)
            open_sky = 1.0 - prm[38] * (1.0 - gs.min(gsk, 1.0))
            amb_r = amb_r * open_sky
            amb_g = amb_g * open_sky
            amb_b = amb_b * open_sky
            glow_r = gr * prm[37]
            glow_g = gg * prm[37]
            glow_b = gb * prm[37]
        if gi_on:
            # The sky and the bounces come from the traced bounce light (denoised apart); the glow stays here
            amb_r = 0.0
            amb_g = 0.0
            amb_b = 0.0
        # Leaves let light through: inside a crown or a bush, light of the sky and the sun scattered by the leaves
        # around (a dim green shade, not black)
        if hit_m == 7 or hit_m == 22 or hit_m == 37 or (hit_m >= 42 and hit_m <= 45):
            lsun = gs.max(prm[6], 0.0) * 0.025
            amb_r += prm[10] * 0.14 + prm[7] * lsun
            amb_g += prm[11] * 0.14 + prm[8] * lsun
            amb_b += prm[12] * 0.14 + prm[9] * lsun
        amb_r += glow_r
        amb_g += glow_g
        amb_b += glow_b
        # A lantern carried by the player: a warm point light, falling off with the distance (soft near it, gone by
        # 12 m), mostly on the faces turned to it; no shadow (it is by the eye: what it lights is mostly what is seen)
        if prm[99] > 0.0:
            lnx = prm[96] - (float(hx) + 0.5 + nx * 0.5) * vs
            lny = prm[97] - (float(hy) + 0.5 + ny * 0.5) * vs
            lnz = prm[98] - (float(hz) + 0.5 + nz * 0.5) * vs
            ld2 = lnx * lnx + lny * lny + lnz * lnz
            if ld2 < 144.0:
                lfac = (gs.max((nx * lnx + ny * lny + nz * lnz) / (gs.sqrt(ld2) + 1e-4), 0.0) * 0.8 + 0.2) * prm[99] / (ld2 + 1.0) * (1.0 - ld2 / 144.0)
                amb_r += lfac
                amb_g += lfac * 0.72
                amb_b += lfac * 0.42
        if gi_on:
            # The sunlight is added after its visibility is averaged over frames
            sun_g = alb_g * prm[8] * gs.max(nx * prm[4] + ny * prm[5] + nz * prm[6], 0.0) / 3.14159265
            sun_b = alb_b * prm[9] * gs.max(nx * prm[4] + ny * prm[5] + nz * prm[6], 0.0) / 3.14159265
            sun_r = alb_r * prm[7] * gs.max(nx * prm[4] + ny * prm[5] + nz * prm[6], 0.0) / 3.14159265
            cosine = 0.0
        # Shadow of the mountains: from this point toward the sun over the relief's maps (the coarse one, then the vast
        # one), soft at its edge (the nearest pass of the ray over the ground, against its distance)
        # (the relief only: what rises less than 16 m above the way, the canopy of the woods blurred over the map, is
        # left to the voxels, which cast their own shadows)
        msh_vis = 1.0
        if prm[6] > 0.0 and prm[46] > 0.0 and prm[115] > 0.5:
            msh_t = gs.max(prm[46] * 2.0, 12.0)
            for msh_k in range(48):
                msh_x = (prm[64] + vdx * hit_t * vs) + prm[4] * msh_t
                msh_y = (prm[65] + vdy * hit_t * vs) + prm[5] * msh_t
                msh_z = (prm[66] + vdz * hit_t * vs) + prm[6] * msh_t
                if msh_z > prm[88] or msh_t > 30000.0:
                    break
                msh_x0 = prm[44]
                msh_y0 = prm[45]
                msh_c = prm[46]
                msh_off = int(prm[92])
                msh_n = prm[94]
                msh_u = (msh_x - msh_x0) / msh_c - 0.5
                msh_v = (msh_y - msh_y0) / msh_c - 0.5
                if msh_u < 0.0 or msh_v < 0.0 or msh_u >= msh_n - 1.0 or msh_v >= msh_n - 1.0:
                    msh_x0 = prm[107]
                    msh_y0 = prm[108]
                    msh_c = prm[109]
                    msh_off = int(prm[110])
                    msh_n = prm[111]
                    msh_u = (msh_x - msh_x0) / msh_c - 0.5
                    msh_v = (msh_y - msh_y0) / msh_c - 0.5
                    if msh_c <= 0.0 or msh_u < 0.0 or msh_v < 0.0 or msh_u >= msh_n - 1.0 or msh_v >= msh_n - 1.0:
                        break
                msh_iu = int(msh_u)
                msh_iv = int(msh_v)
                msh_fu = msh_u - float(msh_iu)
                msh_fv = msh_v - float(msh_iv)
                msh_row = msh_iv + msh_off
                msh_h = (far[msh_row, msh_iu, 0] * (1.0 - msh_fu) + far[msh_row, msh_iu + 1, 0] * msh_fu) * (1.0 - msh_fv) + (far[msh_row + 1, msh_iu, 0] * (1.0 - msh_fu) + far[msh_row + 1, msh_iu + 1, 0] * msh_fu) * msh_fv + prm[87]
                msh_gap = msh_z - msh_h + 16.0 + 0.004 * msh_t
                msh_vis = gs.min(msh_vis, gs.min(gs.max(msh_gap / (0.02 * msh_t + 2.0), 0.0), 1.0))
                if msh_vis <= 0.0:
                    break
                msh_t += gs.max(msh_gap * 0.5, 0.02 * msh_t + msh_c * 0.5)
        # Shadow of the clouds: their optical depth toward the sun on a plane (`procedural.CloudShadow`, in `far`), read
        # where this point's sun ray crosses it; the light let through, scattered forward: 1 / (1 + 0.1125 tau)
        csh_cs = 1.0
        if prm[95] > 0.0 and prm[6] > 0.02:
            csh_d = (prm[119] - (prm[66] + vdz * hit_t * vs)) / prm[6]
            csh_u = ((prm[64] + vdx * hit_t * vs) + prm[4] * csh_d - prm[125]) / prm[127] - 0.5
            csh_v = ((prm[65] + vdy * hit_t * vs) + prm[5] * csh_d - prm[126]) / prm[127] - 0.5
            csh_nx = prm[95]
            csh_ny = prm[95]
            if csh_u >= 0.0 and csh_v >= 0.0 and csh_u < csh_nx - 1.0 and csh_v < csh_ny - 1.0:
                csh_iu = int(csh_u)
                csh_iv = int(csh_v)
                csh_fu = csh_u - float(csh_iu)
                csh_fv = csh_v - float(csh_iv)
                csh_r0 = int(prm[110]) + csh_iv
                csh_c0 = int(prm[111]) + csh_iu
                csh_t00 = far[csh_r0, csh_c0, 0]
                csh_t01 = far[csh_r0, csh_c0 + 1, 0]
                csh_t10 = far[csh_r0 + 1, csh_c0, 0]
                csh_t11 = far[csh_r0 + 1, csh_c0 + 1, 0]
                csh_tau = (csh_t00 * (1.0 - csh_fu) + csh_t01 * csh_fu) * (1.0 - csh_fv) + (csh_t10 * (1.0 - csh_fu) + csh_t11 * csh_fu) * csh_fv
                csh_cs = 1.0 / (1.0 + 0.1125 * csh_tau)
        # The sun's specular lobe (GGX, height-correlated Smith, Schlick's Fresnel; dielectric, F0 0.04): broad on rock and
        # soil, tighter on snow, sharp on wet ground (the sky's mirror of wet ground is `gloss`, below); none under water
        # (the `wet` map's 2: the water's surface has it)
        sp_ndl = gs.max(nx * prm[4] + ny * prm[5] + nz * prm[6], 0.0)
        sp_k = 0.0
        sp_hn = 1.0
        if sp_ndl > 0.0 and glass_n == 0 and sp_sub == 0.0:
            # (a leaves' voxel stands for a clump of leaves turned every way, which hide each other: rough and dim)
            sp_ro = 0.7
            sp_sc = 1.0
            sp_f0 = 0.04
            sp_cap = 4.0
            if palette[hit_m, 5] > 0.55 and palette[hit_m, 5] < 0.65:
                sp_ro = 0.8
                sp_sc = 0.4
            if hit_m == 78:
                # The surface of a lake in a coarse world: water (as the water layer's glint, α 0.08)
                sp_ro = 0.283
                sp_f0 = 0.02
                sp_cap = 60.0
            sp_ro = sp_ro + (0.45 - sp_ro) * sp_snow * (0.0 if hit_m == 78 else 1.0)
            sp_ro = sp_ro + (0.12 - sp_ro) * sp_wet
            sp_a2 = sp_ro * sp_ro * sp_ro * sp_ro
            sp_hx = prm[4] - vdx
            sp_hy = prm[5] - vdy
            sp_hz = prm[6] - vdz
            sp_hn = gs.sqrt(sp_hx * sp_hx + sp_hy * sp_hy + sp_hz * sp_hz) + 1e-9
            sp_ndh = gs.max((nx * sp_hx + ny * sp_hy + nz * sp_hz) / sp_hn, 0.0)
            sp_vdh = gs.max(-(vdx * sp_hx + vdy * sp_hy + vdz * sp_hz) / sp_hn, 0.0)
            sp_ndv = gs.max(-(nx * vdx + ny * vdy + nz * vdz), 1e-3)
            sp_dd = sp_ndh * sp_ndh * (sp_a2 - 1.0) + 1.0
            sp_d = sp_a2 / (3.14159265 * sp_dd * sp_dd)
            sp_v = 0.5 / (sp_ndl * gs.sqrt(sp_ndv * sp_ndv * (1.0 - sp_a2) + sp_a2) + sp_ndv * gs.sqrt(sp_ndl * sp_ndl * (1.0 - sp_a2) + sp_a2) + 1e-6)
            sp_f = sp_f0 + (1.0 - sp_f0) * gs.pow(1.0 - sp_vdh, 5.0)
            sp_k = gs.min(sp_d * sp_v * sp_f * sp_ndl, sp_cap) * (sp_sc + (1.0 - sp_sc) * gs.max(sp_snow, sp_wet))
            if sp_sc < 1.0:
                # The leaves' sheen: their fine hairs and wax brighten a face seen at a grazing angle
                sp_k += 0.1 * gs.pow(1.0 - gs.min(sp_ndv, 1.0), 4.0) * sp_ndl
            if gi_on:
                sun_r += prm[7] * sp_k
                sun_g += prm[8] * sp_k
                sun_b += prm[9] * sp_k
        # Leaves lit from behind: the sunlight through the leaves (a voxel is a clump of a few: some half of what a
        # leaf facing the sun gives back), plus their forward scattering toward an eye looking into the sun
        if bl_on == 1:
            bl_ndl = gs.max(-(nx * prm[4] + ny * prm[5] + nz * prm[6]), 0.0)
            bl_fw = gs.max(vdx * prm[4] + vdy * prm[5] + vdz * prm[6], 0.0)
            bl_k = 0.45 * bl_ndl + 1.2 * gs.pow(bl_fw, 6.0) * gs.min(bl_ndl * 4.0, 1.0)
            if gi_on:
                sun_r += alb_r * prm[7] * bl_k / 3.14159265
                sun_g += alb_g * prm[8] * bl_k / 3.14159265
                sun_b += alb_b * prm[9] * bl_k / 3.14159265
            else:
                cosine += bl_k * lit
        cosine = cosine * msh_vis * csh_cs
        sun_r = sun_r * msh_vis * csh_cs
        sun_g = sun_g * msh_vis * csh_cs
        sun_b = sun_b * msh_vis * csh_cs
        col_r = alb_r * (prm[7] * cosine / 3.14159265 + amb_r)
        col_g = alb_g * (prm[8] * cosine / 3.14159265 + amb_g)
        col_b = alb_b * (prm[9] * cosine / 3.14159265 + amb_b)
        if not gi_on and sp_k > 0.0:
            sp_vis = cosine / sp_ndl
            col_r += prm[7] * sp_k * sp_vis
            col_g += prm[8] * sp_k * sp_vis
            col_b += prm[9] * sp_k * sp_vis
        # Snow glints: one grain in some thirty of a sixth of a voxel, its facet tilted at random, flashes when it
        # mirrors the sun to the eye (stable where they lie, they twinkle as the eye moves; in this frame's shadow ray)
        if sp_snow > 0.5 and sp_k > 0.0 and lit > 0.0 and msh_vis * csh_cs > 0.3:
            sg_x = (prm[64] + vdx * hit_t * vs) / vs - float(hx)
            sg_y = (prm[65] + vdy * hit_t * vs) / vs - float(hy)
            sg_z = (prm[66] + vdz * hit_t * vs) / vs - float(hz)
            sg_i = lgx * 6 + int(gs.min(gs.max(sg_x, 0.0), 0.999) * 6.0)
            sg_j = lgy * 6 + int(gs.min(gs.max(sg_y, 0.0), 0.999) * 6.0)
            sg_l = lgz * 6 + int(gs.min(gs.max(sg_z, 0.0), 0.999) * 6.0)
            sg_h = gs.u32(sg_i) * gs.u32(73856093) ^ gs.u32(sg_j) * gs.u32(19349663) ^ gs.u32(sg_l) * gs.u32(83492791)
            sg_h = (sg_h ^ (sg_h >> gs.u32(15))) * gs.u32(2246822519)
            sg_h = (sg_h ^ (sg_h >> gs.u32(13))) * gs.u32(3266489917)
            sg_h = sg_h ^ (sg_h >> gs.u32(16))
            if (sg_h & gs.u32(31)) == gs.u32(0):
                sg_nx = nx + (float((sg_h >> gs.u32(5)) & gs.u32(255)) / 255.0 - 0.5) * 0.5
                sg_ny = ny + (float((sg_h >> gs.u32(13)) & gs.u32(255)) / 255.0 - 0.5) * 0.5
                sg_nz = nz + (float((sg_h >> gs.u32(21)) & gs.u32(255)) / 255.0 - 0.5) * 0.5
                sg_nn = gs.sqrt(sg_nx * sg_nx + sg_ny * sg_ny + sg_nz * sg_nz)
                sg_c = gs.max((sg_nx * (prm[4] - vdx) + sg_ny * (prm[5] - vdy) + sg_nz * (prm[6] - vdz)) / (sg_nn * sp_hn), 0.0)
                sg_g = gs.pow(sg_c, 600.0) * 8.0 * msh_vis * csh_cs
                if gi_on:
                    sun_r += prm[7] * sg_g
                    sun_g += prm[8] * sg_g
                    sun_b += prm[9] * sg_g
                else:
                    col_r += prm[7] * sg_g
                    col_g += prm[8] * sg_g
                    col_b += prm[9] * sg_g
        glow = palette[hit_m, 3]
        if glow > 0.0:
            if glow >= 1.0:
                # Flames: each voxel flickers at its own pace
                ph = float((hv >> gs.u32(4)) & gs.u32(1023)) * 0.0061
                glow = glow * (0.72 + 0.18 * gs.sin(prm[32] * 11.0 + ph) + 0.10 * gs.sin(prm[32] * 23.0 + ph * 2.3))
            col_r += glow * prm[33] * palette[hit_m, 0] / gs.max(gs.max(palette[hit_m, 0], palette[hit_m, 1]), palette[hit_m, 2]) * jitter
            col_g += glow * prm[33] * palette[hit_m, 1] / gs.max(gs.max(palette[hit_m, 0], palette[hit_m, 1]), palette[hit_m, 2]) * jitter
            col_b += glow * prm[33] * palette[hit_m, 2] / gs.max(gs.max(palette[hit_m, 0], palette[hit_m, 1]), palette[hit_m, 2]) * jitter
        # A wet surface mirrors a little of the sky
        mir_r = sky_r
        mir_g = sky_g
        mir_b = sky_b
        if hit_m == 78:
            # The surface of a lake in a coarse world: the sky and the mountains mirrored, more at grazing angles
            gloss = (0.03 + 0.97 * gs.pow(1.0 - gs.min(gs.abs(vdz), 1.0), 5.0)) * 0.9
            col_r = col_r * (1.0 - gloss)
            col_g = col_g * (1.0 - gloss)
            col_b = col_b * (1.0 - gloss)
            # The mountains mirrored: the ray reflected off the still water marched over the relief's maps (coarse, then vast);
            # what it meets shaded simply (its ground's mean albedo, a wood's crowns, the sun on its slope), hazed over its
            # way; else the sky
            lrf_r = sky_r
            lrf_g = sky_g
            lrf_b = sky_b
            if prm[46] > 0.0 and vdz < 0.0:
                lrf_t = 4.0
                for lrf_k in range(56):
                    lrf_x = (prm[64] + vdx * hit_t * vs) + vdx * lrf_t
                    lrf_y = (prm[65] + vdy * hit_t * vs) + vdy * lrf_t
                    lrf_z = (prm[66] + vdz * hit_t * vs) - vdz * lrf_t
                    if lrf_z > prm[88] or lrf_t > 40000.0:
                        break
                    lrf_x0 = prm[44]
                    lrf_y0 = prm[45]
                    lrf_c = prm[46]
                    lrf_off = int(prm[92])
                    lrf_n = prm[94]
                    lrf_u = (lrf_x - lrf_x0) / lrf_c - 0.5
                    lrf_v = (lrf_y - lrf_y0) / lrf_c - 0.5
                    if lrf_u < 0.0 or lrf_v < 0.0 or lrf_u >= lrf_n - 1.0 or lrf_v >= lrf_n - 1.0:
                        lrf_x0 = prm[107]
                        lrf_y0 = prm[108]
                        lrf_c = prm[109]
                        lrf_off = int(prm[110])
                        lrf_n = prm[111]
                        lrf_u = (lrf_x - lrf_x0) / lrf_c - 0.5
                        lrf_v = (lrf_y - lrf_y0) / lrf_c - 0.5
                        if lrf_c <= 0.0 or lrf_u < 0.0 or lrf_v < 0.0 or lrf_u >= lrf_n - 1.0 or lrf_v >= lrf_n - 1.0:
                            break
                    lrf_iu = int(lrf_u)
                    lrf_iv = int(lrf_v)
                    lrf_fu = lrf_u - float(lrf_iu)
                    lrf_fv = lrf_v - float(lrf_iv)
                    lrf_row = lrf_iv + lrf_off
                    lrf_h = (far[lrf_row, lrf_iu, 0] * (1.0 - lrf_fu) + far[lrf_row, lrf_iu + 1, 0] * lrf_fu) * (1.0 - lrf_fv) + (far[lrf_row + 1, lrf_iu, 0] * (1.0 - lrf_fu) + far[lrf_row + 1, lrf_iu + 1, 0] * lrf_fu) * lrf_fv + prm[87]
                    if lrf_z < lrf_h and lrf_h > prm[47]:
                        lrf_sl = (far[lrf_row, lrf_iu + 1, 0] - far[lrf_row, lrf_iu, 0]) / lrf_c
                        lrf_sk = (far[lrf_row + 1, lrf_iu, 0] - far[lrf_row, lrf_iu, 0]) / lrf_c
                        lrf_nz = 1.0 / gs.sqrt(lrf_sl * lrf_sl + lrf_sk * lrf_sk + 1.0)
                        # The ground there by its mean albedo, a wood by its crowns (the far relief's own colours)
                        lrf_ju = lrf_iu + (1 if lrf_fu > 0.5 else 0)
                        lrf_jv = lrf_row + (1 if lrf_fv > 0.5 else 0)
                        lrf_pk = int(far[lrf_jv, lrf_ju, 3])
                        lrf_ar = float(lrf_pk % 256) / 255.0
                        lrf_ag = float((lrf_pk // 256) % 256) / 255.0
                        lrf_ab = float(lrf_pk // 65536) / 255.0
                        lrf_ar = lrf_ar * lrf_ar
                        lrf_ag = lrf_ag * lrf_ag
                        lrf_ab = lrf_ab * lrf_ab
                        lrf_code = int(far[lrf_jv, lrf_ju, 1])
                        if (lrf_code // 16) % 2 == 1:
                            lrf_sp = (lrf_code // 8192) % 8
                            lrf_m = 7 if lrf_sp == 1 else (42 if lrf_sp == 2 else (43 if lrf_sp == 3 else (22 if lrf_sp == 4 else (45 if lrf_sp == 5 else (44 if lrf_sp == 6 else 7)))))
                            lrf_ar = palette[lrf_m, 0]
                            lrf_ag = palette[lrf_m, 1]
                            lrf_ab = palette[lrf_m, 2]
                        lrf_sun = gs.max(-lrf_sl * lrf_nz * prm[4] - lrf_sk * lrf_nz * prm[5] + lrf_nz * prm[6], 0.0) / 3.14159265
                        # (in the clouds' shadow there too)
                        if prm[95] > 0.0 and prm[6] > 0.02:
                            lrf_cd = (prm[119] - lrf_z) / prm[6]
                            lrf_cu = (lrf_x + prm[4] * lrf_cd - prm[125]) / prm[127]
                            lrf_cv = (lrf_y + prm[5] * lrf_cd - prm[126]) / prm[127]
                            if lrf_cu >= 0.0 and lrf_cv >= 0.0 and lrf_cu < prm[95] - 1.0 and lrf_cv < prm[95] - 1.0:
                                lrf_sun = lrf_sun / (1.0 + 0.1125 * far[int(prm[110]) + int(lrf_cv), int(prm[111]) + int(lrf_cu), 0])
                        lrf_fd = gs.exp(-lrf_t / prm[16])
                        lrf_sky = 0.5 + 0.5 * lrf_nz
                        lrf_r = lrf_ar * (prm[7] * lrf_sun + prm[10] * lrf_sky) * lrf_fd + sky_r * prm[103] * (1.0 - lrf_fd)
                        lrf_g = lrf_ag * (prm[8] * lrf_sun + prm[11] * lrf_sky) * lrf_fd + sky_g * prm[104] * (1.0 - lrf_fd)
                        lrf_b = lrf_ab * (prm[9] * lrf_sun + prm[12] * lrf_sky) * lrf_fd + sky_b * prm[105] * (1.0 - lrf_fd)
                        break
                    lrf_t += gs.max((lrf_z - lrf_h) * 0.5, 0.02 * lrf_t + lrf_c * 0.5)
            mir_r = lrf_r
            mir_g = lrf_g
            mir_b = lrf_b
        col_r += gloss * mir_r
        col_g += gloss * mir_g
        col_b += gloss * mir_b
        # Aerial perspective, per colour: the molecules (scale height 8 km, `prm[120]` × their sea-level
        # extinction) and the haze (scale height `prm[106]` m, extinction 1 / `prm[16]` at sea level) plus the
        # mist low down (`prm[116]`, over some 180 m), each averaged along the ray between its two heights; the sun
        # lights the air as it lights the point seen and the eye (`prm[122]`): the air in a mountain's shadow is in it
        ap_h0 = gs.max(prm[66] - prm[47], 0.0)
        ap_h1 = gs.max((prm[66] + vdz * hit_t * vs) - prm[47], 0.0)
        ap_e0 = gs.exp(-ap_h0 / prm[106])
        ap_avg = ap_e0
        ap_m0 = gs.exp(-ap_h0 / 180.0)
        ap_mavg = ap_m0
        ap_r0 = gs.exp(-ap_h0 / 8000.0)
        ap_ravg = ap_r0
        if gs.abs(ap_h1 - ap_h0) > 1.0:
            ap_avg = prm[106] * (ap_e0 - gs.exp(-ap_h1 / prm[106])) / (ap_h1 - ap_h0)
            ap_mavg = 180.0 * (ap_m0 - gs.exp(-ap_h1 / 180.0)) / (ap_h1 - ap_h0)
            ap_ravg = 8000.0 * (ap_r0 - gs.exp(-ap_h1 / 8000.0)) / (ap_h1 - ap_h0)
        ap_tm = (hit_t * vs) * (ap_avg / prm[16] + prm[116] * ap_mavg / 1200.0)
        ap_tr = (hit_t * vs) * ap_ravg * prm[120]
        # Shafts of sunlight between the clouds: the share of the haze along the view lit past the clouds (their
        # shadow map, `prm[95]`), each sample weighted by the haze there and its light reaching the eye; dithered
        apc_cv = 1.0
        if prm[95] > 0.0 and prm[6] > 0.02:
            apc_len = gs.min(hit_t * vs, 20000.0)
            apc_sw = 0.0
            apc_sv = 0.0
            for apc_k in range(12):
                apc_s = apc_len * (float(apc_k) + cr_j) / 12.0
                apc_z = prm[66] + vdz * apc_s
                apc_w = gs.exp(-gs.max(apc_z - prm[47], 0.0) / prm[106] - apc_s / prm[16])
                apc_t = 1.0
                apc_d = (prm[119] - apc_z) / prm[6]
                apc_u = (prm[64] + vdx * apc_s + prm[4] * apc_d - prm[125]) / prm[127] - 0.5
                apc_v = (prm[65] + vdy * apc_s + prm[5] * apc_d - prm[126]) / prm[127] - 0.5
                if apc_u >= 0.0 and apc_v >= 0.0 and apc_u < prm[95] - 1.0 and apc_v < prm[95] - 1.0:
                    apc_iu = int(apc_u)
                    apc_iv = int(apc_v)
                    apc_fu = apc_u - float(apc_iu)
                    apc_fv = apc_v - float(apc_iv)
                    apc_r0 = int(prm[110]) + apc_iv
                    apc_c0 = int(prm[111]) + apc_iu
                    apc_tau = (far[apc_r0, apc_c0, 0] * (1.0 - apc_fu) + far[apc_r0, apc_c0 + 1, 0] * apc_fu) * (1.0 - apc_fv) + (far[apc_r0 + 1, apc_c0, 0] * (1.0 - apc_fu) + far[apc_r0 + 1, apc_c0 + 1, 0] * apc_fu) * apc_fv
                    apc_t = 1.0 / (1.0 + 0.1125 * apc_tau)
                apc_sw += apc_w
                apc_sv += apc_w * apc_t
            apc_cv = apc_sv / gs.max(apc_sw, 1e-12)
        ap_v = 0.15 + 0.85 * apc_cv * (0.5 * msh_vis + 0.5 * prm[122])
        ap_fr = gs.exp(-(ap_tm + ap_tr * 5.8e-6))
        ap_fg = gs.exp(-(ap_tm + ap_tr * 13.5e-6))
        ap_fb = gs.exp(-(ap_tm + ap_tr * 33.1e-6))
        ap_ir = (1.0 - ap_fr) * (ap_tr * 5.8e-6 * (prm[7] * hz_pr * ap_v + hz_ar * hz_kr) + ap_tm * (prm[7] * hz_pm * ap_v + hz_ar * hz_km)) / gs.max(ap_tr * 5.8e-6 + ap_tm, 1e-9)
        ap_ig = (1.0 - ap_fg) * (ap_tr * 13.5e-6 * (prm[8] * hz_pr * ap_v + hz_ag * hz_kr) + ap_tm * (prm[8] * hz_pm * ap_v + hz_ag * hz_km)) / gs.max(ap_tr * 13.5e-6 + ap_tm, 1e-9)
        ap_ib = (1.0 - ap_fb) * (ap_tr * 33.1e-6 * (prm[9] * hz_pr * ap_v + hz_ab * hz_kr) + ap_tm * (prm[9] * hz_pm * ap_v + hz_ab * hz_km)) / gs.max(ap_tr * 33.1e-6 + ap_tm, 1e-9)
        out_r = col_r * ap_fr + ap_ir
        out_g = col_g * ap_fg + ap_ig
        out_b = col_b * ap_fb + ap_ib
        if gi_on:
            # (contact shadow in the nooks, squared: the bounced light the rays bring falls off faster there than the
            # open sky seen from the face, which they already count)
            ao_gi = (1.0 - 0.06 * float(occ)) * (1.0 - 0.06 * float(occ))
            mod_r = alb_r * ao_gi * ap_fr
            mod_g = alb_g * ao_gi * ap_fg
            mod_b = alb_b * ao_gi * ap_fb
            sun_r = sun_r * ap_fr
            sun_g = sun_g * ap_fg
            sun_b = sun_b * ap_fb
    far_hit = 0
    far_d = 0.0
    # Camera over the voxel world (seen from above, the voxels are in front) or beside it (the far terrain may hide them)
    beside = prm[64] < 0.0 or prm[65] < 0.0 or prm[64] > lim[0] * vs or prm[65] > lim[1] * vs
    # (steep rays up too while under the highest summit: looking up at a great face from its foot)
    if (hit_cell < 0 or beside) and prm[46] > 0.0 and prm[114] > 0.5 and (vdz < 0.6 or prm[66] < prm[88]):
        # Far terrain: march the height field outside the footprint of the voxel world (steps from the height above)
        fcs = prm[46]
        lv_x0 = prm[44]
        lv_y0 = prm[45]
        lv_off = int(prm[92])
        lv_n = prm[94]
        tm = 0.0
        prev = tm
        # The relief drawn in columns of cubes as wide as the map's cells (2, 6, 64 m: bigger farther), their tops on
        # a grid of the land's altitudes; the face met (`ffx..ffz`) lights them, the map says what they are made of
        # (cubes bigger with the distance, by powers of two: about 4 pixels wide, `prm[113]` m per m away; their grid
        # in the land)
        ffx = 0.0
        ffy = 0.0
        ffz = 1.0
        far_code = 0
        far_row = 0
        far_col = 0
        far_leaf = 0
        far_crown = 0
        flx_off = (prm[100] - 2097152.0) * vs
        fly_off = (prm[101] - 2097152.0) * vs
        fcc = 1.0
        for fit in range(512):
            if tm > 60000.0 or (prm[118] > 0.5 and tm > tpl[py, px] + 2.0):
                break
            fqx = prm[64] + vdx * tm
            fqy = prm[65] + vdy * tm
            fqz = prm[66] + vdz * tm
            # (above the top of the voxels, the relief answers there too: summits higher than the world)
            if fqx >= 0.0 and fqy >= 0.0 and fqx <= lim[0] * vs and fqy <= lim[1] * vs and tm < far_t * vs and fqz <= lim[2] * vs:
                # Over the voxels: they answer there
                tm = far_t * vs + 0.01
                prev = tm
                continue
            # Two maps in one array: the fine one (rows from 0, `prm[89:92]` its corner and cell, `prm[93]` its side)
            # near, the coarse one (rows from `prm[92]`, `prm[44:47]`, `prm[94]` its side) to the horizon
            lv_x0 = prm[44]
            lv_y0 = prm[45]
            fcs = prm[46]
            lv_off = int(prm[92])
            lv_n = prm[94]
            if prm[91] > 0.0:
                fnu = (fqx - prm[89]) / prm[91] - 0.5
                fnv = (fqy - prm[90]) / prm[91] - 0.5
                # Toward the edge of the fine map (its last 64 cells), more and more of the coarse one, by the dither
                fne = gs.min(gs.min(fnu, fnv), gs.min(prm[93] - 1.0 - fnu, prm[93] - 1.0 - fnv))
                if fnu >= 0.0 and fnv >= 0.0 and fnu < prm[93] - 1.0 and fnv < prm[93] - 1.0 and dith < fne / 64.0:
                    lv_x0 = prm[89]
                    lv_y0 = prm[90]
                    fcs = prm[91]
                    lv_off = 0
                    lv_n = prm[93]
            ffu = (fqx - lv_x0) / fcs - 0.5
            ffv = (fqy - lv_y0) / fcs - 0.5
            # Beyond the coarse map (and over its last 64 cells, more and more, by the dither): the vast one
            fce = gs.min(gs.min(ffu, ffv), gs.min(lv_n - 1.0 - ffu, lv_n - 1.0 - ffv))
            if prm[109] > 0.0 and lv_off != 0 and dith >= fce / 64.0:
                lv_x0 = prm[107]
                lv_y0 = prm[108]
                fcs = prm[109]
                lv_off = int(prm[110])
                lv_n = prm[111]
                ffu = (fqx - lv_x0) / fcs - 0.5
                ffv = (fqy - lv_y0) / fcs - 0.5
            if ffu < 0.0 or ffv < 0.0 or ffu >= lv_n - 1.0 or ffv >= lv_n - 1.0:
                break
            # The size of the cubes here, and the column the point is over: the map at its centre, its top on the grid
            # of the cubes (all in the land: they stay put)
            fcc = fcs
            for fcl in range(6):
                # (between two sizes, each bigger cube of the land draws its own threshold: a mosaic that stays put)
                fcl_h = gs.u32(int(gs.floor((fqx + flx_off) / (fcc * 2.0)))) * gs.u32(73856093) ^ gs.u32(int(gs.floor((fqy + fly_off) / (fcc * 2.0)))) * gs.u32(19349663)
                fcl_h = (fcl_h ^ (fcl_h >> gs.u32(13))) * gs.u32(1274126177)
                if fcc * 2.0 <= tm * prm[113] * (0.7 + 0.6 * float((fcl_h >> gs.u32(8)) & gs.u32(255)) / 255.0):
                    fcc = fcc * 2.0
            fcx = (gs.floor((fqx + flx_off) / fcc) + 0.5) * fcc - flx_off
            fcy = (gs.floor((fqy + fly_off) / fcc) + 0.5) * fcc - fly_off
            fiu = int(gs.min(gs.max(gs.floor((fcx - lv_x0) / fcs), 0.0), lv_n - 1.0))
            fiv = int(gs.min(gs.max(gs.floor((fcy - lv_y0) / fcs), 0.0), lv_n - 1.0)) + lv_off
            hf = gs.floor((far[fiv, fiu, 0] + prm[87] + prm[112]) / fcc + (0.5 if fcc > 8.0 else 0.0)) * fcc - prm[112]
            # (trees, while the cubes are small: on each cell of the land of 4 m (or a cube), a crown of the map's
            # species there, of its size, over the ground, the floor of the wood under it: the simple trees of the
            # ring, as cubes; as much of the land under crowns as there, a crown of about 4 m on each of their sites
            # of 4.2 m that has a tree (the map's chance there, `[..., 1] // 65536`): bigger cubes, fewer crowns)
            if fcc <= 8.0:
                ftm_g = gs.floor((far[fiv, fiu, 2] + prm[87] + prm[112]) / fcc) * fcc - prm[112]
                ftm_ct = ftm_g
                ftm_cb = ftm_g
                ftm_lm = 0
                ftm_c = gs.max(fcc, 4.0)
                ftm_ix = gs.floor((fcx + flx_off) / ftm_c)
                ftm_iy = gs.floor((fcy + fly_off) / ftm_c)
                ftm_u = int(gs.min(gs.max(gs.floor((((ftm_ix + 0.5) * ftm_c - flx_off) - lv_x0) / fcs), 0.0), lv_n - 1.0))
                ftm_v = int(gs.min(gs.max(gs.floor((((ftm_iy + 0.5) * ftm_c - fly_off) - lv_y0) / fcs), 0.0), lv_n - 1.0)) + lv_off
                ftm_code = int(far[ftm_v, ftm_u, 1])
                ftm_sp = (ftm_code // 8192) % 8
                if ftm_sp > 0 and ftm_sp < 7:
                    ftm_h = gs.u32(int(ftm_ix)) * gs.u32(2654435761) ^ gs.u32(int(ftm_iy)) * gs.u32(2246822519)
                    ftm_h = (ftm_h ^ (ftm_h >> gs.u32(15))) * gs.u32(2246822519)
                    ftm_r = float((ftm_h >> gs.u32(8)) & gs.u32(1023)) / 1023.0
                    if ftm_r < float(ftm_code // 65536) / 255.0 * 0.907:
                        ftm_s = 0.65 + 0.5 * float((ftm_h >> gs.u32(18)) & gs.u32(255)) / 255.0
                        ftm_b = 2.74
                        ftm_t = 5.38
                        ftm_lm = 7
                        if ftm_sp == 2:
                            ftm_b = 4.4
                            ftm_t = 8.4
                            ftm_lm = 42
                        if ftm_sp == 3:
                            ftm_b = 4.99
                            ftm_t = 11.74
                            ftm_lm = 43
                        if ftm_sp == 4:
                            ftm_b = 8.32
                            ftm_t = 12.82
                            ftm_lm = 22
                        if ftm_sp == 5:
                            ftm_b = 1.08
                            ftm_t = 9.0
                            ftm_lm = 45
                        if ftm_sp == 6:
                            ftm_b = 5.22
                            ftm_t = 14.72
                            ftm_lm = 44
                        ftm_gc = far[ftm_v, ftm_u, 2] + prm[87] + prm[112]
                        ftm_ct = gs.max(gs.floor((ftm_gc + ftm_t * ftm_s) / fcc + 0.5) * fcc - prm[112], ftm_g + fcc)
                        ftm_cb = gs.min(gs.floor((ftm_gc + ftm_b * ftm_s) / fcc + 0.5) * fcc - prm[112], ftm_ct - fcc)
                hf = ftm_ct
            # (the sea left to the water layer when it draws it: `prm[82]`, the bottom is met)
            ground = hf if prm[82] > 0.5 else gs.max(hf, prm[47])
            if fqz <= ground:
                # Between the last two steps, cell by cell: the first column the ray enters below its top
                fd_t = prev
                fd_u = (prm[64] + vdx * fd_t + flx_off) / fcc
                fd_v = (prm[65] + vdy * fd_t + fly_off) / fcc
                fd_i = int(gs.floor(fd_u))
                fd_j = int(gs.floor(fd_v))
                fd_si = 1 if vdx > 0.0 else -1
                fd_sj = 1 if vdy > 0.0 else -1
                fd_dx = fcc / gs.max(gs.abs(vdx), 1e-6)
                fd_dy = fcc / gs.max(gs.abs(vdy), 1e-6)
                fd_tx = fd_t + ((float(fd_i + 1) - fd_u) if vdx > 0.0 else (fd_u - float(fd_i))) * fd_dx
                fd_ty = fd_t + ((float(fd_j + 1) - fd_v) if vdy > 0.0 else (fd_v - float(fd_j))) * fd_dy
                fd_side = 2
                fd_hit = tm
                fd_found = 0
                for fdk in range(96):
                    fd_mu = gs.floor(((float(fd_i) + 0.5) * fcc - flx_off - lv_x0) / fcs)
                    fd_mv = gs.floor(((float(fd_j) + 0.5) * fcc - fly_off - lv_y0) / fcs)
                    if fd_mu < 0.0 or fd_mv < 0.0 or fd_mu > lv_n - 1.0 or fd_mv > lv_n - 1.0 or fd_t > tm + fcc:
                        break
                    # The column of this cell: its ground (the sea's level where the sea is not left to the water layer),
                    # and a crown over it, or none (bottom = top = ground)
                    fd_g = gs.floor((far[int(fd_mv) + lv_off, int(fd_mu), 0] + prm[87] + prm[112]) / fcc + (0.5 if fcc > 8.0 else 0.0)) * fcc - prm[112]
                    fd_ct = fd_g
                    fd_cb = fd_g
                    fd_leaf = 0
                    if fcc <= 8.0:
                        ftd_g = gs.floor((far[int(fd_mv) + lv_off, int(fd_mu), 2] + prm[87] + prm[112]) / fcc) * fcc - prm[112]
                        ftd_ct = ftd_g
                        ftd_cb = ftd_g
                        ftd_lm = 0
                        ftd_c = gs.max(fcc, 4.0)
                        ftd_ix = gs.floor(((float(fd_i) + 0.5) * fcc - flx_off + flx_off) / ftd_c)
                        ftd_iy = gs.floor(((float(fd_j) + 0.5) * fcc - fly_off + fly_off) / ftd_c)
                        ftd_u = int(gs.min(gs.max(gs.floor((((ftd_ix + 0.5) * ftd_c - flx_off) - lv_x0) / fcs), 0.0), lv_n - 1.0))
                        ftd_v = int(gs.min(gs.max(gs.floor((((ftd_iy + 0.5) * ftd_c - fly_off) - lv_y0) / fcs), 0.0), lv_n - 1.0)) + lv_off
                        ftd_code = int(far[ftd_v, ftd_u, 1])
                        ftd_sp = (ftd_code // 8192) % 8
                        if ftd_sp > 0 and ftd_sp < 7:
                            ftd_h = gs.u32(int(ftd_ix)) * gs.u32(2654435761) ^ gs.u32(int(ftd_iy)) * gs.u32(2246822519)
                            ftd_h = (ftd_h ^ (ftd_h >> gs.u32(15))) * gs.u32(2246822519)
                            ftd_r = float((ftd_h >> gs.u32(8)) & gs.u32(1023)) / 1023.0
                            if ftd_r < float(ftd_code // 65536) / 255.0 * 0.907:
                                ftd_s = 0.65 + 0.5 * float((ftd_h >> gs.u32(18)) & gs.u32(255)) / 255.0
                                ftd_b = 2.74
                                ftd_t = 5.38
                                ftd_lm = 7
                                if ftd_sp == 2:
                                    ftd_b = 4.4
                                    ftd_t = 8.4
                                    ftd_lm = 42
                                if ftd_sp == 3:
                                    ftd_b = 4.99
                                    ftd_t = 11.74
                                    ftd_lm = 43
                                if ftd_sp == 4:
                                    ftd_b = 8.32
                                    ftd_t = 12.82
                                    ftd_lm = 22
                                if ftd_sp == 5:
                                    ftd_b = 1.08
                                    ftd_t = 9.0
                                    ftd_lm = 45
                                if ftd_sp == 6:
                                    ftd_b = 5.22
                                    ftd_t = 14.72
                                    ftd_lm = 44
                                ftd_gc = far[ftd_v, ftd_u, 2] + prm[87] + prm[112]
                                ftd_ct = gs.max(gs.floor((ftd_gc + ftd_t * ftd_s) / fcc + 0.5) * fcc - prm[112], ftd_g + fcc)
                                ftd_cb = gs.min(gs.floor((ftd_gc + ftd_b * ftd_s) / fcc + 0.5) * fcc - prm[112], ftd_ct - fcc)
                        fd_g = ftd_g
                        fd_ct = ftd_ct
                        fd_cb = ftd_cb
                        fd_leaf = ftd_lm
                    if prm[82] < 0.5:
                        fd_g = gs.max(fd_g, prm[47])
                        fd_ct = gs.max(fd_ct, fd_g)
                        fd_cb = gs.max(fd_cb, fd_g)
                    fd_te = gs.min(fd_tx, fd_ty)
                    fd_zi = prm[66] + vdz * fd_t
                    fd_zo = prm[66] + vdz * fd_te
                    if fd_zi <= fd_g or (fd_ct > fd_g and fd_zi >= fd_cb and fd_zi <= fd_ct):
                        # Through the side of the column (of its ground, or of the crown)
                        fd_hit = fd_t
                        fd_found = 1
                        far_crown = 1 if fd_zi > fd_g else 0
                        if fd_side == 0:
                            ffx = -float(fd_si)
                            ffz = 0.0
                        elif fd_side == 1:
                            ffy = -float(fd_sj)
                            ffz = 0.0
                    elif vdz < 0.0 and fd_ct > fd_g and fd_zi > fd_ct and fd_zo <= fd_ct:
                        # On the top of the crown
                        fd_hit = (fd_ct - prm[66]) / vdz
                        fd_found = 1
                        far_crown = 1
                    elif vdz < 0.0 and fd_zo <= fd_g:
                        # On the ground (under the crowns, or where there are none)
                        fd_hit = (fd_g - prm[66]) / vdz
                        fd_found = 1
                        far_crown = 0
                    elif vdz > 0.0 and fd_ct > fd_g and fd_zi < fd_cb and fd_zo >= fd_cb:
                        # Under the crown, looking up
                        fd_hit = (fd_cb - prm[66]) / vdz
                        fd_found = 1
                        far_crown = 1
                        ffz = -1.0
                    if fd_found != 0:
                        # (what the cube is made of: the ground of its cell of the map, or the leaves of its tree)
                        far_code = int(far[int(fd_mv) + lv_off, int(fd_mu), 1])
                        far_row = int(fd_mv) + lv_off
                        far_col = int(fd_mu)
                        far_leaf = fd_leaf
                        break
                    if fd_tx < fd_ty:
                        fd_t = fd_tx
                        fd_tx += fd_dx
                        fd_i += fd_si
                        fd_side = 0
                    else:
                        fd_t = fd_ty
                        fd_ty += fd_dy
                        fd_j += fd_sj
                        fd_side = 1
                if fd_found != 0:
                    tm = fd_hit
                    far_hit = 1
                    break
                # (none met: under the crowns, the march goes on from where the walk stopped)
                tm = gs.max(tm, fd_t)
            if vdz > 0.0 and fqz > prm[88]:
                break  # above the highest summit of the relief, going up
            prev = tm
            # Not below 1.5 % of the distance plus half a cell: rays near the horizon reach far (the halvings refine)
            # (finer within 4 km: thin ridges and spires are not stepped over)
            tm += gs.max((fqz - ground) * 0.5, (0.004 if tm < 4000.0 else 0.015) * tm + 0.5 * fcs)
        if far_hit != 0 and hit_cell >= 0 and tm > hit_t * vs:
            far_hit = 0
        if far_hit != 0:
            far_d = tm
            hit_cell = -1
            fqx = prm[64] + vdx * tm
            fqy = prm[65] + vdy * tm
            ffu = gs.min(gs.max((fqx - lv_x0) / fcs - 0.5, 0.0), lv_n - 2.001)
            ffv = gs.min(gs.max((fqy - lv_y0) / fcs - 0.5, 0.0), lv_n - 2.001)
            fiu = int(ffu)
            fiv = int(ffv) + lv_off
            fgu = ffu - float(fiu)
            fgv = ffv - float(int(ffv))
            h00 = far[fiv, fiu, 0]
            h10 = far[fiv, fiu + 1, 0]
            h01 = far[fiv + 1, fiu, 0]
            h11 = far[fiv + 1, fiu + 1, 0]
            hf = (h00 * (1.0 - fgu) + h10 * fgu) * (1.0 - fgv) + (h01 * (1.0 - fgu) + h11 * fgu) * fgv + prm[87]
            # What the cube is made of, as the voxels near (`far_code`: the cell of the map it stands on): the material
            # the generator puts on top of the ground there (`VoxelWorld._far_ground`: the rules of `vox_fill_map`
            # themselves), or the leaves of its tree; albedos from the palette, shades and seasons as the voxels' own
            bio = far_code % 32
            canopy = 0
            if bio >= 16:
                canopy = 1
                bio = bio - 16
            flm = 0
            if fcc <= 8.0:
                canopy = far_crown
                if far_crown != 0:
                    flm = far_leaf
            elif canopy != 0:
                # (cubes bigger than the trees: the leaves of the wood's species over the column, the floor between)
                fsp_ = (far_code // 8192) % 8
                flm = 7 if fsp_ == 1 else (42 if fsp_ == 2 else (43 if fsp_ == 3 else (22 if fsp_ == 4 else (45 if fsp_ == 5 else (44 if fsp_ == 6 else 0)))))
            # The point in the land (not the frame: the shades stay put as the worlds move)
            fn3_lx = fqx + (prm[100] - 2097152.0) * vs
            fn3_ly = fqy + (prm[101] - 2097152.0) * vs
            # (each cube a shade of its own, as each voxel near: from its cell in the land)
            fcb_i = int(gs.floor((fn3_lx - ffx * 0.05) / fcc))
            fcb_j = int(gs.floor((fn3_ly - ffy * 0.05) / fcc))
            fcb_k = int(gs.floor((prm[66] + vdz * tm + prm[112] - ffz * 0.05) / fcc))
            fcb_h = gs.u32(fcb_i) * gs.u32(73856093) ^ gs.u32(fcb_j) * gs.u32(19349663) ^ gs.u32(fcb_k) * gs.u32(83492791)
            fcb_h = (fcb_h ^ (fcb_h >> gs.u32(13))) * gs.u32(1274126177)
            fjit = 0.92 + 0.16 * float((fcb_h >> gs.u32(8)) & gs.u32(255)) / 255.0
            # (the ground: the mean albedo of the voxels' tops over the cell, `[..., 3]`: √ in 8 bits per channel)
            fpk = int(far[far_row, far_col, 3])
            fr = float(fpk % 256) / 255.0
            fg = float((fpk // 256) % 256) / 255.0
            fb = float(fpk // 65536) / 255.0
            fr = fr * fr * fjit
            fg = fg * fg * fjit
            fb = fb * fb * fjit
            fls = 1.0 if fcc <= 8.0 else 0.55
            if flm != 0:
                flr = palette[flm, 0] * fjit
                flg = palette[flm, 1] * fjit
                flb = palette[flm, 2] * fjit
                if (flm == 7 or (flm >= 42 and flm <= 44)) and prm[40] > 0.0:
                    # Autumn: each tree its own colour, from the same cells of the land as the voxels' trees
                    fat = gs.u32(int(gs.floor(fn3_lx / 3.2))) * gs.u32(2654435761) ^ gs.u32(int(gs.floor(fn3_ly / 3.2))) * gs.u32(2246822519)
                    fat = (fat ^ (fat >> gs.u32(15))) * gs.u32(2246822519)
                    fahue = float((fat >> gs.u32(8)) & gs.u32(255)) / 255.0
                    fatr = 0.30 if fahue < 0.33 else (0.36 if fahue < 0.7 else 0.24)
                    fatg = 0.10 if fahue < 0.33 else (0.24 if fahue < 0.7 else 0.05)
                    faturn = prm[40] * (0.55 + 0.45 * float((fat >> gs.u32(16)) & gs.u32(255)) / 255.0)
                    flr = flr * (1.0 - faturn) + fatr * fjit * faturn
                    flg = flg * (1.0 - faturn) + fatg * fjit * faturn
                    flb = flb * (1.0 - faturn) + 0.02 * fjit * faturn
                # (a crown of its own: its leaves; a wood in big cubes: its leaves over the floor seen between them)
                fr = flr * fls + fr * (1.0 - fls)
                fg = flg * fls + fg * (1.0 - fls)
                fb = flb * fls + fb * (1.0 - fls)
            # Shadow of the mountains: from this point toward the sun over the relief's maps (the coarse one, then the vast
            # one), soft at its edge (the nearest pass of the ray over the ground, against its distance)
            # (the relief only: what rises less than 16 m above the way, the canopy of the woods blurred over the map, is
            # left to the voxels, which cast their own shadows)
            fsh_vis = 1.0
            if prm[6] > 0.0 and prm[46] > 0.0 and prm[115] > 0.5:
                fsh_t = fcc * 1.5 + fcs
                for fsh_k in range(48):
                    fsh_x = (prm[64] + vdx * tm) + prm[4] * fsh_t
                    fsh_y = (prm[65] + vdy * tm) + prm[5] * fsh_t
                    fsh_z = (prm[66] + vdz * tm + fcc * 0.5) + prm[6] * fsh_t
                    if fsh_z > prm[88] or fsh_t > 30000.0:
                        break
                    fsh_x0 = prm[44]
                    fsh_y0 = prm[45]
                    fsh_c = prm[46]
                    fsh_off = int(prm[92])
                    fsh_n = prm[94]
                    fsh_u = (fsh_x - fsh_x0) / fsh_c - 0.5
                    fsh_v = (fsh_y - fsh_y0) / fsh_c - 0.5
                    if fsh_u < 0.0 or fsh_v < 0.0 or fsh_u >= fsh_n - 1.0 or fsh_v >= fsh_n - 1.0:
                        fsh_x0 = prm[107]
                        fsh_y0 = prm[108]
                        fsh_c = prm[109]
                        fsh_off = int(prm[110])
                        fsh_n = prm[111]
                        fsh_u = (fsh_x - fsh_x0) / fsh_c - 0.5
                        fsh_v = (fsh_y - fsh_y0) / fsh_c - 0.5
                        if fsh_c <= 0.0 or fsh_u < 0.0 or fsh_v < 0.0 or fsh_u >= fsh_n - 1.0 or fsh_v >= fsh_n - 1.0:
                            break
                    fsh_iu = int(fsh_u)
                    fsh_iv = int(fsh_v)
                    fsh_fu = fsh_u - float(fsh_iu)
                    fsh_fv = fsh_v - float(fsh_iv)
                    fsh_row = fsh_iv + fsh_off
                    fsh_h = (far[fsh_row, fsh_iu, 0] * (1.0 - fsh_fu) + far[fsh_row, fsh_iu + 1, 0] * fsh_fu) * (1.0 - fsh_fv) + (far[fsh_row + 1, fsh_iu, 0] * (1.0 - fsh_fu) + far[fsh_row + 1, fsh_iu + 1, 0] * fsh_fu) * fsh_fv + prm[87]
                    fsh_gap = fsh_z - fsh_h + 16.0 + 0.004 * fsh_t
                    fsh_vis = gs.min(fsh_vis, gs.min(gs.max(fsh_gap / (0.02 * fsh_t + 2.0), 0.0), 1.0))
                    if fsh_vis <= 0.0:
                        break
                    fsh_t += gs.max(fsh_gap * 0.5, 0.02 * fsh_t + fsh_c * 0.5)
            # Lit as the voxels near are, at the scale of the cubes: the sun on the face met, unless a column of cubes
            # (the ground's steps, a crown) stands in the way toward it; the sky, less of it where the cubes around
            # crowd the face (the voxels' own rule: 9 % per one of the 8 around, in front of the face); light through
            # the leaves (`vox_render`'s)
            # (a short walk toward the sun through the columns, as the march's: the shadows the voxels cast on one
            # another, of the steps of a slope, of the trees on the floor of the woods, there as cubes; the relief
            # beyond them is the mountains' shadow above)
            # Shadow of the clouds: their optical depth toward the sun on a plane (`procedural.CloudShadow`, in `far`), read
            # where this point's sun ray crosses it; the light let through, scattered forward: 1 / (1 + 0.1125 tau)
            fcsh_cs = 1.0
            if prm[95] > 0.0 and prm[6] > 0.02:
                fcsh_d = (prm[119] - (prm[66] + vdz * tm)) / prm[6]
                fcsh_u = ((prm[64] + vdx * tm) + prm[4] * fcsh_d - prm[125]) / prm[127] - 0.5
                fcsh_v = ((prm[65] + vdy * tm) + prm[5] * fcsh_d - prm[126]) / prm[127] - 0.5
                fcsh_nx = prm[95]
                fcsh_ny = prm[95]
                if fcsh_u >= 0.0 and fcsh_v >= 0.0 and fcsh_u < fcsh_nx - 1.0 and fcsh_v < fcsh_ny - 1.0:
                    fcsh_iu = int(fcsh_u)
                    fcsh_iv = int(fcsh_v)
                    fcsh_fu = fcsh_u - float(fcsh_iu)
                    fcsh_fv = fcsh_v - float(fcsh_iv)
                    fcsh_r0 = int(prm[110]) + fcsh_iv
                    fcsh_c0 = int(prm[111]) + fcsh_iu
                    fcsh_t00 = far[fcsh_r0, fcsh_c0, 0]
                    fcsh_t01 = far[fcsh_r0, fcsh_c0 + 1, 0]
                    fcsh_t10 = far[fcsh_r0 + 1, fcsh_c0, 0]
                    fcsh_t11 = far[fcsh_r0 + 1, fcsh_c0 + 1, 0]
                    fcsh_tau = (fcsh_t00 * (1.0 - fcsh_fu) + fcsh_t01 * fcsh_fu) * (1.0 - fcsh_fv) + (fcsh_t10 * (1.0 - fcsh_fu) + fcsh_t11 * fcsh_fu) * fcsh_fv
                    fcsh_cs = 1.0 / (1.0 + 0.1125 * fcsh_tau)
            fcos = gs.max(ffx * prm[4] + ffy * prm[5] + ffz * prm[6], 0.0) * fsh_vis * fcsh_cs
            # (the columns at the map's own heights, as wide as the cubes: the steps of the cubes are where the
            # heights cross the grid of the cubes, not the land's (a flat beach casts no shadows); from the point
            # met, as high above or below its column's top there)
            fsd_i = int(gs.floor((fqx - ffx * 0.5 * fcc + flx_off) / fcc))
            fsd_j = int(gs.floor((fqy - ffy * 0.5 * fcc + fly_off) / fcc))
            fso_x = (float(fsd_i) + 0.5) * fcc - flx_off
            fso_y = (float(fsd_j) + 0.5) * fcc - fly_off
            fso_mu = int(gs.min(gs.max(gs.floor((fso_x - lv_x0) / fcs), 0.0), lv_n - 1.0))
            fso_mv = int(gs.min(gs.max(gs.floor((fso_y - lv_y0) / fcs), 0.0), lv_n - 1.0)) + lv_off
            fso_g = gs.floor((far[fso_mv, fso_mu, 0] + prm[87] + prm[112]) / fcc + 0.5) * fcc - prm[112]
            fso_ct = fso_g
            fso_cb = fso_g
            if fcc <= 8.0:
                fso_g = gs.floor((far[fso_mv, fso_mu, 2] + prm[87] + prm[112]) / fcc) * fcc - prm[112]
                fso_ct = fso_g
                fso_cb = fso_g
                fso_c = gs.max(fcc, 4.0)
                fso_ix = gs.floor((fso_x + flx_off) / fso_c)
                fso_iy = gs.floor((fso_y + fly_off) / fso_c)
                fso_u = int(gs.min(gs.max(gs.floor((((fso_ix + 0.5) * fso_c - flx_off) - lv_x0) / fcs), 0.0), lv_n - 1.0))
                fso_v = int(gs.min(gs.max(gs.floor((((fso_iy + 0.5) * fso_c - fly_off) - lv_y0) / fcs), 0.0), lv_n - 1.0)) + lv_off
                fso_code = int(far[fso_v, fso_u, 1])
                fso_sp = (fso_code // 8192) % 8
                if fso_sp > 0 and fso_sp < 7:
                    fso_h = gs.u32(int(fso_ix)) * gs.u32(2654435761) ^ gs.u32(int(fso_iy)) * gs.u32(2246822519)
                    fso_h = (fso_h ^ (fso_h >> gs.u32(15))) * gs.u32(2246822519)
                    fso_r = float((fso_h >> gs.u32(8)) & gs.u32(1023)) / 1023.0
                    if fso_r < float(fso_code // 65536) / 255.0 * 0.907:
                        fso_s = 0.65 + 0.5 * float((fso_h >> gs.u32(18)) & gs.u32(255)) / 255.0
                        fso_b = 2.74
                        fso_t = 5.38
                        if fso_sp == 2:
                            fso_b = 4.4
                            fso_t = 8.4
                        if fso_sp == 3:
                            fso_b = 4.99
                            fso_t = 11.74
                        if fso_sp == 4:
                            fso_b = 8.32
                            fso_t = 12.82
                        if fso_sp == 5:
                            fso_b = 1.08
                            fso_t = 9.0
                        if fso_sp == 6:
                            fso_b = 5.22
                            fso_t = 14.72
                        fso_gc = far[fso_v, fso_u, 2] + prm[87] + prm[112]
                        fso_ct = gs.max(gs.floor((fso_gc + fso_t * fso_s) / fcc + 0.5) * fcc - prm[112], fso_g + fcc)
                        fso_cb = gs.min(gs.floor((fso_gc + fso_b * fso_s) / fcc + 0.5) * fcc - prm[112], fso_ct - fcc)
            if prm[82] < 0.5:
                fso_g = gs.max(fso_g, prm[47])
                fso_ct = gs.max(fso_ct, fso_g)
                fso_cb = gs.max(fso_cb, fso_g)
            fst_x = (float(fsd_i) + 0.5) * fcc - flx_off
            fst_y = (float(fsd_j) + 0.5) * fcc - fly_off
            fst_mu = int(gs.min(gs.max(gs.floor((fst_x - lv_x0) / fcs), 0.0), lv_n - 1.0))
            fst_mv = int(gs.min(gs.max(gs.floor((fst_y - lv_y0) / fcs), 0.0), lv_n - 1.0)) + lv_off
            fst_g = far[fst_mv, fst_mu, 0] + prm[87]
            fst_ct = fst_g
            fst_cb = fst_g
            if fcc <= 8.0:
                fst_g = far[fst_mv, fst_mu, 2] + prm[87]
                fst_ct = fst_g
                fst_cb = fst_g
                fst_c = gs.max(fcc, 4.0)
                fst_ix = gs.floor((fst_x + flx_off) / fst_c)
                fst_iy = gs.floor((fst_y + fly_off) / fst_c)
                fst_u = int(gs.min(gs.max(gs.floor((((fst_ix + 0.5) * fst_c - flx_off) - lv_x0) / fcs), 0.0), lv_n - 1.0))
                fst_v = int(gs.min(gs.max(gs.floor((((fst_iy + 0.5) * fst_c - fly_off) - lv_y0) / fcs), 0.0), lv_n - 1.0)) + lv_off
                fst_code = int(far[fst_v, fst_u, 1])
                fst_sp = (fst_code // 8192) % 8
                if fst_sp > 0 and fst_sp < 7:
                    fst_h = gs.u32(int(fst_ix)) * gs.u32(2654435761) ^ gs.u32(int(fst_iy)) * gs.u32(2246822519)
                    fst_h = (fst_h ^ (fst_h >> gs.u32(15))) * gs.u32(2246822519)
                    fst_r = float((fst_h >> gs.u32(8)) & gs.u32(1023)) / 1023.0
                    if fst_r < float(fst_code // 65536) / 255.0 * 0.907:
                        fst_s = 0.65 + 0.5 * float((fst_h >> gs.u32(18)) & gs.u32(255)) / 255.0
                        fst_b = 2.74
                        fst_t = 5.38
                        if fst_sp == 2:
                            fst_b = 4.4
                            fst_t = 8.4
                        if fst_sp == 3:
                            fst_b = 4.99
                            fst_t = 11.74
                        if fst_sp == 4:
                            fst_b = 8.32
                            fst_t = 12.82
                        if fst_sp == 5:
                            fst_b = 1.08
                            fst_t = 9.0
                        if fst_sp == 6:
                            fst_b = 5.22
                            fst_t = 14.72
                        fst_gc = far[fst_v, fst_u, 2] + prm[87] + prm[112]
                        fst_ct = fst_gc + fst_t * fst_s - prm[112]
                        fst_cb = fst_gc + fst_b * fst_s - prm[112]
            if prm[82] < 0.5:
                fst_g = gs.max(fst_g, prm[47])
                fst_ct = gs.max(fst_ct, fst_g)
                fst_cb = gs.max(fst_cb, fst_g)
            fsd_vis = 1.0
            if fcos > 0.0:
                # (a top: at its column's own top, wherever the march met it; a side: as far below its top)
                fsd_pz = (fst_ct if far_crown != 0 else fst_g) - prm[66] - vdz * tm
                if gs.abs(ffz) < 0.5:
                    fsd_pz = (fst_ct - fso_ct) if far_crown != 0 else (fst_g - fso_g)
                fsd_pz = fsd_pz + prm[66] + vdz * tm
                if gs.abs(ffz) < 0.5:
                    # (a side: the column in front of it, lower, does not shade it)
                    fsd_fi = fsd_i + int(ffx)
                    fsd_fj = fsd_j + int(ffy)
                    fsf_x = (float(fsd_fi) + 0.5) * fcc - flx_off
                    fsf_y = (float(fsd_fj) + 0.5) * fcc - fly_off
                    fsf_mu = int(gs.min(gs.max(gs.floor((fsf_x - lv_x0) / fcs), 0.0), lv_n - 1.0))
                    fsf_mv = int(gs.min(gs.max(gs.floor((fsf_y - lv_y0) / fcs), 0.0), lv_n - 1.0)) + lv_off
                    fsf_g = far[fsf_mv, fsf_mu, 0] + prm[87]
                    fsf_ct = fsf_g
                    fsf_cb = fsf_g
                    if fcc <= 8.0:
                        fsf_g = far[fsf_mv, fsf_mu, 2] + prm[87]
                        fsf_ct = fsf_g
                        fsf_cb = fsf_g
                        fsf_c = gs.max(fcc, 4.0)
                        fsf_ix = gs.floor((fsf_x + flx_off) / fsf_c)
                        fsf_iy = gs.floor((fsf_y + fly_off) / fsf_c)
                        fsf_u = int(gs.min(gs.max(gs.floor((((fsf_ix + 0.5) * fsf_c - flx_off) - lv_x0) / fcs), 0.0), lv_n - 1.0))
                        fsf_v = int(gs.min(gs.max(gs.floor((((fsf_iy + 0.5) * fsf_c - fly_off) - lv_y0) / fcs), 0.0), lv_n - 1.0)) + lv_off
                        fsf_code = int(far[fsf_v, fsf_u, 1])
                        fsf_sp = (fsf_code // 8192) % 8
                        if fsf_sp > 0 and fsf_sp < 7:
                            fsf_h = gs.u32(int(fsf_ix)) * gs.u32(2654435761) ^ gs.u32(int(fsf_iy)) * gs.u32(2246822519)
                            fsf_h = (fsf_h ^ (fsf_h >> gs.u32(15))) * gs.u32(2246822519)
                            fsf_r = float((fsf_h >> gs.u32(8)) & gs.u32(1023)) / 1023.0
                            if fsf_r < float(fsf_code // 65536) / 255.0 * 0.907:
                                fsf_s = 0.65 + 0.5 * float((fsf_h >> gs.u32(18)) & gs.u32(255)) / 255.0
                                fsf_b = 2.74
                                fsf_t = 5.38
                                if fsf_sp == 2:
                                    fsf_b = 4.4
                                    fsf_t = 8.4
                                if fsf_sp == 3:
                                    fsf_b = 4.99
                                    fsf_t = 11.74
                                if fsf_sp == 4:
                                    fsf_b = 8.32
                                    fsf_t = 12.82
                                if fsf_sp == 5:
                                    fsf_b = 1.08
                                    fsf_t = 9.0
                                if fsf_sp == 6:
                                    fsf_b = 5.22
                                    fsf_t = 14.72
                                fsf_gc = far[fsf_v, fsf_u, 2] + prm[87] + prm[112]
                                fsf_ct = fsf_gc + fsf_t * fsf_s - prm[112]
                                fsf_cb = fsf_gc + fsf_b * fsf_s - prm[112]
                    if prm[82] < 0.5:
                        fsf_g = gs.max(fsf_g, prm[47])
                        fsf_ct = gs.max(fsf_ct, fsf_g)
                        fsf_cb = gs.max(fsf_cb, fsf_g)
                    fsd_pz = gs.max(fsd_pz, fsf_g + 0.02 * fcc)
                fsd_px = fqx + ffx * 0.02 * fcc
                fsd_py = fqy + ffy * 0.02 * fcc
                fsd_pz = fsd_pz + ffz * 0.02 * fcc
                fsd_u = (fsd_px + flx_off) / fcc
                fsd_v = (fsd_py + fly_off) / fcc
                fsd_i = int(gs.floor(fsd_u))
                fsd_j = int(gs.floor(fsd_v))
                fsd_si = 1 if prm[4] > 0.0 else -1
                fsd_sj = 1 if prm[5] > 0.0 else -1
                fsd_dx = fcc / gs.max(gs.abs(prm[4]), 1e-6)
                fsd_dy = fcc / gs.max(gs.abs(prm[5]), 1e-6)
                fsd_tx = ((float(fsd_i + 1) - fsd_u) if prm[4] > 0.0 else (fsd_u - float(fsd_i))) * fsd_dx
                fsd_ty = ((float(fsd_j + 1) - fsd_v) if prm[5] > 0.0 else (fsd_v - float(fsd_j))) * fsd_dy
                fsd_t = 0.0
                for fsd_k in range(24):
                    fsd_te = gs.min(fsd_tx, fsd_ty)
                    fsd_zi = fsd_pz + prm[6] * fsd_t
                    fsd_zo = fsd_pz + prm[6] * fsd_te
                    if fsd_zi > fsd_pz + 24.0 + fcc:
                        break
                    fsc_x = (float(fsd_i) + 0.5) * fcc - flx_off
                    fsc_y = (float(fsd_j) + 0.5) * fcc - fly_off
                    fsc_mu = int(gs.min(gs.max(gs.floor((fsc_x - lv_x0) / fcs), 0.0), lv_n - 1.0))
                    fsc_mv = int(gs.min(gs.max(gs.floor((fsc_y - lv_y0) / fcs), 0.0), lv_n - 1.0)) + lv_off
                    fsc_g = far[fsc_mv, fsc_mu, 0] + prm[87]
                    fsc_ct = fsc_g
                    fsc_cb = fsc_g
                    if fcc <= 8.0:
                        fsc_g = far[fsc_mv, fsc_mu, 2] + prm[87]
                        fsc_ct = fsc_g
                        fsc_cb = fsc_g
                        fsc_c = gs.max(fcc, 4.0)
                        fsc_ix = gs.floor((fsc_x + flx_off) / fsc_c)
                        fsc_iy = gs.floor((fsc_y + fly_off) / fsc_c)
                        fsc_u = int(gs.min(gs.max(gs.floor((((fsc_ix + 0.5) * fsc_c - flx_off) - lv_x0) / fcs), 0.0), lv_n - 1.0))
                        fsc_v = int(gs.min(gs.max(gs.floor((((fsc_iy + 0.5) * fsc_c - fly_off) - lv_y0) / fcs), 0.0), lv_n - 1.0)) + lv_off
                        fsc_code = int(far[fsc_v, fsc_u, 1])
                        fsc_sp = (fsc_code // 8192) % 8
                        if fsc_sp > 0 and fsc_sp < 7:
                            fsc_h = gs.u32(int(fsc_ix)) * gs.u32(2654435761) ^ gs.u32(int(fsc_iy)) * gs.u32(2246822519)
                            fsc_h = (fsc_h ^ (fsc_h >> gs.u32(15))) * gs.u32(2246822519)
                            fsc_r = float((fsc_h >> gs.u32(8)) & gs.u32(1023)) / 1023.0
                            if fsc_r < float(fsc_code // 65536) / 255.0 * 0.907:
                                fsc_s = 0.65 + 0.5 * float((fsc_h >> gs.u32(18)) & gs.u32(255)) / 255.0
                                fsc_b = 2.74
                                fsc_t = 5.38
                                if fsc_sp == 2:
                                    fsc_b = 4.4
                                    fsc_t = 8.4
                                if fsc_sp == 3:
                                    fsc_b = 4.99
                                    fsc_t = 11.74
                                if fsc_sp == 4:
                                    fsc_b = 8.32
                                    fsc_t = 12.82
                                if fsc_sp == 5:
                                    fsc_b = 1.08
                                    fsc_t = 9.0
                                if fsc_sp == 6:
                                    fsc_b = 5.22
                                    fsc_t = 14.72
                                fsc_gc = far[fsc_v, fsc_u, 2] + prm[87] + prm[112]
                                fsc_ct = fsc_gc + fsc_t * fsc_s - prm[112]
                                fsc_cb = fsc_gc + fsc_b * fsc_s - prm[112]
                    if prm[82] < 0.5:
                        fsc_g = gs.max(fsc_g, prm[47])
                        fsc_ct = gs.max(fsc_ct, fsc_g)
                        fsc_cb = gs.max(fsc_cb, fsc_g)
                    if fsd_zi < fsc_g:
                        fsd_vis = 0.0
                        break
                    if fsc_ct > fsc_g and fsd_zo > fsc_cb and fsd_zi < fsc_ct:
                        # (a crown lets some of the sun through: round in its cell and of tufts, about 45 % of what
                        # crosses a cell of 4 m of it)
                        fsd_vis = fsd_vis * gs.pow(0.45, fcc / 4.0)
                        if fsd_vis < 0.05:
                            fsd_vis = 0.0
                            break
                    if fsd_tx < fsd_ty:
                        fsd_t = fsd_tx
                        fsd_tx += fsd_dx
                        fsd_i += fsd_si
                    else:
                        fsd_t = fsd_ty
                        fsd_ty += fsd_dy
                        fsd_j += fsd_sj
            fcos = fcos * fsd_vis
            fup = 0.5 + 0.5 * ffz
            # (the cube met, and the 8 around the one in front of its face, in the plane of the face)
            fao_i = int(gs.floor((fqx - ffx * 0.5 * fcc + flx_off) / fcc))
            fao_j = int(gs.floor((fqy - ffy * 0.5 * fcc + fly_off) / fcc))
            fao_k = int(gs.floor((prm[66] + vdz * tm - ffz * 0.5 * fcc + prm[112]) / fcc))
            if ffz > 0.5:
                fao_k = int(gs.floor(((fso_ct if far_crown != 0 else fso_g) + prm[112]) / fcc + 0.5)) - 1
            fao_ax = 2 if gs.abs(ffz) > 0.5 else (0 if gs.abs(ffx) > 0.5 else 1)
            fao_occ = 0
            for fao_s in range(8):
                fao_a = fao_s - 1
                fao_b = -1
                if fao_s == 3:
                    fao_a = -1
                    fao_b = 0
                elif fao_s == 4:
                    fao_a = 1
                    fao_b = 0
                elif fao_s >= 5:
                    fao_a = fao_s - 6
                    fao_b = 1
                fao_qi = fao_i + int(ffx)
                fao_qj = fao_j + int(ffy)
                fao_qk = fao_k + int(ffz)
                if fao_ax == 0:
                    fao_qj += fao_a
                    fao_qk += fao_b
                elif fao_ax == 1:
                    fao_qi += fao_a
                    fao_qk += fao_b
                else:
                    fao_qi += fao_a
                    fao_qj += fao_b
                fac_x = (float(fao_qi) + 0.5) * fcc - flx_off
                fac_y = (float(fao_qj) + 0.5) * fcc - fly_off
                fac_mu = int(gs.min(gs.max(gs.floor((fac_x - lv_x0) / fcs), 0.0), lv_n - 1.0))
                fac_mv = int(gs.min(gs.max(gs.floor((fac_y - lv_y0) / fcs), 0.0), lv_n - 1.0)) + lv_off
                fac_g = gs.floor((far[fac_mv, fac_mu, 0] + prm[87] + prm[112]) / fcc + 0.5) * fcc - prm[112]
                fac_ct = fac_g
                fac_cb = fac_g
                if fcc <= 8.0:
                    fac_g = gs.floor((far[fac_mv, fac_mu, 2] + prm[87] + prm[112]) / fcc) * fcc - prm[112]
                    fac_ct = fac_g
                    fac_cb = fac_g
                    fac_c = gs.max(fcc, 4.0)
                    fac_ix = gs.floor((fac_x + flx_off) / fac_c)
                    fac_iy = gs.floor((fac_y + fly_off) / fac_c)
                    fac_u = int(gs.min(gs.max(gs.floor((((fac_ix + 0.5) * fac_c - flx_off) - lv_x0) / fcs), 0.0), lv_n - 1.0))
                    fac_v = int(gs.min(gs.max(gs.floor((((fac_iy + 0.5) * fac_c - fly_off) - lv_y0) / fcs), 0.0), lv_n - 1.0)) + lv_off
                    fac_code = int(far[fac_v, fac_u, 1])
                    fac_sp = (fac_code // 8192) % 8
                    if fac_sp > 0 and fac_sp < 7:
                        fac_h = gs.u32(int(fac_ix)) * gs.u32(2654435761) ^ gs.u32(int(fac_iy)) * gs.u32(2246822519)
                        fac_h = (fac_h ^ (fac_h >> gs.u32(15))) * gs.u32(2246822519)
                        fac_r = float((fac_h >> gs.u32(8)) & gs.u32(1023)) / 1023.0
                        if fac_r < float(fac_code // 65536) / 255.0 * 0.907:
                            fac_s = 0.65 + 0.5 * float((fac_h >> gs.u32(18)) & gs.u32(255)) / 255.0
                            fac_b = 2.74
                            fac_t = 5.38
                            if fac_sp == 2:
                                fac_b = 4.4
                                fac_t = 8.4
                            if fac_sp == 3:
                                fac_b = 4.99
                                fac_t = 11.74
                            if fac_sp == 4:
                                fac_b = 8.32
                                fac_t = 12.82
                            if fac_sp == 5:
                                fac_b = 1.08
                                fac_t = 9.0
                            if fac_sp == 6:
                                fac_b = 5.22
                                fac_t = 14.72
                            fac_gc = far[fac_v, fac_u, 2] + prm[87] + prm[112]
                            fac_ct = gs.max(gs.floor((fac_gc + fac_t * fac_s) / fcc + 0.5) * fcc - prm[112], fac_g + fcc)
                            fac_cb = gs.min(gs.floor((fac_gc + fac_b * fac_s) / fcc + 0.5) * fcc - prm[112], fac_ct - fcc)
                if prm[82] < 0.5:
                    fac_g = gs.max(fac_g, prm[47])
                    fac_ct = gs.max(fac_ct, fac_g)
                    fac_cb = gs.max(fac_cb, fac_g)
                fao_zc = (float(fao_qk) + 0.5) * fcc - prm[112]
                if fao_zc < fac_g or (fac_ct > fac_g and fao_zc > fac_cb and fao_zc < fac_ct):
                    fao_occ += 1
            fao = 1.0 - 0.09 * float(fao_occ)
            famb_r = (prm[10] * fup + prm[13] * (1.0 - fup)) * fao
            famb_g = (prm[11] * fup + prm[14] * (1.0 - fup)) * fao
            famb_b = (prm[12] * fup + prm[15] * (1.0 - fup)) * fao
            if flm != 0:
                # (leaves: the light scattered through them, as the voxels' crowns; a wood in big cubes, its share)
                flsun = gs.max(prm[6], 0.0) * 0.025 * fls
                famb_r += prm[10] * 0.14 * fls + prm[7] * flsun
                famb_g += prm[11] * 0.14 * fls + prm[8] * flsun
                famb_b += prm[12] * 0.14 * fls + prm[9] * flsun
            fcol_r = fr * (prm[7] * fcos / 3.14159265 + famb_r)
            fcol_g = fg * (prm[8] * fcos / 3.14159265 + famb_g)
            fcol_b = fb * (prm[9] * fcos / 3.14159265 + famb_b)
            if bio == 10:
                # A mountain lake: deep green-blue water, the sky mirrored more at grazing angles
                # The mountains mirrored: the ray reflected off the still water marched over the relief's maps (coarse, then vast);
                # what it meets shaded simply (its ground's mean albedo, a wood's crowns, the sun on its slope), hazed over
                # its way; else the sky
                frf_r = sky_r
                frf_g = sky_g
                frf_b = sky_b
                if prm[46] > 0.0 and vdz < 0.0:
                    frf_t = 4.0
                    for frf_k in range(56):
                        frf_x = (prm[64] + vdx * tm) + vdx * frf_t
                        frf_y = (prm[65] + vdy * tm) + vdy * frf_t
                        frf_z = (prm[66] + vdz * tm) - vdz * frf_t
                        if frf_z > prm[88] or frf_t > 40000.0:
                            break
                        frf_x0 = prm[44]
                        frf_y0 = prm[45]
                        frf_c = prm[46]
                        frf_off = int(prm[92])
                        frf_n = prm[94]
                        frf_u = (frf_x - frf_x0) / frf_c - 0.5
                        frf_v = (frf_y - frf_y0) / frf_c - 0.5
                        if frf_u < 0.0 or frf_v < 0.0 or frf_u >= frf_n - 1.0 or frf_v >= frf_n - 1.0:
                            frf_x0 = prm[107]
                            frf_y0 = prm[108]
                            frf_c = prm[109]
                            frf_off = int(prm[110])
                            frf_n = prm[111]
                            frf_u = (frf_x - frf_x0) / frf_c - 0.5
                            frf_v = (frf_y - frf_y0) / frf_c - 0.5
                            if frf_c <= 0.0 or frf_u < 0.0 or frf_v < 0.0 or frf_u >= frf_n - 1.0 or frf_v >= frf_n - 1.0:
                                break
                        frf_iu = int(frf_u)
                        frf_iv = int(frf_v)
                        frf_fu = frf_u - float(frf_iu)
                        frf_fv = frf_v - float(frf_iv)
                        frf_row = frf_iv + frf_off
                        frf_h = (far[frf_row, frf_iu, 0] * (1.0 - frf_fu) + far[frf_row, frf_iu + 1, 0] * frf_fu) * (1.0 - frf_fv) + (far[frf_row + 1, frf_iu, 0] * (1.0 - frf_fu) + far[frf_row + 1, frf_iu + 1, 0] * frf_fu) * frf_fv + prm[87]
                        if frf_z < frf_h and frf_h > prm[47]:
                            frf_sl = (far[frf_row, frf_iu + 1, 0] - far[frf_row, frf_iu, 0]) / frf_c
                            frf_sk = (far[frf_row + 1, frf_iu, 0] - far[frf_row, frf_iu, 0]) / frf_c
                            frf_nz = 1.0 / gs.sqrt(frf_sl * frf_sl + frf_sk * frf_sk + 1.0)
                            # The ground there by its mean albedo, a wood by its crowns (the far relief's own colours)
                            frf_ju = frf_iu + (1 if frf_fu > 0.5 else 0)
                            frf_jv = frf_row + (1 if frf_fv > 0.5 else 0)
                            frf_pk = int(far[frf_jv, frf_ju, 3])
                            frf_ar = float(frf_pk % 256) / 255.0
                            frf_ag = float((frf_pk // 256) % 256) / 255.0
                            frf_ab = float(frf_pk // 65536) / 255.0
                            frf_ar = frf_ar * frf_ar
                            frf_ag = frf_ag * frf_ag
                            frf_ab = frf_ab * frf_ab
                            frf_code = int(far[frf_jv, frf_ju, 1])
                            if (frf_code // 16) % 2 == 1:
                                frf_sp = (frf_code // 8192) % 8
                                frf_m = 7 if frf_sp == 1 else (42 if frf_sp == 2 else (43 if frf_sp == 3 else (22 if frf_sp == 4 else (45 if frf_sp == 5 else (44 if frf_sp == 6 else 7)))))
                                frf_ar = palette[frf_m, 0]
                                frf_ag = palette[frf_m, 1]
                                frf_ab = palette[frf_m, 2]
                            frf_sun = gs.max(-frf_sl * frf_nz * prm[4] - frf_sk * frf_nz * prm[5] + frf_nz * prm[6], 0.0) / 3.14159265
                            # (in the clouds' shadow there too)
                            if prm[95] > 0.0 and prm[6] > 0.02:
                                frf_cd = (prm[119] - frf_z) / prm[6]
                                frf_cu = (frf_x + prm[4] * frf_cd - prm[125]) / prm[127]
                                frf_cv = (frf_y + prm[5] * frf_cd - prm[126]) / prm[127]
                                if frf_cu >= 0.0 and frf_cv >= 0.0 and frf_cu < prm[95] - 1.0 and frf_cv < prm[95] - 1.0:
                                    frf_sun = frf_sun / (1.0 + 0.1125 * far[int(prm[110]) + int(frf_cv), int(prm[111]) + int(frf_cu), 0])
                            frf_fd = gs.exp(-frf_t / prm[16])
                            frf_sky = 0.5 + 0.5 * frf_nz
                            frf_r = frf_ar * (prm[7] * frf_sun + prm[10] * frf_sky) * frf_fd + sky_r * prm[103] * (1.0 - frf_fd)
                            frf_g = frf_ag * (prm[8] * frf_sun + prm[11] * frf_sky) * frf_fd + sky_g * prm[104] * (1.0 - frf_fd)
                            frf_b = frf_ab * (prm[9] * frf_sun + prm[12] * frf_sky) * frf_fd + sky_b * prm[105] * (1.0 - frf_fd)
                            break
                        frf_t += gs.max((frf_z - frf_h) * 0.5, 0.02 * frf_t + frf_c * 0.5)
                lfre = 0.03 + 0.97 * gs.pow(1.0 - gs.min(gs.abs(vdz), 1.0), 5.0)
                ldeep = (prm[7] * gs.max(prm[6], 0.0) + 3.14159265 * prm[11]) / 3.14159265
                fcol_r = 0.012 * ldeep * (1.0 - lfre) + frf_r * lfre
                fcol_g = 0.055 * ldeep * (1.0 - lfre) + frf_g * lfre
                fcol_b = 0.065 * ldeep * (1.0 - lfre) + frf_b * lfre
            elif hf < prm[47] and prm[82] < 0.5:
                # The sea: deep water, the sky mirrored more at grazing angles
                fre = 0.02 + 0.98 * gs.pow(1.0 - gs.min(gs.abs(vdz), 1.0), 5.0)
                deep = (prm[7] * gs.max(prm[6], 0.0) + 3.14159265 * prm[11]) / 3.14159265
                # Shallows show the sand under them, absorbed on the way down and up (red first)
                wd = gs.max(prm[47] - hf, 0.0) * (1.0 + 1.0 / gs.max(gs.abs(vdz), 0.15))
                fcol_r = (0.004 * deep + (0.46 * deep * 0.7 - 0.004 * deep) * gs.exp(-0.42 * wd)) * (1.0 - fre) + sky_r * fre
                fcol_g = (0.022 * deep + (0.40 * deep * 0.7 - 0.022 * deep) * gs.exp(-0.10 * wd)) * (1.0 - fre) + sky_g * fre
                fcol_b = (0.030 * deep + (0.29 * deep * 0.7 - 0.030 * deep) * gs.exp(-0.075 * wd)) * (1.0 - fre) + sky_b * fre
            # Aerial perspective, per colour: the molecules (scale height 8 km, `prm[120]` × their sea-level
            # extinction) and the haze (scale height `prm[106]` m, extinction 1 / `prm[16]` at sea level) plus the
            # mist low down (`prm[116]`, over some 180 m), each averaged along the ray between its two heights; the sun
        # lights the air as it lights the point seen and the eye (`prm[122]`): the air in a mountain's shadow is in it
            apf_h0 = gs.max(prm[66] - prm[47], 0.0)
            apf_h1 = gs.max((prm[66] + vdz * tm) - prm[47], 0.0)
            apf_e0 = gs.exp(-apf_h0 / prm[106])
            apf_avg = apf_e0
            apf_m0 = gs.exp(-apf_h0 / 180.0)
            apf_mavg = apf_m0
            apf_r0 = gs.exp(-apf_h0 / 8000.0)
            apf_ravg = apf_r0
            if gs.abs(apf_h1 - apf_h0) > 1.0:
                apf_avg = prm[106] * (apf_e0 - gs.exp(-apf_h1 / prm[106])) / (apf_h1 - apf_h0)
                apf_mavg = 180.0 * (apf_m0 - gs.exp(-apf_h1 / 180.0)) / (apf_h1 - apf_h0)
                apf_ravg = 8000.0 * (apf_r0 - gs.exp(-apf_h1 / 8000.0)) / (apf_h1 - apf_h0)
            apf_tm = tm * (apf_avg / prm[16] + prm[116] * apf_mavg / 1200.0)
            apf_tr = tm * apf_ravg * prm[120]
            # Shafts of sunlight between the clouds: the share of the haze along the view lit past the clouds (their
            # shadow map, `prm[95]`), each sample weighted by the haze there and its light reaching the eye; dithered
            apfc_cv = 1.0
            if prm[95] > 0.0 and prm[6] > 0.02:
                apfc_len = gs.min(tm, 20000.0)
                apfc_sw = 0.0
                apfc_sv = 0.0
                for apfc_k in range(12):
                    apfc_s = apfc_len * (float(apfc_k) + cr_j) / 12.0
                    apfc_z = prm[66] + vdz * apfc_s
                    apfc_w = gs.exp(-gs.max(apfc_z - prm[47], 0.0) / prm[106] - apfc_s / prm[16])
                    apfc_t = 1.0
                    apfc_d = (prm[119] - apfc_z) / prm[6]
                    apfc_u = (prm[64] + vdx * apfc_s + prm[4] * apfc_d - prm[125]) / prm[127] - 0.5
                    apfc_v = (prm[65] + vdy * apfc_s + prm[5] * apfc_d - prm[126]) / prm[127] - 0.5
                    if apfc_u >= 0.0 and apfc_v >= 0.0 and apfc_u < prm[95] - 1.0 and apfc_v < prm[95] - 1.0:
                        apfc_iu = int(apfc_u)
                        apfc_iv = int(apfc_v)
                        apfc_fu = apfc_u - float(apfc_iu)
                        apfc_fv = apfc_v - float(apfc_iv)
                        apfc_r0 = int(prm[110]) + apfc_iv
                        apfc_c0 = int(prm[111]) + apfc_iu
                        apfc_tau = (far[apfc_r0, apfc_c0, 0] * (1.0 - apfc_fu) + far[apfc_r0, apfc_c0 + 1, 0] * apfc_fu) * (1.0 - apfc_fv) + (far[apfc_r0 + 1, apfc_c0, 0] * (1.0 - apfc_fu) + far[apfc_r0 + 1, apfc_c0 + 1, 0] * apfc_fu) * apfc_fv
                        apfc_t = 1.0 / (1.0 + 0.1125 * apfc_tau)
                    apfc_sw += apfc_w
                    apfc_sv += apfc_w * apfc_t
                apfc_cv = apfc_sv / gs.max(apfc_sw, 1e-12)
            apf_v = 0.15 + 0.85 * apfc_cv * (0.5 * fsh_vis + 0.5 * prm[122])
            apf_fr = gs.exp(-(apf_tm + apf_tr * 5.8e-6))
            apf_fg = gs.exp(-(apf_tm + apf_tr * 13.5e-6))
            apf_fb = gs.exp(-(apf_tm + apf_tr * 33.1e-6))
            apf_ir = (1.0 - apf_fr) * (apf_tr * 5.8e-6 * (prm[7] * hz_pr * apf_v + hz_ar * hz_kr) + apf_tm * (prm[7] * hz_pm * apf_v + hz_ar * hz_km)) / gs.max(apf_tr * 5.8e-6 + apf_tm, 1e-9)
            apf_ig = (1.0 - apf_fg) * (apf_tr * 13.5e-6 * (prm[8] * hz_pr * apf_v + hz_ag * hz_kr) + apf_tm * (prm[8] * hz_pm * apf_v + hz_ag * hz_km)) / gs.max(apf_tr * 13.5e-6 + apf_tm, 1e-9)
            apf_ib = (1.0 - apf_fb) * (apf_tr * 33.1e-6 * (prm[9] * hz_pr * apf_v + hz_ab * hz_kr) + apf_tm * (prm[9] * hz_pm * apf_v + hz_ab * hz_km)) / gs.max(apf_tr * 33.1e-6 + apf_tm, 1e-9)
            # (and wherever the relief ends, it is gone into the haze before: no edge of the world; `prm[117]` its reach)
            ffade = gs.min(gs.max((prm[117] - tm) / (0.3 * prm[117]), 0.0), 1.0)
            out_r = (fcol_r * apf_fr + apf_ir) * ffade + sky_r * (1.0 - ffade)
            out_g = (fcol_g * apf_fg + apf_ig) * ffade + sky_g * (1.0 - ffade)
            out_b = (fcol_b * apf_fb + apf_ib) * ffade + sky_b * (1.0 - ffade)
    # Sea of a world without a water layer (the coarse ring around the detailed world): the plane at sea level, before
    # what the ray hit, outside the footprint `prm[55:59]` (x0, y0, x1, y1 in m) that has water of its own
    sea_hit = 0
    if prm[54] > 0.0 and vdz < 0.0 and prm[66] > prm[47]:
        ts = (prm[47] - prm[66]) / vdz
        seen_t = 1e30
        if hit_cell >= 0:
            seen_t = hit_t * vs
        elif far_hit != 0:
            seen_t = far_d
        sxp = prm[64] + vdx * ts
        syp = prm[65] + vdy * ts
        inside = sxp > prm[55] and syp > prm[56] and sxp < prm[57] and syp < prm[58]
        if ts < seen_t and not inside and ts < 2500.0:
            sea_hit = 1
            # Depth under the plane along the view, to the bottom (the voxels or the far relief)
            wdep = gs.min(seen_t - ts, 60.0) if seen_t < 1e29 else 60.0
            fre = 0.02 + 0.98 * gs.pow(1.0 - gs.min(gs.abs(vdz), 1.0), 5.0)
            deep = (prm[7] * gs.max(prm[6], 0.0) + 3.14159265 * prm[11]) / 3.14159265
            tr_r = gs.exp(-0.42 * wdep)
            tr_g = gs.exp(-0.10 * wdep)
            tr_b = gs.exp(-0.075 * wdep)
            # The light that lit the bottom came down through the water too
            vdep = gs.max(prm[47] - (prm[66] + vdz * seen_t), 0.0) / gs.max(prm[6], 0.2) if seen_t < 1e29 else 60.0
            bot_r = out_r * gs.exp(-0.42 * vdep) * 0.7 if seen_t < 1e29 else 0.0
            bot_g = out_g * gs.exp(-0.10 * vdep) * 0.7 if seen_t < 1e29 else 0.0
            bot_b = out_b * gs.exp(-0.075 * vdep) * 0.72 if seen_t < 1e29 else 0.0
            # Haze already applied to the bottom at its distance: undone roughly by taking the bottom as is
            sea_r = (bot_r * tr_r + 0.004 * deep * (1.0 - tr_r)) * (1.0 - fre) + sky_r * fre
            sea_g = (bot_g * tr_g + 0.022 * deep * (1.0 - tr_g)) * (1.0 - fre) + sky_g * fre
            sea_b = (bot_b * tr_b + 0.030 * deep * (1.0 - tr_b)) * (1.0 - fre) + sky_b * fre
            # Aerial perspective, per colour: the molecules (scale height 8 km, `prm[120]` × their sea-level
            # extinction) and the haze (scale height `prm[106]` m, extinction 1 / `prm[16]` at sea level) plus the
            # mist low down (`prm[116]`, over some 180 m), each averaged along the ray between its two heights; the sun
        # lights the air as it lights the point seen and the eye (`prm[122]`): the air in a mountain's shadow is in it
            aps_h0 = gs.max(prm[66] - prm[47], 0.0)
            aps_h1 = gs.max(prm[47] - prm[47], 0.0)
            aps_e0 = gs.exp(-aps_h0 / prm[106])
            aps_avg = aps_e0
            aps_m0 = gs.exp(-aps_h0 / 180.0)
            aps_mavg = aps_m0
            aps_r0 = gs.exp(-aps_h0 / 8000.0)
            aps_ravg = aps_r0
            if gs.abs(aps_h1 - aps_h0) > 1.0:
                aps_avg = prm[106] * (aps_e0 - gs.exp(-aps_h1 / prm[106])) / (aps_h1 - aps_h0)
                aps_mavg = 180.0 * (aps_m0 - gs.exp(-aps_h1 / 180.0)) / (aps_h1 - aps_h0)
                aps_ravg = 8000.0 * (aps_r0 - gs.exp(-aps_h1 / 8000.0)) / (aps_h1 - aps_h0)
            aps_tm = ts * (aps_avg / prm[16] + prm[116] * aps_mavg / 1200.0)
            aps_tr = ts * aps_ravg * prm[120]
            # Shafts of sunlight between the clouds: the share of the haze along the view lit past the clouds (their
            # shadow map, `prm[95]`), each sample weighted by the haze there and its light reaching the eye; dithered
            apsc_cv = 1.0
            if prm[95] > 0.0 and prm[6] > 0.02:
                apsc_len = gs.min(ts, 20000.0)
                apsc_sw = 0.0
                apsc_sv = 0.0
                for apsc_k in range(12):
                    apsc_s = apsc_len * (float(apsc_k) + cr_j) / 12.0
                    apsc_z = prm[66] + vdz * apsc_s
                    apsc_w = gs.exp(-gs.max(apsc_z - prm[47], 0.0) / prm[106] - apsc_s / prm[16])
                    apsc_t = 1.0
                    apsc_d = (prm[119] - apsc_z) / prm[6]
                    apsc_u = (prm[64] + vdx * apsc_s + prm[4] * apsc_d - prm[125]) / prm[127] - 0.5
                    apsc_v = (prm[65] + vdy * apsc_s + prm[5] * apsc_d - prm[126]) / prm[127] - 0.5
                    if apsc_u >= 0.0 and apsc_v >= 0.0 and apsc_u < prm[95] - 1.0 and apsc_v < prm[95] - 1.0:
                        apsc_iu = int(apsc_u)
                        apsc_iv = int(apsc_v)
                        apsc_fu = apsc_u - float(apsc_iu)
                        apsc_fv = apsc_v - float(apsc_iv)
                        apsc_r0 = int(prm[110]) + apsc_iv
                        apsc_c0 = int(prm[111]) + apsc_iu
                        apsc_tau = (far[apsc_r0, apsc_c0, 0] * (1.0 - apsc_fu) + far[apsc_r0, apsc_c0 + 1, 0] * apsc_fu) * (1.0 - apsc_fv) + (far[apsc_r0 + 1, apsc_c0, 0] * (1.0 - apsc_fu) + far[apsc_r0 + 1, apsc_c0 + 1, 0] * apsc_fu) * apsc_fv
                        apsc_t = 1.0 / (1.0 + 0.1125 * apsc_tau)
                    apsc_sw += apsc_w
                    apsc_sv += apsc_w * apsc_t
                apsc_cv = apsc_sv / gs.max(apsc_sw, 1e-12)
            aps_v = 0.15 + 0.85 * apsc_cv * (0.5 + 0.5 * prm[122])
            aps_fr = gs.exp(-(aps_tm + aps_tr * 5.8e-6))
            aps_fg = gs.exp(-(aps_tm + aps_tr * 13.5e-6))
            aps_fb = gs.exp(-(aps_tm + aps_tr * 33.1e-6))
            aps_ir = (1.0 - aps_fr) * (aps_tr * 5.8e-6 * (prm[7] * hz_pr * aps_v + hz_ar * hz_kr) + aps_tm * (prm[7] * hz_pm * aps_v + hz_ar * hz_km)) / gs.max(aps_tr * 5.8e-6 + aps_tm, 1e-9)
            aps_ig = (1.0 - aps_fg) * (aps_tr * 13.5e-6 * (prm[8] * hz_pr * aps_v + hz_ag * hz_kr) + aps_tm * (prm[8] * hz_pm * aps_v + hz_ag * hz_km)) / gs.max(aps_tr * 13.5e-6 + aps_tm, 1e-9)
            aps_ib = (1.0 - aps_fb) * (aps_tr * 33.1e-6 * (prm[9] * hz_pr * aps_v + hz_ab * hz_kr) + aps_tm * (prm[9] * hz_pm * aps_v + hz_ab * hz_km)) / gs.max(aps_tr * 33.1e-6 + aps_tm, 1e-9)
            out_r = sea_r * aps_fr + aps_ir
            out_g = sea_g * aps_fg + aps_ig
            out_b = sea_b * aps_fb + aps_ib
            far_hit = 1
            far_d = ts
            hit_cell = -1
    if glass_n > 0:
        # Seen through glass: tinted, plus the sky mirrored by its first face (Fresnel, n = 1.5)
        gd = dx if glass_axis == 0 else (dy if glass_axis == 1 else dz)
        gc = gs.min(gs.abs(gd), 1.0)
        gf = 0.06 + 0.94 * gs.pow(1.0 - gc, 5.0)
        # What the face mirrors: the sky when looking at it from below, the lit ground when from above
        ref_r = sky_r if gd > 0.0 or glass_axis != 2 else prm[13]
        ref_g = sky_g if gd > 0.0 or glass_axis != 2 else prm[14]
        ref_b = sky_b if gd > 0.0 or glass_axis != 2 else prm[15]
        out_r = out_r * tint_r * (1.0 - gf) + ref_r * gf * 1.6
        out_g = out_g * tint_g * (1.0 - gf) + ref_g * gf * 1.6
        out_b = out_b * tint_b * (1.0 - gf) + ref_b * gf * 1.6
        mod_r = mod_r * tint_r * (1.0 - gf)
        mod_g = mod_g * tint_g * (1.0 - gf)
        mod_b = mod_b * tint_b * (1.0 - gf)
        sun_r = sun_r * tint_r * (1.0 - gf)
        sun_g = sun_g * tint_g * (1.0 - gf)
        sun_b = sun_b * tint_b * (1.0 - gf)
    dist = 1e30
    if hit_cell >= 0:
        dist = hit_t * vs
    elif far_hit != 0:
        dist = far_d
    if far_hit != 0:
        # The far terrain is shaded whole
        mod_r = 0.0
        mod_g = 0.0
        mod_b = 0.0
        sun_r = 0.0
        sun_g = 0.0
        sun_b = 0.0
        face = -1
    # Sunlight on the face relative to `mod` (× the sun's irradiance), its sign the visibility of this frame's sample
    # The sky through the shafts: the haze up to the clouds (or 20 km) lit by the sun only past them; the share of
    # its light lost in their shadow taken from the sky (the sky table holds that air lit everywhere)
    if hit_cell < 0 and far_hit == 0 and sea_hit == 0 and prm[95] > 0.0 and prm[6] > 0.02:
        sk_len = 20000.0
        if vdz > 0.0:
            sk_len = gs.min((prm[119] + 1500.0 - prm[66]) / vdz, 20000.0)
        if sk_len > 0.0:
            # Shafts of sunlight between the clouds: the share of the haze along the view lit past the clouds (their
            # shadow map, `prm[95]`), each sample weighted by the haze there and its light reaching the eye; dithered
            skc_cv = 1.0
            if prm[95] > 0.0 and prm[6] > 0.02:
                skc_len = gs.min(sk_len, 20000.0)
                skc_sw = 0.0
                skc_sv = 0.0
                for skc_k in range(12):
                    skc_s = skc_len * (float(skc_k) + cr_j) / 12.0
                    skc_z = prm[66] + vdz * skc_s
                    skc_w = gs.exp(-gs.max(skc_z - prm[47], 0.0) / prm[106] - skc_s / prm[16])
                    skc_t = 1.0
                    skc_d = (prm[119] - skc_z) / prm[6]
                    skc_u = (prm[64] + vdx * skc_s + prm[4] * skc_d - prm[125]) / prm[127] - 0.5
                    skc_v = (prm[65] + vdy * skc_s + prm[5] * skc_d - prm[126]) / prm[127] - 0.5
                    if skc_u >= 0.0 and skc_v >= 0.0 and skc_u < prm[95] - 1.0 and skc_v < prm[95] - 1.0:
                        skc_iu = int(skc_u)
                        skc_iv = int(skc_v)
                        skc_fu = skc_u - float(skc_iu)
                        skc_fv = skc_v - float(skc_iv)
                        skc_r0 = int(prm[110]) + skc_iv
                        skc_c0 = int(prm[111]) + skc_iu
                        skc_tau = (far[skc_r0, skc_c0, 0] * (1.0 - skc_fu) + far[skc_r0, skc_c0 + 1, 0] * skc_fu) * (1.0 - skc_fv) + (far[skc_r0 + 1, skc_c0, 0] * (1.0 - skc_fu) + far[skc_r0 + 1, skc_c0 + 1, 0] * skc_fu) * skc_fv
                        skc_t = 1.0 / (1.0 + 0.1125 * skc_tau)
                    skc_sw += skc_w
                    skc_sv += skc_w * skc_t
                skc_cv = skc_sv / gs.max(skc_sw, 1e-12)
            sk_h0 = gs.max(prm[66] - prm[47], 0.0)
            sk_h1 = gs.max(prm[66] + vdz * sk_len - prm[47], 0.0)
            sk_avg = gs.exp(-sk_h0 / prm[106])
            sk_ravg = gs.exp(-sk_h0 / 8000.0)
            if gs.abs(sk_h1 - sk_h0) > 1.0:
                sk_avg = prm[106] * (gs.exp(-sk_h0 / prm[106]) - gs.exp(-sk_h1 / prm[106])) / (sk_h1 - sk_h0)
                sk_ravg = 8000.0 * (gs.exp(-sk_h0 / 8000.0) - gs.exp(-sk_h1 / 8000.0)) / (sk_h1 - sk_h0)
            sk_tm = sk_len * sk_avg / prm[16]
            sk_tr = sk_len * sk_ravg * prm[120]
            sk_dv = 0.85 * (0.5 + 0.5 * prm[122]) * (1.0 - skc_cv)
            sk_lr = (1.0 - gs.exp(-(sk_tm + sk_tr * 5.8e-6))) * prm[7] * (sk_tr * 5.8e-6 * hz_pr + sk_tm * hz_pm) / gs.max(sk_tr * 5.8e-6 + sk_tm, 1e-9) * sk_dv
            sk_lg = (1.0 - gs.exp(-(sk_tm + sk_tr * 13.5e-6))) * prm[8] * (sk_tr * 13.5e-6 * hz_pr + sk_tm * hz_pm) / gs.max(sk_tr * 13.5e-6 + sk_tm, 1e-9) * sk_dv
            sk_lb = (1.0 - gs.exp(-(sk_tm + sk_tr * 33.1e-6))) * prm[9] * (sk_tr * 33.1e-6 * hz_pr + sk_tm * hz_pm) / gs.max(sk_tr * 33.1e-6 + sk_tm, 1e-9) * sk_dv
            out_r = gs.max(out_r - sk_lr, out_r * 0.35)
            out_g = gs.max(out_g - sk_lg, out_g * 0.35)
            out_b = gs.max(out_b - sk_lb, out_b * 0.35)
    sunk = sun_g / gs.max(mod_g, 1e-12) / gs.max(prm[8], 1e-12) if mod_g > 0.0 else 0.0
    if lit <= 0.0:
        sunk = -sunk - 1e-9
    # A model met by the view ray (an animal, moving on its own): marked by the height 2047 in the cell, so that what
    # reuses the previous image (the temporal reconstruction) leaves it out
    if hit_cell >= 0 and p_obj >= 0:
        if objs[0] > 0 and p_obj >= objs[0] * objs[0]:
            hit_cell = (hit_cell & 1048575) | (2047 << 20)
    return out_r, out_g, out_b, hit_cell, dist, gi_r, gi_g, gi_b, mod_r, mod_g, mod_b, face, sunk


# ───────────────────────── Undo ─────────────────────────


@gs.kernel(grid="cells")
def vox_gather(
    cells: gs.i32["n"], index: gs.i32["nb"], mat: gs.u32["words"], lo: gs.i32["c3"], span: gs.i32["c3"], dims: gs.i32["c3"],
    saved: gs.Out[gs.i32["n"]], words: gs.Out[gs.u32["nw"]],
):
    """Copy of the bricks of a box (index entry, and the 128 words of the stored ones), to undo an edit."""
    i = gs.index()
    bx = lo[0] + i % span[0]
    by = lo[1] + (i // span[0]) % span[1]
    bz = lo[2] + i // (span[0] * span[1])
    b = (bz * dims[1] + by) * dims[0] + bx
    v = index[b]
    gs.write(saved, i, v)
    if v >= 0:
        for w in range(128):
            gs.write(words, i * 128 + w, mat[v * 128 + w])


@gs.kernel(grid="saved")
def vox_restore(
    saved: gs.i32["n"], words: gs.u32["nw"], lo: gs.i32["c3"], span: gs.i32["c3"], dims: gs.i32["c3"],
    index: gs.Out[gs.i32["nb"]], mat: gs.Out[gs.u32["mw"]],
):
    """Puts back bricks copied by `vox_gather` (in place: `out=` the index and the voxels of the world)."""
    i = gs.index()
    bx = lo[0] + i % span[0]
    by = lo[1] + (i // span[0]) % span[1]
    bz = lo[2] + i // (span[0] * span[1])
    b = (bz * dims[1] + by) * dims[0] + bx
    v = saved[i]
    gs.write(index, b, v)
    if v >= 0:
        for w in range(128):
            gs.write(mat, v * 128 + w, words[i * 128 + w])


@gs.kernel
def vox_merge(
    r: gs.f32["h", "w"], g: gs.f32["h", "w"], b: gs.f32["h", "w"], cell: gs.i32["h", "w"], dist: gs.f32["h", "w"],
    r2: gs.f32["h", "w"], g2: gs.f32["h", "w"], b2: gs.f32["h", "w"], dist2: gs.f32["h", "w"],
) -> (gs.f32["h", "w"], gs.f32["h", "w"], gs.f32["h", "w"], gs.i32["h", "w"], gs.f32["h", "w"]):
    """Two renders of the same view merged: the nearest of each pixel (the second has no voxel to pick)."""
    y, x = gs.index()
    if dist2[y, x] < dist[y, x]:
        return r2[y, x], g2[y, x], b2[y, x], -1, dist2[y, x]
    return r[y, x], g[y, x], b[y, x], cell[y, x], dist[y, x]


@gs.kernel(grid="bricks")
def vox_carve(
    bricks: gs.i32["n"], dims: gs.i32["c3"], rect: gs.i32["c4"], floor: gs.i32["fy", "fx"], index: gs.Out[gs.i32["nb"]]
):
    """In the rectangle of brick columns `rect` (x0, y0, x1, y1, excluded end), bricks not entirely below `floor`
    (bricks, per column of the rectangle) become air: what is left lies under the ground of the world placed there."""
    i = gs.index()
    bx = i % dims[0]
    by = (i // dims[0]) % dims[1]
    bz = i // (dims[0] * dims[1])
    if bx >= rect[0] and by >= rect[1] and bx < rect[2] and by < rect[3]:
        if bz >= floor[by - rect[1], bx - rect[0]]:
            gs.write(index, i, -1)


@gs.kernel(grid="block")
def vox_write_mask(
    block: gs.i32["bz", "by", "bx"], index: gs.i32["nb"], origin: gs.i32["c3"], dims: gs.i32["c3"],
    mat: gs.Out[gs.u32["words"]],
):
    """Writes the materials ≥ 0 of `block` at voxel `origin` (−1: left as it is). Bricks must be stored."""
    k, j, i = gs.index()
    m = block[k, j, i]
    x = origin[0] + i
    y = origin[1] + j
    z = origin[2] + k
    if m >= 0 and x >= 0 and y >= 0 and z >= 0 and x < dims[0] * 8 and y < dims[1] * 8 and z < dims[2] * 8:
        slot = index[((z >> 3) * dims[1] + (y >> 3)) * dims[0] + (x >> 3)]
        if slot >= 0:
            w = slot * 128 + ((z & 7) >> 2) * 64 + (y & 7) * 8 + (x & 7)
            gs.atomic_and(mat, w, ~(gs.u32(255) << gs.u32((z & 3) * 8)))
            gs.atomic_or(mat, w, gs.u32(m) << gs.u32((z & 3) * 8))


@gs.kernel(grid="pairs")
def vox_copy_slots(pairs: gs.i32["n2"], src: gs.u32["sw"], dst: gs.Out[gs.u32["dw"]]):
    """Copies stored bricks from one store of voxels to another: brick `pairs[2 i]` of `src` into slot
    `pairs[2 i + 1]` of `dst` (the 128 words of each). For moving a world through the endless land (`voxstream.py`):
    the bricks kept are packed into a fresh store, those of the new strips are added after them."""
    j = gs.index()
    if j % 2 == 0:
        a = pairs[j]
        b = pairs[j + 1]
        for w in range(128):
            gs.write(dst, b * 128 + w, src[a * 128 + w])


@gs.kernel
def vox_move_map(src: gs.f32["ny", "nx"], prm: gs.f32["c4"]) -> gs.f32["ny", "nx"]:
    """A map of the columns seen from a world moved by (`prm[0]`, `prm[1]`) columns (`voxstream.py`); what comes in
    takes `prm[2]`, or −1 where `prm[3]` is 1 (marked for the caller to fill)."""
    j, i = gs.index()
    si = i + int(prm[0])
    sj = j + int(prm[1])
    out = prm[2]
    if si >= 0 and sj >= 0 and si < src.shape[1] and sj < src.shape[0]:
        out = src[sj, si]
    elif prm[3] > 0.5:
        out = -1.0
    return out
