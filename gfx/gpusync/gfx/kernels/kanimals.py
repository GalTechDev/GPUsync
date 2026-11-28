"""Animals (`voxanimals.py`): where the ground is under them, many points at once."""

import gpusync as gs


@gs.kernel
def vox_ground_at(
    tpl: gs.f32["n"], pts: gs.f32["n", "c4"], index: gs.i32["nb"], mat: gs.u32["words"], dims: gs.i32["c3"], ground: gs.i32["c256"]
) -> gs.f32["n"]:
    """For each point `pts` (x, y, start z, span; voxels): going down from the start, the top of the first voxel
    whose material is ground (`ground[m]` 1), within `span` voxels. -1: none; -2: the start is inside the ground (a
    wall, a step too high)."""
    i = gs.index()
    x = int(gs.floor(pts[i, 0]))
    y = int(gs.floor(pts[i, 1]))
    z0 = int(gs.floor(pts[i, 2]))
    span = int(pts[i, 3])
    nx = dims[0] * 8
    ny = dims[1] * 8
    nz = dims[2] * 8
    res = -1.0
    if x >= 0 and y >= 0 and x < nx and y < ny:
        for k in range(96):
            z = z0 - k
            if k > span or z < 0:
                break
            m = 0
            if z < nz:
                v = index[((z >> 3) * dims[1] + (y >> 3)) * dims[0] + (x >> 3)]
                if v <= -2:
                    m = -2 - v
                elif v >= 0:
                    word = mat[v * 128 + ((z & 7) >> 2) * 64 + (y & 7) * 8 + (x & 7)]
                    m = int((word >> gs.u32((z & 3) * 8)) & gs.u32(255))
            if ground[m] != 0:
                res = float(z + 1) if k > 0 else -2.0
                break
    return res
