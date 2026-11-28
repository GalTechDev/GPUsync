"""Grown trees hold together: no piece of bark or foliage floats apart from its tree."""

from collections import deque

import numpy as np

from gpusync.gfx.voxels import VoxelConfig, VoxelWorld

TREE = np.zeros(256, bool)
TREE[[6, 7, 22, 37, 38, 39, 40, 41, 42, 43, 44, 45]] = True


def test_no_floating_tree_voxels():
    w = VoxelWorld(VoxelConfig(nx=192, ny=192, nz=384, seed=11, hills=1.0, mountains=0.0, sea_level=-10.0))
    v = w.probe((0, 0, 0), (384, 192, 192))
    tree = TREE[v]
    assert tree.sum() > 1000
    ground = (v != 0) & ~tree & (v < 30)
    pad = np.pad(ground, 1)
    Z, Y, X = tree.shape
    touch = np.zeros_like(tree)
    for dz in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                touch |= pad[1 + dz : Z + 1 + dz, 1 + dy : Y + 1 + dy, 1 + dx : X + 1 + dx]
    seen = tree & touch
    queue = deque(map(tuple, np.argwhere(seen)))
    while queue:
        z, y, x = queue.popleft()
        for dz in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    a, b, c = z + dz, y + dy, x + dx
                    if 0 <= a < Z and 0 <= b < Y and 0 <= c < X and tree[a, b, c] and not seen[a, b, c]:
                        seen[a, b, c] = True
                        queue.append((a, b, c))
    # Trees standing outside this small world reach in (their pieces hold to them out there); nothing else floats
    inner = np.zeros_like(tree)
    inner[:, 64:-64, 64:-64] = True
    assert int((tree & ~seen & inner).sum()) == 0
