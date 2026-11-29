"""Rigid bodies of voxels: a piece that comes loose (a tree cut at its foot, a slab undermined) leaves the world as a
whole, topples and tumbles, and is written back into the world where it comes to rest.

The body is written into the world every frame at its pose (and cleared from the old one), so everything that
renders or simulates the world sees it: shadows, bounced light, water. Its motion is integrated on the CPU (a few
bodies at a time): gravity, then contacts between sample points of its surface and the world around it (read back
around the body each frame), solved by impulses with restitution and friction."""

from __future__ import annotations

from collections import deque

import numpy as np

from .kernels.kvoxsim import vb_raster, vb_unwrite

GRAVITY = 9.81
NEIGHBOURS = [(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1) if (dx, dy, dz) != (0, 0, 0)]


def components(cells: np.ndarray, *, connect26: bool = True, gap: int = 1) -> list[np.ndarray]:
    """Connected groups of voxel coordinates `(n, 3)` (26-neighbourhood: leaves joined by an edge stay together).
    `gap` > 1: voxels within cells of `gap` voxels that touch are joined too (a tuft of leaves a voxel away from its
    twig belongs to the tree)."""
    if gap > 1:
        keys = cells // gap
        uniq, inverse = np.unique(keys, axis=0, return_inverse=True)
        groups = components(uniq, connect26=True, gap=1)
        lookup = {tuple(k): g for g, comp in enumerate(groups) for k in comp.tolist()}
        label = np.array([lookup[tuple(k)] for k in uniq.tolist()])[inverse.ravel()]
        return [cells[label == g] for g in range(len(groups))]
    index = {tuple(c): n for n, c in enumerate(cells.tolist())}
    seen = np.zeros(len(cells), bool)
    out = []
    steps = NEIGHBOURS if connect26 else [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
    for start in range(len(cells)):
        if seen[start]:
            continue
        seen[start] = True
        group = [start]
        queue = deque([start])
        while queue:
            x, y, z = cells[queue.popleft()]
            for dx, dy, dz in steps:
                n = index.get((x + dx, y + dy, z + dz))
                if n is not None and not seen[n]:
                    seen[n] = True
                    group.append(n)
                    queue.append(n)
        out.append(cells[group])
    return out


def rotation(axis_angle: np.ndarray) -> np.ndarray:
    """Rotation matrix of a rotation vector (Rodrigues)."""
    angle = float(np.linalg.norm(axis_angle))
    if angle < 1e-12:
        return np.eye(3)
    k = axis_angle / angle
    kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(angle) * kx + (1 - np.cos(angle)) * kx @ kx


class RigidBody:
    """A loose piece: its voxels (world voxel coordinates when it left, and their materials) and its motion."""

    def __init__(self, world, cells: np.ndarray, mats: np.ndarray, density: np.ndarray) -> None:
        self.world = world
        vs = world.config.voxel
        lo = cells.min(0)
        size = cells.max(0) - lo + 1
        self.grid = np.zeros(size[::-1], np.int32)  # (z, y, x)
        rel = cells - lo
        self.grid[rel[:, 2], rel[:, 1], rel[:, 0]] = mats
        masses = density * vs**3
        self.mass = float(masses.sum())
        centres = (cells + 0.5) * vs
        self.com = (centres * masses[:, None]).sum(0) / self.mass  # world (m)
        self.com_grid = (self.com / vs - lo).astype(np.float64)  # in the grid (voxels)
        r = centres - self.com
        inertia = np.eye(3) * (masses * (r**2).sum(1)).sum() - (masses[:, None, None] * r[:, :, None] * r[:, None, :]).sum(0)
        inertia += np.eye(3) * self.mass * vs * vs / 6.0
        self.inv_inertia_body = np.linalg.inv(inertia)
        # Contact points: voxels of the surface (an empty 6-neighbour), at most 600
        occ = self.grid != 0
        pad = np.pad(occ, 1)
        surface = occ & ~(pad[2:, 1:-1, 1:-1] & pad[:-2, 1:-1, 1:-1] & pad[1:-1, 2:, 1:-1] & pad[1:-1, :-2, 1:-1] & pad[1:-1, 1:-1, 2:] & pad[1:-1, 1:-1, :-2])
        zz, yy, xx = np.nonzero(surface)
        pts = (np.stack([xx, yy, zz], 1) + 0.5 - self.com_grid) * vs
        if len(pts) > 600:
            pts = pts[np.random.default_rng(len(pts)).choice(len(pts), 600, replace=False)]
        self.points = pts  # body frame (m)
        self.R = np.eye(3)
        self.v = np.zeros(3)
        self.w = np.zeros(3)
        self.rest = 0
        self.age = 0.0
        self.placed = None  # the pose last written into the world
        self.model = None  # its block among the free objects (drawn there while it moves), or None

    # ── Into and out of the world ──

    def _params(self, R, com, clear: bool) -> tuple:
        vs = self.world.config.voxel
        prm = np.zeros(16, np.float32)
        prm[0:9] = R.reshape(-1)
        prm[9:12] = com
        prm[12:15] = self.com_grid
        prm[15] = -vs if clear else vs
        # Bounding box of the grid's corners in the world (voxels)
        g = np.array(self.grid.shape[::-1])
        corners = np.array([[a, b, c] for a in (0, g[0]) for b in (0, g[1]) for c in (0, g[2])], float)
        wpts = (corners - self.com_grid) * vs @ R.T + com
        lo = np.floor(wpts.min(0) / vs).astype(np.int32) - 1
        hi = np.ceil(wpts.max(0) / vs).astype(np.int32) + 1
        return prm, lo, hi

    def write(self, clear: bool = False) -> None:
        w = self.world
        if clear:
            if self.placed is not None:
                w.mat = vb_unwrite(self.placed, out=w.mat, device=w.device)
            self.placed = None
            return
        if self.placed is not None:
            # Written already: that copy goes first (one copy at a time)
            w.mat = vb_unwrite(self.placed, out=w.mat, device=w.device)
            self.placed = None
        prm, lo, hi = self._params(self.R, self.com, False)
        lo = np.maximum(lo, 0)
        hi = np.minimum(hi, w.dims * 8)
        if (hi <= lo).any():
            return
        w.store_voxels(lo, hi)
        tpl = np.zeros((hi - lo)[::-1], np.int32)
        cap = int((self.grid != 0).sum() * 2 + 64)
        w.mat, self.placed, _ = vb_raster(tpl, self.grid, w.index, w.dims, lo.astype(np.int32), prm,
                                          out=(w.mat, np.full(cap, -1, np.int32), np.zeros(1, np.int32)), device=w.device)  # fmt: skip

    def pose(self, objects):
        """Its block placed as a free object at its pose (exact rotation, no voxel steps): (model, corner, rotation),
        or None (no room among the models)."""
        if self.model is None:
            self.model = objects.add_model(self.grid.astype(np.uint8), passing=True)
            if self.model is None:
                return None
        vs = self.world.config.voxel
        corner = self.com / vs - self.R @ self.com_grid
        return self.model, corner, self.R.copy()

    @property
    def inside(self) -> bool:
        """Still within the world (a body off its edge or under it is gone)."""
        vs = self.world.config.voxel
        c = self.com / vs
        return bool((c[:2] > -2).all() and (c[:2] < self.world.dims[:2] * 8 + 2).all() and c[2] > -2)

    # ── Motion ──

    def step(self, dt: float, solid: np.ndarray, block_lo: np.ndarray) -> None:
        """`solid`: whether each voxel of the world around is solid, `(z, y, x)` from voxel `block_lo`."""
        vs = self.world.config.voxel
        shape = np.array(solid.shape[::-1])
        pad = np.pad(solid, 1, constant_values=False)
        dirs = np.array([(0, 0, 1), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, -1)])
        n_sub = 4
        h = dt / n_sub
        for _ in range(n_sub):
            self.v[2] -= GRAVITY * h
            # Contacts: surface points inside solid voxels of the world
            p = self.points @ self.R.T + self.com
            q = np.floor(p / vs).astype(int) - block_lo
            inside = (q >= 0).all(1) & (q < shape).all(1)
            hit = np.zeros(len(p), bool)
            hit[inside] = solid[q[inside, 2], q[inside, 1], q[inside, 0]]
            if hit.any():
                idx = np.flatnonzero(hit)
                qq = q[idx] + 1  # in the padded block
                # Normal: the first way out of the solid among the six directions (up first)
                normals = np.zeros((len(idx), 3))
                found = np.zeros(len(idx), bool)
                deep = np.zeros(len(idx), bool)
                for d in dirs:
                    a = qq + d
                    a = np.clip(a, 0, np.array(pad.shape[::-1]) - 1)
                    free = ~pad[a[:, 2], a[:, 1], a[:, 0]]
                    take = free & ~found
                    normals[take] = d
                    found |= free
                normals[~found] = (0, 0, 1)
                deep = ~found
                r = p[idx] - self.com
                inv_i = self.R @ self.inv_inertia_body @ self.R.T
                n_c = len(idx)
                for it in range(4):
                    vel = self.v + np.cross(self.w, r)
                    vn = (vel * normals).sum(1)
                    act = vn < 0.0
                    if not act.any():
                        break
                    rn = np.cross(r, normals)
                    k_n = 1.0 / self.mass + (normals * np.cross(rn @ inv_i.T, r)).sum(1)
                    rest_c = np.where(vn < -GRAVITY * h * 3.0, 0.15, 0.0)
                    j = np.where(act, -(1.0 + rest_c) * vn / k_n, 0.0)
                    vt = vel - vn[:, None] * normals
                    tn = np.linalg.norm(vt, axis=1) + 1e-9
                    t = vt / tn[:, None]
                    rt = np.cross(r, t)
                    k_t = 1.0 / self.mass + (t * np.cross(rt @ inv_i.T, r)).sum(1)
                    jt = np.minimum(tn / k_t, 0.6 * j)
                    imp = j[:, None] * normals - jt[:, None] * t
                    # Jacobi: the contacts share the work
                    share = 1.0 / max(int(act.sum()), 1)
                    self.v += imp.sum(0) * share / self.mass
                    self.w += inv_i @ np.cross(r, imp).sum(0) * share
                push = normals.mean(0)
                if np.linalg.norm(push) > 1e-6:
                    self.com += push / np.linalg.norm(push) * vs * (0.5 if deep.any() else 0.08)
                # Rolling resistance on the ground; resting contact: slow motion dies out (no jitter)
                # Rolling on the ground dies out quickly (a log rolls a little, a crown does not)
                self.w *= 0.95
                if np.linalg.norm(self.v) < 0.1 and np.linalg.norm(self.w) < 0.08:
                    self.v *= 0.7
                    self.w *= 0.85
            self.w *= 0.995
            # Bounded: a bad contact never throws a piece across the world
            sp = np.linalg.norm(self.v)
            if sp > 14.0:
                self.v *= 14.0 / sp
            sw = np.linalg.norm(self.w)
            if sw > 5.0:
                self.w *= 5.0 / sw
            self.com += self.v * h
            self.R = rotation(self.w * h) @ self.R
            u, _, vt_ = np.linalg.svd(self.R)
            self.R = u @ vt_
        self.age += dt
        # Speed without this frame's fall (what a resting body gains from gravity and loses on its support)
        speed = np.linalg.norm(self.v + np.array([0.0, 0.0, GRAVITY * h])) + np.linalg.norm(self.w) * 2.0
        self.rest = self.rest + 1 if speed < 0.35 else 0

    def settle(self, solid: np.ndarray, block_lo: np.ndarray) -> None:
        """Before it rejoins the world: lifted out of the ground it sank into (a voxel at a time)."""
        vs = self.world.config.voxel
        shape = np.array(solid.shape[::-1])
        for _ in range(6):
            p = self.points @ self.R.T + self.com
            q = np.floor(p / vs).astype(int) - block_lo
            inside = (q >= 0).all(1) & (q < shape).all(1)
            if not solid[q[inside, 2], q[inside, 1], q[inside, 0]].any():
                return
            self.com[2] += vs

    @property
    def asleep(self) -> bool:
        return self.rest > 20 or self.age > 8.0
