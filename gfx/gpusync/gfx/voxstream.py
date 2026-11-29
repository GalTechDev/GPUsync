"""An endless land, streamed around the player: a `VoxelWorld` is a window on it that moves by whole chunks, across
the land and up and down its mountains.

    world.shift(sx, sy, sz)        # moves the window by (sx, sy, sz) bricks (one axis at a time, multiples of CHUNK)

Everything in the world's own frame moves by −(sx, sy, sz) bricks: what left the window is dropped (the chunks one
edited are kept aside and come back as they were when the window returns over them), what comes in is generated
(the land is a pure function of the position, `kernels/kvoxgen.py`; a world's heights are above its floor), and what
rides on the world follows: its water, weather, light, free objects, physics and bounced light. The caller moves the
player and the camera by the offset.

The bricks kept stay in their slots; the slots of the bricks left behind are reused for those coming in. What comes in
is made of pieces (boxes of the land on a grid, `make_piece`) that can be generated ahead of the move, a frame or two
before it is needed."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from .kernels.k3d import upload_i32
from .kernels.kvoxel import vox_copy_slots, vox_gather, vox_restore

CHUNK = 8  # bricks: chunks of 6.4 m at 10 cm, the unit of the moves and of what is kept of edits
PIECE = 16  # bricks: the side of a piece of a strip coming in across the land
PIECE_V = 32  # bricks: the side of a piece of a layer coming in from above or below


def origin_bricks(world) -> np.ndarray:
    """The world's corner in the land, in bricks (x, y, z: its floor)."""
    vs = world.config.voxel
    o = world.config.origin
    return np.round(np.array([o[0], o[1], world.config.floor], float) / (8 * vs)).astype(np.int64)


def mark_edited(world, lo, span) -> None:
    """The chunks (cubes of CHUNK bricks of the land) a change of the bricks `lo` … `lo + span` touches: their state is
    kept when they leave the world (whole: a streamed world sits on the grid of chunks, as `find_land` places it)."""
    ob = origin_bricks(world)
    lo = np.asarray(lo)
    hi = lo + np.asarray(span) - 1
    for cz in range(int((ob[2] + lo[2]) // CHUNK), int((ob[2] + hi[2]) // CHUNK) + 1):
        for cy in range(int((ob[1] + lo[1]) // CHUNK), int((ob[1] + hi[1]) // CHUNK) + 1):
            for cx in range(int((ob[0] + lo[0]) // CHUNK), int((ob[0] + hi[0]) // CHUNK) + 1):
                world.edited.add((cx, cy, cz))


def _move(a: np.ndarray, sx: int, sy: int, fill, sz: int = 0) -> np.ndarray:
    """`a[..., (z,) y, x]` seen from a window moved by (sx, sy, sz) cells (sz: along the third axis from the end, for
    an array of three axes); what comes in is `fill`."""
    out = np.full_like(a, fill)
    if a.ndim >= 3:
        nz, ny, nx = a.shape[-3:]
    else:
        nz, (ny, nx) = 1, a.shape[-2:]
    if abs(sx) >= nx or abs(sy) >= ny or abs(sz) >= nz:
        return out
    xs, xd = slice(max(sx, 0), nx + min(sx, 0)), slice(max(-sx, 0), nx + min(-sx, 0))
    ys, yd = slice(max(sy, 0), ny + min(sy, 0)), slice(max(-sy, 0), ny + min(-sy, 0))
    if a.ndim >= 3:
        zs, zd = slice(max(sz, 0), nz + min(sz, 0)), slice(max(-sz, 0), nz + min(-sz, 0))
        out[..., zd, yd, xd] = a[..., zs, ys, xs]
    else:
        out[..., yd, xd] = a[..., ys, xs]
    return out


def strips(world, sx: int, sy: int, sz: int = 0) -> list:
    """The pieces of land a move of (sx, sy, sz) bricks (one axis) brings in: boxes `(x0, y0, z0, x1, y1, z1)` of
    bricks of the land on a grid (the same piece serves any move that brings it in), for `make_piece`."""
    bx, by, bz = (int(d) for d in world.dims)
    n = origin_bricks(world) + np.array([sx, sy, sz])
    # (a move longer than the world brings it all in anew)
    if sx:
        boxes = [(n[0] + (max(bx - sx, 0) if sx > 0 else 0), n[1], n[2], n[0] + (bx if sx > 0 else min(-sx, bx)), n[1] + by, n[2] + bz)]
    elif sy:
        boxes = [(n[0], n[1] + (max(by - sy, 0) if sy > 0 else 0), n[2], n[0] + bx, n[1] + (by if sy > 0 else min(-sy, by)), n[2] + bz)]
    elif sz:
        boxes = [(n[0], n[1], n[2] + (max(bz - sz, 0) if sz > 0 else 0), n[0] + bx, n[1] + by, n[2] + (bz if sz > 0 else min(-sz, bz)))]
    else:
        return []
    step = PIECE_V if sz else PIECE
    out = []
    for x0, y0, z0, x1, y1, z1 in boxes:
        for a in range(int(x0 // step * step), int(x1), step):
            for b in range(int(y0 // step * step), int(y1), step):
                out.append((int(max(a, x0)), int(max(b, y0)), int(z0), int(min(a + step, x1)), int(min(b + step, y1)), int(z1)))
    return out


def make_piece(world, key):
    """The piece of land `key` (bricks x0, y0, z0, x1, y1, z1 of the land), generated as a world of its own."""
    from .voxels import VoxelWorld

    x0, y0, z0, x1, y1, z1 = key
    cfg, vs = world.config, world.config.voxel
    piece = VoxelWorld(replace(cfg, nx=(x1 - x0) * 8, ny=(y1 - y0) * 8, nz=(z1 - z0) * 8, origin=(float(x0 * 8 * vs), float(y0 * 8 * vs)),
                               floor=float(z0 * 8 * vs), headroom=0.0), device=world.device)  # fmt: skip
    piece.index_host()  # read now (ahead of the move), not in the frame of the move
    return piece


class _Slots:
    """Free slots of the store (those of bricks left behind), then fresh ones past the last used."""

    def __init__(self, free: np.ndarray, top: int) -> None:
        self.free, self.used, self.top = free, 0, top

    def take(self, n: int) -> np.ndarray:
        a = self.free[self.used : self.used + n]
        self.used += len(a)
        if len(a) < n:
            extra = np.arange(self.top, self.top + n - len(a))
            self.top += len(extra)
            a = np.concatenate([a, extra])
        return a.astype(np.int64)


def shift_world(world, sx: int, sy: int, sz: int = 0, pieces: dict | None = None) -> np.ndarray:
    """Moves `world` by (sx, sy, sz) bricks through the land. Returns the offset of its frame (m, x y z): positions in
    the world (player, camera) are to be moved by minus it. `pieces`: pieces made ahead, by their key (`strips`)."""
    if (sx != 0) + (sy != 0) + (sz != 0) > 1:
        # One axis at a time
        off = shift_world(world, sx, 0, 0, pieces)
        off = off + shift_world(world, 0, sy, 0, pieces)
        return off + shift_world(world, 0, 0, sz, pieces)
    w = world
    cfg, vs, dev = w.config, w.config.voxel, w.device
    bx, by, bz = (int(d) for d in w.dims)
    if sx == 0 and sy == 0 and sz == 0:
        return np.zeros(3)
    if w.physics is not None:
        w.physics.settle_all()
        w.physics.boxes.clear()
    ob = origin_bricks(w)
    s3 = np.array([sx, sy, sz])
    dims = np.array([bx, by, bz])
    # 1. Edited chunks leaving the window: kept aside (their index entries and voxels)
    for c in sorted(w.edited):
        lc = np.array(c) * CHUNK - ob
        inside_old = (lc < dims).all() and (lc + CHUNK > 0).all()
        inside_new = (lc < dims + s3).all() and (lc + CHUNK > s3).all()
        if inside_old and not inside_new:
            lo = np.maximum(lc, 0).astype(np.int32)
            span = (np.minimum(lc + CHUNK, dims) - lo).astype(np.int32)
            n = int(span.prod())
            saved, words = vox_gather(np.zeros(n, np.int32), w.index, w.mat, lo, span, w.dims,
                                      out=(np.zeros(n, np.int32), np.zeros(n * 128, np.uint32)), device=dev)  # fmt: skip
            w.stash[c] = (lo + ob, span, saved.numpy(), words.numpy())
            w.edited.discard(c)
    # 2. The index of the moved window; the slots of the bricks left behind are free
    idx = w.index_host().reshape(bz, by, bx)
    new = _move(idx, sx, sy, -1, sz)
    in_use = np.zeros(max(w.stored, 1), bool)
    in_use[new[new >= 0]] = True
    slots = _Slots(np.flatnonzero(~in_use[: w.stored]), w.stored)
    # 3. What comes in (made ahead, or now): its bricks into free slots
    nob = ob + s3
    dz_m = sz * 8 * vs
    hm = _move(w.heightmap, sx * 8, sy * 8, 0.0) - dz_m
    bm = _move(w.biome, sx * 8, sy * 8, 0)
    rl = _move(w.river_level, sx * 8, sy * 8, 0.0)
    rl = np.where(rl > 0, rl - dz_m, 0.0)
    copies = []
    for key in strips(w, sx, sy, sz):
        x0, y0, z0 = key[0] - int(nob[0]), key[1] - int(nob[1]), key[2] - int(nob[2])
        x1, y1, z1 = key[3] - int(nob[0]), key[4] - int(nob[1]), key[5] - int(nob[2])
        piece = (pieces or {}).get(key) or make_piece(w, key)
        pidx = piece.index_host().reshape(z1 - z0, y1 - y0, x1 - x0)
        stored = pidx >= 0
        dst = slots.take(int(stored.sum()))
        out = pidx.astype(np.int64)
        out[stored] = dst
        new[z0:z1, y0:y1, x0:x1] = out
        copies.append((piece.mat, np.stack([pidx[stored], dst], 1).astype(np.int32).reshape(-1)))
        if not sz:
            # Columns coming in across the land: their maps (heights above the same floor)
            hm[y0 * 8 : y1 * 8, x0 * 8 : x1 * 8] = piece.heightmap
            bm[y0 * 8 : y1 * 8, x0 * 8 : x1 * 8] = piece.biome
            rl[y0 * 8 : y1 * 8, x0 * 8 : x1 * 8] = piece.river_level
    # 4. Chunks kept aside earlier, coming back into the window: they replace what was generated there
    back = []
    for c, (glo, span, saved, words) in list(w.stash.items()):
        lo = np.asarray(glo) - nob
        if (lo >= 0).all() and (lo + span <= dims).all():
            s2 = saved.copy()
            st = s2 >= 0
            s2[st] = slots.take(int(st.sum()))
            back.append((c, lo.astype(np.int32), np.asarray(span, np.int32), s2, words))
            del w.stash[c]
    # 5. Into the store (grown if the slots run out)
    w.stored = slots.top
    w.ensure_capacity()
    flat = new.reshape(-1).astype(np.int32)
    w.index = upload_i32(flat, device=dev)
    w._index_np = flat
    for src, pairs in copies:
        if len(pairs):
            w.mat = vox_copy_slots(pairs, src, out=w.mat, device=dev)
    for c, lo, span, s2, words in back:
        w.index, w.mat = vox_restore(s2, words, lo, span, w.dims, out=(w.index, w.mat), device=dev)
        w.edited.add(c)
    w._counter = upload_i32(np.array([w.stored], np.int32), device=dev)
    # 6. The world's frame: its corner and floor in the land, its maps
    w.config = replace(cfg, origin=(float(nob[0] * 8 * vs), float(nob[1] * 8 * vs)), floor=float(nob[2] * 8 * vs))
    w.heightmap, w.biome, w.river_level = hm, bm, rl
    w.flow = np.zeros_like(hm)
    w.undo_stack.clear()
    w.redo_stack.clear()
    w._far = None
    w.version += 1
    # 7. What rides on the world follows
    for part in (w.objects, w.water, w.weather, w.light, w.gi):
        if part is not None and hasattr(part, "shift"):
            part.shift(sx * 8, sy * 8, sz * 8)
    return np.array([sx * 8 * vs, sy * 8 * vs, dz_m])


class Streamer:
    """Keeps the player near the middle of `world` (across, and at `height` of its height): when they are a chunk
    away from it, the world moves a chunk (one axis per frame). The pieces a move will bring are made ahead, one per
    frame, while the player nears it (no stall at the move).

        streamer = Streamer(world)
        offset = streamer.follow(player_position)   # each frame; non-zero: move the player and camera by −offset"""

    def __init__(self, world, *, chunk: int = CHUNK, room: float = 1.35, height: float = 0.45) -> None:
        self.world, self.chunk, self.height = world, chunk, height
        self.ready: dict = {}
        self.moves = 0
        self.vertical = True
        # Room for the land met on the way (more bricks in the mountains): the store grows once, now, not while playing
        if world.capacity < int(world.stored * room):
            world.stored, stored = int(world.stored * room), world.stored
            world.ensure_capacity()
            world.stored = stored

    def _need(self, pos) -> tuple:
        w = self.world
        size = np.array([w.config.nx, w.config.ny, w.config.nz]) * w.config.voxel
        d = np.asarray(pos[:3], float) - size * np.array([0.5, 0.5, self.height])
        if not self.vertical:
            d[2] = 0.0
        step = self.chunk * 8 * w.config.voxel
        return d, step

    def follow(self, pos, *, prefetch: bool = True) -> np.ndarray:
        """`prefetch`: may make a piece ahead this frame (`made` says whether it did)."""
        w = self.world
        self.made = False
        d, step = self._need(pos)
        moves = []
        for ax in np.argsort(-np.abs(d)):
            mv = [0, 0, 0]
            mv[ax] = self.chunk if d[ax] > 0 else -self.chunk
            moves.append((tuple(mv), abs(d[ax])))
        # Pieces made ahead from half a chunk out, along each axis (the nearest move first)
        if prefetch:
            for move, dist in moves:
                if dist > 0.5 * step and not self.made:
                    for key in strips(w, *move):
                        if key not in self.ready:
                            self.ready[key] = make_piece(w, key)
                            self.made = True
                            break
        move, dist = moves[0]
        if dist < step:
            return np.zeros(3)
        if dist > 2.5 * step:
            # Far from the middle (a jump, a fall from high, a fast flight): the whole way at once along this axis
            # (beyond the world's size, it all comes in anew), not a chunk a frame for seconds
            k = int(dist // step)
            move = tuple(int(m * k) for m in move)
        keys = strips(w, *move)
        offset = w.shift(*move, pieces={k: self.ready[k] for k in keys if k in self.ready})
        # Pieces used are in the world now; those of the land still to come are kept (a move along another axis)
        for k in keys:
            self.ready.pop(k, None)
        if len(self.ready) > 96:
            self.ready.clear()
        self.moves += 1
        return offset
