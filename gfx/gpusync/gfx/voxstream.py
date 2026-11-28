"""An endless land, streamed around the player: a `VoxelWorld` is a window on it that moves by whole chunks.

    world.shift(sx, sy)            # moves the window by (sx, sy) bricks (multiples of CHUNK) through the land

Everything in the world's own frame moves by −(sx, sy) bricks: what left the window is dropped (the chunks one edited
are kept aside and come back as they were when the window returns over them), the strip that comes in is generated
(the land is a pure function of the position, `kernels/kvoxgen.py`), and what rides on the world follows: its water,
weather, light, free objects, physics and bounced light. The caller moves the player and the camera by the offset.

The bricks kept stay in their slots; the slots of the bricks left behind are reused for those coming in. The strips
can be generated ahead of the move (`make_piece`), a frame or two before it is needed."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from .kernels.k3d import upload_i32
from .kernels.kvoxel import vox_copy_slots, vox_gather, vox_restore

CHUNK = 8  # bricks: chunks of 6.4 m at 10 cm, the unit of the moves and of what is kept of edits


def origin_bricks(world) -> np.ndarray:
    """The world's corner in the land, in bricks."""
    vs = world.config.voxel
    return np.round(np.asarray(world.config.origin, float) / (8 * vs)).astype(np.int64)


def mark_edited(world, lo, span) -> None:
    """The chunks a change of the bricks `lo` … `lo + span` touches (their state is kept when they leave)."""
    ob = origin_bricks(world)
    lo = np.asarray(lo)
    hi = lo + np.asarray(span) - 1
    for cy in range(int((ob[1] + lo[1]) // CHUNK), int((ob[1] + hi[1]) // CHUNK) + 1):
        for cx in range(int((ob[0] + lo[0]) // CHUNK), int((ob[0] + hi[0]) // CHUNK) + 1):
            world.edited.add((cx, cy))


def _move(a: np.ndarray, sx: int, sy: int, fill) -> np.ndarray:
    """`a[..., y, x]` seen from a window moved by (sx, sy) cells; what comes in is `fill`."""
    out = np.full_like(a, fill)
    ny, nx = a.shape[-2:]
    if abs(sx) >= nx or abs(sy) >= ny:
        return out
    xs, xd = slice(max(sx, 0), nx + min(sx, 0)), slice(max(-sx, 0), nx + min(-sx, 0))
    ys, yd = slice(max(sy, 0), ny + min(sy, 0)), slice(max(-sy, 0), ny + min(-sy, 0))
    out[..., yd, xd] = a[..., ys, xs]
    return out


def _rects(bx: int, by: int, sx: int, sy: int) -> list:
    """Rectangles of brick columns `(x0, y0, x1, y1)` of the moved window that were outside it before."""
    rects = []
    if sx > 0:
        rects.append((bx - sx, 0, bx, by))
    elif sx < 0:
        rects.append((0, 0, -sx, by))
    xa, xb = (0, bx - sx) if sx > 0 else (-sx, bx) if sx < 0 else (0, bx)
    if sy > 0:
        rects.append((xa, by - sy, xb, by))
    elif sy < 0:
        rects.append((xa, 0, xb, -sy))
    return [r for r in rects if r[2] > r[0] and r[3] > r[1]]


PIECE = 16  # bricks: the longest side of a piece of strip generated at once (one per frame ahead of a move)


def strips(world, sx: int, sy: int) -> list:
    """The pieces of land a move of (sx, sy) bricks brings in: keys `(x0, y0, x1, y1)`, rectangles of brick columns
    of the land on a grid of PIECE bricks (the same piece serves any move that brings it in), for `make_piece`."""
    nob = origin_bricks(world) + np.array([sx, sy])
    out = []
    for x0, y0, x1, y1 in _rects(int(world.dims[0]), int(world.dims[1]), sx, sy):
        gx0, gy0, gx1, gy1 = x0 + nob[0], y0 + nob[1], x1 + nob[0], y1 + nob[1]
        for a in range(int(gx0 // PIECE * PIECE), int(gx1), PIECE):
            for b in range(int(gy0 // PIECE * PIECE), int(gy1), PIECE):
                out.append((int(max(a, gx0)), int(max(b, gy0)), int(min(a + PIECE, gx1)), int(min(b + PIECE, gy1))))
    return out


def make_piece(world, key):
    """The piece of land `key` (brick columns x0, y0, x1, y1 of the land), generated as a world of its own."""
    from .voxels import VoxelWorld

    x0, y0, x1, y1 = key
    cfg, vs = world.config, world.config.voxel
    origin = (float(x0 * 8 * vs), float(y0 * 8 * vs))
    piece = VoxelWorld(replace(cfg, nx=(x1 - x0) * 8, ny=(y1 - y0) * 8, origin=origin, headroom=0.0), device=world.device)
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


def shift_world(world, sx: int, sy: int, pieces: dict | None = None) -> np.ndarray:
    """Moves `world` by (sx, sy) bricks through the land. Returns the offset of its frame (m, x y z): positions in the
    world (player, camera) are to be moved by minus it. `pieces`: strips made ahead, by their key (`strips`)."""
    w = world
    cfg, vs, dev = w.config, w.config.voxel, w.device
    bx, by, bz = (int(d) for d in w.dims)
    if sx == 0 and sy == 0:
        return np.zeros(3)
    if w.physics is not None:
        w.physics.settle_all()
        w.physics.boxes.clear()
    ob = origin_bricks(w)
    # 1. Edited chunks leaving the window: kept aside (their index entries and voxels)
    for c in sorted(w.edited):
        lx, ly = c[0] * CHUNK - ob[0], c[1] * CHUNK - ob[1]
        inside_old = lx < bx and ly < by and lx + CHUNK > 0 and ly + CHUNK > 0
        inside_new = lx < bx + sx and ly < by + sy and lx + CHUNK > sx and ly + CHUNK > sy
        if inside_old and not inside_new:
            lo = np.array([max(lx, 0), max(ly, 0), 0], np.int32)
            span = np.array([min(lx + CHUNK, bx) - lo[0], min(ly + CHUNK, by) - lo[1], bz], np.int32)
            n = int(span.prod())
            saved, words = vox_gather(np.zeros(n, np.int32), w.index, w.mat, lo, span, w.dims,
                                      out=(np.zeros(n, np.int32), np.zeros(n * 128, np.uint32)), device=dev)  # fmt: skip
            w.stash[c] = (lo + np.array([*ob, 0]), span, saved.numpy(), words.numpy())
            w.edited.discard(c)
    # 2. The index of the moved window; the slots of the bricks left behind are free
    idx = w.index_host().reshape(bz, by, bx)
    new = _move(idx, sx, sy, -1)
    in_use = np.zeros(max(w.stored, 1), bool)
    in_use[new[new >= 0]] = True
    slots = _Slots(np.flatnonzero(~in_use[: w.stored]), w.stored)
    # 3. The strips coming in (made ahead, or now): their bricks into free slots
    nob = ob + np.array([sx, sy])
    hm = _move(w.heightmap, sx * 8, sy * 8, 0.0)
    bm = _move(w.biome, sx * 8, sy * 8, 0)
    rl = _move(w.river_level, sx * 8, sy * 8, 0.0)
    copies = []
    for key in strips(w, sx, sy):
        x0, y0, x1, y1 = key[0] - int(nob[0]), key[1] - int(nob[1]), key[2] - int(nob[0]), key[3] - int(nob[1])
        piece = (pieces or {}).get(key) or make_piece(w, key)
        pidx = piece.index_host().reshape(bz, y1 - y0, x1 - x0)
        stored = pidx >= 0
        dst = slots.take(int(stored.sum()))
        out = pidx.astype(np.int64)
        out[stored] = dst
        new[:, y0:y1, x0:x1] = out
        copies.append((piece.mat, np.stack([pidx[stored], dst], 1).astype(np.int32).reshape(-1)))
        hm[y0 * 8 : y1 * 8, x0 * 8 : x1 * 8] = piece.heightmap
        bm[y0 * 8 : y1 * 8, x0 * 8 : x1 * 8] = piece.biome
        rl[y0 * 8 : y1 * 8, x0 * 8 : x1 * 8] = piece.river_level
    # 4. Chunks kept aside earlier, coming back into the window: they replace what was generated there
    back = []
    for c, (glo, span, saved, words) in list(w.stash.items()):
        lo = glo - np.array([*nob, 0])
        if lo[0] >= 0 and lo[1] >= 0 and lo[0] + span[0] <= bx and lo[1] + span[1] <= by:
            s2 = saved.copy()
            st = s2 >= 0
            s2[st] = slots.take(int(st.sum()))
            back.append((c, lo.astype(np.int32), span, s2, words))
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
    # 6. The world's frame: its corner in the land, its maps
    w.config = replace(cfg, origin=(float(nob[0] * 8 * vs), float(nob[1] * 8 * vs)))
    w.heightmap, w.biome, w.river_level = hm, bm, rl
    w.flow = np.zeros_like(hm)
    w.undo_stack.clear()
    w.redo_stack.clear()
    w._far = None
    w.version += 1
    # 7. What rides on the world follows
    for part in (w.objects, w.water, w.weather, w.light, w.gi):
        if part is not None and hasattr(part, "shift"):
            part.shift(sx * 8, sy * 8)
    return np.array([sx * 8 * vs, sy * 8 * vs, 0.0])


class Streamer:
    """Keeps the player near the middle of `world`: when they are a chunk away from it, the world moves a chunk (along
    one axis per frame). The strips a move will bring are made ahead, a piece per frame, while the player nears the
    edge of the middle (no stall at the move).

        streamer = Streamer(world)
        offset = streamer.follow(player_position)   # each frame; non-zero: move the player and camera by −offset"""

    def __init__(self, world, *, chunk: int = CHUNK, room: float = 1.35) -> None:
        self.world, self.chunk = world, chunk
        self.ready: dict = {}
        self.moves = 0
        # Room for the land met on the way (more bricks in the mountains): the store grows once, now, not while playing
        if world.capacity < int(world.stored * room):
            world.stored, stored = int(world.stored * room), world.stored
            world.ensure_capacity()
            world.stored = stored

    def _need(self, pos) -> tuple:
        w = self.world
        size = np.array([w.config.nx, w.config.ny]) * w.config.voxel
        d = np.asarray(pos[:2], float) - size / 2
        step = self.chunk * 8 * w.config.voxel
        return d, step

    def follow(self, pos, *, prefetch: bool = True) -> np.ndarray:
        """`prefetch`: may make a piece ahead this frame (`made` says whether it did)."""
        w = self.world
        self.made = False
        d, step = self._need(pos)
        moves = []
        for ax in np.argsort(-np.abs(d)):
            sign = 1 if d[ax] > 0 else -1
            moves.append(((sign * self.chunk, 0) if ax == 0 else (0, sign * self.chunk), abs(d[ax])))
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
        keys = strips(w, *move)
        offset = w.shift(*move, pieces={k: self.ready[k] for k in keys if k in self.ready})
        # Pieces used are in the world now; those of the land still to come are kept (a move along the other axis)
        for k in keys:
            self.ready.pop(k, None)
        if len(self.ready) > 64:
            self.ready.clear()
        self.moves += 1
        return offset
