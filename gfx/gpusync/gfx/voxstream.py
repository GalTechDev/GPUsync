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

import time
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
    from .voxtrees import finish

    return finish(piece_steps(world, key))


def piece_steps(world, key):
    """`make_piece` as a generator: each `next` does a short part of the work, and it yields what the next is ("gpu"
    or None: see `VoxelWorld.generate_steps`); returns the piece."""
    from .voxels import VoxelWorld

    x0, y0, z0, x1, y1, z1 = key
    cfg, vs = world.config, world.config.voxel
    yield "gpu"
    piece = VoxelWorld(replace(cfg, nx=(x1 - x0) * 8, ny=(y1 - y0) * 8, nz=(z1 - z0) * 8, origin=(float(x0 * 8 * vs), float(y0 * 8 * vs)),
                               floor=float(z0 * 8 * vs), headroom=0.0), device=world.device, generate=False)  # fmt: skip
    yield from piece.generate_steps()
    yield "gpu"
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
    flat0 = w.index_host()
    idx = flat0.reshape(bz, by, bx)
    new = _move(idx, sx, sy, -1, sz)
    holes = getattr(w, "_holes", None)
    if holes is not None and holes[0] is flat0:
        # The index has not changed since the last move: the slots free then, and those of the bricks leaving now
        ax, s_ = (2, sx) if sx else (1, sy) if sy else (0, sz)
        n_ = idx.shape[ax]
        cut = [slice(None)] * 3
        cut[ax] = slice(0, n_) if abs(s_) >= n_ else slice(0, s_) if s_ > 0 else slice(n_ + s_, n_)
        gone = idx[tuple(cut)]
        free = np.sort(np.concatenate([holes[1], gone[gone >= 0]]))
    else:
        in_use = np.zeros(max(w.stored, 1), bool)
        in_use[new[new >= 0]] = True
        free = np.flatnonzero(~in_use[: w.stored])
    slots = _Slots(free, w.stored)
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
    flat = np.ascontiguousarray(new.reshape(-1), np.int32)
    w.index = upload_i32(flat, device=dev)
    w._index_np = flat
    w._holes = (flat, slots.free[slots.used :])  # (slots still free, while the index stays as it is)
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
    away from it, the world moves a chunk (one axis per frame). The pieces a move will bring are made ahead while the
    player nears it, a few milliseconds of work a frame (`budget`, s; more when a move nears and they are not made),
    so that neither the frames before the move nor the move itself stall.

        streamer = Streamer(world)
        offset = streamer.follow(player_position)   # each frame; non-zero: move the player and camera by −offset

    Or the work apart from the moves, where it costs least: `follow(pos, prefetch=False)`, then `work(reads=False)`
    while the GPU draws the frame (the steps of the CPU alone: trees, lakes), `work()` once it is drawn (the steps
    that launch or read back)."""

    AHEAD = 0.1  # pieces of a move are made from this share of a chunk away from the middle along its axis
    KEEP = 3.0  # s: ... while the player went that way along it lately (not for a side they stand still near)
    HURRY = 0.010  # s: most work a frame when a move nears and its pieces are not all made
    JOBS = 3  # pieces made at once (one waits on the GPU, another goes on)

    def __init__(self, world, *, chunk: int = CHUNK, room: float = 1.35, height: float = 0.45, budget: float = 0.003) -> None:
        self.world, self.chunk, self.height, self.budget = world, chunk, height, budget
        self.ready: dict = {}
        self.jobs: dict = {}  # key: [steps, next step is the GPU's, seconds spent] of the pieces being made
        self.wanted: list = []  # keys of the pieces the next moves bring, most needed first
        self.hurry = budget  # this frame's budget (s)
        self.made = False  # worked on pieces in the last `follow` / `work`
        self.spent = 0.0  # ... for so long (s)
        self._last_d = None
        self._going = np.full(3, -1e9)  # when the player last went away from the middle along each axis (s)
        self._speed = np.zeros(3)  # how far they go away from it a frame along each axis (m, eased)
        self._piece_s = 0.015  # time to make a piece (s, eased)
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

    def _step(self, key) -> None:
        job = self.jobs[key]
        ts = time.perf_counter()
        try:
            job[1] = next(job[0]) == "gpu"
        except StopIteration as done:
            self.ready[key] = done.value
            del self.jobs[key]
            self._piece_s += (job[2] + time.perf_counter() - ts - self._piece_s) * 0.2
            return
        job[2] += time.perf_counter() - ts

    def work(self, budget: float | None = None, *, reads: bool = True, t0: float | None = None, least: bool = False) -> float:
        """Makes pieces of those wanted for `budget` seconds (None: this frame's, `hurry`); `reads`: also the steps that
        launch or read back from the GPU (False: only those of the CPU alone); `least`: one step at least, whatever
        the budget. Returns the time spent (s)."""
        t0 = time.perf_counter() if t0 is None else t0
        budget = self.hurry if budget is None else budget
        # (a move a few frames away with its pieces not made: every step now, the GPU's too)
        reads = reads or self.hurry >= self.HURRY
        if reads and least:
            # Each piece waiting on a step of the GPU gets it (they are short: a launch, or a read of what was computed
            # since); then the budget
            for key in [k for k, j in self.jobs.items() if j[1]]:
                self.made = True
                self._step(key)
        first = least
        while first or time.perf_counter() - t0 < budget:
            first = False
            key = next((k for k, j in self.jobs.items() if reads or not j[1]), None)
            if key is None and len(self.jobs) < self.JOBS:
                key = next((k for k in self.wanted if k not in self.ready and k not in self.jobs), None)
                if key is not None:
                    self.jobs[key] = [piece_steps(self.world, key), True, 0.0]
                    if not reads:
                        continue  # (its first step is the GPU's)
            if key is None:
                break
            self.made = True
            self._step(key)
        spent = time.perf_counter() - t0
        self.spent += spent
        return spent

    def _finish(self, keys) -> None:
        """The pieces being made that a move needs, finished now."""
        for key in [k for k in self.jobs if k in keys]:
            while key in self.jobs:
                self._step(key)

    def follow(self, pos, *, prefetch: bool = True, budget: float | None = None, move: bool = True) -> np.ndarray:
        """`prefetch`: works on pieces ahead this frame, for `budget` seconds at most (None: the streamer's, more in a
        hurry; `made` says whether it did, `spent` how long it took); `move`: may move the world."""
        t0 = time.perf_counter()
        w = self.world
        self.made = False
        self.spent = 0.0
        d, step = self._need(pos)
        if self._last_d is not None:
            grow = np.abs(d) - np.abs(self._last_d)
            self._going[grow > 1e-4] = t0
            self._speed += (np.clip(grow, 0.0, step) - self._speed) * 0.05
        self._last_d = d
        moves = []
        for ax in np.argsort(-np.abs(d)):
            mv = [0, 0, 0]
            mv[ax] = self.chunk if d[ax] > 0 else -self.chunk
            moves.append((tuple(mv), abs(d[ax]), ax))
        # Pieces made ahead from a little way out of the middle along the axes the player goes along (the nearest
        # move first)
        ahead = [(mv, dist, ax) for mv, dist, ax in moves if dist > self.AHEAD * step and t0 - self._going[ax] < self.KEEP]
        self.wanted = [k for mv, _, _ in ahead for k in strips(w, *mv)]
        self.hurry = self.budget if budget is None else budget
        # Hurry when the next moves near and their pieces are not all made: the work of each, and of those before it,
        # spread over the frames left before it
        left = 0.0
        for mv, dist, ax in ahead:
            keys = strips(w, *mv)
            left += sum(k not in self.ready for k in keys) - 0.5 * sum(k in self.jobs for k in keys)
            frames = max((step - dist) / max(self._speed[ax], 1e-3), 1.0)
            self.hurry = max(self.hurry, min(left * self._piece_s / frames, self.HURRY))
        if prefetch:
            self.work(t0=t0)
        if not move:
            return np.zeros(3)
        move, dist, _ = moves[0]
        if dist < step:
            return np.zeros(3)
        if dist > 2.5 * step:
            # Far from the middle (a jump, a fall from high, a fast flight): the whole way at once along this axis
            # (beyond the world's size, it all comes in anew), not a chunk a frame for seconds
            k = int(dist // step)
            move = tuple(int(m * k) for m in move)
        keys = strips(w, *move)
        self._finish(keys)
        offset = w.shift(*move, pieces={k: self.ready[k] for k in keys if k in self.ready})
        # Pieces used are in the world now; those of the land still to come are kept (a move along another axis)
        for k in keys:
            self.ready.pop(k, None)
        if len(self.ready) > 96:
            self.ready.clear()
        # (what the next moves bring is known again next frame)
        self._last_d = None
        self.wanted = []
        self.moves += 1
        return offset
