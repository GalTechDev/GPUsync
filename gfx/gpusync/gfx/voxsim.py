"""Physics of a voxel world: sand and gravel fall and slide, unsupported blocks collapse, fire spreads, explosions.

    physics = VoxelPhysics(world)       # then every edit of `world` wakes the area around it
    physics.step(dt)                    # each frame
    physics.ignite(centre, radius)      # sets fire to what burns there
    physics.explode(centre, radius)     # a crater, debris, flames; what it leaves unsupported falls

Only active boxes are simulated (`kernels/kvoxsim.py`): a box opens around each edit and closes once nothing has moved
or burnt in it for a second. Flames, smoke and debris are particles of the world's `VoxelWater`."""

from __future__ import annotations

import math

import numpy as np

from .kernels.k3d import upload_i32
from .kernels.kvoxel import vox_edit_alloc, vox_edit_fill
from .kernels.kvoxsim import vs_fall, vs_fire, vs_ignite, vs_loose, vs_snapshot, vs_support
from .voxels import MATERIAL_INDEX, rules

# Margins of a box around an edit (m): sideways, below, above (a tree cut at its foot is 9 m tall); the largest box (m³)
MARGIN_M = (6.4, 2.4, 12.0)
MAX_VOLUME = 19.2**3


class _Box:
    __slots__ = ("lo", "span", "sup", "idle", "pending", "tpl", "cols", "age", "burning", "loose", "loose_hist", "crumble")

    def __init__(self, lo, span):
        self.lo, self.span = np.asarray(lo, np.int32), np.asarray(span, np.int32)
        self.sup = None
        self.idle = 0
        self.pending: list = []
        self.age = 0
        self.burning = True
        self.loose = None
        self.loose_hist: list = []
        self.crumble = False
        shape = (int(span[2]) * 8, int(span[1]) * 8, int(span[0]) * 8)
        self.tpl = np.zeros(shape, np.int32)
        self.cols = np.zeros(shape[1:], np.int32)

    @property
    def voxel_lo(self) -> np.ndarray:
        return (self.lo * 8).astype(np.int32)

    def overlaps(self, lo, span) -> bool:
        return bool(((self.lo < lo + span) & (lo < self.lo + self.span)).all())


class VoxelPhysics:
    """Falls, collapses and fire inside active boxes of a `VoxelWorld`."""

    def __init__(self, world, *, iterations: int = 4, passes: int = 1, max_boxes: int = 6) -> None:
        self.world, self.device = world, world.device
        self.rules_np = rules(world.config.voxel)
        self.rules = upload_i32(self.rules_np, device=self.device)
        self.iterations, self.passes, self.max_boxes = iterations, passes, max_boxes
        self.boxes: list[_Box] = []
        self.frame = 0
        # Fire: mean time before a burning voxel burns out, and before it lights one given neighbour (s)
        self.burn_time, self.spread_time = 7.0, 0.4
        self.sparks = 0.25
        # Loose solids leave as rigid bodies (True) or fall voxel by voxel (False)
        self.rigid = True
        self.bodies: list = []
        self._moved: dict = {}
        # A piece in motion is drawn as a free object (`voxobj.py`: smooth turns, nothing written along its path) and
        # rejoins the world where it comes to rest: whole trees fall as one. Without free objects it is written
        # into the world at each pose (voxel steps), and only small pieces do
        self.smooth = True
        self.max_body_voxels = 60000 if self.smooth else 4000  # larger loose pieces fall voxel by voxel
        self.max_body_size = 18.0 if self.smooth else 3.0  # (m) so do longer ones
        self.max_bodies = 6
        world.physics = self

    # ── Boxes ──

    def activate_bricks(self, lo, span) -> None:
        """Wakes the area around bricks `lo` … `lo + span` (an edit): merged with the boxes it overlaps while the
        union stays small enough, otherwise a box of its own."""
        dims = self.world.dims
        brick = 8 * self.world.config.voxel
        MARGIN = tuple(int(np.ceil(m / brick)) for m in MARGIN_M)
        MAX_BRICKS = int(MAX_VOLUME / brick**3)
        lo, span = np.asarray(lo), np.asarray(span)
        lo2 = np.maximum(lo - np.array([MARGIN[0], MARGIN[0], MARGIN[1]]), 0)
        hi2 = np.minimum(lo + span + np.array([MARGIN[0], MARGIN[0], MARGIN[2]]), dims)
        merged = True
        while merged:
            merged = False
            for box in self.boxes:
                if box.overlaps(lo2, hi2 - lo2):
                    ulo = np.minimum(box.lo, lo2)
                    uhi = np.maximum(box.lo + box.span, hi2)
                    if np.prod(uhi - ulo) <= MAX_BRICKS:
                        self.boxes.remove(box)
                        lo2, hi2 = ulo, uhi
                        merged = True
                        break
        # Too large: trimmed evenly around the edit, the top first
        centre = lo + span / 2.0
        while np.prod(hi2 - lo2) > MAX_BRICKS:
            ext = hi2 - lo2
            axis = 2 if ext[2] > 16 else int(np.argmax(ext[:2]))
            if centre[axis] - lo2[axis] > hi2[axis] - centre[axis]:
                lo2[axis] += 1
            else:
                hi2[axis] -= 1
        span2 = hi2 - lo2
        if (span2 <= 0).any():
            return
        if len(self.boxes) >= self.max_boxes:
            # Out goes the box quiet for the longest
            self.boxes.remove(max(self.boxes, key=lambda b: b.idle))
        # Always (again): an undo may have put air bricks back into a box
        self._store(lo2, span2)
        self.boxes.append(_Box(lo2, span2))

    def activate(self, centre, radius: float) -> None:
        """Wakes the area within `radius` (m) of `centre` (m)."""
        vs = self.world.config.voxel
        c = np.asarray(centre, np.float64) / vs
        lo = np.floor((c - radius / vs) / 8).astype(np.int32)
        hi = np.floor((c + radius / vs) / 8).astype(np.int32)
        lo = np.maximum(lo, 0)
        self.activate_bricks(lo, np.maximum(hi - lo + 1, 1))

    def _store(self, lo, span) -> None:
        """Every brick of the box gets stored voxels (a falling voxel may land in a brick that was air)."""
        w, dev = self.world, self.device
        n = int(np.prod(span))
        before = w.stored
        w.index, w._counter, fresh = vox_edit_alloc(
            np.zeros(n, np.int32), np.asarray(lo, np.int32), np.asarray(span, np.int32), w.dims, 1,
            out=(w.index, w._counter, np.zeros(2 * n, np.int32)), device=dev,
        )  # fmt: skip
        w.stored = int(w._counter.numpy()[0])
        w.ensure_capacity()
        if w.stored > before:
            w.mat = vox_edit_fill(fresh, w.capacity, out=w.mat, device=dev)

    # ── Step ──

    @property
    def active(self) -> bool:
        return bool(self.boxes)

    def step(self, dt: float) -> None:
        """One step of every active box: fire, then the support, the loose pieces leaving as rigid bodies, falls of
        what is granular and slides; then the rigid bodies move."""
        # The bodies leave the world while the boxes work (they would look loose themselves)
        for body in self.bodies:
            body.write(clear=True)
        self._boxes(dt)
        self._step_bodies(dt)

    def _boxes(self, dt: float) -> None:
        if not self.boxes:
            self.frame += 1
            return
        w, dev = self.world, self.device
        water = w.water
        changed = False
        p_out = 1.0 - math.exp(-dt / self.burn_time)
        p_spread = 1.0 - math.exp(-dt / self.spread_time)
        grow = []
        for box in list(self.boxes):
            # What happened in the previous frame (read one frame late: no stall)
            moves, burning, faces = 0, False, 0
            for a in box.pending:
                v = a.numpy()
                moves += int(v[0])
                if len(v) > 1:
                    burning = burning or bool(v[1] & 1)
                    faces |= int(v[1]) >> 1
            box.pending = []
            box.burning = burning or box.age == 0
            if moves:
                changed = True
                # The chunks of the land it covers are changed (kept when the world moves away from them)
                from .voxstream import mark_edited

                mark_edited(w, box.lo, box.span)
            box.idle = 0 if (moves or burning) else box.idle + 1
            if box.idle > 60 and box.age > 2:
                self.boxes.remove(box)
                continue
            if faces:
                grow.append((box, faces))
            box.age += 1
            lo = box.voxel_lo
            snap = vs_snapshot(box.tpl, w.index, w.mat, w.dims, lo, device=dev)
            if box.burning and water is not None:
                fprm = np.array([(self.frame * 104729) & 0xFFFFFF, p_out, p_spread, w.config.voxel, water.pool, self.sparks, 0, 0], np.float32)
                w.mat, moved, water.state, water.counter = vs_fire(
                    snap, w.index, w.dims, lo, self.rules, fprm,
                    out=(w.mat, np.zeros(2, np.int32), water.state, water.counter), device=dev,
                )  # fmt: skip
                box.pending.append(moved)
                snap = vs_snapshot(box.tpl, w.index, w.mat, w.dims, lo, device=dev)
            if box.sup is None:
                box.sup = upload_i32(np.zeros(box.tpl.shape, np.int32), device=dev)
            # Right after the box opened (an edit): enough iterations for the support to reach across the whole box
            # at once (a cut tree is known loose in one go, not bit by bit); after moves, a few more
            n_it = self.iterations * (3 if moves else 1)
            if box.age <= 2:
                n_it = max(n_it, int(max(box.tpl.shape) * 0.75))
            for _ in range(n_it):
                box.sup = vs_support(snap, box.sup, self.rules, lo, device=dev)
            if self.rigid:
                # Loose solids, once their count has settled
                count = int(box.loose.numpy()[0]) if box.loose is not None else 0
                box.loose_hist = (box.loose_hist + [count])[-3:]
                if count > 0 and len(box.loose_hist) == 3 and len(set(box.loose_hist)) == 1:
                    self._extract(box, snap)
                    box.loose_hist = []
                    snap = vs_snapshot(box.tpl, w.index, w.mat, w.dims, lo, device=dev)
                    changed = True
                box.loose = vs_loose(snap, box.sup, self.rules, device=dev)
            for k in range(self.passes):
                if k:
                    snap = vs_snapshot(box.tpl, w.index, w.mat, w.dims, lo, device=dev)
                q = self.frame * self.passes + k
                axis, sign = [(0, 1), (1, 1), (0, -1), (1, -1)][q % 4]
                for mode in (0, 1):
                    if mode:
                        snap = vs_snapshot(box.tpl, w.index, w.mat, w.dims, lo, device=dev)
                    prm = np.array([axis, sign, (self.frame * 7919 + k * 31) & 0xFFFFFF, (q // 4) % 2, mode, int(self.rigid and not box.crumble), 0, 0], np.int32)
                    w.mat, box.sup, moved = vs_fall(box.cols, snap, w.index, w.dims, lo, self.rules, prm,
                                                    out=(w.mat, box.sup, np.zeros(1, np.int32)), device=dev)  # fmt: skip
                    box.pending.append(moved)
        # Fire at the edge of a box: open the area beyond that face
        for box, faces in grow:
            for f in range(6):
                if faces & (1 << f):
                    axis, side = f // 2, f % 2
                    lo, span = box.lo.copy(), box.span.copy()
                    if side:
                        lo[axis] = box.lo[axis] + box.span[axis] - 1
                    else:
                        lo[axis] = max(box.lo[axis] - 1, 0)
                    span[axis] = 1
                    if (lo < self.world.dims).all():
                        self.activate_bricks(lo, span)
        if changed:
            w.version += 1
            if w.weather is not None:
                w.weather.tops_changed()
            if water is not None:
                water.ground_changed()
        self.frame += 1

    # ── Rigid bodies ──

    def _extract(self, box, snap) -> None:
        """The loose solids of a box (read back), grouped into connected pieces: each leaves the world as a rigid body
        (a few voxels: as debris)."""
        from .voxbody import RigidBody, components
        from .voxels import MATERIALS

        w = self.world
        s = snap.numpy()
        sup = box.sup.numpy()
        kinds = self.rules_np[:, 0]
        solid = (s != 0) & (kinds[s] != 2)
        loose = solid & (sup >= 255)
        if not loose.any():
            return
        # The piece: the loose voxels and the solid ones joined to them whose support is far from the ground (they
        # are on their way to being found loose too)
        candidate = loose
        zz, yy, xx = np.nonzero(candidate)
        lo = box.voxel_lo
        cells = np.stack([xx, yy, zz], 1) + lo
        flag = loose[zz, yy, xx]
        density = np.array([m.density for m in MATERIALS] + [2000.0] * (256 - len(MATERIALS)))
        parts = []
        for part in components(cells, gap=3):
            rel = part - lo
            if loose[rel[:, 2], rel[:, 1], rel[:, 0]].any():
                parts.append(part)
        del flag
        # What comes loose together leaves together: the pieces of a cut tree (trunk, limbs, tufts of leaves a few
        # voxels from their twigs) make one body; crumbs fall as debris
        big = [p_ for p_ in parts if len(p_) >= 12]
        small = [p_ for p_ in parts if len(p_) < 12]
        total = sum(len(p_) for p_ in big)
        extent = 0.0
        if big:
            allc = np.concatenate(big)
            extent = float((allc.max(0) - allc.min(0)).max()) * w.config.voxel
        if total > self.max_body_voxels or extent > self.max_body_size:
            # Too large for a rigid body (a whole tree): this box lets its loose solids fall voxel by voxel
            box.crumble = True
            return
        parts = ([np.concatenate(big)] if big else []) + small
        for part in parts:
            # A piece that already moved twice near here stays as it lies (no endless jostling)
            key = tuple((part.mean(0) // 16).astype(int))
            moved = self._moved.get(key, 0)
            if moved >= 2 and len(part) >= 12:
                continue
            self._moved[key] = moved + 1
            mats = s[part[:, 2] - lo[2], part[:, 1] - lo[1], part[:, 0] - lo[0]]
            # Out of the world first (the body is written back at its own pose)
            block_lo = part.min(0)
            size = part.max(0) - block_lo + 1
            grid = np.zeros(size[::-1], np.int32)
            rel = part - block_lo
            grid[rel[:, 2], rel[:, 1], rel[:, 0]] = mats
            w.clear_voxels(block_lo, grid)
            foliage_only = ((self.rules_np[mats, 4] == 0) | ((mats >= 30) & (mats <= 37))).all()
            if len(part) < 12 or (foliage_only and len(part) < 400) or len(self.bodies) >= self.max_bodies:
                # Too small (or too many bodies): debris
                if w.water is not None:
                    vs = w.config.voxel
                    rows = np.zeros((len(part), 8), np.float32)
                    rows[:, 0:3] = (part + 0.5) * vs
                    rows[:, 5] = -0.5
                    rows[:, 6] = 3.0
                    rows[:, 7] = -mats
                    w.water._pending.append(rows)
                continue
            body = RigidBody(w, part, mats, density[mats])
            # The cut gives way: a slight turn about a horizontal axis (a balanced trunk on its stump still topples)
            a = np.random.default_rng(self.frame + len(part)).uniform(0, 2 * np.pi)
            # (a tall piece, a felled tree, toward the side its weight leans to, harder: it falls rather than stands)
            base = (part[part[:, 2] <= part[:, 2].min() + 2].mean(0) + 0.5) * w.config.voxel
            lean = body.com[:2] - base[:2]
            if np.linalg.norm(lean) > 0.05:
                a = float(np.arctan2(lean[1], lean[0]))
            tall = (part[:, 2].max() - part[:, 2].min()) * w.config.voxel > 3.0
            # (turning toward +x is a spin about +y)
            body.w = np.array([-np.sin(a), np.cos(a), 0.0]) * (0.9 if tall else 0.25)
            if not self._drawn(body):
                body.write()
            self.bodies.append(body)

    def _step_bodies(self, dt: float) -> None:
        if not self.bodies:
            return
        from .voxels import MATERIALS, SOLID

        # What stops a falling piece: not the foliage of the trees around (a felled crown sweeps through it)
        stops = SOLID & ~np.array([i < len(MATERIALS) and ("leaves" in MATERIALS[i].name or "needles" in MATERIALS[i].name) for i in range(256)])
        w = self.world
        vs = w.config.voxel
        for body in list(self.bodies):
            if not body.inside:
                self.bodies.remove(body)
                continue
            # The world around the body (its box, swept by its motion this frame)
            prm, lo, hi = body._params(body.R, body.com, False)
            reach = int(np.ceil((np.linalg.norm(body.v) * dt + 0.3) / vs))
            lo = np.maximum(lo - reach, 0)
            hi = np.minimum(hi + reach, w.dims * 8)
            block = w.probe(lo, tuple((hi - lo)[::-1]))
            body.step(dt, stops[block], lo)
            if body.asleep:
                body.settle(stops[block], lo)
            drawn = body.model is not None and not body.asleep
            if not drawn:
                body.write()
            if body.asleep or body.com[2] < -2.0:
                self.bodies.remove(body)
                # At rest: it is part of the world again; wake the area (what it lies on may give way)
                self.activate(body.com, 1.0)
        self._show_bodies()
        w.version += 1
        if w.water is not None:
            # Bodies in motion move the ground of the water without taking its volume away
            w.water.ground_changed(displace=False)

    def _drawn(self, body) -> bool:
        """Whether `body` is drawn as a free object while it moves (else written into the world at each pose)."""
        if not self.smooth:
            return False
        w = self.world
        if getattr(w, "objects", None) is None:
            from .voxobj import VoxelObjects

            w.objects = VoxelObjects(w)
        return body.pose(w.objects) is not None

    def _show_bodies(self) -> None:
        objs = getattr(self.world, "objects", None)
        if objs is None:
            return
        objs.bodies = [p for p in (b.pose(objs) for b in self.bodies if b.model is not None) if p is not None]
        if not self.bodies:
            objs.clear_passing()

    def settle_all(self) -> None:
        """Every body in flight rejoins the world where it is (before a save or an undo snapshot)."""
        for body in self.bodies:
            body.write(clear=True)
            body.write()
        self.bodies.clear()
        self._show_bodies()

    # ── Actions ──

    def ignite(self, centre, radius: float = 0.3, chance: float = 1.0) -> None:
        """Sets fire to the flammable voxels within `radius` (m) of `centre` (m)."""
        self.activate(centre, radius + 0.5)
        w, vs = self.world, self.world.config.voxel
        box = self.boxes[-1] if self.boxes else None
        for b in self.boxes:
            c = np.asarray(centre) / vs / 8
            if ((b.lo <= c) & (c < b.lo + b.span)).all():
                box = b
        if box is None:
            return
        lo = box.voxel_lo
        snap = vs_snapshot(box.tpl, w.index, w.mat, w.dims, lo, device=self.device)
        prm = np.array([*(np.asarray(centre) / vs), radius / vs, chance, self.frame * 31 + 7, 0, 0], np.float32)
        w.mat = vs_ignite(snap, w.index, w.dims, lo, self.rules, prm, out=w.mat, device=self.device)
        box.idle = 0
        box.burning = True

    def explode(self, centre, radius: float = 1.5, *, debris: int = 500, seed: int | None = None) -> None:
        """A blast: the voxels within `radius` (m) thrown as debris, flames and smoke, fire set to what burns around;
        the area is woken, so what is left unsupported falls."""
        w, vs = self.world, self.world.config.voxel
        rng = np.random.default_rng(self.frame if seed is None else seed)
        c = np.asarray(centre, np.float64)
        r = radius / vs
        o = np.floor(c / vs - r).astype(int)
        size = int(2 * r) + 2
        block = w.probe(o, (size, size, size))  # (z, y, x)
        zz, yy, xx = np.nonzero(block)
        pos = (np.stack([xx, yy, zz], 1) + o + 0.5) * vs
        inside = np.linalg.norm(pos - c, axis=1) <= radius
        pos, mats = pos[inside], block[zz, yy, xx][inside]
        rows = []
        if len(pos):
            pick = rng.choice(len(pos), size=min(debris, len(pos)), replace=False)
            p, m = pos[pick], mats[pick]
            d = p - c
            d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-6
            d[:, 2] = np.abs(d[:, 2]) + 0.6
            v = d * rng.uniform(4.0, 11.0, (len(p), 1)) * min(radius, 3.0) / 1.5
            r8 = np.zeros((len(p), 8), np.float32)
            r8[:, 0:3], r8[:, 3:6], r8[:, 6], r8[:, 7] = p, v, rng.uniform(2.0, 5.0, len(p)), -m
            rows.append(r8)
        # Fireball and smoke
        n = 260
        d = rng.normal(0.0, 1.0, (n, 3))
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        d[:, 2] = np.abs(d[:, 2])
        f8 = np.zeros((n, 8), np.float32)
        f8[:, 0:3] = c + d * radius * rng.uniform(0.2, 0.9, (n, 1))
        f8[:, 3:6] = d * rng.uniform(1.0, 5.0, (n, 1))
        smoke = rng.random(n) < 0.45
        f8[:, 6] = np.where(smoke, rng.uniform(3.0, 6.0, n), rng.uniform(0.3, 0.9, n))
        f8[:, 7] = np.where(smoke, -251.0, -250.0)
        rows.append(f8)
        w.edit_sphere(c, radius, 0)
        if w.water is not None:
            w.water._pending.extend(rows)
            depth, level = w.water.depth_at(c[0], c[1])
            if depth > 0.05 and level > c[2] - radius:
                w.water.splash((c[0], c[1], level), 2.5, count=600)
        self.activate(c, radius + 2.0)
        self.ignite(c, radius + 0.8, chance=0.35)
