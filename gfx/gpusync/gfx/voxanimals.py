"""Animals of a voxel world: wild ones by biome and farm animals (out in the wild too), as free voxel objects.

    herd = Animals(world)                 # uses `world.objects` (free objects), made if missing
    herd.farm(centre)                     # a few farm animals around a place (the garden of a house)
    herd.update(dt, eye)                  # each frame, before rendering: they live, move, and are posed
    herd.shift(dx, dy, dz)                # the world's frame moved through the land (m)

Each animal is six small blocks of voxels (body, head, four legs), each with its own position and rotation: it walks
and turns smoothly, its legs swing around the hips, its head bobs and goes down to graze; it follows the ground
(found on the GPU, `kernels/kanimals.py`), climbs steps of up to half a metre, keeps out of the water, turns away
from walls. Wild animals flee the player (each at its own distance); farm animals only step aside. They appear out
of sight at 45 to 70 m from the camera and go away beyond 80 m, so that about `limit` live around it."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .kernels.kanimals import vox_ground_at
from .voxels import MATERIAL_INDEX as MI
from .voxels import MATERIALS, SOLID


@dataclass(frozen=True)
class Species:
    name: str
    body: tuple  # length, width, height (voxels)
    leg: tuple  # height, thickness (voxels)
    head: tuple  # length, width, height (voxels)
    neck: int  # length of the neck (voxels; 0: the head sits on the front of the body)
    coat: str
    belly: str
    legs: str
    face: str
    walk: float  # m/s
    run: float
    flee: float  # how near the player may come (m; small: farm animals only step aside)
    herd: tuple  # (fewest, most)
    farm: bool = False
    extra: str = ""  # "horns", "antlers", "comb", "ears", "spots", "mane", "hump", "snout", "tail"
    hop: bool = False


SPECIES = [
    Species("sheep", (10, 6, 6), (4, 1), (3, 3, 3), 0, "wool", "wool", "dark wool", "dark wool", 0.6, 2.5, 4.0, (3, 6), True, "tail"),
    Species("cow", (16, 8, 8), (7, 2), (4, 4, 4), 1, "cow hide", "cow hide", "cow hide", "cow hide", 0.7, 2.0, 0.0, (2, 4), True, "horns spots snout tail"),
    Species("pig", (10, 6, 6), (3, 2), (4, 4, 4), 0, "pig skin", "pig skin", "pig skin", "pig skin", 0.6, 2.5, 3.0, (2, 4), True, "snout tail"),
    Species("chicken", (4, 3, 3), (2, 1), (2, 2, 2), 1, "feathers", "feathers", "beak", "feathers", 0.5, 2.0, 4.0, (3, 6), True, "comb tail"),
    Species("horse", (16, 6, 7), (9, 2), (5, 3, 3), 6, "horse coat", "horse coat", "horse coat", "horse coat", 1.2, 6.0, 6.0, (2, 4), True, "mane tail"),
    Species("deer", (12, 5, 6), (8, 1), (4, 3, 3), 3, "deer coat", "pale fur", "deer coat", "deer coat", 1.0, 8.0, 20.0, (2, 5), False, "antlers tail"),
    Species("reindeer", (13, 6, 7), (8, 2), (4, 3, 3), 3, "reindeer coat", "white fur", "reindeer coat", "reindeer coat", 1.0, 6.0, 15.0, (3, 6), False, "antlers tail"),
    Species("rabbit", (4, 3, 3), (1, 1), (2, 2, 2), 0, "rabbit fur", "pale fur", "rabbit fur", "rabbit fur", 0.8, 6.0, 10.0, (1, 3), False, "ears", True),
    Species("fox", (7, 3, 3), (3, 1), (3, 3, 2), 0, "fox fur", "white fur", "mane", "fox fur", 1.0, 6.0, 14.0, (1, 2), False, "snout tail"),
    Species("arctic fox", (7, 3, 3), (3, 1), (3, 3, 2), 0, "white fur", "white fur", "white fur", "white fur", 1.0, 6.0, 14.0, (1, 2), False, "snout tail"),
    Species("goat", (10, 5, 6), (5, 1), (3, 3, 3), 2, "goat coat", "goat coat", "goat coat", "goat coat", 0.8, 4.0, 8.0, (2, 5), True, "horns tail"),
    Species("camel", (16, 7, 7), (12, 2), (4, 3, 3), 7, "camel coat", "camel coat", "camel coat", "camel coat", 1.0, 3.0, 0.0, (1, 3), True, "hump tail"),
    Species("bear", (16, 9, 9), (5, 3), (5, 5, 5), 0, "bear fur", "bear fur", "bear fur", "bear fur", 0.9, 4.0, 8.0, (1, 1), False, "snout"),
    Species("wolf", (10, 4, 5), (5, 1), (3, 3, 3), 1, "wolf fur", "pale fur", "wolf fur", "wolf fur", 1.1, 6.5, 12.0, (2, 4), False, "snout tail"),
]
SPECIES_INDEX = {s.name: i for i, s in enumerate(SPECIES)}

# Who hunts the player at night (`Animals.night`): damage of a bite, how far it smells the player (m)
HUNTERS = {"wolf": (2.0, 22.0), "bear": (4.0, 14.0)}

# Biomes of the world (0 plain, 1 forest, 2 dry, 3 shore, 4 mountain, 5 taiga, 6 river, 7 desert, 8 tundra): who
# lives there, and how often
BIOME_FAUNA = {
    0: {"sheep": 3, "cow": 3, "horse": 2, "pig": 1, "chicken": 1, "rabbit": 3, "fox": 1, "deer": 1},
    1: {"deer": 3, "rabbit": 2, "fox": 2, "pig": 1, "bear": 1, "wolf": 1},
    2: {"goat": 2, "horse": 2, "rabbit": 2, "sheep": 2, "chicken": 1},
    3: {"rabbit": 1, "chicken": 1, "sheep": 1},
    4: {"goat": 4, "sheep": 1, "deer": 1, "wolf": 1},
    5: {"reindeer": 3, "fox": 2, "rabbit": 1, "bear": 1, "wolf": 2},
    6: {"deer": 1, "cow": 1, "rabbit": 1},
    7: {"camel": 3, "goat": 1},
    8: {"reindeer": 3, "arctic fox": 2, "wolf": 1},
}

# What animals stand on: the solid voxels but foliage (they walk under and through it) and bark is a wall
_FOLIAGE = {m.name for m in MATERIALS if "leaves" in m.name or "needles" in m.name}
GROUND = np.array([1 if SOLID[i] and (i >= len(MATERIALS) or MATERIALS[i].name not in _FOLIAGE) else 0 for i in range(256)], np.int32)


def _models(sp: Species, rng: np.random.Generator) -> tuple:
    """Voxels `(z, y, x)` of the body (x forward; its tail at x = 0), the head (with its neck) and a leg; and the
    points where they join: the hips (body), the neck's foot (head, body)."""
    L, W, H = sp.body
    hump = 3 if "hump" in sp.extra else 0
    body = np.zeros((H + hump, W, L + 1), np.uint8)
    body[:H, :, 1:] = MI[sp.coat]
    body[0, 1:-1, 2:-1] = MI[sp.belly]
    # Rounded: the long edges of the back and the corners go
    for z in (H - 1,):
        body[z, 0, :] = 0
        body[z, -1, :] = 0
    for x in (1, L):
        for z in (0, H - 1):
            body[z, :, x] = 0
        body[:, 0, x] = 0
        body[:, -1, x] = 0
    if "spots" in sp.extra:
        for _ in range(5):
            cx, cy, cz = rng.integers(1, L + 1), rng.integers(0, W), rng.integers(1, H)
            r = rng.integers(1, 3)
            sl = (slice(max(cz - r, 0), cz + r), slice(max(cy - r, 0), cy + r + 1), slice(max(cx - r - 1, 1), cx + r + 1))
            body[sl] = np.where(body[sl] != 0, MI["black hide"], 0)
    if hump:
        x0 = L // 3
        body[H : H + hump, 1:-1, x0 : x0 + L // 3] = MI[sp.coat]
        body[H + hump - 1, 1:-1, x0] = 0
        body[H + hump - 1, 1:-1, x0 + L // 3 - 1] = 0
    if "mane" in sp.extra:
        body[H - 1, W // 2, L - 3 : L] = MI["mane"]
    if "tail" in sp.extra:
        tail = MI["mane"] if "mane" in sp.extra else MI[sp.coat]
        top = H - 2
        length = max(2, H // 2)
        if sp.name.endswith("fox"):
            body[top - 1 : top + 1, W // 2, 0] = tail
            body[top - 2, W // 2, 0] = MI["white fur"]
        else:
            body[max(top - length, 0) : top + 1, W // 2, 0] = tail
    # Head and neck: the neck rises from its foot (x = 0 … nt), the head forward at its top
    hl, hw, hh = sp.head
    n = sp.neck
    nt = max(min(hw - 1, 3), 1)
    top_extra = 3
    head = np.zeros((n + hh + top_extra, hw, max(hl, nt)), np.uint8)
    if n:
        head[:n, (hw - nt) // 2 : (hw - nt) // 2 + nt, 0:nt] = MI[sp.coat]
    head[n : n + hh, :, 0:hl] = MI[sp.face]
    if "mane" in sp.extra and n:
        head[1 : n + hh, hw // 2, 0] = MI["mane"]
    if "snout" in sp.extra and hl >= 3:
        head[n : n + max(hh // 2, 1), max(hw // 2 - 1, 0) : hw // 2 + 1, hl - 1] = MI["snout" if sp.name not in ("fox", "arctic fox", "wolf") else "mane"]
    if sp.name == "chicken":
        head[n, :, hl - 1] = MI["beak"]
    if hw >= 3 and hl >= 3:
        head[n + hh - 2, 0, hl - 2] = MI["eye"]
        head[n + hh - 2, hw - 1, hl - 2] = MI["eye"]
    t = n + hh
    if "horns" in sp.extra:
        head[t, 0, 0] = head[t, hw - 1, 0] = MI["horn"]
        head[t + 1, 0, 0] = head[t + 1, hw - 1, 0] = MI["horn"]
    if "antlers" in sp.extra:
        for y in (0, hw - 1):
            head[t : t + 3, y, 0] = MI["horn"]
            head[t + 1, y, 1 % head.shape[2]] = MI["horn"]
            head[t + 2, y, min(2, head.shape[2] - 1)] = MI["horn"]
    if "comb" in sp.extra:
        head[t, hw // 2, :] = MI["comb"]
    if "ears" in sp.extra:
        head[t : t + 2, 0, 0] = MI[sp.coat]
        head[t : t + 2, hw - 1, 0] = MI[sp.coat]
    lh, lt = sp.leg
    leg = np.full((lh, lt, lt), MI[sp.legs], np.uint8)
    if lh >= 4 and sp.legs not in ("beak",):
        leg[0] = MI["hoof"] if not sp.name.endswith("fox") and sp.name not in ("bear", "rabbit") else MI[sp.legs]
    # Joints: hips in the body's frame (x, y at the leg's middle, z = 0), the neck's foot in the head's frame and on
    # the body
    m = lt / 2.0
    xs = (1 + m + (1 if L > 6 else 0), L + 1 - m - (1 if L > 6 else 0))
    ys = (m + (1 if W > 4 else 0), W - m - (1 if W > 4 else 0))
    hips = [(xs[1], ys[0]), (xs[1], ys[1]), (xs[0], ys[0]), (xs[0], ys[1])]  # front left, front right, back left, back right
    if n:
        neck_head = (nt / 2.0, hw / 2.0, 0.0)
        neck_body = (L + 1 - nt / 2.0 - 0.5, W / 2.0, H - 1.5)
    else:
        neck_head = (0.0, hw / 2.0, hh * 0.35)
        neck_body = (L + 0.6, W / 2.0, H * 0.6)
    return body, head, leg, hips, neck_head, neck_body


FINE = 3  # model voxels per voxel of the world (3.3 cm at 10 cm): rounder bodies, finer heads


def _round(block: np.ndarray, region, power: float) -> None:
    """Carves `block` (fine voxels) to a rounded box over `region` (z0, z1, y0, y1, x0, x1, fine voxels): the voxels of
    the region outside |u|^p + |v|^p + |w|^p <= 1 go (p: 2 an ellipsoid, larger a box with round edges)."""
    z0, z1, y0, y1, x0, x1 = region
    zz, yy, xx = np.mgrid[z0:z1, y0:y1, x0:x1]
    u = (xx + 0.5 - (x0 + x1) / 2) / max((x1 - x0) / 2, 1e-6)
    v = (yy + 0.5 - (y0 + y1) / 2) / max((y1 - y0) / 2, 1e-6)
    w = (zz + 0.5 - (z0 + z1) / 2) / max((z1 - z0) / 2, 1e-6)
    out = np.abs(u) ** power + np.abs(v) ** power + np.abs(w) ** power > 1.0
    sub = block[z0:z1, y0:y1, x0:x1]
    sub[out] = 0


def _refine(sp: Species, body: np.ndarray, head: np.ndarray, leg: np.ndarray) -> tuple:
    """The models in voxels FINE times smaller: each voxel split, then the body, the head and the legs rounded."""
    k = FINE
    up = lambda a: np.repeat(np.repeat(np.repeat(a, k, 0), k, 1), k, 2)
    body, head, leg = up(body), up(head), up(leg)
    L, W, H = sp.body
    # The trunk of the body (not the tail at x = 0, nor a hump above it): a rounded box
    _round(body, (0, H * k, 0, W * k, k, (L + 1) * k), 3.2)
    hl, hw, hh = sp.head
    n = sp.neck
    _round(head, (n * k, (n + hh) * k, 0, hw * k, 0, hl * k), 2.6)
    if n:
        nt = max(min(hw - 1, 3), 1)
        y0 = (hw - nt) // 2 * k
        _round(head, (0, n * k + k, y0, y0 + nt * k, 0, nt * k), 2.2)
    # Legs: round, a little thinner toward the foot
    lh, lt = sp.leg
    zz, yy, xx = np.mgrid[0 : lh * k, 0 : lt * k, 0 : lt * k]
    r = lt * k / 2.0
    taper = 0.8 + 0.2 * zz / max(lh * k - 1, 1)
    leg[np.hypot(xx + 0.5 - r, yy + 0.5 - r) > r * taper + 0.35] = 0
    return body, head, leg


def _rz(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _ry(a: float) -> np.ndarray:
    """Turn about the animal's side axis: positive dips the front (x) down."""
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


@dataclass
class Animal:
    species: int
    pos: np.ndarray  # x, y (m, the world's frame), z: the ground under it (m)
    yaw: float
    home: np.ndarray
    models: tuple  # (body, head, leg) model numbers
    joints: tuple
    state: str = "idle"
    timer: float = 0.0
    speed: float = 0.0
    heading: float = 0.0
    phase: float = 0.0
    pitch: float = 0.0
    head_pitch: float = 0.0
    tame: bool = False  # kept (farm animals of the house): does not go away with the distance
    shorn: float = 0.0  # a sheep: seconds until its wool has grown back (0: woolly)
    spent: float = 0.0  # a cow, a goat, a hen: seconds of game until it gives milk or an egg again


class Animals:
    """The animals around the camera (`limit` at most, wild and farm, by biome)."""

    def __init__(self, world, *, limit: int = 24, seed: int = 11) -> None:
        self.world = world
        if getattr(world, "objects", None) is None:
            from .voxobj import VoxelObjects

            world.objects = VoxelObjects(world)
        self.objects = world.objects
        self.limit = limit
        self.rng = np.random.default_rng(seed)
        self.animals: list[Animal] = []
        self._variants: dict = {}  # species → list of (models, joints): a few coats of each
        self._bodies: dict = {}  # body model → its voxels
        self._spawn_clock = 0.0
        self.time_scale = 1.0  # game seconds per second (the day's pace: wool grows back in game time)
        self.night = False  # the hunters hunt (set by the game: at night, in survival)
        self.bites = 0.0  # damage dealt to the player since the game last took it

    # ── Models ──

    def _variant(self, k: int):
        vs = self._variants.setdefault(k, [])
        if len(vs) < (3 if "spots" in SPECIES[k].extra else 1):
            body, head, leg, hips, nh, nb = _models(SPECIES[k], self.rng)
            body, head, leg = _refine(SPECIES[k], body, head, leg)
            o = self.objects
            ids = (o.add_model(body), o.add_model(head), o.add_model(leg))
            self._bodies[ids[0]] = body
            vs.append((ids, (hips, nh, nb)))
        return vs[int(self.rng.integers(len(vs)))]

    def _shorn_models(self, a: Animal) -> tuple:
        """A sheep's body without its fleece (thinner, its skin showing), the same head and legs."""
        key = ("shorn", a.models[0])
        if key not in self._variants:
            o = self.objects
            word, size = o.models[a.models[0]]
            body = self._bodies[a.models[0]].copy()
            # The fleece taken: the wool within a voxel of the world (FINE fine voxels) of the air goes
            wool = body == MI["wool"]
            solid = body != 0
            for _ in range(FINE):
                pad = np.pad(solid, 1)
                inner = pad[2:, 1:-1, 1:-1] & pad[:-2, 1:-1, 1:-1] & pad[1:-1, 2:, 1:-1] & pad[1:-1, :-2, 1:-1] & pad[1:-1, 1:-1, 2:] & pad[1:-1, 1:-1, :-2]
                solid = solid & (inner | ~wool)
            body[wool & ~solid] = 0
            body[body == MI["wool"]] = MI["pale fur"]
            self._variants[key] = o.add_model(body)
        return (self._variants[key], a.models[1], a.models[2])

    # ── The player ──

    def pick(self, eye, direction, reach: float = 4.0) -> Animal | None:
        """The animal the player points at (its body, within `reach` m), nearest first, or None."""
        vs = self.world.config.voxel
        eye = np.asarray(eye, float)
        d = np.asarray(direction, float)
        d = d / (np.linalg.norm(d) + 1e-12)
        best, best_t = None, reach
        for a in self.animals:
            sp = SPECIES[a.species]
            L, W, H = sp.body
            c = np.array([a.pos[0], a.pos[1], a.pos[2] + (sp.leg[0] + H) * 0.5 * vs])  # (legs and body)
            # The body as a box turned with the animal
            ca, sa = math.cos(a.yaw), math.sin(a.yaw)
            rot = np.array([[ca, sa, 0.0], [-sa, ca, 0.0], [0.0, 0.0, 1.0]])
            o = rot @ (eye - c)
            dd = rot @ d
            half = np.array([L, W, H + sp.leg[0]]) * 0.5 * vs + 0.05
            t0, t1 = 0.0, best_t
            for k in range(3):
                if abs(dd[k]) < 1e-9:
                    if abs(o[k]) > half[k]:
                        t0, t1 = 1.0, 0.0
                    continue
                ta, tb = (-half[k] - o[k]) / dd[k], (half[k] - o[k]) / dd[k]
                t0, t1 = max(t0, min(ta, tb)), min(t1, max(ta, tb))
            if t0 <= t1 and t0 < best_t:
                best, best_t = a, t0
        return best

    def shear(self, a: Animal, regrow: float = 300.0) -> int:
        """Shears a woolly sheep: the voxels of wool it gives (0: not a sheep, or shorn already). Its wool grows back
        in `regrow` seconds of game."""
        if SPECIES[a.species].name != "sheep" or a.shorn > 0.0:
            return 0
        a.wool = a.models
        a.models = self._shorn_models(a)
        a.shorn = regrow
        # (startled: a few steps away)
        a.state, a.timer = "walk", 1.5
        a.heading = a.yaw + math.pi
        return 60

    # What the farm animals give: (product, amount: food points), and how long until they give again (game s)
    PRODUCE = {"cow": ("milk", 6.0, 1800.0), "goat": ("milk", 4.0, 1800.0), "chicken": ("egg", 3.0, 900.0)}

    def gather(self, a: Animal) -> tuple:
        """Milks a cow or a goat, takes a hen's egg: (product, food points), or (None, 0) if it has nothing now."""
        p = self.PRODUCE.get(SPECIES[a.species].name)
        if p is None or a.spent > 0.0:
            return None, 0.0
        a.spent = p[2]
        return p[0], p[1]

    # ── The ground ──

    def _ground(self, pts) -> np.ndarray:
        """Tops of the ground (m) under points (x, y m; start z m; span m): -1 none, -2 inside it."""
        w = self.world
        vs = w.config.voxel
        p = np.asarray(pts, np.float32).reshape(-1, 4) / np.float32(vs)
        r = vox_ground_at(np.zeros(len(p), np.float32), p, w.index, w.mat, w.dims, GROUND, device=w.device).numpy()
        return np.where(r >= 0, r * vs, r)

    def _wet(self, x: float, y: float, top: float) -> bool:
        w = self.world
        if top < w.sea_local + 0.05:
            return True
        rl = getattr(w, "river_level", None)
        if rl is None:
            return False
        vs = w.config.voxel
        j, i = int(y / vs), int(x / vs)
        if not (0 <= j < rl.shape[0] and 0 <= i < rl.shape[1]):
            return False
        return bool(rl[j, i] > top + 0.05)

    # ── Life ──

    def add(self, name: str, x: float, y: float, *, tame: bool = False) -> Animal | None:
        """An animal of the species `name` at (x, y) (m), on the ground there (None: no ground, or water)."""
        w = self.world
        hm = getattr(w, "heightmap", None)
        vs = w.config.voxel
        j, i = int(y / vs), int(x / vs)
        start = (float(hm[j, i]) + 4.0) if hm is not None and 0 <= j < hm.shape[0] and 0 <= i < hm.shape[1] else w.config.nz * vs - 0.1
        top = float(self._ground([(x, y, start, 9.0)])[0])
        if top < 0 or self._wet(x, y, top):
            return None
        k = SPECIES_INDEX[name]
        models, joints = self._variant(k)
        a = Animal(k, np.array([x, y, top]), float(self.rng.uniform(0, 2 * math.pi)), np.array([x, y]), models, joints, tame=tame)
        a.heading = a.yaw
        a.timer = float(self.rng.uniform(0.0, 3.0))
        a.phase = float(self.rng.uniform(0.0, 6.28))
        self.animals.append(a)
        return a

    def farm(self, centre, *, inner: float = 4.0, radius: float = 10.0) -> int:
        """Farm animals between `inner` and `radius` (m) of `centre` (m): sheep, chickens, a cow, pigs, a horse.
        Returns how many."""
        n = 0
        for name, count in (("sheep", 3), ("chicken", 4), ("cow", 1), ("pig", 2), ("horse", 1)):
            for _ in range(count):
                for _try in range(8):
                    a = self.rng.uniform(0, 2 * math.pi)
                    r = self.rng.uniform(inner, radius)
                    if self.add(name, centre[0] + r * math.cos(a), centre[1] + r * math.sin(a), tame=True) is not None:
                        n += 1
                        break
        return n

    def _spawn(self, eye, look: float | None) -> None:
        w = self.world
        vs = w.config.voxel
        bm = getattr(w, "biome", None)
        for _try in range(6):
            # Out of sight: behind or to the side of the camera when its heading is known
            a = self.rng.uniform(0, 2 * math.pi) if look is None else look + math.pi + self.rng.uniform(-2.0, 2.0)
            r = self.rng.uniform(45.0, 70.0)
            x, y = eye[0] + r * math.cos(a), eye[1] + r * math.sin(a)
            j, i = int(y / vs), int(x / vs)
            if bm is None or not (0 <= j < bm.shape[0] and 0 <= i < bm.shape[1]):
                continue
            fauna = BIOME_FAUNA.get(int(bm[j, i]) % 9, {})
            if not fauna:
                continue
            names = list(fauna)
            wts = np.array([fauna[s] for s in names], float)
            name = names[int(self.rng.choice(len(names), p=wts / wts.sum()))]
            sp = SPECIES[SPECIES_INDEX[name]]
            count = int(self.rng.integers(sp.herd[0], sp.herd[1] + 1))
            count = min(count, self.limit - len(self.animals))
            made = []
            for _k in range(count * 3):
                if len(made) >= count:
                    break
                px, py = x + self.rng.normal(0.0, 3.0), y + self.rng.normal(0.0, 3.0)
                b = self.add(name, px, py)
                if b is not None:
                    b.home = np.array([x, y])
                    made.append(b)
            if made:
                return

    def update(self, dt: float, eye, look: float | None = None) -> None:
        """`dt` seconds have passed; `eye`: the camera (m, the world's frame), `look`: its heading (radians)."""
        dt = min(max(dt, 0.0), 0.1)
        eye = np.asarray(eye, float)
        # Away: beyond 80 m (the tame ones beyond 300 m), out of the world
        w = self.world
        size = np.array([w.config.nx, w.config.ny]) * w.config.voxel
        keep = []
        for a in self.animals:
            d = math.hypot(a.pos[0] - eye[0], a.pos[1] - eye[1])
            inside = 0.5 < a.pos[0] < size[0] - 0.5 and 0.5 < a.pos[1] < size[1] - 0.5
            if inside and d < (300.0 if a.tame else 80.0):
                keep.append(a)
        self.animals = keep
        self._spawn_clock += dt
        wild = sum(1 for a in self.animals if not a.tame)
        if wild < self.limit and self._spawn_clock > 0.5:
            self._spawn_clock = 0.0
            self._spawn(eye, look)
        if not self.animals:
            self.objects.placed = []
            return
        # Their minds: what each wants to do now
        for a in self.animals:
            if a.spent > 0.0:
                a.spent = max(a.spent - dt * self.time_scale, 0.0)
            if a.shorn > 0.0:
                a.shorn = max(a.shorn - dt * self.time_scale, 0.0)
                if a.shorn == 0.0 and getattr(a, "wool", None) is not None:
                    a.models = a.wool
            sp = SPECIES[a.species]
            a.timer -= dt
            dp = math.hypot(a.pos[0] - eye[0], a.pos[1] - eye[1])
            hunt = HUNTERS.get(sp.name)
            if hunt is not None and self.night and dp < hunt[1] and abs(eye[2] - 1.6 - a.pos[2]) < 3.0:
                # At night the hunters come for the player, and bite within reach (once a second)
                a.state = "chase"
                a.heading = math.atan2(eye[1] - a.pos[1], eye[0] - a.pos[0])
                a.timer = 1.0
                a.bite_wait = max(getattr(a, "bite_wait", 0.0) - dt, 0.0)
                if dp < (sp.body[0] * 0.5 + 6.0) * w.config.voxel and a.bite_wait <= 0.0:
                    self.bites += hunt[0]
                    a.bite_wait = 1.0  # (real seconds)
            elif sp.flee > 0.0 and dp < sp.flee:
                a.state = "flee"
                a.heading = math.atan2(a.pos[1] - eye[1], a.pos[0] - eye[0]) + float(self.rng.normal(0.0, 0.2))
                a.timer = 1.5 if sp.flee > 5.0 else 0.8
            elif a.timer <= 0.0:
                r = self.rng.random()
                if a.state == "flee":
                    a.state = "idle"
                    a.timer = float(self.rng.uniform(1.0, 3.0))
                elif r < 0.35:
                    a.state = "graze"
                    a.timer = float(self.rng.uniform(3.0, 9.0))
                elif r < 0.55:
                    a.state = "idle"
                    a.timer = float(self.rng.uniform(1.0, 4.0))
                else:
                    a.state = "walk"
                    a.timer = float(self.rng.uniform(2.0, 6.0))
                    # Toward somewhere near home (the herd stays together)
                    tx = a.home[0] + self.rng.normal(0.0, 6.0) - a.pos[0]
                    ty = a.home[1] + self.rng.normal(0.0, 6.0) - a.pos[1]
                    a.heading = math.atan2(ty, tx)
        # Where each would go this frame, and the ground there (one call for all)
        vs = w.config.voxel
        pts, steps = [], []
        for a in self.animals:
            sp = SPECIES[a.species]
            want = {"walk": sp.walk, "flee": sp.run, "chase": sp.run * 0.75}.get(a.state, 0.0)
            if a.state == "chase" and math.hypot(a.pos[0] - eye[0], a.pos[1] - eye[1]) < (sp.body[0] * 0.5 + 4.0) * vs:
                want = 0.0  # (close enough: it bites, it does not climb into the player)
            a.speed += (want - a.speed) * min(1.0, dt * (4.0 if a.state == "flee" else 2.0))
            # Turn toward the heading (a few radians a second)
            da = (a.heading - a.yaw + math.pi) % (2 * math.pi) - math.pi
            a.yaw += max(min(da, 3.0 * dt), -3.0 * dt)
            fx, fy = math.cos(a.yaw), math.sin(a.yaw)
            step = a.speed * dt
            nx, ny = a.pos[0] + fx * step, a.pos[1] + fy * step
            reach = (sp.body[0] / 2.0 + 1.0) * vs
            back = (sp.body[0] / 2.0) * vs
            z0 = a.pos[2] + 0.55
            pts += [(nx, ny, z0, 3.0), (nx + fx * reach, ny + fy * reach, z0, 3.0), (nx - fx * back, ny - fy * back, z0, 3.0)]
            steps.append((nx, ny, reach, back))
        # (asked of the GPU one frame in three: reading it back stalls the frame; in between, the last answers)
        self._tick = getattr(self, "_tick", 0) + 1
        cache = getattr(self, "_gcache", {})
        if self._tick % 3 == 0 or any(id(a) not in cache for a in self.animals):
            g = self._ground(pts).reshape(-1, 3)
            self._gcache = {id(a): row for a, row in zip(self.animals, g)}
        else:
            g = np.array([cache[id(a)] for a in self.animals])
        for a, (nx, ny, reach, back), (gc, gf, gb) in zip(self.animals, steps, g):
            sp = SPECIES[a.species]
            inside = 1.0 < nx < size[0] - 1.0 and 1.0 < ny < size[1] - 1.0
            ok = inside and gc >= 0 and gf >= 0 and abs(gc - a.pos[2]) < 0.55 and not self._wet(nx + math.cos(a.yaw) * reach, ny + math.sin(a.yaw) * reach, gf)
            if ok:
                a.pos[0], a.pos[1] = nx, ny
                a.pos[2] += (gc - a.pos[2]) * min(1.0, dt * 10.0)
                if gb >= 0:
                    a.pitch += (-math.atan2(gf - gb, reach + back) - a.pitch) * min(1.0, dt * 6.0)
            else:
                # A wall, a drop, water: turn away and stand a moment
                if gc >= 0 and abs(gc - a.pos[2]) < 0.55:
                    a.pos[2] += (gc - a.pos[2]) * min(1.0, dt * 10.0)
                a.speed = 0.0
                a.heading = a.yaw + float(self.rng.choice([-1.0, 1.0])) * float(self.rng.uniform(1.2, 2.6))
                if a.state != "flee":
                    a.state = "idle"
                    a.timer = float(self.rng.uniform(0.5, 1.5))
            # The gait: the legs' phase moves with the distance walked (a stride of about the legs' length)
            stride = max(sp.leg[0] * vs * 2.2, 0.25)
            a.phase += a.speed * dt / stride * 2.0 * math.pi
            want_head = 1.0 if a.state == "graze" else (-0.15 if a.state == "flee" else 0.0)
            a.head_pitch += (want_head - a.head_pitch) * min(1.0, dt * 3.0)
        self.objects.placed = [p for a in self.animals for p in self._pose(a)]

    def _pose(self, a: Animal) -> list:
        """The six blocks of an animal this frame: (model, corner (voxels), rotation)."""
        sp = SPECIES[a.species]
        vs = self.world.config.voxel
        body_m, head_m, leg_m = a.models
        hips, neck_head, neck_body = a.joints
        L, W, H = sp.body
        lh, lt = sp.leg
        moving = min(a.speed / max(sp.walk, 0.1), 1.0)
        s = math.sin(a.phase)
        bob = (abs(s) * (3.0 if sp.hop else 0.6)) * moving
        rb = _rz(a.yaw) @ _ry(a.pitch)
        # The body stands on its legs: the middle of its bottom over the animal's place
        p = np.array([a.pos[0] / vs, a.pos[1] / vs, a.pos[2] / vs + lh + bob - 0.3])
        pivot = np.array([1.0 + L / 2.0, W / 2.0, 0.0])
        body_corner = p - rb @ pivot
        fs = 1.0 / FINE  # (the models are in finer voxels)
        out = [(body_m, body_corner, rb, fs)]
        # The legs: diagonal pairs swing together (a trot; hoppers move them as one)
        amp = (0.55 if sp.hop else 0.5) * moving
        for k, (hx, hy) in enumerate(hips):
            ph = a.phase + (0.0 if (k in (0, 3) or sp.hop) else math.pi) + (math.pi * 0.5 if sp.hop and k >= 2 else 0.0)
            rl = rb @ _ry(amp * math.sin(ph))
            hip = body_corner + rb @ np.array([hx, hy, 0.5])
            out.append((leg_m, hip - rl @ np.array([lt / 2.0, lt / 2.0, float(lh)]), rl, fs))
        # The head: bobs as it walks, goes down to graze (more for the long necks)
        down = a.head_pitch * (1.25 if sp.neck >= 3 else 0.6)
        nod = 0.06 * math.sin(2.0 * a.phase) * moving + (0.08 * math.sin(a.timer * 3.0) if a.state == "graze" else 0.0)
        rh = rb @ _ry(down + nod)
        neck = body_corner + rb @ np.asarray(neck_body)
        out.append((head_m, neck - rh @ np.asarray(neck_head), rh, fs))
        return out

    def census(self) -> dict:
        """How many of each species are about."""
        out: dict = {}
        for a in self.animals:
            out[SPECIES[a.species].name] = out.get(SPECIES[a.species].name, 0) + 1
        return out

    def shift(self, dx: float, dy: float, dz: float = 0.0) -> None:
        """The world's frame moved by (dx, dy, dz) m through the land: the animals stay where they are in it."""
        d = np.array([dx, dy, dz])
        for a in self.animals:
            a.pos = a.pos - d
            a.home = a.home - d[:2]
