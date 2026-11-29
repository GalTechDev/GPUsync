"""Rules of play over a voxel world: inventory, creative and survival modes.

    inv = Inventory(creative=False)
    inv.collect(world.probe(...))            # what a dig removed goes into the bag
    if inv.take(material, n): world.edit(...)
    body = Vitals()
    body.update(dt, under_water=..., landed_speed=...)

Creative: every material, without counting; flying allowed; digging at once. Survival: the bag counts what was dug,
building spends it; digging takes the time of the material's hardness; falls hurt; under water the air runs out;
at zero health, back to the spawn point."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .voxels import MATERIAL_INDEX, MATERIALS

HOTBAR = ("stone", "dirt", "grass", "sand", "planks", "brick", "glass", "cobblestone", "wood", "lamp")


@dataclass
class Inventory:
    """A bag of materials (counts in voxels) and a hotbar of ten slots pointing into it."""

    creative: bool = True
    counts: dict = field(default_factory=dict)
    slots: list = field(default_factory=lambda: [MATERIAL_INDEX[n] for n in HOTBAR])
    selected: int = 0
    tools: set = field(default_factory=set)  # names of the tools owned (`TOOLS`)

    @property
    def material(self) -> int:
        return self.slots[self.selected]

    def count(self, material: int) -> int | None:
        """Voxels in the bag (None: unlimited, creative)."""
        return None if self.creative else int(self.counts.get(material, 0))

    def collect(self, removed: np.ndarray) -> dict:
        """Puts the solid voxels of `removed` (materials) into the bag; returns what came in. Burning voxels give
        their charcoal or nothing; air is skipped."""
        got = {}
        if self.creative:
            return got
        ids, n = np.unique(np.asarray(removed).ravel(), return_counts=True)
        for m, k in zip(ids.tolist(), n.tolist()):
            if m == 0 or m >= len(MATERIALS) or MATERIALS[m].burning:
                continue
            self.counts[m] = self.counts.get(m, 0) + k
            got[m] = k
        return got

    def take(self, material: int, n: int) -> bool:
        """Spends `n` voxels of `material`; False (nothing spent) if the bag holds fewer."""
        if self.creative:
            return True
        have = self.counts.get(material, 0)
        if have < n:
            return False
        self.counts[material] = have - n
        return True

    def craft(self, recipe: "Recipe", times: int = 1) -> int:
        """Makes `recipe` up to `times` times from what the bag holds (any of its alternative inputs, the most
        plentiful first); returns how many times it was made. In creative, nothing to make."""
        if self.creative:
            return 0
        made = 0
        for _ in range(times):
            use = []
            for names, n in recipe.inputs:
                options = sorted((MATERIAL_INDEX[x] for x in names), key=lambda m: -self.counts.get(m, 0))
                if self.counts.get(options[0], 0) < n:
                    break
                use.append((options[0], n))
            else:
                if recipe.tool and recipe.output in self.tools:
                    break
                for m, n in use:
                    self.counts[m] -= n
                if recipe.tool:
                    self.tools.add(recipe.output)
                else:
                    out = MATERIAL_INDEX[recipe.output]
                    self.counts[out] = self.counts.get(out, 0) + recipe.count
                made += 1
                continue
            break
        return made

    def can_craft(self, recipe: "Recipe") -> int:
        """How many times `recipe` could be made now (a tool: once, if not owned yet)."""
        if self.creative or (recipe.tool and recipe.output in self.tools):
            return 0
        k = 10**9
        for names, n in recipe.inputs:
            k = min(k, sum(self.counts.get(MATERIAL_INDEX[x], 0) for x in names) // n)  # (its alternatives one after another)
        return int(k)

    def assign(self, material: int) -> None:
        """Puts `material` in the selected slot of the hotbar."""
        self.slots[self.selected] = int(material)


@dataclass(frozen=True)
class Recipe:
    """`inputs`: (alternative materials, voxels) each; makes `count` voxels of `output`."""

    output: str
    count: int
    inputs: tuple
    tool: bool = False  # makes a tool (kept once, not voxels)


LOGS = ("wood", "beech bark", "birch bark", "pine bark", "dead wood")
# What the bag can turn into building material (voxels in, voxels out)
RECIPES = (
    Recipe("planks", 2, ((LOGS, 1),)),  # a log sawn into boards
    Recipe("cobblestone", 1, ((("stone", "granite", "basalt"), 1),)),
    Recipe("glass", 1, ((("sand",), 2),)),  # sand melted
    Recipe("brick", 1, ((("clay",), 2),)),  # clay fired
    Recipe("lamp", 2, ((("glass",), 2), (("coal ore", "charcoal"), 1))),
    Recipe("charcoal", 1, ((LOGS, 2),)),
    # Tools: made once, they speed up digging (the best one owned counts)
    Recipe("wood pickaxe", 1, ((("planks",), 30),), tool=True),
    Recipe("stone pickaxe", 1, ((("planks",), 20), (("cobblestone",), 40)), tool=True),
    Recipe("axe", 1, ((("planks",), 20), (("cobblestone",), 20)), tool=True),
)
# How much faster each tool digs, and what (rock: hardness from 1; wood: barks, logs, planks)
TOOLS = {"wood pickaxe": ("rock", 0.6), "stone pickaxe": ("rock", 0.35), "axe": ("wood", 0.35)}


def mining_time(material: int, voxels: int, *, creative: bool = False, tools=()) -> float:
    """Seconds of digging for `voxels` of `material` (a ball of 40 cm of stone, about 270 voxels of 10 cm, about
    0.8 s), faster with the best of `tools` (names, `TOOLS`) for it."""
    if creative:
        return 0.0
    m = MATERIALS[material]
    kind = "wood" if (m.name in LOGS or m.name == "planks") else ("rock" if m.hardness >= 1.0 else None)
    k = min([f for t, (what, f) in TOOLS.items() if t in tools and what == kind] + [1.0])
    return 0.006 * m.hardness * max(voxels, 1) ** 0.8 * k


@dataclass
class Vitals:
    """Health, air and food of the player in survival. Food runs down with the time of the game (a full belly
    lasts about a day); empty, health goes; well fed, health comes back."""

    health: float = 20.0
    air: float = 15.0  # seconds of breath
    food: float = 20.0
    max_health: float = 20.0
    max_air: float = 15.0
    max_food: float = 20.0
    regen: float = 0.25  # health per second when not hurt for a while
    calm: float = 0.0
    hunger: float = 20.0 / 86400.0  # food spent per second of game (a day)

    def update(self, dt: float, *, under_water: bool, game: float = 0.0) -> None:
        """`dt` real seconds; `game`: seconds of game time that passed (the day's pace: hunger)."""
        self.food = max(self.food - self.hunger * game, 0.0)
        if self.food <= 0.0:
            self.hurt(0.25 * dt)
        if under_water:
            self.air = max(self.air - dt, 0.0)
            if self.air <= 0.0:
                self.hurt(1.0 * dt)
        else:
            self.air = min(self.air + 4.0 * dt, self.max_air)
        self.calm += dt
        if self.calm > 5.0 and self.food > 0.3 * self.max_food:
            self.health = min(self.health + self.regen * dt, self.max_health)

    def land(self, speed: float) -> float:
        """A landing at `speed` m/s (downward): damage from 8 m/s (a fall of about 3 m). Returns the damage."""
        dmg = max(speed - 8.0, 0.0) * 1.5
        if dmg:
            self.hurt(dmg)
        return dmg

    def eat(self, amount: float) -> float:
        """Food eaten (points; a full belly is `max_food`): what it took."""
        took = min(amount, self.max_food - self.food)
        self.food += took
        return took

    def hurt(self, amount: float) -> None:
        self.health = max(self.health - amount, 0.0)
        self.calm = 0.0

    @property
    def dead(self) -> bool:
        return self.health <= 0.0

    def respawn(self) -> None:
        self.health, self.air, self.calm, self.food = self.max_health, self.max_air, 0.0, self.max_food


WOOD = ("wood", "beech bark", "birch bark", "pine bark", "dead wood")
FOLIAGE = ("leaves", "pine needles", "bush leaves", "beech leaves", "birch leaves", "poplar leaves", "spruce needles")


def harvest(world, voxel, *, reach: int = 60, limit: int = 40000):
    """Takes a piece of wood lying in the world (a felled tree, a log, a stump, a branch) whole: the wood and leaves
    joined to the voxel `voxel` (26-neighbours, within `reach` voxels), if it is not a standing tree (its bark rises
    less than 1.5 m: a standing one is felled first, by digging its trunk, and falls). Returns the materials taken
    (to put in the bag), or None if there is nothing to take there."""
    from collections import deque

    from .voxels import MATERIAL_INDEX

    tree = np.zeros(256, bool)
    tree[[MATERIAL_INDEX[n] for n in WOOD + FOLIAGE]] = True
    bark = np.zeros(256, bool)
    bark[[MATERIAL_INDEX[n] for n in WOOD]] = True
    v = np.asarray(voxel, int)
    lo = np.maximum(v - np.array([reach, reach, reach]), 0)
    hi = np.minimum(v + np.array([reach, reach, reach]) + 1, world.dims * 8)
    block = world.probe(lo, tuple((hi - lo)[::-1]))
    s = tuple((v - lo)[::-1])
    if not bark[block[s]]:
        return None
    mask = tree[block]
    seen = np.zeros_like(mask)
    seen[s] = True
    queue = deque([s])
    Z, Y, X = mask.shape
    n = 1
    while queue and n < limit:
        z, y, x = queue.popleft()
        for dz in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    a, b, c = z + dz, y + dy, x + dx
                    if 0 <= a < Z and 0 <= b < Y and 0 <= c < X and mask[a, b, c] and not seen[a, b, c]:
                        seen[a, b, c] = True
                        queue.append((a, b, c))
                        n += 1
    zs = np.nonzero(seen & bark[block])[0]
    if len(zs) == 0 or (zs.max() - zs.min() + 1) * world.config.voxel > 1.5:
        return None  # a standing tree (or too big to take at once)
    taken = block[seen]
    world.clear_voxels(lo, np.where(seen, block, 0))
    blo = lo // 8
    world._changed(blo, (hi - 1) // 8 - blo + 1)
    return taken
