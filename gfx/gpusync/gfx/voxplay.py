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

    def assign(self, material: int) -> None:
        """Puts `material` in the selected slot of the hotbar."""
        self.slots[self.selected] = int(material)


def mining_time(material: int, voxels: int, *, creative: bool = False) -> float:
    """Seconds of digging for `voxels` of `material` (a ball of 40 cm of stone, about 270 voxels of 10 cm, about
    0.8 s)."""
    if creative:
        return 0.0
    return 0.006 * MATERIALS[material].hardness * max(voxels, 1) ** 0.8


@dataclass
class Vitals:
    """Health and air of the player in survival."""

    health: float = 20.0
    air: float = 15.0  # seconds of breath
    max_health: float = 20.0
    max_air: float = 15.0
    regen: float = 0.25  # health per second when not hurt for a while
    calm: float = 0.0

    def update(self, dt: float, *, under_water: bool) -> None:
        if under_water:
            self.air = max(self.air - dt, 0.0)
            if self.air <= 0.0:
                self.hurt(1.0 * dt)
        else:
            self.air = min(self.air + 4.0 * dt, self.max_air)
        self.calm += dt
        if self.calm > 5.0:
            self.health = min(self.health + self.regen * dt, self.max_health)

    def land(self, speed: float) -> float:
        """A landing at `speed` m/s (downward): damage from 8 m/s (a fall of about 3 m). Returns the damage."""
        dmg = max(speed - 8.0, 0.0) * 1.5
        if dmg:
            self.hurt(dmg)
        return dmg

    def hurt(self, amount: float) -> None:
        self.health = max(self.health - amount, 0.0)
        self.calm = 0.0

    @property
    def dead(self) -> bool:
        return self.health <= 0.0

    def respawn(self) -> None:
        self.health, self.air, self.calm = self.max_health, self.max_air, 0.0
