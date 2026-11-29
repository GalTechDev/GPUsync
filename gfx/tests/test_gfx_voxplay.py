"""Tools of the voxel sandbox: brush shapes and modes, copy and paste, inventory and survival rules."""

import numpy as np

from gpusync.gfx.voxels import MATERIAL_INDEX as MI
from gpusync.gfx.voxels import VoxelConfig, VoxelWorld
from gpusync.gfx.voxplay import Inventory, Vitals, mining_time


def flat():
    return VoxelWorld(VoxelConfig(nx=64, ny=64, nz=64, trees=False, caves=0.0, sea_level=-10.0, base_height=2.0, hills=0.0, mountains=0.0))


def test_box_brush_and_modes():
    w = flat()
    gz = w.height(3.2, 3.2)
    w.edit((3.2, 3.2, gz + 0.5), (0.3, 0.3, 0.3), MI["brick"], shape="box")
    blk = w.probe((0, 0, 0), (64, 64, 64))
    assert (blk == MI["brick"]).sum() == 6 * 6 * 6
    # Paint changes only solid voxels: the brick cube and the ground under it, not the air around
    w.edit((3.2, 3.2, gz + 0.5), (1.0, 1.0, 1.0), MI["gold ore"], shape="sphere", mode="paint")
    blk = w.probe((0, 0, 0), (64, 64, 64))
    assert (blk == MI["brick"]).sum() == 0 and (blk == MI["gold ore"]).sum() > 216
    before = (blk != 0).sum()
    # Fill: only the air, solid voxels keep their material
    w.edit((3.2, 3.2, gz + 0.5), (0.5, 0.5, 0.5), MI["glass"], shape="cylinder", mode="fill")
    blk = w.probe((0, 0, 0), (64, 64, 64))
    assert (blk == MI["gold ore"]).sum() > 216 and (blk != 0).sum() > before


def test_copy_paste_and_undo():
    w = flat()
    gz = w.height(1.0, 1.0)
    w.edit((1.0, 1.0, gz + 0.3), (0.2, 0.4, 0.3), MI["planks"], shape="box")
    block = w.copy((0.7, 0.5, gz), (1.3, 1.5, gz + 0.65))
    assert (block == MI["planks"]).sum() == 4 * 8 * 6
    rotated = np.rot90(block, 1, axes=(1, 2))
    w.paste(rotated, (4.0, 4.0, gz))
    pasted = w.copy((4.0, 4.0, gz), (4.0 + 0.1 * rotated.shape[2] - 0.05, 4.0 + 0.1 * rotated.shape[1] - 0.05, gz + 0.65))
    assert (pasted == MI["planks"]).sum() == 4 * 8 * 6
    w.undo()
    again = w.copy((4.0, 4.0, gz), (4.95, 4.95, gz + 0.65))
    assert (again == MI["planks"]).sum() == 0


def test_inventory_counts_in_survival():
    inv = Inventory(creative=False)
    got = inv.collect(np.array([0, 3, 3, 2, MI["burning wood"]]))
    assert got == {3: 2, 2: 1}
    assert inv.take(3, 2) and not inv.take(3, 1)
    assert Inventory(creative=True).take(3, 1000)
    assert mining_time(MI["stone"], 10) > mining_time(MI["sand"], 10) > 0.0
    assert mining_time(MI["stone"], 10, creative=True) == 0.0


def test_vitals_falls_and_drowning():
    v = Vitals()
    assert v.land(6.0) == 0.0
    assert v.land(14.0) > 0.0
    v.respawn()
    for _ in range(40):
        v.update(1.0, under_water=True)
    assert v.dead


def test_harvest_takes_a_log_whole_not_a_standing_trunk():
    from gpusync.gfx.voxplay import harvest

    w = flat()
    gz = w.height(3.2, 3.2)
    w.edit((3.2, 3.2, gz + 0.3), (2.0, 0.25, 0.25), MI["beech bark"], shape="box")
    w.edit((1.0, 1.0, gz + 2.0), (0.2, 0.2, 2.0), MI["wood"], shape="box")
    got = harvest(w, np.array([32, 32, int((gz + 0.3) / 0.1)]))
    assert got is not None and (got == MI["beech bark"]).sum() > 1000
    assert (w.probe((0, 0, 0), (64, 64, 64)) == MI["beech bark"]).sum() == 0
    assert harvest(w, np.array([10, 10, int((gz + 2.0) / 0.1)])) is None
    assert (w.probe((0, 0, 0), (64, 64, 64)) == MI["wood"]).sum() > 0


def test_crafting_turns_the_bag_into_building_material():
    from gpusync.gfx.voxplay import RECIPES, Inventory
    from gpusync.gfx.voxels import MATERIAL_INDEX as MI

    inv = Inventory(creative=False)
    inv.collect(np.array([MI["beech bark"]] * 5 + [MI["pine bark"]] * 2 + [MI["sand"]] * 5))
    planks = next(r for r in RECIPES if r.output == "planks")
    glass = next(r for r in RECIPES if r.output == "glass")
    assert inv.can_craft(planks) == 7 and inv.can_craft(glass) == 2
    assert inv.craft(planks, 6) == 6  # beech and pine, the most plentiful first
    assert inv.count(MI["planks"]) == 12 and inv.count(MI["beech bark"]) + inv.count(MI["pine bark"]) == 1
    assert inv.craft(planks, 10) == 1 and inv.count(MI["planks"]) == 14
    assert inv.craft(glass, 9) == 2 and inv.count(MI["sand"]) == 1
    assert Inventory(creative=True).craft(planks) == 0


def test_hunger_and_eating():
    from gpusync.gfx.voxplay import Vitals

    v = Vitals()
    v.update(1.0, under_water=False, game=43200.0)  # half a day: half the food
    assert abs(v.food - 10.0) < 0.01 and v.health == 20.0
    v.update(1.0, under_water=False, game=86400.0)  # starving: health goes
    assert v.food == 0.0
    for _ in range(8):
        v.update(1.0, under_water=False)
    assert v.health < 20.0
    assert v.eat(6.0) == 6.0 and v.eat(100.0) == 14.0 and v.food == 20.0


def test_tools_are_made_once_and_dig_faster():
    from gpusync.gfx.voxplay import RECIPES, Inventory, mining_time
    from gpusync.gfx.voxels import MATERIAL_INDEX as MI

    inv = Inventory(creative=False)
    inv.collect(np.array([MI["planks"]] * 100 + [MI["cobblestone"]] * 50))
    pick = next(r for r in RECIPES if r.output == "stone pickaxe")
    assert inv.can_craft(pick) == 1 and inv.craft(pick, 5) == 1 and "stone pickaxe" in inv.tools
    assert inv.can_craft(pick) == 0 and inv.craft(pick) == 0  # once
    assert inv.count(MI["planks"]) == 80 and inv.count(MI["cobblestone"]) == 10
    bare = mining_time(MI["stone"], 270)
    assert mining_time(MI["stone"], 270, tools=inv.tools) < 0.4 * bare
    assert mining_time(MI["dirt"], 270, tools=inv.tools) == mining_time(MI["dirt"], 270)
