"""The list of guns a bot carries: each gun has its own state, and the shots are those of the gun in hand."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.jaxbatch import JaxBatch, JaxEngagement
from mapgen.sim.jaxdrops import FIREARM
from mapgen.sim.jaxkits import JaxKits
from mapgen.sim.kit_draw import DrawnGun, DrawnKit, Pool
from mapgen.sim.kit_table import table
from tests.sim.jax_support import ATTACK, DEFEND, corridor_map

POOL = Pool.live()
CLASS = "template_rifleman_security_coop"
RIFLE, SHOTGUN, PISTOL = DrawnGun("weapon_m4a1"), DrawnGun("weapon_toz"), DrawnGun("weapon_m9")
# The enemy is in sight from the start, and the shooter fires at it from this time on.
REACTION, READY = 6.0, 60
# By this tick each way to get the gun is over, and the shooter has the enemy in view again.
SAME_START = 5
GUNS = 1


def _batch(*guns: DrawnGun, floor: DrawnGun = PISTOL) -> JaxBatch:
    """A shooter with the kit `guns` and a target that never fires. `floor` lies at the shooter's feet, loaded.
    The hit draws depend on the guns of the batch (the most pellets, the rounds of one tick), so the target carries
    the guns that the shooter has not, and every batch has the same."""
    rest = tuple(g for g in (RIFLE, SHOTGUN, PISTOL) if g not in (*guns, floor))
    kits = [DrawnKit(CLASS, "security", guns=guns), DrawnKit(CLASS, "security", guns=(floor, *rest))]
    dealt = table(POOL, kits, np.asarray([[[0], [1]]]), np.zeros((1, 2)))
    engage = JaxEngagement(["rifle"] * 2, reactions=[REACTION, 99.0], kit_table=dealt, drops=True)
    agents = [AgentSpec(ATTACK, ((1,),)), AgentSpec(DEFEND, ((3,),))]
    batch = JaxBatch(
        corridor_map(),
        agents,
        seed=3,
        rounds=1,
        time_limit=60.0,
        hooks=(JaxKits(dealt), engage),
        ends_on_arrival=False,
    )
    batch.state["switch_to"] = np.full((1, 2), -1, np.int32)
    batch.state["view"] = np.full((1, 2, 2), np.nan, np.float32)
    row = int(dealt.kit_guns[1, 0])
    item = {"kind": FIREARM, "gun": row, "rounds": dealt.guns[row].magazine, "pos": batch.state["positions"][0, 0]}
    for name, value in item.items():
        batch.hook_state[GUNS][f"item_{name}"][0, 0] = value
    batch.hook_state[GUNS]["item_area"][0, 0] = np.asarray(batch.state["area_index"])[0, 0]
    return batch


def _switch(batch: JaxBatch, place: int) -> None:
    batch.state["switch_to"] = np.asarray([[place, -1]], np.int32)
    batch.step()
    batch.state["switch_to"] = np.asarray([[-1, -1]], np.int32)


def _pick_up(batch: JaxBatch) -> None:
    batch.state["view"] = np.asarray([[[0.0, -89.0], [np.nan] * 2]], np.float32)
    batch.state["use_press"] = np.asarray([[True, False]])
    batch.step()
    batch.state["view"] = np.full((1, 2, 2), np.nan, np.float32)
    batch.state["use_press"] = np.zeros((1, 2), bool)
    assert int(np.asarray(batch.state["picked_kind"])[0, 0]) == FIREARM


def _gun(batch: JaxBatch) -> dict[str, Any]:
    return {k[4:]: np.asarray(v)[0, 0] for k, v in batch.hook_state[GUNS].items() if k.startswith("gun_")}


def _burst(batch: JaxBatch) -> tuple[str, list[float]]:
    """The gun in hand while the shooter fires, and the health that a target that outlives it has lost after each tick.
    The first rounds of a burst can miss, so one shot says nothing."""
    dealt = batch.hooks[0]
    assert isinstance(dealt, JaxKits)
    full = 1e5
    # A shooter that looks down for a gun loses the enemy for a tick, so its reaction time starts again: here each one's
    # starts at the same tick.
    while int(np.asarray(batch.tick)) < SAME_START:
        batch.step()
    batch.hook_state[GUNS]["visible_for"] = np.zeros((1, 2, 2), np.float32)
    health = np.array(batch.state["health"])
    health[0, 1] = full
    batch.state["health"] = health
    lost = []
    while int(np.asarray(batch.tick)) < SAME_START + READY + 40:
        batch.step()
        lost.append(full - float(np.asarray(batch.state["health"])[0, 1]))
    row = int(np.asarray(batch.state["gun_row"])[0, 0])
    # The ways to get the gun take a different number of ticks before the first round.
    return dealt.table.names[row].weapon, lost[-40:]


@pytest.mark.parametrize(("gun", "other", "place"), [(SHOTGUN, RIFLE, 1), (RIFLE, SHOTGUN, 0)])
def test_a_burst_is_the_same_from_the_kit_after_a_switch_and_after_a_pickup(
    gun: DrawnGun, other: DrawnGun, place: int
) -> None:
    from_kit = _burst(_batch(gun))
    switched = _batch(RIFLE, SHOTGUN)
    _switch(switched, 1)
    _switch(switched, place)
    picked = _batch(other, floor=gun)
    _pick_up(picked)
    assert from_kit[0] == gun.weapon
    assert max(from_kit[1]) > 0
    assert _burst(switched) == from_kit
    assert _burst(picked) == from_kit


def test_every_gun_keeps_its_own_state_through_the_switches() -> None:
    batch = _batch(RIFLE, SHOTGUN, PISTOL)
    batch.step()
    start = _gun(batch)
    # Each gun gets other counts, so a mix-up shows.
    for place, clip in ((0, 7), (1, 3), (2, 5)):
        _switch(batch, place)
        state = batch.hook_state[GUNS]
        state["gun_clip"] = np.array(state["gun_clip"])
        state["gun_mags"] = np.array(state["gun_mags"])
        state["gun_racked"] = np.array(state["gun_racked"])
        state["gun_clip"][0, 0] = clip
        state["gun_mags"][0, 0] = 10 * clip
        state["gun_racked"][0, 0] = False
    for place, clip in ((1, 3), (0, 7), (2, 5)):
        _switch(batch, place)
        now = _gun(batch)
        assert int(now["kit"]) == int(start["list_kit"][place])
        assert int(now["hand"]) == place
        assert int(now["clip"]) == clip
        assert set(now["mags"].tolist()) == {10 * clip}
        # A gun that was put away has had its first draw.
        assert bool(now["racked"])


def test_a_switch_to_an_empty_place_or_to_the_gun_in_hand_changes_nothing() -> None:
    batch = _batch(RIFLE, SHOTGUN)
    # The first gun racks at the start. After that a wait would be the switch's.
    while float(_gun(batch)["wait"]) > 0.0:
        batch.step()
        assert int(np.asarray(batch.tick)) < READY, "the rack never ended"
    for place in (0, 2):
        _switch(batch, place)
        now = _gun(batch)
        assert int(now["hand"]) == 0
        assert float(now["wait"]) == 0.0


def test_yes_to_a_switch_takes_the_next_gun_of_the_list_and_comes_round() -> None:
    batch = _batch(RIFLE, SHOTGUN, PISTOL)
    seen = []
    for _ in range(4):
        batch.state["switch_weapon"] = np.asarray([[True, False]])
        batch.step()
        seen.append(int(_gun(batch)["hand"]))
    assert seen == [1, 2, 0, 1]


def test_a_kit_with_no_primary_starts_with_its_first_secondary_in_hand() -> None:
    batch = _batch(PISTOL, SHOTGUN)
    batch.step()
    dealt = batch.hooks[0]
    assert isinstance(dealt, JaxKits)
    kits = dealt.table
    assert kits.names[int(_gun(batch)["kit"])] == PISTOL
