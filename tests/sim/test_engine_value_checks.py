"""Level 0's stance, lean and slide play the values in `tests/fixtures/engine_golden.json`.

Each test reads the measured number from the golden file and compares the motor's outcome with it, so the mechanics
ledger can name it as the engine check of its row."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import guns, jaxdrops, jaxmotor, weightmotion
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.constants import TICK
from mapgen.sim.explosive_use import ExplosiveCommand, ExplosiveFeatures
from mapgen.sim.jaxbatch import JaxBatch, JaxEngagement
from mapgen.sim.jaxdrops import FIREARM
from tests.sim.jax_support import ATTACK, DEFEND
from tests.sim.test_crouch import DT as CROUCH_DT
from tests.sim.test_crouch import _eye_after
from tests.sim.test_drops_engine import _aim_and_use, _batch, _held_gun, _items, _kill_agent_1, _micro_map
from tests.sim.test_grenade_fuse_timing import _run
from tests.sim.test_jax_guns import _agent_out_of_sight_with, _ordered
from tests.sim.test_lean import _leaning
from tests.sim.test_slide import HEAVY, LIGHT, _slid_at, _slides_on, _sprint, _step

GOLDEN = json.loads((Path(__file__).parent.parent / "fixtures" / "engine_golden.json").read_text())
VALUES = {v["name"]: v.get("expected") for v in GOLDEN["values"]}


def test_the_eye_takes_the_measured_ticks_to_lower_and_to_rise() -> None:
    lower = int(VALUES["stance_ticks.weapon_m4a1.stand.crouch.ticks"])
    rise = int(VALUES["stance_ticks.weapon_m4a1.crouch.stand.ticks"])
    crouch_eye, stand_eye = float(VALUES["crouch_eye"]), jaxmotor.STAND_EYE_HEIGHT
    assert _eye_after(lower - 1, True) > crouch_eye + 0.1
    assert _eye_after(lower, True) == pytest.approx(crouch_eye, abs=0.5)
    assert _eye_after(rise - 1, False, jaxmotor.CROUCH_EYE_HEIGHT) < stand_eye - 0.1
    assert _eye_after(rise, False, jaxmotor.CROUCH_EYE_HEIGHT) == pytest.approx(stand_eye)


@pytest.mark.parametrize("side", [-1, 1])
def test_a_lean_reaches_full_in_the_measured_ticks_and_not_before(side: int) -> None:
    ticks = int(VALUES["lean.0.left.ticks"])
    assert float(_leaning(ticks - 1, side).lean) * side < 1.0
    assert float(_leaning(ticks, side).lean) == side


def test_a_slide_covers_the_measured_distance_in_the_measured_seconds() -> None:
    seconds = float(VALUES["slide.hold.flat.weapon_m4a1.seconds"])
    distance = float(VALUES["slide.hold.flat.weapon_m4a1.distance"])
    assert seconds == jaxmotor.SLIDE_SECONDS
    ticks = int(seconds / CROUCH_DT)
    assert _slid_at(ticks) < distance
    assert _slid_at(ticks + 2) == pytest.approx(distance, abs=1e-3)


def test_a_slide_of_a_kit_without_weight_is_the_one_measured_with_the_tug_theater() -> None:
    *_, speed, time = weightmotion.curves_at(0.0)
    seconds = jaxmotor.slide_seconds(time)
    assert seconds == pytest.approx(float(VALUES["slide_tug.seconds"]), abs=CROUCH_DT)
    distance = float(jaxmotor.slide_distance(seconds, speed, time))
    assert distance == pytest.approx(float(VALUES["slide_tug.distance"]), rel=0.01)


@pytest.mark.parametrize("weight", [LIGHT, HEAVY])
@pytest.mark.parametrize(("start", "run"), [("rest", 0.0), ("run", 1.0)])
def test_a_sprint_slides_from_the_measured_ticks_on(weight: float, start: str, run: float) -> None:
    def slid(ticks: float) -> bool:
        state, now = _sprint(ticks * CROUCH_DT, weight=weight, run=run)
        begin = float(state.position[0])
        state = _step(state, now, slide=True, move=False)
        for i in range(1, 40):
            state = _step(state, now + i * CROUCH_DT, move=False)
        return float(state.position[0]) - begin > 100.0

    assert not slid(VALUES[f"slide_start.{start}.longest_failed_ticks"])
    assert slid(VALUES[f"slide_start.{start}.shortest_slid_ticks"])


def test_a_sprint_up_the_measured_slope_gives_no_slide() -> None:
    assert VALUES["slide.hold.up.weapon_m4a1.slid"] == 0
    slope = float(np.tan(np.radians(15.0)))
    assert not _slides_on(slope)
    assert _slides_on(-slope)  # `slide.hold.down`: the measured slide
    assert float(VALUES["slide.hold.down.weapon_m4a1.distance"]) == jaxmotor.SLIDE_DISTANCE


@pytest.mark.parametrize("weapon", ["weapon_m590", "weapon_m40a1"])
def test_a_round_by_round_gun_loads_its_rounds_at_the_measured_times(weapon: str) -> None:
    first = float(VALUES[f"round_by_round.{weapon}.first_round_seconds"])
    per_round = float(VALUES[f"round_by_round.{weapon}.round_seconds"])
    magazine = int(VALUES[f"fire.{weapon}.magazine"])
    played = guns.MEASURED[weapon]
    assert played.first_round == pytest.approx(first, abs=0.05)
    assert played.per_round == pytest.approx(per_round, abs=0.016)
    # The gun is built from the measured values, so the loading logic of `gun_tick` is what is compared.
    gun = replace(
        played,
        magazine=magazine,
        spares=magazine * 2,
        first_round=first,
        per_round=per_round,
        chamber_time=0.0,
        chamber=guns.GUNS[weapon].chamber,
    )
    # The shotgun's start loads a round by itself when the tube is empty, so its first round is timed with one round in
    # the tube and one in the chamber.
    chambered = 2 * int(gun.start_loads)
    batch, _ = _agent_out_of_sight_with(chambered, gun)
    states = _ordered(batch, int((first + per_round * magazine) / TICK) + 10)  # from the order to reload on
    clips = [int(s["clip"][0]) for s in states]
    # Only a gun that starts with a round in the chamber ends one above its tube.
    full = magazine + int(chambered > 0)
    loads = full - chambered
    for rounds in range(1, loads + 1):
        expected = first + per_round * (rounds - 1)
        arrived = next(i for i, clip in enumerate(clips) if clip >= rounds + chambered) + 1
        assert expected - 1e-6 <= arrived * TICK <= expected + 2 * TICK
    assert clips[-1] == full


def _pickup_at(distance: float) -> tuple[JaxBatch, int, int]:
    """Agent 1's gun lies `distance` units in front of agent 0, which aims at it and presses use; gives the batch,
    the rounds in the item and the rounds in the gun agent 0 held."""
    batch = _batch()
    _kill_agent_1(batch)
    own = batch.hook_state[0]
    item = int(np.flatnonzero(_items(batch)["kind"] == FIREARM)[0])
    me = np.asarray(batch.state["positions"])[0, 0]
    own["item_pos"][0, item] = me + np.array([distance, 0.0, 0.0])
    in_item = int(_items(batch)["rounds"][item])
    held = int(np.asarray(own["gun_clip"])[0, 0])
    _aim_and_use(batch, me + np.array([distance, 0.0, 0.0]))
    return batch, in_item, held


def test_a_pickup_at_the_measured_longest_distance_works_and_one_at_the_shortest_miss_does_not() -> None:
    name = "pickup.weapon_m4a1.weapon_m4a1"
    longest = float(VALUES[f"{name}.longest_picked"])
    missed = float(VALUES[f"{name}.shortest_missed"])
    assert _held_gun(_pickup_at(longest)[0]) == 1
    assert _held_gun(_pickup_at(missed)[0]) == 0


def test_a_firearm_pickup_swaps_the_guns_and_keeps_the_clips() -> None:
    name = "pickup.weapon_m4a1.weapon_m4a1"
    assert VALUES[f"{name}.swapped"] == "yes"
    assert VALUES[f"{name}.clip_kept"] == "yes"
    assert int(VALUES[f"{name}.gained"]) == 1
    batch, in_item, held = _pickup_at(float(VALUES[f"{name}.longest_picked"]))
    # The firearm goes to slot 0 of the kit, which `_held_gun` reads.
    assert int(VALUES[f"{name}.slot"]) == 0
    assert _held_gun(batch) == 1
    # The agent has only the rounds of the item; its own gun lies where it stands, with its clip.
    assert int(np.asarray(batch.hook_state[0]["gun_clip"])[0, 0]) == in_item
    items = _items(batch)
    dropped = np.flatnonzero(items["kind"] == FIREARM)
    assert [int(items["gun"][n]) for n in dropped] == [0]
    assert int(items["rounds"][dropped[0]]) == held
    assert int(np.asarray(batch.hook_state[0]["gun_mags"])[0, 0].sum()) == int(VALUES[f"{name}.reserve"])


@pytest.mark.parametrize("weapon", ["weapon_m249", "weapon_m40a1", "weapon_m4a1", "weapon_m590", "weapon_ump45"])
def test_a_picked_up_gun_fires_the_measured_time_after_it_is_drawn_and_is_not_racked_again(weapon: str) -> None:
    ready = float(VALUES[f"rack.{weapon}.pickup.wait.ready"])
    # The measurement counts from the draw, which starts once the item is in the inventory.
    in_inventory = float(VALUES["pickup.weapon_m4a1.weapon_m4a1.seconds"])
    # Agent 0 holds a gun that racks for longer than the test takes to pick up the gun of agent 1, and has agent 2 in
    # sight all the time, so its trigger is held. Agents 1 and 2 never fire.
    held = replace(guns.GUNS["weapon_akm"], rack=30.0)
    engagement = JaxEngagement(
        ["rifle"] * 3,
        reactions=[0.0, 1000.0, 1000.0],
        rate_scales=[0.0] * 3,
        guns=[held, guns.GUNS[weapon], held],
        drops=True,
    )
    batch = JaxBatch(
        _micro_map(wall=False),
        [AgentSpec(ATTACK, ((1,),)), AgentSpec(DEFEND, ((2,),)), AgentSpec(DEFEND, ((3,),))],
        seed=3,
        rounds=1,
        time_limit=40.0,
        hooks=(engagement,),
        ends_on_arrival=False,
    )
    batch.state["view"] = np.full((1, 3, 2), np.nan, np.float32)
    batch.step()
    where = _kill_agent_1(batch)
    assert np.asarray(batch.state["racking"])[0, 0]
    _aim_and_use(batch, where)
    pressed = 3 * TICK
    own = batch.hook_state[0]
    assert _held_gun(batch) == 1
    assert np.asarray(own["gun_racked"])[0, 0]
    assert not np.asarray(batch.state["racking"])[0, 0]
    batch.state["use_press"][0, 0] = False
    for _ in range(round(2.0 / TICK)):
        batch.step()
        if np.asarray(batch.hook_state[0]["gun_shots"])[0, 0] > 0:
            break
    first_shot = float(np.asarray(batch.hook_state[0]["gun_shot_at"])[0, 0])
    assert first_shot - pressed - in_inventory == pytest.approx(ready, abs=0.016)


def _timed_run(
    commands: list[ExplosiveCommand], counts: list[dict[str, int]], **kw: Any
) -> tuple[list[int], list[list[bool]], Any, Any]:
    return _run(commands, counts, features=ALL_THROWN, **kw)


ALL_THROWN = ExplosiveFeatures(frag=True, smoke=True, flash=True, fire=True, fuse_timing=True)
THROWN = {
    "frag": "weapon_m67",
    "smoke": "weapon_m18",
    "flash": "weapon_m84",
    "incendiary": "weapon_anm14",
    "fire": "weapon_molotov",
}


@pytest.mark.parametrize("kind", ["frag", "smoke", "flash", "incendiary"])
def test_a_thrown_grenade_goes_off_the_measured_fuse_after_the_press_whether_cooked_or_not(kind: str) -> None:
    weapon = THROWN[kind]
    fuse = float(VALUES[f"grenade_fuse.{weapon}.overhand.fuse_seconds"])
    assert VALUES[f"grenade_fuse.{weapon}.overhand.fuse_start"] == "pin"
    for cook in (0.0, 2.5):
        gone, _, _, _ = _timed_run([ExplosiveCommand(0, 1, 0, kind, 6, cook=cook)], [{kind: 1}, {}])
        assert (gone[0] - 1) * TICK == pytest.approx(fuse, abs=TICK / 2 + 0.016)


@pytest.mark.parametrize("kind", list(THROWN))
def test_a_holder_killed_with_an_armed_grenade_drops_it_and_it_goes_off_after_the_measured_time(kind: str) -> None:
    weapon = THROWN[kind]
    detonate = float(VALUES[f"grenade_death.{weapon}.detonate"])
    from_pin = float(VALUES[f"grenade_death.{weapon}.from_pin"])
    assert VALUES[f"grenade_death.{weapon}.dropped"] == "yes"
    # The check's holder and ours are attackers. The frag that kills ours is a defender's, of the bot team, which
    # pulls its pin faster: the holder presses as long before that blast as the game's holder held its grenade.
    killer = ExplosiveCommand(0, 1, 1, "frag", 1)
    counts = [{kind: 1}, {"frag": 1}]
    never = ExplosiveCommand(0, 1000, 0, kind, 10)
    killed = _timed_run([killer, never], counts, defender=10)[0][0]
    pressed = killed - round((from_pin - detonate) / TICK)
    # The attacker presses a throw at the defender's area and has not released it when it dies.
    commands = [killer, ExplosiveCommand(0, pressed, 0, kind, 10)]
    gone, alive, state, _ = _timed_run(commands, counts, defender=10)
    assert alive[gone[0] - 1][0] is False
    dropped = int(np.asarray(state["drop_tick"])[0, 1])
    assert dropped >= 0, "the grenade fell"
    assert (gone[1] - dropped) * TICK == pytest.approx(detonate, abs=TICK / 2 + 0.016)
    assert (gone[1] - pressed) * TICK == pytest.approx(from_pin, abs=TICK + 0.016)


@pytest.mark.parametrize("kind", ["smoke", "flash", "fire"])
def test_a_switch_away_from_an_armed_grenade_does_what_the_game_measured(kind: str) -> None:
    weapon = THROWN[kind]
    goes_off = VALUES[f"grenade_cancel.{weapon}.switch.detonated"] == "yes"
    kept = VALUES[f"grenade_cancel.{weapon}.switch.kept"] == "yes"
    cancel = ExplosiveCommand(0, 1, 0, kind, 6, cook=1.0, cancel=True)
    gone, _, state, _ = _timed_run([cancel], [{kind: 1}, {}], defender=10)
    assert (gone[0] > 0) == goes_off
    assert bool(np.asarray(state["count"])[0, 0].sum() == 1) == kept
    if goes_off:
        # It never left the hand.
        assert bool(np.asarray(state["local"])[0, 0])


def _dead_agents_drop(count: int) -> jaxdrops.ItemTables:
    """`count` agents, each with a rifle and its clip, die at once at distinct points; the items of the world."""
    gun = {
        "kit": jnp.ones(count, jnp.int32),
        "clip": jnp.full(count, 30, jnp.int32),
        "mags": jnp.full((count, 2), 30, jnp.int32),
    }
    positions = jnp.asarray([[100.0 * i, 0.0, 0.0] for i in range(count)], jnp.float32)
    items, _, _ = jaxdrops.drop_on_death(
        jaxdrops.no_items(), gun, jnp.zeros(count, jnp.int32), positions, jnp.ones(count, bool)
    )
    return items


def test_a_dropped_gun_is_never_removed_or_moved_and_the_measured_twenty_drops_all_stay() -> None:
    remaining = int(VALUES["drop_limit.weapon_m4a1.remaining"])
    assert VALUES["drop_limit.weapon_m4a1.capped"] == "no"
    assert VALUES["drop_life.weapon_m4a1.removed"] == "no"
    items = _dead_agents_drop(remaining)
    assert int((np.asarray(items.kind) == FIREARM).sum()) == remaining
    # The watch outlasts the measured life, and the round must still be running at its end.
    batch = _batch(time_limit=2 * jaxdrops.MIN_ITEM_LIFE)
    where = _kill_agent_1(batch)
    slot = int(np.flatnonzero(_items(batch)["kind"] == FIREARM)[0])
    for _ in range(int(jaxdrops.MIN_ITEM_LIFE / TICK) + 20):
        batch.step()
    assert not bool(np.asarray(batch.round_over)[0])
    after = _items(batch)
    assert int(after["kind"][slot]) == FIREARM
    np.testing.assert_allclose(after["pos"][slot], where)
