"""A charge (C4, IED): it lies where it lands, its owner's trigger sets it off, and it blasts by the common rule."""

from __future__ import annotations

import functools
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import explosives, grenadeenv
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.constants import TICK
from mapgen.sim.explosive_use import C4, DUST, DUST_ROWS, FRAG, NOTHING, PENDING, SMOKE, ExplosiveFeatures, ticks
from mapgen.sim.hullfield import HullField
from mapgen.sim.jaxbatch import DeviceState, JaxBatch, device_tree
from mapgen.sim.jaxexplosives import BODY_SHARE, HIT, LYING, NO_CHARGE, SET_OFF, JaxExplosives, item_times
from mapgen.sim.jaxmotor import STAND_EYE_HEIGHT
from mapgen.sim.map import SimMap
from mapgen.sim.settings import ROUND_SERVER
from mapgen.sim.thrown import thrown_names
from mapgen.sim.throwtimes import charge_times
from tests.sim import parity_world as world_of_windows
from tests.sim.jax_support import ATTACK, DEFEND
from tests.sim.parity_world import WINDOW
from tests.sim.support import checkpoint_rules
from tests.sim.test_blast_cover import ENEMY, EYES, FULL, STAND, THROWER
from tests.sim.test_explosive_use import NO_WALL, _cache_map
from tests.sim.test_hull_clip import _box_mesh
from tests.sim.test_one_sight import FLOOR, _field, _strip

DAMAGE, RADIUS, PENETRATION, FUSE = 380.0, 1200.0, 240.0, 0.5
OWNER, MATE, FOE = 0, 1, 2
FUSE_TICKS, DRAW_TICKS = ticks(FUSE), ticks(grenadeenv.TRIGGER_DRAW)
WALL = (100.0, -100.0, 0.0, 116.0, 100.0, 200.0)
_GOLDEN = json.loads((Path(__file__).parents[1] / "fixtures" / "engine_golden.json").read_text(encoding="utf-8"))
READS = {r["name"]: r["expected"] for r in _GOLDEN["static_reads"]}


@functools.cache
def _started(
    boxes: tuple[tuple[float, ...], ...] = (),
    hold: bool = False,
    smoke: bool = False,
    mates: bool = False,
    surf: bool | None = None,
) -> tuple[JaxBatch, dict[str, Any], dict[str, Any]]:
    """The owner of one C4, a mate and an enemy on the strip of nav areas, after the first tick.
    With `surf` they are in the yard with a window, a `func_breakable_surf` or a `func_breakable`."""
    sim: SimMap = _strip()
    agents = [AgentSpec(THROWER, ((0,),)), AgentSpec(THROWER, ((5,),)), AgentSpec(ENEMY, ((5,),))]
    hook = JaxExplosives(
        explosives.build_tables(sim, _box_mesh([FLOOR])),
        [{"c4": 1, "frag": 1}, {}, {}],
        [],
        features=ExplosiveFeatures(frag=True, c4=True, fuse_timing=True, smoke=smoke),
        policy_throws=True,
        charge_hold=hold,
        game_settings=replace(ROUND_SERVER, friendly_fire_explosives=mates),
    )
    field: HullField = _field(list(boxes)) if surf is None else world_of_windows.window_field(WINDOW)
    batch = JaxBatch(
        sim, agents, seed=1, rounds=1, time_limit=60.0, hooks=(hook,), hull_field=field, ends_on_arrival=False
    )
    if surf is not None:
        assert batch._breaking is not None
        batch._breaking = batch._breaking._replace(window=jnp.full_like(jnp.asarray(batch._breaking.window), surf))
    for name in ("throw_request_kind", "throw_request_area"):
        batch.state[name] = jnp.full((1, 3), -1, jnp.int32)
    batch.state["detonate_request"] = jnp.zeros((1, 3), jnp.bool_)
    batch.state["motor_driven"] = jnp.ones((1, 3), jnp.bool_)
    batch.state["crouched"] = jnp.zeros((1, 3), jnp.bool_)
    batch.state["view"] = jnp.zeros((1, 3, 2), jnp.float32)
    batch.step()
    return batch, device_tree(batch.state), device_tree(batch.hook_state[0])


class World:
    """One round from its first tick on, with the players held where the test puts them."""

    def __init__(
        self,
        places: dict[int, float] | None = None,
        boxes: tuple[tuple[float, ...], ...] = (),
        hold: bool = False,
        smoke: bool = False,
        mates: bool = False,
        *,
        surf: bool | None = None,
    ) -> None:
        self.batch, began, own = _started(boxes, hold, smoke, mates, surf)
        self.batch.tick, self.batch.state, self.batch.hook_state[0] = (
            1,
            DeviceState(dict(began)),
            DeviceState(dict(own)),
        )
        self.at = np.array(began["positions"])
        for who, x in {OWNER: 5000.0, MATE: 6000.0, FOE: 7000.0, **(places or {})}.items():
            self.at[0, who] = (x, 0.0, 0.0)
        self.batch.state["health"] = jnp.full((1, 3), FULL, jnp.float32)

    @property
    def hook(self) -> JaxExplosives:
        hook = self.batch.hooks[0]
        assert isinstance(hook, JaxExplosives)
        return hook

    @property
    def own(self) -> Any:
        return self.batch.hook_state[0]

    def step(self, count: int = 1) -> None:
        for _ in range(count):
            self.batch.state["positions"] = jnp.asarray(self.at)
            self.batch.step()
            self.batch.state["detonate_request"] = jnp.zeros((1, 3), jnp.bool_)
            self.batch.state["throw_request_kind"] = jnp.full((1, 3), -1, jnp.int32)

    def lay(self, x: float = 0.0, who: int = OWNER) -> None:
        """A charge of player `who` that lies at `x`, with the trigger ready."""
        for name, value in (("charge_state", LYING), ("charge_at", (x, 0.0, 0.0)), ("charge_area", 0)):
            column = np.array(self.own[name])
            column[0, who] = value
            self.own[name] = jnp.asarray(column)

    def drop(self, x: float = 0.0, who: int = OWNER, kind: int = FRAG) -> None:
        """A thrown grenade of player `who` that lies at `x` with a long fuse."""
        hold: dict[str, Any] = {"command_kind": kind, "command_target": 0, "command_state": PENDING}
        hold |= {"local": False, "loose_by": -1}
        hold |= {"blast_tick": self.batch.tick + 500, "land_release": 0, "land_air": 0.0, "land_late": 0}
        for name, value in {**hold, "land_point": (x, 0.0, 0.0), "loose_left": self.hook._holds[kind]}.items():
            column = np.array(self.own[name])
            column[0, who - 3] = value
            self.own[name] = jnp.asarray(column)

    def lies(self, who: int = OWNER) -> bool:
        """Whether the grenade of `drop` has still to go off."""
        return int(np.asarray(self.own["command_state"])[0, who - 3]) == PENDING

    def trigger(self, who: int = OWNER) -> None:
        self.batch.state["detonate_request"] = jnp.asarray([[k == who for k in range(3)]])

    def blow(self, who: int = OWNER) -> None:
        """Set the charge off and play until just after its blast."""
        self.trigger(who)
        self.step(DRAW_TICKS + FUSE_TICKS + 1)

    def lost(self, who: int) -> float:
        return FULL - float(np.asarray(self.batch.state["health"])[0, who])

    def charge(self) -> int:
        return int(np.asarray(self.own["charge_state"])[0, OWNER])

    def last_blast(self) -> int:
        """The tick of the last blast of a charge, of any player."""
        return int(np.asarray(self.own["blast_tick"])[0, -4])

    def kill(self, who: int) -> None:
        for name, value in (("alive", False), ("health", 0.0)):
            column = np.array(self.batch.state[name])
            column[0, who] = value
            self.batch.state[name] = jnp.asarray(column)

    def set(self, name: str, value: Any, who: int = OWNER) -> None:
        """One player's value in the core state."""
        column = np.array(self.batch.state[name])
        column[0, who] = value
        self.batch.state[name] = jnp.asarray(column)

    def held(self, who: int = OWNER) -> int:
        return int(np.asarray(self.own["count"])[0, who, C4])


def _open(distance: float) -> float:
    """The table's damage to a standing player at this distance on the floor."""
    return DAMAGE * (1.0 - float(np.hypot(distance, EYES[STAND])) / RADIUS)


@pytest.mark.parametrize("distance", [300.0, 900.0])
def test_a_charge_hurts_an_enemy_by_the_table(distance: float) -> None:
    world = World({FOE: distance})
    world.lay()
    world.blow()
    assert world.lost(FOE) == pytest.approx(_open(distance), abs=0.05)
    assert world.charge() == NO_CHARGE


def test_a_wall_stops_a_charge_beyond_its_penetration_radius() -> None:
    near, far = World({FOE: 200.0}, (WALL,)), 300.0
    near.lay()
    near.blow()
    assert near.lost(FOE) == pytest.approx(_open(200.0) * (1.0 - BODY_SHARE), abs=0.05)
    behind = World({FOE: far}, (WALL,))
    behind.lay()
    behind.blow()
    assert behind.lost(FOE) == 0.0


def test_a_charge_lies_until_its_trigger_and_goes_off_a_fuse_after_the_press() -> None:
    world = World({FOE: 300.0})
    world.lay()
    world.step(100)
    assert (world.lost(FOE), world.charge()) == (0.0, LYING)
    world.trigger()
    world.step(DRAW_TICKS + FUSE_TICKS)
    assert (world.lost(FOE), world.charge()) == (0.0, SET_OFF)
    world.step()
    assert world.lost(FOE) > 0.0


def _cache_after_the_blast(gap: float, owner: int) -> tuple[float, int]:
    """The health of a cache `gap` units from a charge of player `owner` (0 attacks, 1 defends) after its blast, and
    the stage the round is in then."""
    sim = _cache_map(x=550.0 - gap)
    agents = [AgentSpec(ATTACK, ((10,),)), AgentSpec(DEFEND, ((9,),))]
    hook = JaxExplosives(
        explosives.build_tables(sim, NO_WALL), [{}, {}], [], features=ExplosiveFeatures(c4=True), policy_throws=True
    )
    hooks = (hook, checkpoint_rules("jax", sim, ROUND_SERVER))
    batch = JaxBatch(sim, agents, seed=1, rounds=1, time_limit=30.0, hooks=hooks, ends_on_arrival=False)
    batch.state["throw_request_kind"] = jnp.full((1, 2), -1, jnp.int32)
    batch.state["throw_request_area"] = jnp.full((1, 2), -1, jnp.int32)
    batch.state["detonate_request"] = jnp.asarray([[owner == 0, owner == 1]])
    own = batch.hook_state[0]
    for name, value in (("charge_state", LYING), ("charge_at", (550.0, 50.0, 0.0)), ("charge_area", 5)):
        column = np.array(own[name])
        column[0, owner] = value
        own[name] = jnp.asarray(column)
    for _ in range(DRAW_TICKS + FUSE_TICKS + 2):
        batch.step()
    rules = batch.hook_state[1]
    return float(np.asarray(rules["cache_health"])[0]), int(np.asarray(rules["stage"])[0])


def test_a_charge_on_a_cache_destroys_it_and_one_far_away_or_of_a_defender_does_not() -> None:
    assert _cache_after_the_blast(0.0, 0)[1] == 1
    # The cache has 200 health. The game took these from it at the two distances, two tries each.
    for gap, lost in ((600.0, 190.1), (800.0, 126.8)):
        left, stage = _cache_after_the_blast(gap, 0)
        assert stage == 0
        assert left == pytest.approx(200.0 - lost, abs=1.0)
    assert _cache_after_the_blast(0.0, 1) == (200.0, 0)


@pytest.mark.parametrize(("who", "walls", "set_off"), [(FOE, (), True), (MATE, (), False), (FOE, (WALL,), False)])
def test_the_blast_of_an_enemy_sets_a_charge_off_and_that_of_a_mate_or_behind_a_wall_does_not(
    who: int, walls: tuple[tuple[float, ...], ...], set_off: bool
) -> None:
    world = World(boxes=walls)
    world.lay()
    world.lay(500.0, who)
    world.blow(who)
    before = world.last_blast()
    assert world.charge() == (HIT if set_off else LYING)
    world.step(ticks(grenadeenv.HIT_FUSE) - 1)
    assert world.charge() == (HIT if set_off else LYING)
    world.step()
    assert world.charge() == (NO_CHARGE if set_off else LYING)
    assert world.last_blast() == before + (ticks(grenadeenv.HIT_FUSE) if set_off else 0)


def test_a_charge_that_a_blast_set_off_is_gone_when_its_owner_dies_first() -> None:
    world = World()
    world.lay()
    world.lay(500.0, FOE)
    world.blow(FOE)
    before = world.last_blast()
    world.step(ticks(grenadeenv.HIT_FUSE) - 2)
    world.kill(OWNER)
    world.step(ticks(0.5))
    assert (world.charge(), world.last_blast()) == (NO_CHARGE, before)


def test_a_player_can_blow_themselves_up_and_hurts_a_mate_less() -> None:
    world = World({OWNER: 300.0, MATE: -300.0, FOE: 7000.0})
    world.lay()
    world.blow()
    assert world.lost(OWNER) == pytest.approx(_open(300.0), abs=0.05)
    factor = world.hook.friendly_factors[0]
    assert world.lost(MATE) == pytest.approx(_open(300.0) * factor, abs=0.05)


def test_a_training_can_hold_the_trigger_while_the_blast_would_reach_the_owner() -> None:
    world = World({OWNER: 1100.0}, hold=True)
    world.lay()
    world.trigger()
    world.step()
    assert world.charge() == LYING
    world.at[0, OWNER, 0] = 1250.0
    world.step()
    assert world.charge() == LYING, "the order was not kept"
    world.trigger()
    world.step()
    assert world.charge() == SET_OFF


def test_a_wall_lets_the_owner_set_the_charge_off_from_close_by() -> None:
    world = World({OWNER: 400.0}, (WALL,), hold=True)
    world.lay()
    world.trigger()
    world.step()
    assert world.charge() == SET_OFF


def test_the_charge_of_a_dead_owner_is_gone_unless_its_fuse_runs() -> None:
    world = World({FOE: 300.0})
    world.lay()
    world.trigger()
    world.step(DRAW_TICKS)
    world.kill(OWNER)
    world.step(FUSE_TICKS + 2)
    assert (world.lost(FOE), world.charge()) == (0.0, NO_CHARGE)
    fused = World({FOE: 300.0})
    fused.lay()
    fused.trigger()
    fused.step(DRAW_TICKS + 1)
    fused.kill(OWNER)
    fused.step(FUSE_TICKS)
    assert fused.lost(FOE) == pytest.approx(_open(300.0), abs=0.05)


def test_a_thrown_charge_lands_near_its_target_and_leaves_the_hand_free() -> None:
    world = World({OWNER: float(_strip().areas[0].center[0])})
    landing = world.hook.tables.landing
    assert landing is not None
    reach = np.asarray(landing.valid)[0, :, grenadeenv.CHARGE]
    assert reach[0]
    assert not reach.all(), "a charge is thrown less far than a grenade"
    target = _strip().areas[0]
    world.batch.state["throw_request_kind"] = jnp.asarray([[C4, -1, -1]])
    world.batch.state["throw_request_area"] = jnp.asarray([[target.id, -1, -1]])
    world.step(ticks(grenadeenv.CHARGE_RELEASE) - 1)
    assert world.charge() == NO_CHARGE, "still in the hand"
    world.step(ticks(2.0))
    assert world.charge() == LYING
    where = np.asarray(world.own["charge_at"])[0, OWNER]
    assert np.linalg.norm(where[:2] - np.asarray(target.center[:2])) < 120.0
    assert int(np.asarray(world.own["count"])[0, OWNER, C4]) == 0
    # The charge lies in its own place, so the player can throw a grenade.
    world.batch.state["throw_request_kind"] = jnp.asarray([[0, -1, -1]])
    world.step()
    assert int(np.asarray(world.own["count"])[0, OWNER, 0]) == 0


def test_a_charge_raises_dust_when_it_goes_off_and_not_when_it_lands() -> None:
    world = World({OWNER: float(_strip().areas[0].center[0])}, smoke=True)
    world.batch.state["throw_request_kind"] = jnp.asarray([[C4, -1, -1]])
    world.batch.state["throw_request_area"] = jnp.asarray([[_strip().areas[0].id, -1, -1]])
    world.step(ticks(grenadeenv.CHARGE_RELEASE) + ticks(2.0))
    assert world.charge() == LYING
    assert not np.asarray(world.batch.state["dust"]).any()
    where = np.asarray(world.own["charge_at"])[0, OWNER]
    world.trigger()
    world.step(DRAW_TICKS + FUSE_TICKS + 1)
    seconds = DUST["c4"].seconds
    dust = np.asarray(world.batch.state["dust"])[0]
    assert [DUST_ROWS[row] for row in dust[dust > 0]] == [DUST["c4"]]
    np.testing.assert_allclose(np.asarray(world.batch.state["smoke_center"])[0][dust > 0], [where], atol=1e-3)
    assert (
        abs(int(np.asarray(world.batch.state["smoke_until"])[0][dust > 0][0]) - world.batch.tick - ticks(seconds)) <= 1
    )


def test_a_press_ordered_right_after_the_throw_waits_for_the_trigger_only() -> None:
    world = World({OWNER: float(_strip().areas[0].center[0]), FOE: 300.0})
    world.batch.state["throw_request_kind"] = jnp.asarray([[C4, -1, -1]])
    world.batch.state["throw_request_area"] = jnp.asarray([[_strip().areas[0].id, -1, -1]])
    world.step()
    thrown_at = int(np.asarray(world.own["command_tick"])[0, -3])
    for _ in range(ticks(3.0)):
        if world.charge() == LYING:
            break
        world.step()
    ready = thrown_at + ticks(grenadeenv.CHARGE_RELEASE) + ticks(grenadeenv.TRIGGER_READY)
    assert world.batch.tick < ready, "it lies before the trigger is ready"
    world.trigger()
    world.step(ticks(3.0))
    assert world.last_blast() == ready + FUSE_TICKS


def test_a_thrower_who_dies_before_the_landing_leaves_no_charge() -> None:
    world = World({OWNER: float(_strip().areas[0].center[0]), FOE: 300.0})
    world.batch.state["throw_request_kind"] = jnp.asarray([[C4, -1, -1]])
    world.batch.state["throw_request_area"] = jnp.asarray([[_strip().areas[0].id, -1, -1]])
    world.step(2)
    assert int(np.asarray(world.own["count"])[0, OWNER, C4]) == 0, "the throw has begun"
    world.kill(OWNER)
    world.step(ticks(grenadeenv.CHARGE_RELEASE + 2.0))
    assert (world.lost(FOE), world.charge()) == (0.0, NO_CHARGE)
    assert int(np.asarray(world.own["command_state"])[0, -3]) == NOTHING


PLANT_TICKS = ticks(grenadeenv.PLANT_SECONDS)


def _at_the_wall(**places: float) -> World:
    """The owner stands 30 units before the wall, looks at it and holds the plant button down."""
    world = World({OWNER: WALL[0] - 30.0, **{{"foe": FOE, "mate": MATE}[k]: x for k, x in places.items()}}, (WALL,))
    world.set("plant_request", True)
    return world


def test_a_planted_charge_sticks_to_the_wall_and_its_blast_starts_there() -> None:
    world = _at_the_wall(foe=-300.0, mate=600.0)
    world.step(PLANT_TICKS)
    assert (world.charge(), world.held()) == (NO_CHARGE, 1), "still in the hand"
    world.step()
    assert (world.charge(), world.held()) == (LYING, 0)
    x, y, z = np.asarray(world.batch.state["charge_point"])[0, OWNER]
    assert (x, y, z) == (pytest.approx(WALL[0], abs=6.0), pytest.approx(0.0, abs=0.1), pytest.approx(STAND_EYE_HEIGHT))
    planted = world.batch.tick
    world.trigger()
    world.step(ticks(3.0))
    # The trigger is taken in hand after the plant.
    assert world.last_blast() == pytest.approx(planted + ticks(grenadeenv.PLANT_READY) + FUSE_TICKS, abs=1)
    away = float(np.hypot(x + 300.0, 1.0))
    # The owner stands on the line to the enemy, and a body takes its share of a blast.
    assert world.lost(FOE) == pytest.approx(DAMAGE * (1.0 - away / RADIUS) * (1.0 - BODY_SHARE), abs=0.1)
    assert world.lost(MATE) == 0.0, "the wall covers who stands behind it"


def _at_the_window(surf: bool) -> World:
    """The owner stands 30 units before the middle of a window, looks at it and holds the plant button down."""
    world = World(surf=surf)
    world.at[0, OWNER] = (WINDOW.mins[0] - 30.0, (WINDOW.mins[1] + WINDOW.maxs[1]) / 2, 0.0)
    world.set("plant_request", True)
    return world


@pytest.mark.parametrize(("surf", "left"), [(True, LYING), (False, NO_CHARGE)])
def test_a_charge_sticks_to_a_pane_and_goes_with_a_broken_one_that_the_game_removes(surf: bool, left: int) -> None:
    world = _at_the_window(surf)
    world.step(PLANT_TICKS + 1)
    assert (world.charge(), world.held()) == (LYING, 0)
    assert np.asarray(world.batch.state["charge_point"])[0, OWNER, 0] == pytest.approx(WINDOW.mins[0], abs=2.0)
    world.set("plant_request", False)
    world.step(10)
    assert world.charge() == LYING, "the pane is whole"
    world.batch.state["breaking_taken"] = jnp.full_like(world.batch.state["breaking_taken"], jnp.inf)
    world.step()
    assert world.charge() == left
    assert world.last_blast() < 0, "it is gone without a blast"


def test_a_broken_window_takes_no_charge() -> None:
    world = _at_the_window(surf=True)
    world.batch.state["breaking_taken"] = jnp.full_like(world.batch.state["breaking_taken"], jnp.inf)
    world.step(PLANT_TICKS + 5)
    assert (world.charge(), world.held()) == (NO_CHARGE, 1)


def test_a_charge_sticks_as_far_as_the_library_lets_it() -> None:
    # The wall is known to the size of a box of the sight field.
    for gap, state in ((-6.0, LYING), (6.0, NO_CHARGE)):
        world = _at_the_wall()
        world.at[0, OWNER, 0] = WALL[0] - READS["charge.plant_reach"] - gap
        world.step(PLANT_TICKS + 2)
        assert world.charge() == state, gap


def test_a_player_keeps_the_charge_when_the_button_or_the_view_leaves_the_wall() -> None:
    world = _at_the_wall()
    for name, off, on in (("plant_request", False, True), ("view", (90.0, 0.0), (0.0, 0.0))):
        world.step(PLANT_TICKS)
        world.set(name, off)
        world.step(2)
        world.set(name, on)
        world.step(PLANT_TICKS)
        assert (world.charge(), world.held()) == (NO_CHARGE, 1), name
        world.set(name, off)
        world.step()
        world.set(name, on)
    world.step(PLANT_TICKS + 1)
    assert world.charge() == LYING


def test_a_charge_sticks_only_to_what_is_close_and_an_ied_to_nothing() -> None:
    far = _at_the_wall()
    far.at[0, OWNER, 0] = WALL[0] - 60.0
    far.step(PLANT_TICKS + 2)
    assert far.charge() == NO_CHARGE
    # The floor is too far from a standing eye and close enough for a crouched one.
    down = World({OWNER: 60.0})
    down.set("plant_request", True)
    down.set("view", (0.0, -89.0))
    down.step(PLANT_TICKS + 2)
    assert down.charge() == NO_CHARGE
    down.set("crouched", True)
    down.step(PLANT_TICKS + 2)
    assert down.charge() == LYING
    assert np.asarray(down.batch.state["charge_point"])[0, OWNER, 2] == pytest.approx(0.0, abs=5.0)
    # An insurgent's charge is an IED.
    ied = World({FOE: WALL[0] - 30.0}, (WALL,))
    counts = np.array(ied.own["count"])
    counts[0, FOE, C4] = 1
    ied.own["count"] = jnp.asarray(counts)
    ied.set("plant_request", True, FOE)
    ied.step(PLANT_TICKS + 2)
    assert (int(np.asarray(ied.own["charge_state"])[0, FOE]), ied.held(FOE)) == (NO_CHARGE, 1)


def test_a_bot_is_told_where_it_can_plant() -> None:
    world = _at_the_wall()
    world.set("plant_request", False)
    world.set("view", (180.0, 0.0))
    world.step()
    can = np.asarray(world.batch.state["can_plant"])[0]
    assert can.tolist() == [True, False, False]
    assert np.asarray(world.batch.state["plant_point"])[0, OWNER, 0] == pytest.approx(WALL[0], abs=6.0)
    world.at[0, OWNER, 0] = 5000.0
    world.step()
    assert not np.asarray(world.batch.state["can_plant"])[0].any()


def _next_to_a_charge(gap: float = 50.0, boxes: tuple[tuple[float, ...], ...] = (), x: float = 60.0) -> World:
    """The owner looks at their charge, which lies `gap` ahead of them, and presses use."""
    world = World({OWNER: x}, boxes)
    count = np.array(world.own["count"])
    count[0, OWNER, C4] = 0
    world.own["count"] = jnp.asarray(count)
    world.lay(x + gap)
    world.set("view", (0.0, -float(np.degrees(np.arctan2(EYES[STAND], gap)))))
    world.set("take_back_request", True)
    return world


def test_the_owner_takes_a_lying_charge_back_with_the_use_key() -> None:
    world = _next_to_a_charge()
    world.step()
    assert (world.charge(), world.held()) == (NO_CHARGE, 1)
    for name, value in (
        ("take_back_request", False),
        ("plant_request", True),
        ("view", (0.0, -89.0)),
        ("crouched", True),
    ):
        world.set(name, value)
    world.step(PLANT_TICKS + 1)
    assert (world.charge(), world.held()) == (LYING, 0), "it can be used again at once"


def test_only_those_whom_the_library_lets_take_a_charge_back() -> None:
    read = READS["charge.take_back"]
    own = _next_to_a_charge()
    own.step()
    assert (own.held() == 1) is read["owner"]
    pressed = _next_to_a_charge()
    pressed.set("take_back_request", False)
    pressed.trigger()
    pressed.step()
    pressed.set("take_back_request", True)
    pressed.step()
    assert (pressed.held() == 1) is read["owner_after_the_trigger"]
    other = _next_to_a_charge()
    other.set("take_back_request", False)
    other.at[0, MATE] = other.at[0, OWNER]
    other.set("take_back_request", True, MATE)
    other.set("view", np.asarray(other.batch.state["view"])[0, OWNER], MATE)
    other.step(2)
    assert (other.held(MATE) == 1) is read["other_player"]


def test_nobody_takes_back_a_charge_that_is_set_off_or_out_of_reach_or_not_theirs() -> None:
    set_off = _next_to_a_charge()
    set_off.set("take_back_request", False)
    set_off.trigger()
    set_off.step()
    set_off.set("take_back_request", True)
    set_off.step()
    assert set_off.charge() == SET_OFF
    for world in (_next_to_a_charge(90.0), _next_to_a_charge(boxes=((78.0, -90.0, 0.0, 94.0, 90.0, 200.0),), x=50.0)):
        world.step(2)
        assert (world.charge(), world.held()) == (LYING, 0)
    away = _next_to_a_charge()
    away.set("view", (180.0, 0.0))
    away.step(2)
    assert away.charge() == LYING
    other = _next_to_a_charge()
    other.set("take_back_request", False)
    other.at[0, MATE] = other.at[0, OWNER]
    other.set("take_back_request", True, MATE)
    other.set("view", np.asarray(other.batch.state["view"])[0, OWNER], MATE)
    other.step(2)
    assert (other.charge(), other.held(MATE)) == (LYING, 0)


def test_a_charge_taken_back_with_the_trigger_in_hand_waits_for_the_hands() -> None:
    world = _at_the_wall()
    world.step(PLANT_TICKS + 1)
    world.set("plant_request", False)
    world.set("take_back_request", True)
    world.step()
    assert (world.charge(), world.held()) == (NO_CHARGE, 1)
    world.set("take_back_request", False)
    world.set("plant_request", True)
    world.step(ticks(charge_times(None).back))
    assert world.charge() == NO_CHARGE
    world.step(PLANT_TICKS + 1)
    assert world.charge() == LYING


def test_the_trigger_is_put_away_before_the_gun_is_drawn() -> None:
    world = World()
    world.lay()
    pressed = world.batch.tick + 1 + DRAW_TICKS
    world.trigger()
    world.step()
    free_at = float(np.asarray(world.batch.state["hands_free_at"])[0, OWNER])
    assert free_at == pytest.approx((pressed + ticks(0.54)) * TICK, abs=0.01)


def test_the_ied_has_its_own_times() -> None:
    kinds = ("frag", "c4")
    rows = item_times(kinds).charge
    ied = rows[len(kinds) + 1 + thrown_names().index("weapon_c4_ied")]
    assert tuple(rows[1]) == (ticks(1.24), ticks(0.54), ticks(1.28))
    assert tuple(ied) == (ticks(1.36), ticks(0.63), ticks(1.36))


def test_the_ticks_are_those_of_the_simulator() -> None:
    assert pytest.approx(round(FUSE / TICK)) == FUSE_TICKS


# The longest time from a blast to that of the grenade it sets off (`jaxexplosives.SET_OFF_SECONDS`).
SET_OFF_TICKS = ticks(0.3)


@pytest.mark.parametrize(
    ("who", "mates", "goes"), [(FOE, False, True), (OWNER, False, True), (MATE, False, False), (MATE, True, True)]
)
def test_a_blast_sets_a_lying_grenade_off_and_that_of_a_mate_only_where_the_server_says_so(
    who: int, mates: bool, goes: bool
) -> None:
    world = World(mates=mates)
    world.drop()
    world.lay(500.0, who)
    world.blow(who)
    assert world.lies()  # it goes off 0.2 to 0.3 s after the blast
    world.step(SET_OFF_TICKS)
    assert world.lies() is not goes


@pytest.mark.parametrize(("kind", "boxes"), [(SMOKE, ()), (FRAG, (WALL,))])
def test_a_blast_does_nothing_to_a_lying_smoke_grenade_or_behind_a_wall(
    kind: int, boxes: tuple[tuple[float, ...], ...]
) -> None:
    world = World(boxes=boxes, smoke=True)
    world.drop(kind=kind)
    world.lay(500.0, FOE)
    world.blow(FOE)
    world.step(SET_OFF_TICKS)
    assert world.lies()


def test_the_damage_of_two_blasts_to_a_lying_grenade_adds_up() -> None:
    # 1074 units away a charge does 40 of the 50 that the grenade holds.
    world = World()
    world.drop()
    for blast in range(2):
        world.lay(1074.0, FOE)
        world.blow(FOE)
        world.step(SET_OFF_TICKS)
        assert world.lies() is (blast == 0)


def test_a_grenade_that_an_enemy_set_off_hurts_as_the_enemys() -> None:
    # The charge is 1000 units from the grenade and does not reach the teammate of the thrower, 300 units behind it.
    lost = {}
    for who in (OWNER, FOE):
        world = World({MATE: -300.0})
        world.drop()
        world.lay(1000.0, who)
        world.blow(who)
        assert world.lost(MATE) == 0.0
        world.step(SET_OFF_TICKS)
        lost[who] = world.lost(MATE)
    assert lost[FOE] > 0.0
    assert lost[OWNER] == pytest.approx(ROUND_SERVER.friendly_fire_damage * lost[FOE], abs=0.1)
