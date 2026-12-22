"""The played guns hold, load and share their rounds as the ammunition run of the engine check measured.

The expected values are the operator's rows of that run (TUG checkpoint theater, three equal tries for each), copied
from the report and not read from the gun table."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import weapon_stats as ws
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.constants import TICK
from mapgen.sim.guns import GUNS, Gun
from mapgen.sim.jaxbatch import JaxBatch, JaxEngagement
from mapgen.sim.jaxguns import gun_state, gun_tables, gun_tick
from tests.sim.jax_support import ATTACK, DEFEND, corridor_map
from tests.sim.test_drops_engine import _aim_and_use, _held_gun, _kill_agent_1, _micro_map
from tests.sim.test_jax_guns import _shot_times, _steps

# Shots from a full gun until the clip and the chamber were empty.
SHOTS = {"weapon_uzi": 30, "weapon_m16a1": 30, "weapon_rpk": 75, "weapon_mp5": 30, "weapon_scar": 20}
# Seconds from the reload press on that empty gun until the magazine is in.
DRY_RELOAD = {
    "weapon_uzi": 4.203,
    "weapon_m16a1": 2.843,
    "weapon_rpk": 5.312,
    "weapon_mp5": 3.140,
    "weapon_scar": 2.843,
}
# The reserve of a shotgun bought with the chest rig.
RESERVE = {"weapon_m590": 40, "weapon_toz": 30, "weapon_m1014": 26}
# The full load of an empty gun: the seconds from the reload press to the last round, and from there to the first shot.
LAST_ROUND_TO_SHOT = {"weapon_m590": 0.953, "weapon_m40a1": 1.515}

# When each round of that load went in, back from the measured last one. The m590 took 9 rounds: the simulator's gun is
# full after 8, because it does not count the round in the chamber apart.
ROUNDS_IN = {
    "weapon_m590": [8.453 - 0.7343 * k for k in range(8, 0, -1)],
    "weapon_m40a1": [4.500 - 0.8125 * k for k in range(4, -1, -1)],
}


def _still(gun: Gun) -> Gun:
    """`gun` without its rack, so a fight starts at once."""
    return replace(gun, rack=0.0)


@pytest.fixture(scope="module")
def dry_run() -> list[dict[str, np.ndarray[Any, Any]]]:
    """The guns of `SHOTS`, one per agent, full at the start: each fires at an enemy that never dies until it is dry,
    and then reloads."""
    guns = [_still(GUNS[weapon]) for weapon in SHOTS]
    count = len(guns)
    engagement = JaxEngagement(
        ["rifle"] * (count + 1),
        reactions=[0.1] * count + [1000.0],
        rate_scales=[0.0] * (count + 1),
        guns=[*guns, _still(GUNS["weapon_m4a1"])],
    )
    agents = [AgentSpec(ATTACK, ((1,),))] * count + [AgentSpec(DEFEND, ((10,),))]
    batch = JaxBatch(
        corridor_map(), agents, seed=3, rounds=1, time_limit=60.0, hooks=(engagement,), ends_on_arrival=False
    )
    return _steps(batch, 170)


@pytest.mark.parametrize("weapon", list(SHOTS))
def test_a_full_gun_fires_the_measured_rounds_before_it_is_dry(
    dry_run: list[dict[str, np.ndarray[Any, Any]]], weapon: str
) -> None:
    me = list(SHOTS).index(weapon)
    dry = next(i for i, s in enumerate(dry_run) if s["clip"][me] == 0)
    assert sum(int(s["shots"][me]) for s in dry_run[: dry + 1]) == SHOTS[weapon]
    # The gun that a drawn weapon plays holds the same.
    doc = ws.load()
    assert ws.gun(doc, ws.configure(doc, weapon)).magazine == SHOTS[weapon]


@pytest.mark.parametrize("weapon", list(DRY_RELOAD))
def test_a_dry_gun_reloads_in_the_measured_time(dry_run: list[dict[str, np.ndarray[Any, Any]]], weapon: str) -> None:
    me = list(SHOTS).index(weapon)
    pressed = next(i for i, s in enumerate(dry_run) if s["kind"][me] != 0)
    assert int(dry_run[pressed]["clip"][me]) == 0
    loaded = next(i for i, s in enumerate(dry_run) if i > pressed and s["kind"][me] == 0)
    assert int(dry_run[loaded]["clip"][me]) + int(dry_run[loaded]["shots"][me]) == SHOTS[weapon]
    # A reload starts at the end of a tick and its magazine goes in within one.
    assert DRY_RELOAD[weapon] - 0.016 <= (loaded - pressed) * TICK <= DRY_RELOAD[weapon] + TICK + 0.016


@pytest.mark.parametrize("weapon", sorted(RESERVE))
def test_a_shotgun_with_the_chest_rig_carries_the_measured_reserve(weapon: str) -> None:
    doc = ws.load()
    assert ws.gun(doc, ws.configure(doc, weapon)).spares == RESERVE[weapon]


def _full_load(weapon: str) -> list[dict[str, np.ndarray[Any, Any]]]:
    """The gun of one agent, empty at the start, loads until it is full; the trigger is held from then on."""
    gun = GUNS[weapon]
    tables = gun_tables([gun])
    g: Any = {k: jnp.asarray(v[0]) for k, v in gun_state([gun], tables, 1).items()}
    g = {**g, "clip": jnp.zeros(1, jnp.int32), "estimate": jnp.zeros(1, jnp.float32)}
    yes = jnp.ones(1, bool)

    @jax.jit
    def step(g: Any, tick: Any, held: Any) -> Any:
        key = jax.random.key(0)
        nobody = jnp.zeros(1, jnp.int32)
        return gun_tick(tables, g, alive=yes, aiming=held, sees=held, live=True, tick=tick, target=nobody, key=key)

    states: list[dict[str, np.ndarray[Any, Any]]] = []
    held = False
    for tick in range(1, 130):
        g = step(g, tick, yes & held)
        states.append({k: np.asarray(v) for k, v in g.items()})
        held = held or int(states[-1]["clip"][0]) == gun.magazine
    return states


@pytest.mark.parametrize("weapon", sorted(LAST_ROUND_TO_SHOT))
def test_a_full_round_by_round_load_holds_the_gun_for_the_measured_time_after_its_last_round(weapon: str) -> None:
    states = _full_load(weapon)
    full = next(i for i, s in enumerate(states) if int(s["clip"][0]) == GUNS[weapon].magazine)
    shot = _shot_times(states, 0)[0]
    # The last round went in within the tick that ends at (full + 1) ticks.
    after = shot - (full + 1) * TICK
    assert LAST_ROUND_TO_SHOT[weapon] - TICK - 0.016 <= after <= LAST_ROUND_TO_SHOT[weapon] + 0.016
    pressed = next(i for i, s in enumerate(states) if s["kind"][0] != 0)
    for rounds, expected in enumerate(ROUNDS_IN[weapon], start=1):
        arrived = next(i for i, s in enumerate(states) if int(s["clip"][0]) >= rounds)
        assert expected - 0.016 <= (arrived - pressed) * TICK <= expected + TICK + 0.016


def _pick_up(held: Gun, lying: Gun) -> tuple[list[int], list[int], JaxBatch]:
    """Agent 0 carries `held` and picks up `lying`, the gun of the dead agent 1: its magazines before and after."""
    engagement = JaxEngagement(
        ["rifle", "rifle"], reactions=[1000.0, 1000.0], rate_scales=[0.0, 0.0], guns=[held, lying], drops=True
    )
    batch = JaxBatch(
        _micro_map(wall=False),
        [AgentSpec(ATTACK, ((1,),)), AgentSpec(DEFEND, ((2,),))],
        seed=3,
        rounds=1,
        time_limit=40.0,
        hooks=(engagement,),
        ends_on_arrival=False,
    )
    batch.state["view"] = np.full((1, 2, 2), np.nan, np.float32)
    batch.step()
    batch.hook_state[0]["gun_clip"][0, 1] = 7
    where = _kill_agent_1(batch)
    before = np.asarray(batch.hook_state[0]["gun_mags"])[0, 0].tolist()
    _aim_and_use(batch, where)
    assert _held_gun(batch) == 1
    assert int(np.asarray(batch.hook_state[0]["gun_clip"])[0, 0]) == 7
    return before, np.asarray(batch.hook_state[0]["gun_mags"])[0, 0].tolist(), batch


def test_a_picked_up_m4a1_loads_the_magazines_of_an_mk18() -> None:
    before, after, batch = _pick_up(GUNS["weapon_mk18"], GUNS["weapon_m4a1"])
    assert sum(before) > 0
    assert after == before
    batch.state["use_press"][0, 0] = False
    states = _steps(batch, 50)
    assert max(int(s["clip"][0]) for s in states) >= 30


def test_a_picked_up_m4a1_does_not_load_the_magazines_of_an_m249() -> None:
    before, after, _ = _pick_up(GUNS["weapon_m249"], GUNS["weapon_m4a1"])
    assert sum(before) > 0
    assert sum(after) == 0


def _loads(held: Gun, lying: Gun) -> bool:
    types = np.asarray(gun_tables([held, lying]).magazine_type)
    return bool(types[0] == types[1])


def test_magazines_of_another_size_and_loose_rounds_of_another_gun_do_not_load() -> None:
    # Not measured, so the simulator gives nothing to the new gun.
    for held, lying in (("weapon_sterling", "weapon_mp5"), ("weapon_m590", "weapon_toz")):
        assert GUNS[held].ammo == GUNS[lying].ammo
        assert not _loads(GUNS[held], GUNS[lying])


def test_the_spares_of_the_same_weapon_load_into_a_team_mates_gun() -> None:
    assert _loads(GUNS["weapon_m4a1"], GUNS["weapon_m4a1"])
    assert _loads(GUNS["weapon_m590"], GUNS["weapon_m590"])


def test_an_ammunition_upgrade_changes_which_magazines_load() -> None:
    doc = ws.load()
    name, upgrade = next(
        (n, u)
        for n, u in sorted(doc["upgrades"].items())
        if u["ammo_type_override"] and "weapon_m4a1" in u["allowed_weapons"]
    )
    plain, changed = (ws.gun(doc, ws.configure(doc, "weapon_m4a1", up)) for up in ((), (name,)))
    assert changed.ammo == upgrade["ammo_type_override"] != plain.ammo
    assert not _loads(changed, plain)
