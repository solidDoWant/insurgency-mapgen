"""The burn of players in the simulator's fire: flames from each hit, damage after leaving the fire, prone, spread."""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping
from dataclasses import replace
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.explosive_use import FIRE, ExplosiveCommand, ExplosiveFeatures
from mapgen.sim.fire import FireValues, area_damage_facts, fire_values
from mapgen.sim.jaxexplosives import JaxExplosives
from tests.sim.jax_support import ATTACK, DEFEND, corridor_map
from tests.sim.support import new_batch
from tests.sim.test_explosive_use import _tables

FIRE_ON = ExplosiveFeatures(frag=True, smoke=True, fire=True, player_burn=True)
# A fire 240 units wide that burns for half a second and takes 1 health a tick, so what the flames add is clear.
SMALL = FireValues(radius=240.0, start_radius=240.0, spread_seconds=0.1, lifetime=0.5, tick_seconds=0.1, damage=1.0)
# The flames: 7 s each, 0.5 health per flame every 0.5 s (the interim rate), spread every 1 s within 95 units.


# Where each area lies, for the spread tests: the fire is at area 6; area 7 is inside its radius (240), and the
# others lie outside it, 95 units (area 8), 96 (area 9) and 90 (area 10) from area 7.
SPREAD_PLACES = {6: (0.0, 0.0), 7: (230.0, 0.0), 8: (325.0, 0.0), 9: (230.0, 96.0), 10: (230.0, -90.0)}


def _room(
    prone: set[int],
    areas: dict[int, int],
    places: Mapping[int, tuple[float, ...]] | None = None,
    *,
    teams: dict[int, int] | None = None,
    throws: int = 1,
    same_slot: bool = False,
    values: FireValues = SMALL,
    kind: str = "fire",
    water: tuple[Any, ...] = (),
) -> Any:
    """Agent 0 throws a molotov at area 6 from area 1; agent n stands in area `areas[n]` (agent 1 is in the fire's
    centre by default). The areas named in `places` are moved to those (x, y) or
    (x, y, z); the others keep their place."""
    count = max([1, *areas, *prone]) + 1
    sim = replace(corridor_map(), water=water)
    if places:
        moved = []
        for a in sim.areas:
            x, y, z = (*places.get(a.id, a.center), 0.0)[:3]
            corners = ((x - 5, y - 5, z), (x + 5, y - 5, z), (x + 5, y + 5, z), (x - 5, y + 5, z))
            moved.append(replace(a, center=(x, y, z), corners=corners))
        sim = replace(sim, areas=tuple(moved))
    agents = [AgentSpec(ATTACK, ((1,),))] + [
        AgentSpec((teams or {}).get(i, DEFEND), ((areas.get(i, 6),),)) for i in range(1, count)
    ]
    # `same_slot`: the throw comes late, so a test lights the fires of one slot's ring itself.
    commands = [ExplosiveCommand(0, 1, 0, kind, 6)] * throws
    if same_slot:
        commands = [ExplosiveCommand(0, 50, 0, kind, 6)] * throws
    hook = JaxExplosives(
        _tables(sim), [{kind: throws}] + [{}] * (count - 1), commands, features=FIRE_ON, fire_values=values
    )
    batch = new_batch("jax", sim, agents, seed=1, rounds=1, time_limit=60.0, hooks=(hook,), ends_on_arrival=False)
    batch.state["prone"] = jnp.asarray([[i in prone for i in range(count)]])
    return batch


def _flames(batch: Any) -> list[int]:
    until = np.asarray(batch.state["flame_until"])[0]
    return [int((row > int(batch.tick)).sum()) for row in until]


def _health(batch: Any) -> list[float]:
    return [float(v) for v in np.asarray(batch.state["health"])[0]]


def _run(batch: Any, steps: int) -> list[list[int]]:
    seen = []
    for _ in range(steps):
        batch.step()
        seen.append(_flames(batch))
    return seen


def test_each_hit_of_the_fire_adds_a_flame_while_the_player_stands_in_it() -> None:
    batch = _room(set(), {})
    flames = [f[1] for f in _run(batch, 8)]
    first = flames.index(1)
    assert flames[first : first + 3] == [1, 2, 3], "one more flame for every hit"
    assert flames[first + 4] == 5, "the fire (0.5 s long) hit five times"


def test_the_flames_go_on_burning_after_the_fire_and_stop_seven_seconds_after_the_last_hit() -> None:
    batch = _room(set(), {})
    series = _run(batch, 120)
    flames = [f[1] for f in series]
    last_hit = max(i for i in range(1, len(flames)) if flames[i] > flames[i - 1])
    assert flames[last_hit] == 5
    assert flames[last_hit + 65] > 0, "still burning 6.5 s after the last hit, and the fire has long been out"
    assert flames[last_hit + 72] == 0, "every flame is out after 7 s"


def test_the_flames_keep_taking_health_until_they_go_out() -> None:
    batch = _room(set(), {})
    _run(batch, 8)
    after_fire = _health(batch)[1]
    _run(batch, 10)
    assert _health(batch)[1] < after_fire, "the fire is out and the health still falls"
    _run(batch, 100)
    settled = _health(batch)[1]
    _run(batch, 30)
    assert _health(batch)[1] == settled


def test_the_flames_deal_half_a_health_each_per_flame_tick() -> None:
    batch = _room(set(), {})
    _run(batch, 8)
    # Five flames put out on the same ticks: from here every half second they take 5 * 0.5.
    before = _health(batch)[1]
    steps = 0
    while steps < 5 and _health(batch)[1] == before:
        batch.step()
        steps += 1
    assert before - _health(batch)[1] == pytest.approx(2.5)


def test_a_prone_player_catches_no_flame_from_the_fire() -> None:
    batch = _room({1}, {})
    flames = _run(batch, 40)
    assert max(f[1] for f in flames) == 0
    assert _health(batch)[1] < 100.0, "the fire itself still hurts"


def test_going_prone_puts_out_every_flame_at_once() -> None:
    batch = _room(set(), {})
    _run(batch, 8)
    assert _flames(batch)[1] == 5
    batch.state["prone"] = jnp.asarray([[False, True]])
    batch.step()
    assert _flames(batch)[1] == 0


def _spread_room_flames() -> list[list[int]]:
    """Agent 1 burns in area 7; agent 2 is 95 units from it, agent 3 96 and agent 4 (prone) 90."""
    return _run(_room({4}, {1: 7, 2: 8, 3: 9, 4: 10}, SPREAD_PLACES), 40)


def test_a_burning_player_sets_a_standing_player_within_95_units_alight() -> None:
    flames = _spread_room_flames()
    assert max(f[1] for f in flames) > 0
    assert max(f[2] for f in flames) > 0


def test_the_spread_skips_a_player_96_units_away() -> None:
    assert max(f[3] for f in _spread_room_flames()) == 0


def test_the_spread_skips_a_prone_player() -> None:
    assert max(f[4] for f in _spread_room_flames()) == 0


def test_the_burn_state_exists_only_with_the_fire_switch_on() -> None:
    agents = [AgentSpec(ATTACK, ((1,),)), AgentSpec(DEFEND, ((6,),))]
    sim = corridor_map()
    hook = JaxExplosives(
        _tables(sim),
        [{"frag": 1}, {}],
        [ExplosiveCommand(0, 1, 0, "frag", 6)],
        features=ExplosiveFeatures(frag=True, smoke=True),
    )
    batch = new_batch("jax", sim, agents, seed=1, rounds=1, time_limit=60.0, hooks=(hook,), ends_on_arrival=False)
    assert "flame_until" not in batch.state


def _increases(batch: Any, agent: int, steps: int) -> list[int]:
    """The ticks after which `agent` holds more flames than a step before."""
    ticks, last = [], 0
    for _ in range(steps):
        batch.step()
        now = _flames(batch)[agent]
        if now > last:
            ticks.append(int(batch.tick))
        last = now
    return ticks


def test_the_spread_lights_a_player_only_once_a_second() -> None:
    ticks = _increases(_room(set(), {1: 7, 2: 8}, SPREAD_PLACES), 2, 60)
    assert len(ticks) >= 3
    assert {b - a for a, b in itertools.pairwise(ticks)} == {10}, "one second apart, a tick being 0.1 s"


def test_the_spread_reaches_a_player_of_the_other_team() -> None:
    flames = _run(_room(set(), {1: 7, 2: 8}, SPREAD_PLACES, teams={2: ATTACK}), 40)
    assert max(f[2] for f in flames) > 0


def test_the_spread_distance_counts_height() -> None:
    # Area 8 lies 95 units straight above area 7, area 9 lies 96 below it; the fire's own height limit keeps both
    # out of the fire.
    places = {6: (0.0, 0.0), 7: (230.0, 0.0), 8: (230.0, 0.0, 95.0), 9: (230.0, 0.0, -96.0)}
    flames = _run(_room(set(), {1: 7, 2: 8, 3: 9}, places), 40)
    assert max(f[2] for f in flames) > 0
    assert max(f[3] for f in flames) == 0


def test_two_fires_that_hit_in_one_tick_light_two_flames() -> None:
    flames = [f[1] for f in _run(_room(set(), {}, throws=2), 8)]
    first = flames.index(2)
    assert 1 not in flames[: first + 1], "never one flame: both fires hit at once"
    assert flames[first + 1] == 4


def test_two_fires_of_one_command_slot_that_overlap_add_two_flames_a_tick() -> None:
    batch = _room(set(), {}, same_slot=True)
    # The throw is 50 ticks off; two fires of slot 0's ring are lit by hand on the player in area 6.
    start, area, centre, kind = (
        np.asarray(batch.state[k]).copy() for k in ("fire_start", "fire_area", "fire_center", "fire_kind")
    )
    start[0, 0, :2] = 0
    area[0, 0, :2] = np.asarray(batch.state["area_index"])[0, 1]
    centre[0, 0, :2] = np.asarray(batch.state["positions"])[0, 1]
    kind[0, 0, :2] = FIRE
    batch.state.update(
        fire_start=jnp.asarray(start),
        fire_area=jnp.asarray(area),
        fire_center=jnp.asarray(centre),
        fire_kind=jnp.asarray(kind),
    )
    batch.step()
    assert _flames(batch)[1] == 2, "one flame for each fire that hit"


def test_a_player_placed_again_loses_its_flames() -> None:
    batch = _room(set(), {})
    _run(batch, 8)
    assert _flames(batch)[1] > 0
    mask = jnp.asarray([False, True])
    placed = batch.place_round({k: v[0] for k, v in batch.state.items()}, mask, jnp.asarray([0, 0]))
    assert np.asarray(placed["flame_until"])[1].max() < 0
    assert np.asarray(placed["flame_until"])[0].max() < 0


def test_seven_seconds_in_an_incendiary_fire_hold_every_flame() -> None:
    values = replace(fire_values(area_damage_facts()["grenade_anm14"]), damage=0.01)
    assert values.tick_seconds == 0.38
    batch = _room(set(), {}, values=values, kind="incendiary")
    peak = max(f[1] for f in _run(batch, 120))
    assert peak >= math.ceil(7 / 0.38)
    assert np.asarray(batch.state["flame_until"]).shape[-1] >= peak
