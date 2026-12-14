"""The burn of players in the simulator's fire: flames from each hit, damage after leaving the fire, prone, spread."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim.core import AgentSpec
from mapgen.sim.explosive_use import ExplosiveCommand, ExplosiveFeatures
from mapgen.sim.fire import FireValues
from mapgen.sim.jaxexplosives import JaxExplosives
from tests.sim.jax_support import ATTACK, DEFEND, corridor_map
from tests.sim.support import new_batch
from tests.sim.test_explosive_use import _tables

FIRE_ON = ExplosiveFeatures(frag=True, smoke=True, launcher=True, fire=True)
# A fire 240 units wide that burns for half a second and takes 1 health a tick, so what the flames add is clear.
SMALL = FireValues(radius=240.0, start_radius=240.0, spread_seconds=0.1, lifetime=0.5, tick_seconds=0.1, damage=1.0)
# The flames: 7 s each, 0.5 health per flame every 0.5 s (the interim rate), spread every 1 s within 95 units.


# Where each area lies, for the spread tests: the fire is at area 6; area 7 is inside its radius (240), and the
# others lie outside it, 95 units (area 8), 96 (area 9) and 90 (area 10) from area 7.
SPREAD_PLACES = {6: (0.0, 0.0), 7: (230.0, 0.0), 8: (325.0, 0.0), 9: (230.0, 96.0), 10: (230.0, -90.0)}


def _room(prone: set[int], areas: dict[int, int], places: dict[int, tuple[float, float]] | None = None) -> Any:
    """Agent 0 throws a molotov at area 6 from area 1; agent n stands in area `areas[n]` (agent 1 is in the fire's
    centre by default). The areas named in `places` are moved to those (x, y); the others keep their place."""
    count = max([1, *areas, *prone]) + 1
    sim = corridor_map()
    if places:
        moved = []
        for a in sim.areas:
            x, y = places.get(a.id, (a.center[0], a.center[1]))
            corners = ((x - 5, y - 5, 0.0), (x + 5, y - 5, 0.0), (x + 5, y + 5, 0.0), (x - 5, y + 5, 0.0))
            moved.append(replace(a, center=(x, y, 0.0), corners=corners))
        sim = replace(sim, areas=tuple(moved))
    agents = [AgentSpec(ATTACK, ((1,),))] + [AgentSpec(DEFEND, ((areas.get(i, 6),),)) for i in range(1, count)]
    command = ExplosiveCommand(0, 1, 0, "fire", 6)
    hook = JaxExplosives(
        _tables(sim), [{"fire": 1}] + [{}] * (count - 1), [command], features=FIRE_ON, fire_values=SMALL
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
        features=ExplosiveFeatures(frag=True, smoke=True, launcher=True),
    )
    batch = new_batch("jax", sim, agents, seed=1, rounds=1, time_limit=60.0, hooks=(hook,), ends_on_arrival=False)
    assert "flame_until" not in batch.state
