"""A thrown grenade that touches a player hurts that player and falls down there. A molotov flies through."""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.geometry.collision import CollisionMesh
from mapgen.sim import directhit, explosives
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.explosive_use import ExplosiveFeatures
from mapgen.sim.hullfield import HULL_HALF_WIDTH, STANCE_HEIGHTS
from mapgen.sim.jaxbatch import JaxBatch, JaxPolicies
from mapgen.sim.jaxexplosives import JaxExplosives
from tests.sim.jax_support import ATTACK, DEFEND, corridor_map
from tests.sim.test_batch_reload_throw import _team
from tests.sim.test_grenade_bounce import _floor

START, END, AIR, GRAVITY = jnp.asarray([0.0, 0.0, 64.0]), jnp.asarray([800.0, 0.0, 2.0]), 1.0, 680.0
OPEN_FIELD = CollisionMesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=int))
SMOKE = 1


def _touch(*feet: tuple[float, float, float], height: float = 72.0) -> tuple[list[bool], float, list[float]]:
    """Who the whole arc touches, one simulation tick after the other."""
    for tick in range(10):
        who, speed, falls = directhit.contact(
            START,
            END,
            AIR,
            GRAVITY,
            jnp.float32(0.1 * tick),
            jnp.float32(0.1 * (tick + 1)),
            jnp.asarray(feet, jnp.float32),
            jnp.full(len(feet), height),
            jnp.ones(len(feet), bool),
        )
        if bool(who.any()):
            return np.asarray(who).tolist(), float(speed), np.asarray(falls).tolist()
    return [False] * len(feet), 0.0, []


def test_a_grenade_touches_the_first_player_that_its_arc_passes_through() -> None:
    # The arc is 118 units high in its middle, so it flies over a player who stands there.
    assert _touch((400.0, 0.0, 0.0))[0] == [False]
    assert _touch((790.0, 0.0, 0.0), (750.0, 0.0, 0.0))[0] == [False, True]
    assert _touch((750.0, 40.0, 0.0))[0] == [False], "beside the line"


def test_a_grenade_leaves_the_hand_through_a_teammate_whose_hull_overlaps_the_thrower() -> None:
    wide = 2 * HULL_HALF_WIDTH
    assert _touch((0.0, 0.0, 0.0), (wide - 1.0, 0.0, 0.0))[0] == [False, False]
    assert _touch((wide + 1.0, 0.0, 0.0))[0] == [True], "one who stands clear in front of the thrower stops it"
    assert _touch((0.0, 0.0, 0.0), (750.0, 0.0, 0.0))[0] == [False, True], "and it still touches the next one"


def test_a_grenade_flies_over_a_prone_player_that_it_would_touch_standing() -> None:
    assert _touch((700.0, 0.0, 0.0))[0] == [True]
    assert _touch((700.0, 0.0, 0.0), height=STANCE_HEIGHTS[2])[0] == [False]


def test_the_grenade_falls_down_in_front_of_the_player_and_its_speed_is_that_of_the_arc() -> None:
    _, speed, falls = _touch((750.0, 0.0, 0.0))
    assert falls == pytest.approx([750.0 - directhit.FALLS_BEFORE, 0.0, 0.0], abs=1e-3)
    # 800 units a second along the ground, and between the 0 at the top and the 402 down at the end.
    assert 800.0 < speed < float(np.hypot(800.0, 402.0))


def _throw(kind: int, name: str, there: bool, team: int = DEFEND, mesh: CollisionMesh = OPEN_FIELD) -> Any:
    """A batch in which agent 0 throws `name` from the first area to the sixth, 500 units away. Agent 1 stands in the
    sixth area (`there`), or far behind it."""
    sim = corridor_map()
    agents = [AgentSpec(ATTACK, ((1,),)), AgentSpec(team, ((6,) if there else (10,),))]
    features = ExplosiveFeatures(frag=True, smoke=True, fire=True)
    hooks = (
        JaxPolicies(sim, {ATTACK: _team(kind=kind, area=6)}, [1]),
        JaxExplosives(explosives.build_tables(sim, mesh), [{name: 1}, {}], features=features, policy_throws=True),
    )
    return JaxBatch(sim, agents, seed=3, rounds=1, time_limit=12.0, hooks=hooks, ends_on_arrival=False)


def test_a_thrower_with_a_teammate_on_the_same_place_still_reaches_the_target() -> None:
    sim = corridor_map()
    agents = [AgentSpec(ATTACK, ((1,),)), AgentSpec(ATTACK, ((1,),)), AgentSpec(DEFEND, ((10,),))]
    hooks = (
        JaxPolicies(sim, {ATTACK: _team(kind=SMOKE, area=6)}, [1]),
        JaxExplosives(
            explosives.build_tables(sim, OPEN_FIELD),
            [{"smoke": 1}, {}, {}],
            features=ExplosiveFeatures(smoke=True),
            policy_throws=True,
        ),
    )
    batch = JaxBatch(sim, agents, seed=3, rounds=1, time_limit=12.0, hooks=hooks, ends_on_arrival=False)
    for _ in range(70):
        places = np.asarray(batch.state["positions"]).copy()
        places[0, 1] = places[0, 0]
        batch.state["positions"] = places
        batch.step()
    own = batch.hook_state[1]
    (slot,) = np.flatnonzero(np.asarray(own["land_release"])[0] >= 0)
    target = next(a.center for a in sim.areas if a.id == 6)
    assert np.asarray(own["land_point"])[0, slot, :2] == pytest.approx(target[:2], abs=1.0)


def _lost(batch: Any, ticks: int) -> float:
    for _ in range(ticks):
        batch.step()
    return 100.0 - float(np.asarray(batch.state["health"])[0, 1])


def _falls_before(batch: Any) -> float:
    """How far from agent 1 the one thrown grenade lies."""
    own = batch.hook_state[1]
    (slot,) = np.flatnonzero(np.asarray(own["land_release"])[0] >= 0)
    gap = np.asarray(own["land_point"])[0, slot] - np.asarray(batch.state["positions"])[0, 1]
    return float(np.linalg.norm(gap[:2]))


def test_a_smoke_that_touches_a_player_hurts_once_and_goes_off_in_front_of_them() -> None:
    batch = _throw(SMOKE, "smoke", there=True)
    lost = _lost(batch, 70)
    speed = lost / directhit.DAMAGE_PER_SPEED
    assert 400.0 < speed < 1200.0, "one hit at the speed of a throw"
    assert _falls_before(batch) == pytest.approx(directhit.FALLS_BEFORE, abs=0.1)


def test_a_smoke_past_nobody_hurts_nobody() -> None:
    assert _lost(_throw(SMOKE, "smoke", there=False), 70) == 0.0


def test_a_smoke_that_touches_a_teammate_takes_no_health_and_falls_down_there_too() -> None:
    batch = _throw(SMOKE, "smoke", there=True, team=ATTACK)
    assert _lost(batch, 70) == 0.0
    assert _falls_before(batch) == pytest.approx(directhit.FALLS_BEFORE, abs=0.1)


def test_no_throw_slides_so_its_arc_ends_where_the_table_says_it_lands() -> None:
    """A throw is cooked to go off as it lands. The contact test of the arc counts on that."""
    table = explosives.build_tables(corridor_map(), _floor("concrete")).landing
    assert table is not None
    assert table.valid.any()
    assert (table.flight - table.air)[table.valid].max() < 0.1
