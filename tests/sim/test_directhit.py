"""A thrown grenade that touches a player hurts an enemy and flies off the body. A molotov flies through."""

from __future__ import annotations

from typing import Any

import jax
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
from mapgen.sim.launcher_flight import area_grid
from mapgen.sim.sightfield import solid_grid_of
from mapgen.sim.thrown import values
from tests.sim.jax_support import ATTACK, DEFEND, corridor_map
from tests.sim.test_batch_reload_throw import _team
from tests.sim.test_grenade_bounce import _floor
from tests.sim.test_one_sight import _field

START, END, AIR, GRAVITY = jnp.asarray([0.0, 0.0, 64.0]), jnp.asarray([800.0, 0.0, 2.0]), 1.0, 680.0
OPEN_FIELD = CollisionMesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=int))
SMOKE = 1


def _touch(*feet: tuple[float, float, float], height: float = 72.0) -> tuple[list[bool], float, list[float]]:
    """Who the whole arc touches, one simulation tick after the other."""
    for tick in range(10):
        who, speed, place = directhit.contact(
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
            return np.asarray(who).tolist(), float(speed), np.asarray(place).tolist()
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


def test_the_grenade_touches_the_side_of_the_hull_at_the_speed_of_the_arc() -> None:
    _, speed, place = _touch((750.0, 0.0, 0.0))
    assert place[0] == pytest.approx(750.0 - HULL_HALF_WIDTH, abs=8.0)
    assert 0.0 <= place[2] <= 72.0
    # 800 units a second along the ground, and between the 0 at the top and the 402 down at the end.
    assert 800.0 < speed < float(np.hypot(800.0, 402.0))


@pytest.mark.parametrize(("speed", "health"), [(500.0, 10.0), (1000.0, 20.0), (1200.0, 32.0), (3000.0, 140.0)])
def test_a_touch_takes_health_by_the_curve_of_the_theater(speed: float, health: float) -> None:
    curve = jnp.asarray(values("weapon_m67").touch.impact, jnp.float32)
    assert float(directhit.taken(curve, speed)) == pytest.approx(health, abs=1e-3)


def test_a_body_throws_a_grenade_evenly_in_every_direction() -> None:
    ways = np.asarray(jax.vmap(directhit.any_way)(jax.random.split(jax.random.key(1), 4000)))
    np.testing.assert_allclose(np.linalg.norm(ways, axis=1), 1.0, atol=1e-5)
    # Even over a sphere: each part of a direction is even between -1 and 1.
    np.testing.assert_allclose(ways.mean(axis=0), 0.0, atol=0.05)
    np.testing.assert_allclose((ways**2).mean(axis=0), 1.0 / 3.0, atol=0.03)


FLOOR = (
    jnp.asarray([[-1000.0, -1000.0, 1000.0, 1000.0]]),
    jnp.zeros((1, 4)),
    jax.tree.map(jnp.asarray, area_grid(np.asarray([[-1000.0, -1000.0, 1000.0, 1000.0]], np.float32))),
)


def _off(leaves: tuple[float, float, float], left: float = 5.0, solid: Any = None) -> tuple[np.ndarray, float]:
    point, area, air = directhit.fly_on(
        jnp.asarray([0.0, 0.0, 60.0]), jnp.asarray(leaves), 680.0, left, 0, 0, FLOOR, jnp.ones((1, 1), bool), solid
    )
    assert int(area) == 0
    return np.asarray(point), float(air)


def test_a_grenade_off_a_body_falls_and_slides_and_a_wall_or_its_fuse_ends_the_way() -> None:
    falls = float(np.sqrt(2 * 60.0 / 680.0))
    point, air = _off((400.0, 0.0, 0.0))
    assert air == pytest.approx(falls, abs=0.03)
    # 168 units in the air, and then the slide with what the floor leaves of 400.
    slides = (400.0 - 163.0 / 290.0 * 680.0 * falls) ** 2 / (2 * 404.0)
    assert point == pytest.approx([400.0 * falls + slides, 0.0, 0.0], abs=12.0)
    early, _ = _off((400.0, 0.0, 0.0), left=0.2)
    assert early == pytest.approx([80.0, 0.0, 60.0 - 340.0 * 0.04], abs=0.5)
    held, _ = _off((400.0, 0.0, 0.0), solid=solid_grid_of(_field([(100.0, -200.0, 0.0, 104.0, 200.0, 200.0)])))
    assert 80.0 <= held[0] <= 100.0
    assert held[2] == pytest.approx(0.0, abs=0.5)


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


def _lost(batch: Any, ticks: int, *, uncooked: bool = False) -> float:
    """The health that agent 1 loses in `ticks`. The throws are cooked to go off as they land; one that is not
    (`uncooked`) goes off 4 seconds later, so what it does after a touch can be seen."""
    for _ in range(ticks):
        batch.step()
        own = batch.hook_state[1]
        thrown = np.asarray(own["land_release"]) >= 0
        if uncooked and thrown.any():
            own["blast_tick"] = np.asarray(own["blast_tick"]) + np.where(thrown, 40, 0).astype(np.int32)
            uncooked = False
    assert not uncooked, "nobody threw"
    return 100.0 - float(np.asarray(batch.state["health"])[0, 1])


def _place(batch: Any) -> tuple[float, bool]:
    """How far from agent 1 the one thrown grenade lies, and whether it flew off a player."""
    own = batch.hook_state[1]
    (slot,) = np.flatnonzero(np.asarray(own["land_release"])[0] >= 0)
    gap = np.asarray(own["land_point"])[0, slot] - np.asarray(batch.state["positions"])[0, 1]
    return float(np.linalg.norm(gap[:2])), bool(np.asarray(own["land_late"])[0, slot] > 0)


def _speed_off(batch: Any) -> float:
    """At least the speed that the grenade left the body with, from its drop and its time in the air. The way along the
    ground has the slide in it, so only the part up or down is exact."""
    own = batch.hook_state[1]
    (slot,) = np.flatnonzero(np.asarray(own["land_release"])[0] >= 0)
    start, end = (np.asarray(own[k])[0, slot] for k in ("land_from", "land_point"))
    air = float(np.asarray(own["land_air"])[0, slot])
    assert air > 0.0, "it went off on the body"
    up = (end[2] - start[2]) / air + 0.5 * 680.0 * air
    return float(np.hypot(np.linalg.norm((end - start)[:2]) / air, up))


def test_a_smoke_that_touches_a_player_hurts_once_and_goes_off_beside_them() -> None:
    batch = _throw(SMOKE, "smoke", there=True)
    lost = _lost(batch, 70, uncooked=True)
    # One hit at the speed of a throw: about 1,000 units a second.
    assert 16.0 < lost < 32.0
    away, flew_off = _place(batch)
    assert flew_off
    # With 0.06 of its speed it gets no further than this in its fall.
    assert away < 60.0
    assert 20.0 < _speed_off(batch) < 90.0


def test_a_smoke_past_nobody_hurts_nobody() -> None:
    batch = _throw(SMOKE, "smoke", there=False)
    assert _lost(batch, 70) == 0.0
    assert not _place(batch)[1]


def test_a_smoke_that_touches_a_teammate_takes_no_health_and_flies_off_with_more_of_its_speed() -> None:
    batch = _throw(SMOKE, "smoke", there=True, team=ATTACK)
    assert _lost(batch, 70, uncooked=True) == 0.0
    assert _place(batch)[1]
    assert _speed_off(batch) > 250.0, "off an enemy it has 60"


def test_no_throw_slides_so_its_arc_ends_where_the_table_says_it_lands() -> None:
    """A throw is cooked to go off as it lands. The contact test of the arc counts on that."""
    table = explosives.build_tables(corridor_map(), _floor("concrete")).landing
    assert table is not None
    assert table.valid.any()
    assert (table.flight - table.air)[table.valid].max() < 0.1
