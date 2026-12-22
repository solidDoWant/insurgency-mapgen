"""Water slows a player by its depth, puts a burning player out and drowns the fire of a grenade."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.model.nav import AreaAttribute
from mapgen.sim import water
from mapgen.sim.jaxmotor import STAND_EYE_HEIGHT, idle_intents, motor_state, motor_step
from mapgen.sim.map import SimArea, SimEdge, read_sim_map, sim_map_document, with_water, write_sim_map
from mapgen.sim.movement import CROUCH_RUN_SPEED
from tests.sim.jax_support import corridor_map
from tests.sim.test_fire_burn import _flames, _room

# The speeds of the player settings (units a second): run, sprint, walk and crouch walk.
RUN, SPRINT, WALK, CROUCH_WALK = 170.0, 288.0, 80.0, 46.0


@pytest.mark.parametrize(
    ("over", "speed", "crouched", "prone", "goes"),
    [
        (11.0, RUN, False, False, RUN),
        (12.0, RUN, False, False, 0.72 * RUN),
        (41.0, SPRINT, False, False, 0.72 * SPRINT),
        (42.0, SPRINT, False, False, WALK),
        (20.0, 100.0, True, False, 100.0),
        (42.0, 100.0, True, False, CROUCH_WALK),
        (50.0, 30.0, True, True, 30.0),
    ],
)
def test_water_slows_a_player_by_its_depth_and_the_stance(
    over: float, speed: float, crouched: bool, prone: bool, goes: float
) -> None:
    assert float(water.slowed(np, speed, over, crouched, prone)) == pytest.approx(goes)


def test_the_depth_is_the_water_over_the_feet_inside_a_box() -> None:
    boxes = water.boxes([[((0.0, 0.0, -50.0), (100.0, 100.0, 10.0)), ((50.0, 0.0, 0.0), (100.0, 100.0, 30.0))], []])
    assert boxes.shape == (2, 2, 2, 3)
    feet = np.array([[10.0, 10.0, -20.0], [60.0, 10.0, 0.0], [10.0, 10.0, 12.0], [200.0, 10.0, 0.0]], np.float32)
    assert water.depth(np, boxes[0], feet).tolist() == [30.0, 30.0, 0.0, 0.0]
    assert water.depth(np, boxes[1], feet).tolist() == [0.0] * 4


def test_wet_and_dry_batches_have_tables_of_one_shape() -> None:
    pool = ((0.0, 0.0, -50.0), (100.0, 100.0, 10.0))
    dry, wet, many = (water.batch_table([pool] * n) for n in (0, 3, 9))
    assert dry.shape == wet.shape == (8, 2, 3)
    assert many.shape == (16, 2, 3)
    feet = np.array([[10.0, 10.0, -20.0]], np.float32)
    assert [float(water.depth(np, t, feet)[0]) for t in (dry, wet, many)] == [0.0, 30.0, 30.0]


def test_a_region_keeps_only_the_water_that_touches_it() -> None:
    near, far = (((0.0, 0.0, -9.0), (10.0, 10.0, 5.0)), ((900.0, 0.0, -9.0), (950.0, 10.0, 5.0)))
    assert water.touching([near, far], (5.0, -50.0), (100.0, 50.0)) == (near,)


def test_a_burning_player_who_steps_into_water_is_out_and_the_fire_lights_no_one_in_it() -> None:
    x, y, _ = next(a.center for a in corridor_map().areas if a.id == 6)
    beside = {7: (x, y + 20.0)}
    dry = _room(set(), {1: 7}, beside)
    # The fire hits for the first time one period after it starts.
    for _ in range(4):
        dry.step()
    assert _flames(dry)[1] >= 1
    # A puddle under the victim, beside the point where the bottle breaks.
    wet = _room(set(), {1: 7}, beside, water=(((x - 500.0, y + 10.0, -10.0), (x + 500.0, y + 500.0, 5.0)),))
    for _ in range(4):
        wet.step()
    assert np.asarray(wet.state["health"])[0, 1] < 100.0, "the fire itself still hurts"
    assert _flames(wet)[1] == 0
    # A flame that burns already goes out too.
    until = np.asarray(wet.state["flame_until"]).copy()
    until[0, 1, 0] = 1000
    wet.state["flame_until"] = until
    wet.step()
    assert _flames(wet)[1] == 0


def test_a_grenade_that_burns_does_nothing_in_water() -> None:
    batch = _room(set(), {1: 6}, water=(((-5000.0, -5000.0, -10.0), (5000.0, 5000.0, 5.0)),))
    for _ in range(4):
        batch.step()
    assert (np.asarray(batch.state["fire_start"]) == -1).all()
    assert np.asarray(batch.state["health"])[0, 1] == 100.0


def test_the_water_of_a_map_slows_its_walks_and_is_kept_in_its_file(tmp_path: Path) -> None:
    dry = corridor_map()
    edge = dry.edges[0]
    pool = ((-5000.0, -5000.0, -10.0), (5000.0, 5000.0, 20.0))
    wet = with_water(dry, [pool])
    assert wet.edges[0].distance == edge.distance
    # The centres are 100 units apart.
    assert wet.edges[0].seconds == pytest.approx(edge.seconds + 100.0 / (0.72 * RUN) - 100.0 / RUN)
    assert with_water(dry, []).edges == dry.edges
    kept = read_sim_map(write_sim_map(wet, tmp_path))
    assert kept.water == (pool,)
    assert kept.edges[0].seconds == pytest.approx(wet.edges[0].seconds, abs=1e-6), "a file keeps six decimals"


def _link(kind: str, *wet: int, attributes: int = 0) -> float:
    """The extra seconds of a link from an area 60 units wide to one of 200; those of `wet` (0, 1) are in deep water."""

    def area(i: int, west: float, east: float) -> SimArea:
        corners = ((west, 0.0, 0.0), (east, 0.0, 0.0), (east, 100.0, 0.0), (west, 100.0, 0.0))
        return SimArea(i, ((west + east) / 2.0, 50.0, 0.0), attributes, corners, None)

    areas = (area(1, 0.0, 60.0), area(2, 60.0, 260.0))
    dry = replace(corridor_map(), areas=areas, edges=(SimEdge(1, 2, 130.0, 5.0, kind),), stages=())
    pools = [((0.0, 0.0, -10.0), (60.0, 100.0, 50.0)), ((60.0, 0.0, -10.0), (260.0, 100.0, 50.0))]
    return with_water(dry, [pools[i] for i in wet]).edges[0].seconds - 5.0


@pytest.mark.parametrize(("wet", "way"), [((), 0.0), ((0,), 30.0), ((1,), 100.0), ((0, 1), 130.0)])
def test_only_the_way_inside_a_wet_area_takes_longer(wet: tuple[int, ...], way: float) -> None:
    extra = way / WALK - way / RUN
    assert _link("walk", *wet) == pytest.approx(extra)
    assert _link("drop", *wet) == pytest.approx(extra), "the time of the fall stays"
    assert _link("ladder", *wet) == 0.0


def test_a_link_that_meets_no_water_stays_as_it_is() -> None:
    dry = corridor_map()
    far, beside = ((9000.0, 0.0, -10.0), (9100.0, 100.0, 50.0)), ((-50.0, 0.0, -10.0), (10.0, 100.0, 50.0))
    for pools in ([], [far], [beside]):
        wet = with_water(dry, pools)
        assert sim_map_document(wet) == {**sim_map_document(dry), "water": sim_map_document(wet)["water"]}
        assert wet.water == tuple(pools)
        assert all(a is b for a, b in zip(wet.edges, dry.edges, strict=True))


def test_only_the_wet_part_of_a_way_takes_longer() -> None:
    """The pool covers the middle 50 of the 100 units between two centres, and neither centre."""
    dry = corridor_map()
    edge = next(e for e in dry.edges if (e.source, e.target) == (1, 2))
    x, _, _ = dry.areas[0].center
    pool = ((x + 25.0, 0.0, -10.0), (x + 75.0, 100.0, 50.0))
    extra = next(e for e in with_water(dry, [pool]).edges if (e.source, e.target) == (1, 2)).seconds - edge.seconds
    assert extra == pytest.approx(50.0 / WALK - 50.0 / RUN)


def test_a_crouched_way_through_water_is_measured_against_the_crouched_speed() -> None:
    extra = _link("walk", 0, 1, attributes=int(AreaAttribute.CROUCH))
    assert extra == pytest.approx(130.0 / CROUCH_WALK - 130.0 / CROUCH_RUN_SPEED)


def test_a_bot_cannot_go_prone_in_deep_water() -> None:
    state = motor_state((0.0, 0.0, 0.0))._replace(eye=jnp.float32(STAND_EYE_HEIGHT))
    intent = jax.tree.map(lambda a: a[0], idle_intents(1))._replace(prone=jnp.bool_(True))
    nowhere, no_walk = jnp.zeros(3, jnp.float32), jnp.bool_(False)
    agents, present = jnp.zeros((1, 3), jnp.float32), jnp.ones(1, jnp.bool_)

    def eye(over: float) -> float:
        now = state
        for k in range(30):
            now = motor_step(
                now, intent, 0.1 * k, 0.1, agents, present, nowhere, no_walk, jax.random.key(k), water=jnp.float32(over)
            )
        return float(now.eye)

    assert eye(20.0) == STAND_EYE_HEIGHT
    assert eye(0.0) < STAND_EYE_HEIGHT - 20.0
