"""How deep the water of a map is at a player's feet, how much it slows them, and what a map file keeps of it."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from mapgen.sim import water
from mapgen.sim.map import read_sim_map, with_water, write_sim_map
from tests.sim.jax_support import corridor_map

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


def test_the_water_of_a_map_slows_its_walks_and_is_kept_in_its_file(tmp_path: Path) -> None:
    dry = corridor_map()
    edge = dry.edges[0]
    pool = ((-5000.0, -5000.0, -10.0), (5000.0, 5000.0, 20.0))
    wet = with_water(dry, [pool])
    assert wet.edges[0].distance == edge.distance
    assert wet.edges[0].seconds == pytest.approx(edge.seconds / 0.72)
    assert with_water(dry, []).edges == dry.edges
    kept = read_sim_map(write_sim_map(wet, tmp_path))
    assert kept.water == (pool,)
    assert kept.edges[0].seconds == pytest.approx(wet.edges[0].seconds, abs=1e-6), "a file keeps six decimals"
