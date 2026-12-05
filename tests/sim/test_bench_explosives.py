"""The speed benchmark reports the speed cost of explosives."""

from __future__ import annotations

import numpy as np

from mapgen.geometry.collision import CollisionMesh
from mapgen.sim import explosives
from mapgen.sim.bench import benchmark
from tests.sim.jax_support import corridor_scenario

NO_WALL = CollisionMesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=int))


def test_the_speed_test_reports_rounds_per_minute_with_and_without_explosives() -> None:
    scenario = corridor_scenario(time_limit=30.0)
    tables = explosives.build_tables(scenario.sim_map, NO_WALL)
    report = benchmark(scenario, "jax", seed=1, rounds=2, batch_size=2, explosive_tables=tables)
    cost = report["explosives"]
    assert cost["rounds"] == 2
    assert cost["rounds_per_minute_without"] > 0
    assert cost["rounds_per_minute_with"] > 0
    assert cost["speed_cost"] == 1 - cost["rounds_per_minute_with"] / cost["rounds_per_minute_without"]


def test_the_speed_test_has_no_explosives_block_without_the_tables() -> None:
    report = benchmark(corridor_scenario(time_limit=30.0), "jax", seed=1, rounds=2, batch_size=2)
    assert report["explosives"] is None
