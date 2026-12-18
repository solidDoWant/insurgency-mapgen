"""Fog cuts sight with a chance that falls along the line of sight, in both cores."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.fog import FogController
from mapgen.sim.fogsight import see_chance
from mapgen.sim.map import SimMap
from tests.sim.jax_support import ATTACK, DEFEND, corridor_map
from tests.sim.support import BACKENDS, new_batch

# The areas of the corridor are 100 units apart, so area 1 and area n are 100 * (n - 1) units apart.
FOG = FogController("master", start=200.0, end=600.0, max_density=1.0)


def _first_seen(backend: str, sim: SimMap, far_area: int) -> Any:
    agents = [AgentSpec(team=ATTACK, routes=((1,),)), AgentSpec(team=DEFEND, routes=((far_area,),))]
    batch = new_batch(backend, sim, agents, seed=3, rounds=1, time_limit=2.0, ends_on_arrival=False)
    batch.run()
    rounds = batch.document()["rounds"]
    assert isinstance(rounds, list)
    return rounds[0]["agents"][0]["first_seen"]


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_target_inside_the_fog_start_is_seen_and_one_at_the_fog_end_is_not(backend: str) -> None:
    sim = replace(corridor_map(), fog_controllers=(FOG,))
    assert _first_seen(backend, sim, 3) is not None  # 200 units: exactly the start
    assert _first_seen(backend, sim, 7) is None  # 600 units: exactly the end
    assert _first_seen(backend, sim, 9) is None  # past the end


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_map_without_fog_sees_as_far_as_before(backend: str) -> None:
    assert _first_seen(backend, corridor_map(), 9) is not None


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_thin_fog_lets_a_target_be_seen_before_its_end(backend: str) -> None:
    """At 500 units a fog of density 0.2 leaves a chance of 0.85, so over 20 ticks it is seen."""
    thin = replace(FOG, max_density=0.2)
    assert _first_seen(backend, replace(corridor_map(), fog_controllers=(thin,)), 6) is not None


@pytest.mark.parametrize(
    ("distance", "expected"),
    [(0.0, 1.0), (200.0, 1.0), (300.0, 0.75), (400.0, 0.5), (599.0, 1 - 399.0 / 400.0), (600.0, 0.0), (900.0, 0.0)],
)
def test_the_chance_to_see_falls_in_a_straight_line_to_the_fog_end(distance: float, expected: float) -> None:
    assert float(see_chance(np, np.float64(distance), 200.0, 600.0, 1.0)) == pytest.approx(expected)


def test_the_density_scales_the_fall_before_the_end() -> None:
    assert float(see_chance(np, np.float64(400.0), 200.0, 600.0, 0.5)) == pytest.approx(0.75)


def test_the_two_cores_give_the_same_chances() -> None:
    distances = np.linspace(0.0, 900.0, 37, dtype=np.float32)
    np.testing.assert_allclose(
        np.asarray(see_chance(jnp, jnp.asarray(distances), 200.0, 600.0, 0.6)),
        see_chance(np, distances, 200.0, 600.0, 0.6),
        rtol=1e-6,
        atol=1e-4,
    )


def test_nothing_is_seen_from_the_fog_end_even_in_a_thin_fog() -> None:
    assert float(see_chance(np, np.float64(600.0), 200.0, 600.0, 0.5)) == 0.0
    assert float(see_chance(np, np.float64(599.0), 200.0, 600.0, 0.5)) > 0.5
