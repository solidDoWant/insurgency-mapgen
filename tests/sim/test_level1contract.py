"""The contract switch reserves level 1's ally, resupply and kit input columns at their final width."""

from __future__ import annotations

import jax
import numpy as np

from mapgen.sim import level1contract
from mapgen.sim.level1env import Observation
from mapgen.sim.level1learned import flat_input
from mapgen.sim.observation_sources import LEVEL1
from tests.sim.test_level1env import _env

ROWS = 6


def test_the_reserved_fields_exist_with_their_final_width_and_are_zero() -> None:
    env = _env(1, contract=True, area_rows=ROWS)
    obs = env.observation()
    rounds, learners = np.asarray(obs.alive).shape
    expected = {
        "ally_velocity": (rounds, learners, learners, 3),
        "ally_goal_row": (rounds, learners, learners),
        "ally_next_waypoint": (rounds, learners, learners, 3),
        "ally_class": (rounds, learners, learners, 5),
        "ally_kit": (rounds, learners, learners, 4 + 6 + 3),
        "area_resupply": (rounds, learners, ROWS),
        "resupply_in": (rounds, learners),
        "supply_budget": (rounds, learners),
        "kit_change_pending": (rounds, learners),
        "allowed_items": (rounds, learners, 5),
    }
    assert set(expected) == set(level1contract.FIELDS)
    for name, shape in expected.items():
        value = np.asarray(getattr(obs, name))
        assert value.shape == shape, name
        assert not value.any(), name


def test_without_the_switch_none_of_the_reserved_fields_exist_and_the_input_keeps_its_width() -> None:
    off = _env(1, area_rows=ROWS).observation()
    on = _env(1, contract=True, area_rows=ROWS).observation()
    for name in level1contract.FIELDS:
        assert getattr(off, name) is None, name
        assert getattr(on, name) is not None, name
    others = [f for f in Observation._fields if f not in level1contract.FIELDS]
    for f in others:
        for a, b in zip(jax.tree.leaves(getattr(off, f)), jax.tree.leaves(getattr(on, f)), strict=True):
            assert np.asarray(a).tobytes() == np.asarray(b).tobytes(), f
    extra = flat_input(on).shape[-1] - flat_input(off).shape[-1]
    learners = np.asarray(on.alive).shape[1]
    assert extra == learners * (3 + 1 + 3 + 5 + 13) + ROWS + 3 + 5


def test_every_reserved_field_names_its_source() -> None:
    assert set(level1contract.FIELDS) <= set(LEVEL1)
