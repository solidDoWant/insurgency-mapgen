"""The contract switch reserves level 1's ally, resupply and kit input columns at their final width."""

from __future__ import annotations

import jax
import numpy as np

from mapgen.sim import level1contract, level1items, level1order
from mapgen.sim.areafeatures import FEATURES
from mapgen.sim.level1env import Observation
from mapgen.sim.level1learned import flat_input
from mapgen.sim.observation_sources import LEVEL1
from tests.sim.test_level1env import _env

ROWS = 6


def test_the_reserved_fields_exist_with_their_final_width_and_are_zero() -> None:
    obs = _env(1, contract=True, area_rows=ROWS).observation()
    rounds, learners = np.asarray(obs.alive).shape
    expected = {
        "ally_velocity": (rounds, learners, learners, 3),
        "ally_known": (rounds, learners, learners),
        "ally_report_age": (rounds, learners, learners),
        "ally_next_waypoint": (rounds, learners, learners, 3),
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


def test_the_area_rows_gain_the_resupply_and_ally_goal_columns_at_zero() -> None:
    off = np.asarray(_env(1, area_rows=ROWS).observation().area_features)
    on = np.asarray(_env(1, contract=True, area_rows=ROWS).observation().area_features)
    assert level1contract.AREA_COLUMNS == ("resupply_zone", "ally_goal_here")
    assert off.shape[-1] == len(FEATURES)
    assert on.shape[:-1] == off.shape[:-1]
    assert on.shape[-1] == len(FEATURES) + 2
    assert on[..., : len(FEATURES)].tobytes() == off.tobytes()
    assert not on[..., len(FEATURES) :].any()


def test_without_the_switch_none_of_the_reserved_fields_exist_and_the_input_keeps_its_width() -> None:
    off = _env(1, area_rows=ROWS).observation()
    on = _env(1, contract=True, area_rows=ROWS).observation()
    for name in (*level1contract.FIELDS, *level1order.FIELDS, *level1items.FIELDS):
        assert getattr(off, name) is None, name
        assert getattr(on, name) is not None, name
    contract_fields = {*level1contract.FIELDS, *level1order.FIELDS, *level1items.FIELDS, "area_features"}
    for f in (f for f in Observation._fields if f not in contract_fields):
        for a, b in zip(jax.tree.leaves(getattr(off, f)), jax.tree.leaves(getattr(on, f)), strict=True):
            assert np.asarray(a).tobytes() == np.asarray(b).tobytes(), f
    learners = np.asarray(on.alive).shape[1]
    # Ally rows (3 + 1 + 1 + 3), the bot's own three flags and the 5 allowed-item entries; the two area
    # columns are in `area_features`, which the flat input does not hold.
    own = learners * (3 + 1 + 1 + 3) + 3 + 5
    # One item slot: known, place, age, in sight, kind (gun or grenade), the gun's class, fill, grenade kind, count
    # and "not found".
    item = 1 + 3 + 1 + 1 + 2 + level1items.CLASS_WIDTH + 1 + len(level1items.GRENADE_KINDS) + 1 + 1
    assert flat_input(on).shape[-1] - flat_input(off).shape[-1] == own + level1items.SLOTS * item


def test_every_reserved_field_names_its_source() -> None:
    assert set(level1contract.FIELDS) <= set(LEVEL1)


def test_level_1_holds_no_teammate_kit_or_class_but_keeps_the_rest() -> None:
    obs = _env(1, contract=True).observation()
    for name in ("ally_kit", "ally_class"):
        assert name not in level1contract.FIELDS
        assert name not in Observation._fields
        assert name not in LEVEL1
    for name in ("ally_velocity", "ally_next_waypoint", "ally_known", "ally_report_age"):
        assert getattr(obs, name) is not None, name
    assert obs.alive is not None
