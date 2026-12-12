"""Every observation field names its source, and a hidden world field never changes a level-1 observation."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from mapgen.sim.level2env import Level2Env
from mapgen.sim.observation_sources import REGISTRIES, UNMODELLED, Source
from tests.sim.test_level1env import _env
from tests.sim.test_level2env import CONFIG, _sim


@pytest.mark.parametrize("name", sorted(REGISTRIES))
def test_every_observation_field_declares_a_source(name: str) -> None:
    observation, sources = REGISTRIES[name]
    assert set(observation._fields) == set(sources)
    assert all(isinstance(s, Source) for s in sources.values())


def test_the_fields_that_still_leak_are_the_known_ones() -> None:
    assert {
        "level0": frozenset(),
        "level1": frozenset({"enemies_alive", "ally_position", "ally_goal_kind", "ally_sees_enemy"}),
        "level2": frozenset(),
    } == UNMODELLED


def _bytes(env_obs: Any) -> dict[str, bytes]:
    return {f: np.asarray(v).tobytes() for f, v in zip(env_obs._fields, env_obs, strict=True) if v is not None}


def _hide_changes(env: Any) -> None:
    """Change what only the world knows about the unseen enemies: health, grenades, magazines, aim."""
    state = env.batch.state
    enemies = np.asarray(env.batch.team) == 3
    for key, value in (("health", 1.0), ("explosive_count", 0), ("magazines", 0), ("ammo_estimate", 0.0)):
        leaf = np.array(state[key])
        leaf[:, enemies] = value
        state[key] = type(state[key])(leaf) if not isinstance(state[key], np.ndarray) else leaf


def test_an_unseen_enemys_health_and_kit_change_no_observed_field() -> None:
    plain, changed = _env(1), _env(1)
    assert not np.asarray(plain.observation().enemy_in_sight).any()
    before = _bytes(plain.observation())
    _hide_changes(changed)
    assert _bytes(changed.observation()) == before


def test_the_leak_test_sees_a_changed_enemy_count() -> None:
    plain, changed = _env(1), _env(1)
    state = changed.batch.state
    alive = np.array(state["alive"])
    alive[:, 3] = False
    state["alive"] = type(state["alive"])(alive) if not isinstance(state["alive"], np.ndarray) else alive
    assert _bytes(changed.observation())["enemies_alive"] != _bytes(plain.observation())["enemies_alive"]


@pytest.mark.parametrize("name", sorted(REGISTRIES))
def test_no_observation_field_carries_an_enemys_health_or_ammo(name: str) -> None:
    observation, _ = REGISTRIES[name]
    for field in observation._fields:
        if field.startswith(("enemy", "target", "ally")):
            assert not any(word in field for word in ("health", "ammo", "armour", "armor", "magazine")), field


def test_an_unseen_defenders_state_and_skill_change_no_commander_field() -> None:
    plain, changed = Level2Env(_sim(), CONFIG, 3), Level2Env(_sim(), CONFIG, 3)
    state = changed.batch.state
    for key, value in (("health", 1.0), ("magazines", 0), ("ammo_estimate", 0.0)):
        leaf = np.array(state[key])
        leaf[:, 3:] = value
        state[key] = type(state[key])(leaf) if not isinstance(state[key], np.ndarray) else leaf
    assert _bytes(changed.observation()._replace(key=None)) == _bytes(plain.observation()._replace(key=None))
