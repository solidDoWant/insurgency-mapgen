"""Every observation field names its source, and a hidden world field never changes a level-1 observation."""

from __future__ import annotations

from typing import Any

import jax
import numpy as np
import pytest

from mapgen.sim.level2env import Level2Env
from mapgen.sim.observation_sources import LEVEL0, REGISTRIES, UNMODELLED, Source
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
        "level1": frozenset(),
        "level2": frozenset(),
    } == UNMODELLED


def _bytes(env_obs: Any) -> dict[str, bytes]:
    return {
        f: b"".join(np.asarray(x).tobytes() for x in jax.tree.leaves(v))
        for f, v in zip(env_obs._fields, env_obs, strict=True)
        if v is not None
    }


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


def test_an_unseen_enemys_health_and_kit_change_no_observed_field_with_the_heads_on() -> None:
    plain, changed = _env(1, heads=True, area_rows=6), _env(1, heads=True, area_rows=6)
    before = plain.observation()
    assert before.explosives_held is not None
    assert before.skill_intent is not None
    _hide_changes(changed)
    assert _bytes(changed.observation()) == _bytes(before)


def _set(env: Any, key: str, leaf: Any) -> None:
    state = env.batch.state
    state[key] = type(state[key])(leaf) if not isinstance(state[key], np.ndarray) else leaf


def _team_view(env: Any) -> dict[str, bytes]:
    """What learner 0 hears of its team."""
    obs = env.observation()
    return {
        f: np.asarray(v)[:, 0].tobytes() if f.startswith("ally_") else np.asarray(v).tobytes()
        for f, v in zip(obs._fields, obs, strict=True)
        if f.startswith("ally_") and v is not None
    }


def _reader_view(env: Any) -> dict[str, bytes]:
    """Every field that learner 0 reads (the fields of a bot have the learner as their second axis)."""
    obs, learners = env.observation(), env.learners
    out = {}
    for name, value in zip(obs._fields, obs, strict=True):
        if value is not None and name not in ("ally_alive", "skill_intent", "team_truth", "round_left"):
            leaf = np.asarray(value)
            mine = leaf[:, 0] if leaf.ndim >= 2 and leaf.shape[1] == learners else leaf
            out[name] = mine.tobytes()
    return out


def test_a_teammate_out_of_contact_changes_no_observed_field() -> None:
    switches: dict[str, Any] = {"heads": True, "area_rows": 6, "contract": True, "kit_stats": True}
    plain, moved = _env(1, **switches), _env(1, **switches)
    for env in (plain, moved):
        while env.time < 2.6:  # past the first callout
            env.step(None)
    areas = np.array(moved.batch.state["area_index"])
    positions = np.array(moved.batch.state["positions"])
    centers = np.asarray([a.center for a in moved.sim_map.areas], np.float32)
    # The teammate stands in another area now, with other health and explosives, and an enemy dies.
    areas[:, 1] = (areas[:, 1] + 1) % len(centers)
    positions[:, 1] = centers[areas[:, 1]]
    alive = np.array(moved.batch.state["alive"])
    alive[:, 3] = False
    for key, leaf in (("area_index", areas), ("positions", positions), ("alive", alive)):
        _set(moved, key, leaf)
    for key, value in (("health", 40.0), ("explosive_count", 0)):
        leaf = np.array(moved.batch.state[key])
        leaf[:, 1] = value
        _set(moved, key, leaf)
    assert _reader_view(moved) == _reader_view(plain)


def test_a_dead_enemy_moves_no_callout_and_the_enemy_count_is_absent_with_team_counts_off() -> None:
    plain, changed = _env(1), _env(1)
    alive = np.array(changed.batch.state["alive"])
    alive[:, 3] = False
    _set(changed, "alive", alive)
    for env in (plain, changed):
        for _ in range(8):
            env.step(None)
    assert changed.observation().enemy_alive_count is None
    assert _team_view(changed)["ally_position"] == _team_view(plain)["ally_position"]  # no count leaks into a callout


@pytest.mark.parametrize("name", sorted(REGISTRIES))
def test_no_observation_field_carries_an_enemys_health_or_ammo(name: str) -> None:
    observation, _ = REGISTRIES[name]
    for field in observation._fields:
        # A player tells an enemy's armour class from its model, so the class of an enemy seen is allowed.
        if field.startswith(("enemy", "target", "ally")) and field != "enemy_armour":
            assert not any(word in field for word in ("health", "ammo", "armour", "armor", "magazine")), field


def test_the_only_ammo_a_level0_policy_sees_is_its_own() -> None:
    ammo_fields = {f for f in LEVEL0 if "ammo" in f}
    assert ammo_fields == {"ammo_estimate"}
    assert all(LEVEL0[f] is Source.OWN_STATE for f in ammo_fields)
    assert LEVEL0["own_weapon"] is Source.OWN_STATE


def test_an_unseen_defenders_state_and_skill_change_no_commander_field() -> None:
    plain, changed = Level2Env(_sim(), CONFIG, 3), Level2Env(_sim(), CONFIG, 3)
    state = changed.batch.state
    for key, value in (("health", 1.0), ("magazines", 0), ("ammo_estimate", 0.0)):
        leaf = np.array(state[key])
        leaf[:, 3:] = value
        state[key] = type(state[key])(leaf) if not isinstance(state[key], np.ndarray) else leaf
    assert _bytes(changed.observation()._replace(key=None)) == _bytes(plain.observation()._replace(key=None))


def test_a_fire_the_learner_can_neither_see_nor_hear_changes_no_observed_field() -> None:
    from tests.sim.test_fire_rows import _env as fire_env  # noqa: PLC0415
    from tests.sim.test_fire_rows import _light  # noqa: PLC0415

    quiet, burning = fire_env(hidden=True, sound_db=70.0), fire_env(hidden=True, sound_db=70.0)
    _light(burning, (5000.0, 0.0, 0.0), elsewhere=True)
    assert _bytes(quiet.observation()) == _bytes(burning.observation())


def test_the_lifetime_of_a_fire_the_learner_sees_changes_no_observed_field() -> None:
    from tests.sim.test_fire_rows import _env as fire_env  # noqa: PLC0415
    from tests.sim.test_fire_rows import _light  # noqa: PLC0415

    short, long = fire_env(lifetime=7.0), fire_env(lifetime=20.0)
    for env in (short, long):
        _light(env, (100.0, 0.0, 0.0), since=3)
    assert _bytes(short.observation()) == _bytes(long.observation())
