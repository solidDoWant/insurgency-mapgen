"""The level-2 training environment: stage flags, determinism, and orders that reach the bots' goals."""

from __future__ import annotations

import functools
from dataclasses import replace
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim.features import FeaturesError
from mapgen.sim.level2env import (
    KNOB_NAMES,
    LEVEL2_STAGES,
    ORDER_MOVE,
    ORDER_NONE,
    ORDER_ROUTE,
    Level2Config,
    Level2Env,
    Orders,
    sample_episode,
    scripted_commander,
)
from mapgen.sim.screen import load_sim_map

BSP = Path(__file__).parents[1] / "fixtures" / "fixture_checkpoint" / "fixture_checkpoint.bsp"
ONE = LEVEL2_STAGES[1]
CONFIG = Level2Config(stage=ONE, attackers=3, defenders=3, rounds=2)


@functools.cache
def _sim():  # type: ignore[no-untyped-def]
    return load_sim_map(BSP)


def _bytes(env: Level2Env) -> bytes:
    return env.batch.positions.tobytes() + repr(env.outcomes()).encode()


def test_a_short_run_of_a_stage_is_the_same_bytes_for_a_seed() -> None:
    def run(seed: int) -> bytes:
        env = Level2Env(_sim(), CONFIG, seed)
        env.play(scripted_commander(env.sim_map), seconds=6.0)
        return _bytes(env)

    assert run(5) == run(5)
    assert run(5) != run(6)


def test_the_stage_names_are_unique_and_each_stage_has_its_own_flags() -> None:
    names = [s.name for s in LEVEL2_STAGES]
    assert len(set(names)) == len(names)
    flags = {s.name: s.features for s in LEVEL2_STAGES}
    assert flags["level2-one-checkpoint"].stages == 1
    assert flags["level2-caches"].objectives == "cache"
    assert flags["level2-counterattacks"].counterattacks
    assert not flags["level2-several-checkpoints"].counterattacks
    assert all(s.features.respawns and s.features.teammates for s in LEVEL2_STAGES)


def test_an_environment_plays_with_the_switches_its_stage_declares() -> None:
    sim = _sim()
    none = Level2Env(sim, replace(CONFIG, stage=LEVEL2_STAGES[0]), 1)
    assert all(s.objective is None for s in none.sim_map.stages)
    assert none.settings.counterattack_disable
    one = Level2Env(sim, CONFIG, 1)
    assert len(one.sim_map.stages) == 1
    assert one.settings.counterattack_disable
    assert one.settings.wave_count_attackers > 0
    last = Level2Env(sim, replace(CONFIG, stage=LEVEL2_STAGES[4]), 1)
    assert len(last.sim_map.stages) == len(sim.stages)
    assert last.settings.counterattack_disable is False


def test_a_stage_with_no_cache_on_a_map_without_one_is_refused() -> None:
    if any(s.objective is not None and s.objective.kind == "cache" for s in _sim().stages):
        pytest.skip("the fixture has a cache")
    with pytest.raises(FeaturesError):
        Level2Env(_sim(), replace(CONFIG, stage=LEVEL2_STAGES[3]), 1)


def test_an_episode_samples_skills_settings_and_knobs_inside_their_ranges() -> None:
    base = CONFIG.settings
    seen = set()
    for seed in range(40):
        ep = sample_episode(CONFIG, seed)
        seen.add(ep.composition)
        assert 0.5 * base.capture_time - 1e-6 <= ep.settings.capture_time <= 1.5 * base.capture_time + 1e-6
        for name, (low, high) in CONFIG.knob_ranges.items():
            assert low - 1e-6 <= getattr(ep.knobs, name) <= high + 1e-6
        assert len(ep.skill) == 6
    assert len(seen) == 5
    assert sample_episode(CONFIG, 3) == sample_episode(CONFIG, 3)


def test_the_commander_knobs_are_inputs_of_the_observation() -> None:
    env = Level2Env(_sim(), CONFIG, 2)
    obs = env.observation()
    assert obs.knobs.shape == (2, len(KNOB_NAMES))
    assert np.allclose(np.asarray(obs.knobs[0]), env.episode.knobs.vector())
    assert obs.skill.shape == (2, 3)
    assert obs.enemy_skill.shape == (2, 3)


def test_a_changed_order_changes_the_bots_goals_at_the_next_level_one_step() -> None:
    env = Level2Env(_sim(), CONFIG, 4)
    env.tick()
    first = env.move_areas()
    areas = sorted(a.id for a in env.sim_map.areas)
    far = jnp.full((2, 3), areas[-1], jnp.int32)
    near = jnp.full((2, 3), areas[0], jnp.int32)
    zero = jnp.zeros((2, 3), jnp.float32)
    kind = jnp.full((2, 3), ORDER_MOVE, jnp.int32)
    env.set_orders(Orders(kind, far, zero))
    env.tick()
    toward_far = env.move_areas()
    env.set_orders(Orders(kind, near, zero))
    env.tick()
    toward_near = env.move_areas()
    assert (toward_far != toward_near).any()
    assert (toward_far == areas[-1]).any()
    assert (toward_near == areas[0]).any()
    assert first.shape == toward_far.shape


def test_with_no_order_the_bots_stay_put_and_with_a_route_they_walk() -> None:
    env = Level2Env(_sim(), CONFIG, 4)
    env.set_orders(Orders(jnp.full((2, 3), ORDER_NONE, jnp.int32), jnp.full((2, 3), -1, jnp.int32), jnp.zeros((2, 3))))
    env.tick()
    # No goal: each bot stays in the area it is in.
    assert (env.move_areas() == env.batch.area_ids[:, :3]).all()
    env.set_orders(Orders(jnp.full((2, 3), ORDER_ROUTE, jnp.int32), jnp.zeros((2, 3), jnp.int32), jnp.zeros((2, 3))))
    env.tick()
    assert (env.move_areas() != env.batch.area_ids[:, :3]).any()


def test_the_group_limit_knob_puts_every_bot_on_one_route() -> None:
    env = Level2Env(_sim(), replace(CONFIG, attackers=6), 9)
    obs = env.observation()
    knobs = np.asarray(obs.knobs).copy()
    knobs[:, KNOB_NAMES.index("max_groups")] = 1.0
    orders = scripted_commander(env.sim_map)(obs._replace(knobs=jnp.asarray(knobs)))
    assert (np.asarray(orders.target) == np.asarray(orders.target)[:, :1]).all()
