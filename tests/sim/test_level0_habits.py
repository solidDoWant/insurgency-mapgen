"""Level 0 draws the skill knobs that its bots have under level 1, reads them, and each changes the rule it names."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import habits, level0env, level0io, trainer
from mapgen.sim.level0env import LEARNER, SKILL_RANGES, TARGET, Level0Config, Level0EnvError
from mapgen.sim.level0exam import exam_config
from mapgen.sim.settings import DEFAULT_KNOBS, Darkness
from tests.sim.test_level0_darkness import _looks, _source, _start
from tests.sim.test_level0io import ORDERED, _hook_input

DRAWN = replace(ORDERED, batch=64, skill_ranges=SKILL_RANGES)


def _fixed(name: str, value: float) -> dict[str, tuple[float, float]]:
    return {name: (value, value)}


def _reset(config: Level0Config) -> tuple[level0env.Level0State, level0env.Observation]:
    state, obs = level0env.reset(jax.random.key(5), config)
    return state, obs


def test_each_episode_draws_every_knob_and_leaves_the_older_draws_as_they_were() -> None:
    state, obs = _reset(DRAWN)
    plain, before = _reset(replace(DRAWN, skill_ranges={}))
    skill = dict(zip(level0io.SKILLS, np.asarray(obs.skill).T, strict=True))
    for name, (low, high) in SKILL_RANGES.items():
        assert low <= skill[name].min() < skill[name].max() <= high
        assert len(np.unique(skill[name])) == DRAWN.batch
    assert np.array_equal(np.asarray(state.motors.turn_rate)[:, LEARNER], skill["turn_rate"])
    assert np.array_equal(np.asarray(obs.knobs), np.asarray(before.knobs))
    assert np.array_equal(np.asarray(obs.position), np.asarray(before.position))
    unchanged = np.asarray(before.skill)[:, [level0io.SKILLS.index(name) for name in SKILL_RANGES]]
    assert (unchanged == np.asarray([DEFAULT_KNOBS.turn_rate, 1.0, 1.0, 1.0], np.float32)).all()
    assert (np.asarray(state.motors.turn_rate)[:, TARGET] == np.asarray(plain.motors.turn_rate)[:, TARGET]).all()


def test_the_network_reads_its_knobs_in_its_own_trainer_as_under_level_1() -> None:
    state, obs = _reset(DRAWN)
    trained = np.asarray(trainer.features(obs, False))
    own = _hook_input(state, obs)._replace(
        skill=level0io.skill_input(_learner(state), state.habits), fire_mode=obs.fire_mode
    )
    hooked = np.asarray(level0io.level0_features(own, obs.order))
    # The hook's view is wrapped into the game's range, which may round the last bit of an angle.
    np.testing.assert_array_max_ulp(trained[3], hooked[3], maxulp=1)
    other = obs._replace(skill=obs.skill * 1.5)
    changed = np.flatnonzero((np.asarray(trainer.features(other, False)) != trained).any(axis=0))
    assert len(changed) == len(level0io.SKILLS)
    without = replace(ORDERED, orders=False, skill_ranges=SKILL_RANGES)
    _, seen = _reset(without)
    more = np.asarray(trainer.features(seen._replace(skill=seen.skill * 1.5), False))
    assert (more != np.asarray(trainer.features(seen, False))).any(axis=0).sum() == len(SKILL_RANGES)


def _learner(state: level0env.Level0State) -> Any:
    return jax.tree.map(lambda a: a[:, LEARNER], state.motors)


def test_a_network_input_without_the_knobs_is_refused() -> None:
    state, obs = _reset(replace(ORDERED, batch=4))
    own = _hook_input(state, obs)
    with pytest.raises(ValueError, match="skill knobs"):
        level0io.level0_features(own._replace(skill=None), obs.order)


def test_poor_light_scales_how_often_a_target_in_the_dark_is_missed() -> None:
    def share(factor: float) -> float:
        state = _start(
            _source(0.0),
            low_light=Darkness(full_light=300.0, miss_dark=0.6),
            low_light_strength=(1.0, 1.0),
            skill_ranges=_fixed("poor_light", factor),
        )
        seen, clear = _looks(state)
        return float(seen[clear].mean())

    assert share(0.5) == pytest.approx(0.7, abs=0.15)
    assert share(1.5) == pytest.approx(0.1, abs=0.1)
    assert share(3.0) == 0.0


def test_misread_scales_how_often_the_armour_is_read_wrongly() -> None:
    config = Level0Config(
        batch=1024, map_seeds=1, guns="full", target_health=True, episode_loadout=True, armour_seen=True
    )

    def wrong(factor: float) -> float:
        state, _ = _reset(replace(config, skill_ranges=_fixed("misread", factor)))
        far = state.motors.position.at[:, TARGET].set(state.motors.position[:, LEARNER] + jnp.array([4000.0, 0.0, 0.0]))
        state = state._replace(motors=state.motors._replace(position=far))
        nothing = jnp.full(config.batch, level0env.level0loadout.NOT_SEEN, jnp.int32)
        read = level0env.map_episodes(
            lambda s: level0env._armour_read(s, jnp.bool_(True)), state._replace(armour_read=nothing)
        )
        return float(np.mean(np.asarray(read) != np.asarray(state.loadout_armour)))

    assert wrong(0.5) == pytest.approx(0.25, abs=0.05)
    assert wrong(1.5) == pytest.approx(0.75, abs=0.05)
    assert wrong(3.0) == 1.0


def test_ammo_error_scales_the_error_of_the_count() -> None:
    config = Level0Config(batch=32, map_seeds=1, guns="full")

    firing = jnp.ones(32, bool)

    def error(factor: float) -> Any:
        state, obs = _reset(replace(config, skill_ranges=_fixed("ammo_error", factor)))
        for _ in range(4):
            result = level0env.step(state, level0env.scripted_policy(obs, jax.random.key(0))._replace(fire=firing))
            state, obs = result.state, result.observation
        assert state.gun is not None
        return np.asarray(state.gun["estimate"][:, 0]) - np.asarray(state.gun["clip"][:, 0])

    small, large = error(0.5), error(2.0)
    assert np.abs(small).max() > 0.0
    assert large == pytest.approx(4.0 * small, abs=1e-3)


def test_the_exam_of_a_fixed_skill_pins_every_knob_at_that_skill() -> None:
    low, mid, high = (dict(exam_config(DRAWN, s).skill_ranges) for s in ("low", "mid", "high"))
    assert low == {
        "turn_rate": (180.0,) * 2,
        "poor_light": (1.6,) * 2,
        "misread": (1.6,) * 2,
        "ammo_error": (3.0,) * 2,
    }
    assert {name: ends for name, ends in mid.items() if name in habits.HABITS} == dict.fromkeys(
        [name for name in SKILL_RANGES if name in habits.HABITS], (1.0, 1.0)
    )
    assert high["ammo_error"] == (0.3, 0.3)
    assert exam_config(DRAWN, "mixed").skill_ranges == SKILL_RANGES


def test_other_ranges_are_no_other_program_and_a_wrong_one_is_refused() -> None:
    assert level0env.program_key(DRAWN) == level0env.program_key(replace(DRAWN, skill_ranges={}))
    for ranges in ({"notice": (0.5, 1.0)}, {"misread": (0.0, 1.0)}, {"misread": (2.0, 1.0)}):
        with pytest.raises(Level0EnvError, match="skill"):
            replace(DRAWN, skill_ranges=ranges)
