"""At level 2 the skill of a bot, which its commander sees, sets how it reacts, aims and turns, as at level 1."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import jax
import numpy as np
import pytest

from mapgen.sim import habits
from mapgen.sim.level0hook import Level0Hook
from mapgen.sim.level1env import KNOB_NAMES, KNOB_RANGES, knobs_at
from mapgen.sim.level1exam import skill_knobs
from mapgen.sim.level2env import Level2Env, Level2EnvError, sample_episode
from mapgen.sim.settings import DEFAULT_KNOBS, HABITS, Level0Knobs
from tests.sim.test_level2env import CONFIG, _sim


def _motor(env: Level2Env, name: str) -> Any:
    """R x A: the knob that every bot plays with, in its motor or in the state of the round."""
    if name in HABITS:
        return np.asarray(habits.of(env.batch.state, name))
    hook, own = env.batch.hooks[0], env.batch.hook_state[0]
    assert isinstance(hook, Level0Hook)
    return np.asarray(getattr(jax.tree.unflatten(hook._tree, [own[n] for n in hook._names])["motor"], name))


def _env(**config: Any) -> Level2Env:
    """Every second bot is the best and the others are the worst."""
    setup = replace(CONFIG, **config)
    count = setup.attackers + setup.defenders
    skill = tuple(float(i % 2) for i in range(count))
    return Level2Env(_sim(), setup, 3, episode=replace(sample_episode(setup, 3), skill=skill))


def _row(knobs: Level0Knobs, name: str) -> Any:
    """Equal to an array when every value of it is the knob."""
    return pytest.approx(getattr(knobs, name))


def test_the_ends_of_the_skill_are_the_ends_of_every_range() -> None:
    worst, best = knobs_at(0.0), knobs_at(1.0)
    assert (worst.reaction_time, best.reaction_time) == KNOB_RANGES["reaction_time"][::-1]
    assert (worst.aim_spread, best.aim_spread) == KNOB_RANGES["aim_spread"][::-1]
    assert (worst.tracking_lag, best.tracking_lag) == KNOB_RANGES["tracking_lag"][::-1]
    assert (worst.turn_rate, best.turn_rate) == KNOB_RANGES["turn_rate"]
    assert [skill_knobs(s, 1, 0)[0] for s in ("low", "mid", "high")] == [worst, knobs_at(0.5), best]


def test_bots_of_different_skill_differ_in_every_knob_in_both_teams() -> None:
    env = _env()
    seen = np.asarray(env.observation().skill)
    for name in KNOB_NAMES:
        values = _motor(env, name)
        assert np.ptp(values[:, 0::2]) == 0.0, name
        assert values[:, 0::2] == _row(knobs_at(0.0), name), name
        assert values[:, 1::2] == _row(knobs_at(1.0), name), name
    # The commander sees the skill that its bots play with.
    assert (seen == np.arange(seen.shape[1]) % 2).all()


def test_the_games_own_bots_keep_their_settings() -> None:
    env = _env(learner="attack", stock_defenders=True)
    for name in KNOB_NAMES:
        values = _motor(env, name)
        assert values[:, CONFIG.attackers :] == _row(DEFAULT_KNOBS, name), name
        assert values[:, 0] == _row(knobs_at(0.0), name), name


def test_knobs_set_by_hand_play_in_place_of_those_of_the_skill() -> None:
    count = CONFIG.attackers + CONFIG.defenders
    hand = tuple(replace(knobs_at(0.5), aim_spread=1.0 + 0.1 * i, misread=0.5 + 0.1 * i) for i in range(count))
    episode = replace(sample_episode(CONFIG, 3), skill=(0.5,) * count, bot_knobs=hand)
    env = Level2Env(_sim(), CONFIG, 3, episode=episode)
    for name in ("aim_spread", "misread", "turn_rate"):
        assert _motor(env, name)[0] == pytest.approx([getattr(k, name) for k in hand]), name
    assert (np.asarray(env.observation().skill) == 0.5).all()
    with pytest.raises(Level2EnvError, match=f"needs {count} bots, not 1"):
        replace(episode, bot_knobs=hand[:1])
