"""The movement stage's reward pays the scripted walker more than each degenerate one, and its terms add up
(tests/sim/degenerate_shared.py)."""

from __future__ import annotations

from dataclasses import replace

import jax
import numpy as np
import pytest

from mapgen.sim import level0env
from mapgen.sim.jaxmotor import idle_intents
from mapgen.sim.level0env import Level0Config, walking_policy
from mapgen.sim.trainer import episode_returns
from tests.sim import degenerate_shared as ds


@pytest.mark.parametrize("name", ds.judged("movement"))
def test_the_scripted_policy_beats_a_degenerate_policy_at_the_starting_skill(name: str) -> None:
    ds.assert_scripted_beats("movement", name)


def test_the_movement_reward_breakdown_splits_the_return_into_goal_fall_and_the_rest() -> None:
    config = ds.config_of("movement")
    weights = config.reward_weights
    for policy in (walking_policy, ds.still):
        played = level0env.rollout(jax.random.key(7), config, policy)
        got = level0env.reward_breakdown(played, weights)
        # The steps after an episode's own limit earn nothing.
        own = np.arange(len(played.rewards))[:, None] < np.asarray(played.lengths)
        reached = (np.asarray(played.info.reached) & own).any(axis=0)
        lost = (np.asarray(played.info.fall_health) * own).sum(axis=0) / 100.0
        assert got["reward_goal"] == pytest.approx(weights["goal"] * reached.mean(), abs=1e-6)
        assert got["reward_fall"] == pytest.approx(-weights["fall"] * lost.mean(), abs=1e-4)
        assert sum(got.values()) == pytest.approx(float(np.mean(episode_returns(played))), abs=1e-3)
    assert (
        level0env.reward_breakdown(level0env.rollout(jax.random.key(7), config, walking_policy), weights)["reward_goal"]
        > 0.0
    )


def test_arriving_at_the_goal_by_any_path_pays_the_goal_and_ends_the_episode() -> None:
    # A goal with a follow-up order still to come gives that order and pays nothing.
    config = replace(ds.config_of("movement"), follow_up_share=0.0)
    state, _ = level0env.reset(jax.random.key(7), config)
    assert not np.asarray(state.reached).any()  # no episode starts with its goal in reach
    motors = state.motors
    at_goal = motors.position.at[:, level0env.LEARNER].set(state.goal)
    jumped = state._replace(motors=motors._replace(position=at_goal))
    result = level0env.step(jumped, idle_intents(config.batch))
    weights = config.reward_weights
    # On stairs a goal lies on the line between two areas, inside the steps, where no bot can be put.
    level = np.ptp(np.asarray(state.route)[..., 2], axis=1) < 1.0
    assert level.sum() > ds.BATCH / 2
    assert bool(np.asarray(result.info.reached)[level].all())
    assert bool(np.asarray(result.info.goal_done)[level].all())
    assert (np.asarray(result.reward)[level] > weights["goal"] - 1.0).all()


TIMED = {"path_error": 0.1, "hit": 1.0, "time": 0.5, "fall": 20.0, "exposed": 0.2}


def test_the_return_per_second_does_not_change_with_the_step_length() -> None:
    """Every time-based term is a weight per second: the same behaviour over the same seconds earns the same."""
    full = Level0Config(batch=8, episode_seconds=2.0, map_seeds=2, reward_weights=TIMED)
    half = replace(full, dt=full.dt / 2)
    assert half.steps == 2 * full.steps
    totals = [
        float(np.mean(np.asarray(level0env.rollout(jax.random.key(7), c, ds.still).rewards).sum(axis=0)))
        for c in (full, half)
    ]
    assert totals[0] < -0.5  # the path error and the time cost both ran
    assert totals[1] == pytest.approx(totals[0], rel=0.05)
