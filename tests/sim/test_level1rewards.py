"""The per-bot reward terms of level 1: what the environment reports for each bot and how the trainer pays it."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim.curriculum import LEVEL1
from mapgen.sim.jaxbatch import JaxEngagement
from mapgen.sim.level1env import Level1Config, Level1Env
from mapgen.sim.level1trainer import Level1TrainConfig, Rewards, Step, _advantages, _returns, bot_rewards
from tests.sim.test_level1env import _region_map, _tables

pytestmark = pytest.mark.xdist_group("heavy-sim-files")


def _info(dealt: Any, taken: Any, mates: Any) -> Any:
    return SimpleNamespace(
        dealt=np.asarray(dealt, np.float32),
        taken=np.asarray(taken, np.float32),
        to_teammates=np.asarray(mates, np.float32),
    )


def test_each_bot_is_paid_its_own_damage_terms_at_the_weights() -> None:
    info = _info([[100.0, 0.0, 50.0]], [[0.0, 100.0, 25.0]], [[0.0, 0.0, 100.0]])
    rewards = Rewards(dealt=2.0, taken=-3.0, teammates=-5.0, time=-0.5)
    got = bot_rewards(info, rewards, many=False)
    # Each step is 0.1 s long, so the time term is -0.05.
    np.testing.assert_allclose(got, [[2.0 - 0.05, -3.0 - 0.05, 1.0 - 0.75 - 5.0 - 0.05]], atol=1e-6)


def test_the_team_share_mixes_in_exactly_the_configured_fraction_of_the_team_mean() -> None:
    info = _info([[100.0, 0.0, 0.0, 0.0]], np.zeros((1, 4)), np.zeros((1, 4)))
    alone = bot_rewards(info, Rewards(time=0.0, team_share=0.5), many=False)
    mixed = bot_rewards(info, Rewards(time=0.0, team_share=0.5), many=True)
    np.testing.assert_allclose(alone, [[1.0, 0.0, 0.0, 0.0]])
    np.testing.assert_allclose(mixed, [[1.0 + 0.5 * 0.25, 0.125, 0.125, 0.125]])
    none = bot_rewards(info, Rewards(time=0.0, team_share=0.0), many=True)
    np.testing.assert_allclose(none, alone)


def _steps(valid: list[bool]) -> list[Step]:
    z = np.zeros((1, 1), np.float32)
    return [Step(z, z, z, z.astype(np.int32), z, z, np.array([[v]])) for v in valid]


def test_a_death_cuts_the_return_between_two_lives() -> None:
    steps = _steps([True, True, True])
    reward = np.array([[[1.0]], [[2.0]], [[4.0]]], np.float32)
    ends = np.array([[[False]], [[True]], [[False]]])
    got = _returns(steps, reward, 0.5, ends)[:, 0, 0]
    np.testing.assert_allclose(got, [1.0 + 0.5 * 2.0, 2.0, 4.0])
    cfg = Level1TrainConfig(gamma=0.5, gae_lambda=1.0)
    adv, target = _advantages(steps, reward, cfg, ends)
    np.testing.assert_allclose(target[:, 0, 0], got)
    assert adv.shape == (3, 1, 1)


def test_a_teammate_hit_is_credited_to_the_shooter_only_when_the_target_lives() -> None:
    fired = jnp.array([True, True, False])
    mates = jnp.array([[False, True, True], [True, False, True], [True, True, False]])
    alive = jnp.array([True, False, True])
    victims, hits = JaxEngagement._mate_kills(fired, mates, alive)
    assert victims.tolist() == [True, True, True]
    assert hits.tolist() == [1, 2, 0]


def _env(**kw: Any) -> Level1Env:
    config = Level1Config(
        stage=LEVEL1[1].stage, learners=4, opponents_count=2, rounds=3, episode_seconds=20.0, opponents="shooting", **kw
    )
    return Level1Env(_region_map(), config, 5, explosive_tables=_tables())


def test_the_per_bot_terms_of_a_scripted_round_add_up_to_the_round_totals() -> None:
    env = _env()
    kills = np.zeros(3)
    deaths = np.zeros(3)
    dealt = np.zeros(3)
    taken = np.zeros(3)
    lost = np.zeros(3)
    for _ in range(150):
        if env.done:
            break
        info = env.step(None)
        kills += info.kills
        deaths += info.deaths
        dealt += info.dealt.sum(axis=1)
        taken += info.taken.sum(axis=1)
        lost += info.died.sum(axis=1)
    assert info.dealt.shape == (3, 4)
    np.testing.assert_allclose(dealt, 100.0 * kills)
    np.testing.assert_allclose(taken, 100.0 * deaths)
    np.testing.assert_array_equal(lost, deaths)
    assert deaths.sum() > 0
