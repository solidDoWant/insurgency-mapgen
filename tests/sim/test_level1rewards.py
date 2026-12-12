"""The per-bot reward terms of level 1: what the environment reports for each bot and how the trainer pays it."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim.curriculum import LEVEL1
from mapgen.sim.explosive_use import GONE_OFF
from mapgen.sim.jaxbatch import JaxEngagement
from mapgen.sim.jaxexplosives import JaxExplosives
from mapgen.sim.kits import attacker_weapons, kit_guns
from mapgen.sim.level1env import Level1Config, Level1Env
from mapgen.sim.level1trainer import Level1TrainConfig, Rewards, Step, _advantages, _returns, bot_rewards
from tests.sim.test_level1env import _region_map, _tables

pytestmark = pytest.mark.xdist_group("heavy-sim-files")


def _info(dealt: Any, taken: Any, mates: Any, alive: Any = None) -> Any:
    taken = np.asarray(taken, np.float32)
    return SimpleNamespace(
        dealt=np.asarray(dealt, np.float32),
        taken=taken,
        to_teammates=np.asarray(mates, np.float32),
        alive=np.ones(taken.shape, bool) if alive is None else np.asarray(alive),
    )


def test_each_bot_is_paid_its_own_damage_terms_at_the_weights() -> None:
    info = _info([[100.0, 0.0, 50.0]], [[0.0, 100.0, 25.0]], [[0.0, 0.0, 100.0]])
    rewards = Rewards(dealt=2.0, taken=-3.0, teammates=-5.0, time=-0.5)
    got = bot_rewards(info, rewards, many=False)
    # Each step is 0.1 s long, so the time term is -0.05.
    np.testing.assert_allclose(got, [[2.0 - 0.05, -3.0 - 0.05, 1.0 - 0.75 - 5.0 - 0.05]], atol=1e-6)


def test_the_team_share_mixes_in_exactly_the_configured_fraction_of_the_living_teammates_mean() -> None:
    info = _info([[100.0, 0.0, 0.0, 0.0]], np.zeros((1, 4)), np.zeros((1, 4)))
    rewards = Rewards(time=0.0, team_share=0.5)
    np.testing.assert_allclose(bot_rewards(info, rewards, many=False), [[1.0, 0.0, 0.0, 0.0]])
    # The bot itself is not in its own mean: the others get half of its 1.0 over their three living mates.
    np.testing.assert_allclose(bot_rewards(info, rewards, many=True), [[1.0, 0.5 / 3 * 1.0, 0.5 / 3, 0.5 / 3]])
    none = bot_rewards(info, Rewards(time=0.0, team_share=0.0), many=True)
    np.testing.assert_allclose(none, [[1.0, 0.0, 0.0, 0.0]])


def test_a_dead_teammate_is_left_out_of_the_share() -> None:
    info = _info([[0.0, 100.0, 0.0]], np.zeros((1, 3)), np.zeros((1, 3)), alive=[[True, True, False]])
    got = bot_rewards(info, Rewards(time=0.0, team_share=0.5), many=True)
    # Bot 0 has one living mate (bot 1: 1.0); bot 1 has one (bot 0: 0.0); bot 2 has two (mean 0.5).
    np.testing.assert_allclose(got, [[0.5, 1.0, 0.25]], atol=1e-6)


def test_the_time_term_is_the_same_for_every_bot_with_the_share_on() -> None:
    info = _info(np.zeros((1, 3)), np.zeros((1, 3)), np.zeros((1, 3)))
    got = bot_rewards(info, Rewards(time=-0.4, team_share=0.5), many=True)
    # 0.1 s a step: -0.04 each, and not 1.5 times that.
    np.testing.assert_allclose(got, [[-0.04, -0.04, -0.04]], atol=1e-6)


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


def test_a_teammate_hit_by_two_shooters_counts_for_the_lowest_numbered_one() -> None:
    engagement = JaxEngagement(["rifle"] * 3, guns=kit_guns(attacker_weapons(3)), team_kill_credit=True)
    reached = jnp.array([[False, False, True], [False, False, True], [False, False, False]])
    alive = jnp.array([True, True, True])
    own = {"team_kills": jnp.zeros(3, jnp.int32)}
    assert engagement._mate_credit(own, reached, alive)["team_kills"].tolist() == [1, 0, 0]
    assert engagement._mate_credit(own, reached, jnp.array([True, True, False]))["team_kills"].tolist() == [0, 0, 0]


def test_without_the_credit_the_engagement_state_has_no_teammate_count() -> None:
    engagement = JaxEngagement(["rifle"] * 3, guns=kit_guns(attacker_weapons(3)))
    assert engagement._mate_credit({}, jnp.zeros((3, 3), bool), jnp.ones(3, bool)) == {}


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


def test_a_blast_death_is_credited_to_the_thrower() -> None:
    env = _env()
    hook = next(i for i, h in enumerate(env.batch.hooks) if isinstance(h, JaxExplosives))
    state = env.batch.hook_state[hook]
    waiting = np.asarray(state["command_state"]).copy()
    before = (waiting.copy(), np.asarray(state["command_agent"]))
    alive_before = np.asarray(env.batch.state["alive"]).copy()
    # Learner 1 (agent 1) throws in round 0: the command goes off and an enemy and a teammate die.
    waiting[0, -3] = GONE_OFF
    state["command_state"] = waiting
    state["command_agent"] = np.asarray(state["command_agent"]).copy()
    state["command_agent"][0, -3] = 1
    alive = alive_before.copy()
    alive[0, [4, 2]] = False
    env.batch.state["alive"] = alive
    credit = np.zeros((2, *alive.shape), np.int64)
    zeros = np.zeros(alive.shape, np.int64)
    env._credit_tick(credit, alive_before, zeros, zeros, (before[0], np.asarray(state["command_agent"])))
    assert credit[0, 0].tolist() == [0, 1, 0, 0, 0, 0]
    assert credit[1, 0].tolist() == [0, 1, 0, 0, 0, 0]
    assert credit[:, 1:].sum() == 0
