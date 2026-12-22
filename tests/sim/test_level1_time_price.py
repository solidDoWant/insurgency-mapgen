"""Urgency as the price of time in level 1's reward, and the time a death still pays."""

from __future__ import annotations

import itertools
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from mapgen.sim.level1env import LEARNER_TEAM, Level1Env, Level1Episode
from mapgen.sim.level1exam import Task, skill_knobs
from mapgen.sim.level1policy import Level1Policy, ScriptedLevel1Policy
from mapgen.sim.level1trainer import Demonstrator, Rewards, bot_rewards, death_time_charge, play_recorded, time_weight
from mapgen.sim.settings import ROUND_SERVER
from tests.sim.test_level1trainer import LEVEL1, _sim, _tables

pytestmark = pytest.mark.xdist_group("level1trainer")

DEATH_TICK = 20
TIME_ONLY = Rewards(dealt=0.0, taken=0.0, teammates=0.0, goal=0.0, time=-0.01, team_share=0.0)


def test_the_time_weight_is_a_tenth_of_a_point_per_second_at_full_urgency() -> None:
    np.testing.assert_allclose(time_weight(Rewards(), [0.0, 0.5, 1.0]), [-0.01, -0.055, -0.1], rtol=1e-12)


def test_each_bot_pays_the_time_of_its_own_orders_urgency() -> None:
    zeros = np.zeros((1, 3), np.float32)
    info = SimpleNamespace(dealt=zeros, taken=zeros, to_teammates=zeros, alive=np.ones((1, 3), bool))
    got = bot_rewards(info, Rewards(), many=False, urgency=np.array([[0.0, 0.5, 1.0]]))
    # A step is 0.1 s.
    np.testing.assert_allclose(got, [[-0.001, -0.0055, -0.01]], rtol=1e-6)


def _charge(alive_after: list[bool], *, undone: bool = True, cut: int = 10) -> float:
    """The charge of one learner's death at step 2 of 5 recorded steps, at weight -1 per second and gamma 0.5."""
    died = np.zeros((5, 1, 1), bool)
    died[2] = True
    alive = np.array([True, True, True, *alive_after])[:, None, None]
    weight = np.full((5, 1, 1), -1.0)
    charge = death_time_charge(died, alive, np.full((5, 1), undone), weight, 0.5, cut)
    assert np.count_nonzero(charge) <= 1
    return float(charge[2, 0, 0])


def test_a_death_without_respawn_pays_the_discounted_time_to_the_episode_cut() -> None:
    # Steps 3 to 9 are charged: 0.1 s each at -1 per second, discounted by 0.5^1 .. 0.5^7.
    assert _charge([False, False]) == pytest.approx(-0.1 * (1.0 - 0.5**7))
    assert _charge([False, False], cut=11) == pytest.approx(-0.1 * (1.0 - 0.5**8))


def test_a_death_followed_by_a_respawn_pays_only_to_the_respawn() -> None:
    # Back at step 4: only step 3 is charged; back at step 3: nothing is.
    assert _charge([False, True]) == pytest.approx(-0.1 * 0.5)
    assert _charge([True, True]) == 0.0


def test_a_death_after_the_goal_is_done_pays_no_charge() -> None:
    assert _charge([False, False], undone=False) == 0.0


def _demonstrator_that_dies(env: Level1Env, task: Task) -> Demonstrator:
    """The scripted learner, dead in every round at the latest after `DEATH_TICK` ticks, however the fight goes."""
    real, ticks = env.batch.step, itertools.count(1)
    learners = np.flatnonzero(env.batch.team == LEARNER_TEAM)

    def step() -> None:
        real()
        if next(ticks) == DEATH_TICK:
            alive = np.asarray(env.batch.state["alive"]).copy()
            alive[:, learners] = False
            env.batch.state["alive"] = alive

    env.batch.step = step  # type: ignore[method-assign]
    return Demonstrator(env, task)


def _game(urgency: float, contract: bool, *, dies: bool = False, seconds: float = 1.0) -> tuple[Any, ...]:
    sim = _sim()
    area = min(a.id for a in sim.areas)
    tasks = (Task("hold", area, urgency), Task("take", area, urgency))
    episode = Level1Episode(skill_knobs("mid", 1, 0) + skill_knobs("mid", 1, 1), ROUND_SERVER)
    config = replace(LEVEL1, contract=contract, rounds=4, episode_seconds=seconds)

    def other(env: object, task: Task) -> Level1Policy:
        return ScriptedLevel1Policy(env, task.area)  # type: ignore[arg-type]

    learner = _demonstrator_that_dies if dies else Demonstrator
    return play_recorded(sim, config, learner, other, tasks, episode, 5, _tables(), TIME_ONLY, gamma=0.9)


def _paid(steps: list[Any], reward: np.ndarray, ends: np.ndarray) -> np.ndarray:
    """The rewards of the valid steps that end in no death."""
    valid = np.stack([s.valid for s in steps]) & ~ends
    return np.asarray(reward[valid])


def test_a_recorded_game_with_the_contract_prices_time_by_the_orders_urgency() -> None:
    *_, steps, reward, ends = _game(1.0, contract=True)
    paid = _paid(steps, reward, ends)
    assert paid.size > 0
    np.testing.assert_allclose(paid, -0.01, rtol=1e-5)


def test_without_the_contract_the_urgency_and_the_death_change_nothing() -> None:
    *_, steps, reward, ends = _game(1.0, contract=False, dies=True, seconds=6.0)
    assert ends.any(axis=(0, 2)).all()
    # Every valid step, the death steps too, pays the plain time term.
    np.testing.assert_allclose(_paid(steps, reward, ends & False), -0.001, rtol=1e-5)
    off = _game(0.0, contract=False, dies=True, seconds=6.0)
    np.testing.assert_array_equal(off[4], reward)


def test_a_recorded_death_of_a_holder_pays_the_time_it_would_have_held() -> None:
    *_, reward, ends = _game(0.0, contract=True, dies=True, seconds=6.0)
    assert ends.any(axis=(0, 2)).all()
    t, r, i = (int(x) for x in np.argwhere(ends)[0])
    # A hold is never done, so the death is charged from the next step to the 60th (the 6 s cut) at gamma 0.9.
    k = np.arange(1, 60 - t)
    expected = -0.001 - 0.001 * float((0.9**k).sum())
    assert reward[t, r, i] == pytest.approx(expected, rel=1e-5)
