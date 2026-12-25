"""The training games of level 1 share their programs: what a game is about must not compile the play again."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import jax
import numpy as np
import pytest

from mapgen.sim import jaxbatch, level1trainer
from mapgen.sim.level1env import Level1Config, Level1Env, Level1Episode
from mapgen.sim.level1exam import PolicyFactory, Task, scripted_benchmark, skill_knobs
from mapgen.sim.level1learn import Rollout
from mapgen.sim.level1players import Network
from mapgen.sim.level1policy import ScriptedLevel1Policy
from mapgen.sim.level1trainer import Rewards, default_net, play_recorded, policy_factory
from mapgen.sim.settings import ROUND_SERVER
from tests.sim.level0_shared import quick_compiles
from tests.sim.test_level1_cache_rounds import _cache_config
from tests.sim.test_level1trainer import _sim, _tables

CONFIG = replace(
    _cache_config(kit=(("frag", 1),)),
    combat=True,
    opponents="goals",
    learners=2,
    opponents_count=2,
    rounds=3,
    episode_seconds=4.0,
)


def _game(config: Level1Config, opponent: str, *, swapped: bool) -> Rollout:
    sim, net = _sim(), default_net(config)
    area = min(a.id for a in sim.areas)
    tasks = (Task("take", area, 0.5), Task("hold", area, 0.25))
    params, frozen = (_params(config, seed) for seed in (1, 2))

    def learner(env: Level1Env, task: Task) -> Any:
        return Network(ScriptedLevel1Policy(env, task.area), net, params, jax.random.key(3))

    other: PolicyFactory = scripted_benchmark if opponent == "scripted" else policy_factory(frozen, net)
    knobs = skill_knobs("mid", 2, 0) + skill_knobs("mid", 2, 1)
    episode = Level1Episode(knobs, ROUND_SERVER)
    return play_recorded(sim, config, learner, other, tasks, episode, 5, _tables(), Rewards(), swapped, gamma=0.99)


def _just_the_two(
    env: Level1Env, tasks: tuple[Task, Task], learner: PolicyFactory, other: PolicyFactory, swapped: bool
) -> tuple[tuple[Any, Any], bool]:
    """Stands in for `_seated`: a program for just the two policies that play."""
    ours, theirs = tasks[::-1] if swapped else tasks
    pair = learner(env, ours), level1trainer.opponent_policy(env, theirs, other)
    return (pair[::-1] if swapped else pair), False


def _params(config: Level1Config, seed: int) -> Any:
    return level1trainer.initial_params([_sim()], config, default_net(config), seed, None, lambda _: _tables())


def test_who_plays_and_in_which_seat_compiles_nothing_and_changes_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    """The learner in either seat, against a network and against the scripted benchmark, are one program, and each game
    is the one of a program that is made for it alone."""
    games = [("scripted", True), ("network", False), ("scripted", False), ("network", True)]
    with quick_compiles():
        _params(CONFIG, 1)
        together, traces = {}, []
        for who, swapped in games:
            before = jaxbatch.step_traces()
            together[who, swapped] = _game(CONFIG, who, swapped=swapped)
            traces.append(jaxbatch.step_traces() - before)
        assert traces[0] > 0
        assert traces[1:] == [0, 0, 0]
        monkeypatch.setattr(level1trainer, "_seated", _just_the_two)
        alone = {key: _game(CONFIG, key[0], swapped=key[1]) for key in games[:2]}
    for key, game in alone.items():
        assert np.asarray(game.batch.valid).any()
        ours, theirs = (jax.tree_util.tree_flatten_with_path(g)[0] for g in (together[key], game))
        assert len(ours) == len(theirs)
        for (path, a), (_, b) in zip(ours, theirs, strict=True):
            name = f"{key} {jax.tree_util.keystr(path)}"
            if np.issubdtype(np.asarray(a).dtype, np.floating):
                np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-5, err_msg=name)
            else:
                np.testing.assert_array_equal(a, b, err_msg=name)
    # The four games are not one and the same.
    prints = {np.asarray(g.batch.log_prob).tobytes() for g in together.values()}
    assert len(prints) == len(games)
