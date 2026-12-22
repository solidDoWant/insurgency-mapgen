"""A level-0 episode that is over records nothing more: a dead bot does not see, shoot or hit in any score."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import aimexam, level0env, positionalexam, ranges, trainer
from mapgen.sim.level0env import Level0Config, Rollout

CONFIG = Level0Config(
    batch=16,
    episode_seconds=3.0,
    map_seeds=2,
    guns="aim",
    falling=True,
    target_fires=True,
    knob_ranges={**Level0Config().knob_ranges, "aim_spread": (0.0, 0.0), "reaction_time": (0.2, 0.2)},
)


@pytest.fixture(scope="module")
def played() -> tuple[Rollout, np.ndarray]:
    """A rollout whose bots die of the target's first hit, and which bots a frozen step would have let hit on."""
    state, obs = level0env.reset(jax.random.key(3), CONFIG)
    state = state._replace(fall_lost=state.fall_lost.at[:, level0env.LEARNER].set(99.0))
    kept: list[tuple[Any, Any, Any, Any]] = []
    ghost = np.zeros(CONFIG.batch, bool)
    for key in jax.random.split(jax.random.key(4), CONFIG.steps):
        action = level0env.scripted_policy(obs, key)._replace(fire=jnp.ones(CONFIG.batch, bool))
        result = level0env.step(state, action)
        # The same step of the same state, if the bot were alive.
        alive = level0env.step(state._replace(fall_lost=jnp.zeros_like(state.fall_lost)), action)
        ghost |= np.asarray(alive.info.hit & ~result.info.running)
        kept.append((obs, action, result.reward, result.info))
        state, obs = result.state, result.observation
    observations, actions, rewards, info = (
        jax.tree.map(lambda *x: np.stack([np.asarray(leaf) for leaf in x]), *part) for part in zip(*kept, strict=True)
    )
    return Rollout(observations, actions, rewards, info), ghost


def _cut(played: Rollout) -> Rollout:
    """The steps of each episode up to its death, one after the other as one long episode."""
    alive = np.asarray(played.info.running)
    return jax.tree.map(
        lambda leaf: np.concatenate([leaf[alive[:, i], i] for i in range(alive.shape[1])])[:, None], played
    )


def test_the_scores_count_only_the_steps_while_the_bot_is_alive(played: tuple[Rollout, np.ndarray]) -> None:
    whole, ghost = played
    assert ghost.any()  # at least one dead bot would have hit
    dead = ~np.asarray(whole.info.running)
    assert dead.any()
    cut = _cut(whole)
    for score in (
        lambda p: level0env.scores(p, CONFIG.dt),
        aimexam.style_hit_rates,
        lambda p: {k: v for k, v in aimexam.aim_scores(p, CONFIG).items() if k not in ("return", "time_to_first_hit")},
        lambda p: {
            k: v
            for k, v in positionalexam.positional_scores(p, CONFIG).items()
            if k not in ("return", "exposed_seconds")
        },
    ):
        assert score(whole) == pytest.approx(score(cut), rel=1e-5, nan_ok=True)
    seconds = positionalexam.positional_scores(whole, CONFIG)["exposed_seconds"] * CONFIG.batch
    assert seconds == pytest.approx(positionalexam.positional_scores(cut, CONFIG)["exposed_seconds"])
    episodes = ranges.from_rollout(whole, CONFIG.dt)
    assert sum(e.hits for e in episodes) == int(np.asarray(cut.info.hit & cut.info.counted).sum())
    assert sum(e.counted for e in episodes) == int(np.asarray(cut.info.counted).sum())


def test_an_ended_episode_gives_the_shot_price_nothing(played: tuple[Rollout, np.ndarray]) -> None:
    whole, _ = played
    stats = np.asarray(trainer._aim_stats(whole.info))
    assert not stats[~np.asarray(whole.info.running)].any()
    assert stats.any()


def test_an_info_without_the_running_steps_counts_every_step() -> None:
    info = level0env.StepInfo(np.asarray([[1.0], [3.0]]), *([None] * 8))
    assert level0env.mean_path_error(info) == 2.0
    assert level0env.mean_path_error(replace_running(info)) == 1.0


def replace_running(info: level0env.StepInfo) -> level0env.StepInfo:
    return info._replace(running=np.asarray([[True], [False]]))
