"""What a level-0 stage does with the checkpoint of the stage before it: it keeps the actor, resets or keeps the noise
by its group, and trains the critic alone before the actor moves."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import trainer as trainer_module
from mapgen.sim.aimstage import AimEnvironment
from mapgen.sim.rehearsal import stopped_rising, warm_pending_critic
from mapgen.sim.skillsources import LEVEL0_SOURCES, starts_group
from mapgen.sim.trainer import TrainConfig, _is_critic_leaf, _unseen_explained
from tests.sim.level0_shared import quick_compiles
from tests.sim.test_stage_critic import _value_layer

CONFIG = TrainConfig(
    hidden=8,
    rollout_episodes=8,
    exam_episodes=4,
    episode_seconds=1.0,
    seed=1,
    critic_warmup_iterations=3,
)
NOISE = 0.7


@pytest.fixture(scope="module")
def handed_over() -> Iterator[dict[str, Any]]:
    """An aim stage that starts from an earlier stage's checkpoint, whose policy has its own noise, then warms its
    critic and takes one step."""
    with quick_compiles():
        env = AimEnvironment(CONFIG)
        params = env.trainer._initial().params
        noisy = {**params["params"], "log_std": jnp.full_like(params["params"]["log_std"], NOISE)}
        # No episode of this tiny batch need pay anything. A critic that expects hits has something to unlearn.
        head = _value_layer(params)
        noisy[head] = {**noisy[head], "bias": jnp.full_like(noisy[head]["bias"], 0.5)}
        saved = env.trainer._initial()
        checkpoint = trainer_module.stage_checkpoint("movement", type(saved)({"params": noisy}, saved.opt_state, 5))
        start = env.start(checkpoint)
        warmed = warm_pending_critic(env, start, jax.random.key(7))
        history = env.warm_history
        again = warm_pending_critic(env, warmed, jax.random.key(7))
        yield {
            "env": env,
            "given": noisy,
            "start": start,
            "warmed": warmed,
            "again": again,
            "history": history,
            "stepped": env.step(warmed, 0),
            "fresh": env.start(None),
            "checkpoint": checkpoint,
        }


def _changed(before: Any, after: Any) -> set[bool]:
    """Whether the parameters that moved are the critic's: one value for each kind that moved."""
    depth = 2
    moved = jax.tree_util.tree_map_with_path(
        lambda path, a, b: (_is_critic_leaf(path, depth), not np.array_equal(a, b)), before, after
    )
    pairs = jax.tree_util.tree_leaves(moved, is_leaf=lambda x: isinstance(x, tuple))
    return {critic for critic, changed in pairs if changed}


def test_the_warm_up_moves_the_critic_alone_and_the_step_after_it_moves_the_actor(handed_over: dict[str, Any]) -> None:
    assert handed_over["env"].trainer.net.depth == 2
    assert _changed(handed_over["start"].params, handed_over["warmed"].params) == {True}
    assert False in _changed(handed_over["warmed"].params, handed_over["stepped"].params)


def test_the_warm_up_runs_once_and_only_from_a_checkpoint(handed_over: dict[str, Any]) -> None:
    env = handed_over["env"]
    # The stage's own episodes are the only source here.
    assert [len(source) for source in handed_over["history"]] == [CONFIG.critic_warmup_iterations]
    assert handed_over["again"] is handed_over["warmed"]
    assert not env.carried
    assert warm_pending_critic(env, handed_over["fresh"], jax.random.key(7)) is handed_over["fresh"]


def test_the_first_stage_of_a_group_resets_the_noise_and_a_later_one_keeps_it(
    handed_over: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    start = handed_over["start"].params["params"]
    np.testing.assert_allclose(start["log_std"], CONFIG.initial_log_std)
    for name, layer in handed_over["given"].items():
        if name != "log_std":
            jax.tree.map(np.testing.assert_array_equal, layer, start[name])
    one_group = tuple(replace(s, group="aim") if s.name == "movement" else s for s in LEVEL0_SOURCES)
    monkeypatch.setattr(trainer_module, "starts_group", partial(starts_group, sources=one_group))
    kept = handed_over["env"].start(handed_over["checkpoint"]).params["params"]
    np.testing.assert_allclose(kept["log_std"], NOISE)


@pytest.mark.parametrize(
    ("history", "stopped"),
    [
        ([0.0, 0.2, 0.2], False),  # no more values than the patience
        ([0.0, 0.2, 0.1, 0.2, 0.4], False),  # a dip, then a rise
        ([0.0, 0.5, 0.4, 0.5, 0.505], True),
        ([0.0, 0.5, 0.4, 0.5, 0.52], False),
    ],
)
def test_the_warm_up_stops_only_after_several_iterations_without_a_rise(history: list[float], stopped: bool) -> None:
    assert stopped_rising(history, min_gain=0.01, patience=3) is stopped


def test_each_source_has_its_own_explained_variance_on_the_returns_its_episodes_paid() -> None:
    # Two steps of five episodes: two of the stage's own, two of a source the critic knows, one that pays nothing.
    rewards = jnp.array([[1.0, 0.0, 2.0, 0.0, 0.0], [0.0, 1.0, 0.0, 4.0, 0.0]])
    discounts = jnp.array([[1.0] * 5, [0.0] * 5])
    returns = jnp.array([[1.0, 1.0, 2.0, 4.0, 0.0], [0.0, 1.0, 0.0, 4.0, 0.0]])
    values = returns.at[:, :2].set(0.0).at[:, 4].set(jnp.array([3.0, -3.0]))
    got = _unseen_explained(rewards, discounts, values, jnp.ones((2, 5), jnp.bool_), (2, 2, 1))
    assert float(got["unseen_explained_0"]) == pytest.approx(0.0, abs=1e-6)
    assert float(got["unseen_explained_1"]) == pytest.approx(1.0)
    # Returns that are all the same have nothing to explain: not 1, and not a division by nothing.
    assert float(got["unseen_explained_2"]) == 0.0
