"""A training step of each level-0 stage costs about its PPO update: setting up the iteration's episodes is not
host-side work that outgrows the update itself."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import pytest

from mapgen.sim import aimexam, aimstage, level0env, positionalexam, positionalstage, shootstage
from mapgen.sim.trainer import TrainConfig

CONFIG = TrainConfig(
    hidden=8, rollout_episodes=8, exam_episodes=8, episode_seconds=1.0, bc_steps=1, ppo_iterations=2, ppo_epochs=1
)
# A step is a reset and a PPO update; the reset may cost at most this many PPO updates (run op by op on the
# host, it costs a hundred or more).
BUDGET = 20.0


def _best(call: Callable[[], Any], repeats: int = 3) -> float:
    """The best of `repeats` timed calls, after one warm-up call (which compiles)."""
    jax.block_until_ready(call())  # type: ignore[no-untyped-call]
    best = float("inf")
    for _ in range(repeats):
        start = time.perf_counter()
        jax.block_until_ready(call())  # type: ignore[no-untyped-call]
        best = min(best, time.perf_counter() - start)
    return best


def _kinds(config: Any, kinds: tuple[str, ...]) -> jax.Array:
    return jnp.arange(config.batch) % len(kinds)


@pytest.mark.parametrize(
    ("environment", "reset"),
    [
        (aimstage.AimEnvironment, lambda k, c: aimexam.reset_kinds(k, c, _kinds(c, aimexam.KINDS))),
        (shootstage.MoveAndShootEnvironment, level0env.reset),
        (
            positionalstage.PositionalEnvironment,
            lambda k, c: positionalexam.reset_kinds(k, c, _kinds(c, positionalexam.KINDS)),
        ),
    ],
)
def test_a_stage_step_costs_little_more_than_its_ppo_update(environment: Any, reset: Any) -> None:
    env = environment(CONFIG)
    state = env.start(None)
    stepped = _best(lambda: env.step(state, 0).params)
    k_reset, k_play = jax.random.split(jax.random.key(0))
    played = env.step(state, 0)
    assert played.step == state.step + 1
    episodes, obs = reset(k_reset, env.train_config)
    update = _best(
        lambda: env.trainer._ppo_step(state.params, state.opt_state, episodes, obs, k_play, iteration=state.step)[0]
    )
    assert stepped < (1.0 + BUDGET) * update
