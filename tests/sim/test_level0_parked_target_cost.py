"""A level-0 step with no target in any episode moves only the learners and traces no eye line to a target.

Without a target (the movement stage), the target stands parked, unseen and unhittable, yet its hull moves and
the eye lines to it were a third of a step's memory traffic on regions with a collision mesh. Callbacks count
the bots the hull mover moves and the eye lines it traces, so these checks need no GPU or timer.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import hullfield, sightfield
from mapgen.sim.level0env import LEARNER, Level0Config, Level0State, reset, scripted_policy, step
from tests.sim.test_level0_device_loops import CONFIG as REGION_CONFIG

STEPS = 3


def _step(state: Level0State, action: Any) -> Any:
    return step(state, action)


def _counted_step(config: Level0Config, monkeypatch: pytest.MonkeyPatch) -> tuple[list[int], list[int]]:
    """The number of bots of each hull move and the number of eye lines traced, over `STEPS` steps."""
    moved: list[int] = []
    sights: list[int] = []
    hull_moves, line_clear = hullfield.hull_moves, sightfield.line_clear

    def counted_moves(*args: Any) -> Any:
        bots = args[4].shape[0]
        jax.debug.callback(lambda: moved.append(bots))
        return hull_moves(*args)

    def counted_sight(*args: Any) -> Any:
        jax.debug.callback(lambda: sights.append(1))
        return line_clear(*args)

    state, obs = reset(jax.random.key(0), config)
    monkeypatch.setattr(hullfield, "hull_moves", counted_moves)
    monkeypatch.setattr(sightfield, "line_clear", counted_sight)
    # The step is jitted: trace it again with the counting movers, and drop that trace afterwards.
    jax.clear_caches()  # type: ignore[no-untyped-call]
    stepper = jax.jit(_step)
    for k in range(STEPS):
        result = stepper(state, scripted_policy(obs, jax.random.key(k)))
        state, obs = result.state, result.observation
    jax.block_until_ready(state)  # type: ignore[no-untyped-call]
    jax.effects_barrier()  # type: ignore[no-untyped-call]
    jax.clear_caches()  # type: ignore[no-untyped-call]
    return moved, sights


def test_a_step_with_no_target_moves_only_the_learners_and_traces_no_eye_line(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    moved, sights = _counted_step(replace(REGION_CONFIG, with_target=False), monkeypatch)
    assert moved == [REGION_CONFIG.batch] * STEPS
    assert sights == []


def test_a_step_with_targets_moves_both_bots_and_traces_the_eye_lines(monkeypatch: pytest.MonkeyPatch) -> None:
    moved, sights = _counted_step(REGION_CONFIG, monkeypatch)
    assert moved == [2 * REGION_CONFIG.batch] * STEPS
    assert sights != []


def _learner_view(state: Level0State, result: Any) -> list[bytes]:
    """Everything a step gives the learner, from the second episode on: the state and the observation without
    the target's position, the reward, `done` and the step's info."""
    kept = state._replace(motors=state.motors._replace(position=state.motors.position[:, LEARNER]))
    # The parked target's own position is left out: the full step drops it onto the floor under it, and the
    # skipped step leaves it where reset parked it. The policy never reads it.
    seen = result.observation._replace(target_position=result.observation.position)
    leaves = jax.tree.leaves((kept, seen, result.reward, result.done, result.info))
    return [
        np.asarray(jax.random.key_data(leaf) if jnp.issubdtype(leaf.dtype, jax.dtypes.prng_key) else leaf)[1:].tobytes()
        for leaf in leaves
    ]


def test_skipping_the_parked_targets_leaves_the_learners_steps_unchanged() -> None:
    state, obs = reset(jax.random.key(0), replace(REGION_CONFIG, with_target=False))
    # One episode with a target makes the batch take the full step, with every parked target moved and seen.
    full_state = state._replace(has_target=state.has_target.at[0].set(True))
    full_obs = obs
    stepper = jax.jit(_step)
    for k in range(STEPS):
        skipped = stepper(state, scripted_policy(obs, jax.random.key(k)))
        full = stepper(full_state, scripted_policy(full_obs, jax.random.key(k)))
        assert _learner_view(skipped.state, skipped) == _learner_view(full.state, full)
        state, obs = skipped.state, skipped.observation
        full_state, full_obs = full.state, full.observation
