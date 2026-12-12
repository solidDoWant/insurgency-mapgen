"""The scripted level-1 policy: a short run of each stage, and the swap with another policy."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim.curriculum import LEVEL1
from mapgen.sim.jaxskills import HOLD_ANGLE, MOVE_TO
from mapgen.sim.level1env import Action, Level1Env, Level1EnvError, Observation, no_action
from mapgen.sim.level1policy import Level1Policy, ScriptedLevel1Policy
from tests.sim.test_level1env import _env


def _run(index: int, policy: Level1Policy | None = None, seed: int = 3) -> tuple[bytes, Level1Env]:
    env = _env(index, seed)
    env.play(policy or ScriptedLevel1Policy(env), seconds=1.0)
    obs = env.observation()
    return b"".join(np.asarray(leaf).tobytes() for leaf in (*obs, env.batch.positions)), env


@pytest.mark.parametrize("index", range(len(LEVEL1)))
def test_scripted_policy_plays_each_stage_with_the_same_bytes_twice(index: int) -> None:
    first, env = _run(index)
    assert first == _run(index)[0]
    assert env.time == pytest.approx(1.0, abs=0.11)
    assert (np.asarray(env.observation().goal_kind) == MOVE_TO).all()


def test_scripted_policy_moves_the_learners() -> None:
    env = _env(1)
    start = np.asarray(env.batch.positions)[:, :2].copy()
    env.play(ScriptedLevel1Policy(env), seconds=2.0)
    assert (np.linalg.norm(np.asarray(env.batch.positions)[:, :2] - start, axis=-1) > 1.0).any()


def test_a_learned_policy_replaces_the_scripted_one_without_other_changes() -> None:
    def learned(obs: Observation) -> Action:
        rounds, learners = np.asarray(obs.alive).shape
        base = no_action(learners)
        kind = jnp.full((rounds, learners), HOLD_ANGLE, jnp.int32)
        return Action(kind, *(jnp.broadcast_to(x, (rounds, *x.shape)) for x in base[1:] if x is not None))

    for index in range(len(LEVEL1)):
        scripted_env, learned_env = _env(index), _env(index)
        scripted_env.play(ScriptedLevel1Policy(scripted_env), seconds=0.5)
        learned_env.play(learned, seconds=0.5)
        assert (np.asarray(scripted_env.observation().goal_kind) == MOVE_TO).all()
        assert (np.asarray(learned_env.observation().goal_kind) == HOLD_ANGLE).all()
        assert scripted_env.time == pytest.approx(learned_env.time)


def test_a_target_outside_the_region_is_refused() -> None:
    env = _env(0)
    with pytest.raises(Level1EnvError, match="not in the region"):
        ScriptedLevel1Policy(env, max(a.id for a in env.sim_map.areas) + 1)
