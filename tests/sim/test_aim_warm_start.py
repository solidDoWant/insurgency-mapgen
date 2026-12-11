"""The aim stage clones the scripted teacher before its PPO, whatever stage it starts from."""

import jax
import numpy as np

from mapgen.sim.aimstage import AimEnvironment
from mapgen.sim.trainer import TrainConfig

SMALL = TrainConfig(hidden=8, bc_steps=3, bc_episodes=4, bc_batch=16, rollout_episodes=4, episode_seconds=1.0)


def _leaves(params: object) -> list[np.ndarray]:
    return [np.asarray(x) for x in jax.tree.leaves(params)]


def test_the_aim_stage_clones_the_teacher_before_ppo_from_a_new_network() -> None:
    cloned = AimEnvironment(SMALL).start(None)
    plain = AimEnvironment(SMALL.model_copy(update={"aim_bc_steps": 0})).start(None)
    assert any(not np.array_equal(a, b) for a, b in zip(_leaves(cloned.params), _leaves(plain.params), strict=True))
    assert cloned.step == 0


def test_a_resumed_aim_stage_is_not_cloned_again() -> None:
    env = AimEnvironment(SMALL)
    first = env.start(None)
    resumed = env.start(env.save(first))
    assert all(np.array_equal(a, b) for a, b in zip(_leaves(resumed.params), _leaves(first.params), strict=True))
