"""An exam's resets are compiled once per configuration and draw the same episodes as the eager reset."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim import aimexam, aimstage
from mapgen.sim.trainer import TrainConfig

CONFIG = TrainConfig(
    hidden=8, rollout_episodes=8, exam_episodes=8, episode_seconds=1.0, bc_steps=1, ppo_iterations=2, ppo_epochs=1
)


def test_the_compiled_reset_draws_the_episodes_of_the_eager_reset() -> None:
    config = aimstage.AimEnvironment(CONFIG).train_config
    kinds = jnp.arange(config.batch) % len(aimexam.KINDS)
    key = jax.random.key(3)
    state, obs, setups = aimexam.reset_counted(key, config, kinds)
    from mapgen.sim import level0env  # noqa: PLC0415

    eager, _, eager_setups = level0env.reset_counted(key, config, lambda s, k: aimexam.with_kinds(s, kinds, k))
    assert np.array_equal(np.asarray(state.motors.position), np.asarray(eager.motors.position))
    assert np.array_equal(np.asarray(state.map_id), np.asarray(eager.map_id))
    assert level0env.setup_totals(setups) == level0env.setup_totals(eager_setups)
    assert obs is not None


def test_a_configuration_is_compiled_once() -> None:
    config = aimstage.AimEnvironment(CONFIG).train_config
    kinds = jnp.zeros(config.batch, jnp.int32)
    aimexam.reset_counted(jax.random.key(1), config, kinds)
    compiled = dict(aimexam._RESETS)
    aimexam.reset_counted(jax.random.key(2), config, kinds)
    assert aimexam._RESETS.keys() == compiled.keys()
    assert all(aimexam._RESETS[k] is compiled[k] for k in compiled)
