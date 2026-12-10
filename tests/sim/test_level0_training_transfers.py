"""Once a level-0 stage's training state is on the device, its training steps copy nothing to the device from the
host.

On a GPU each upload is a host-to-device copy in every call, and a training stage makes thousands of calls. The
transfer guard raises on any implicit upload, so this check needs no GPU or timer.
"""

from __future__ import annotations

import jax

from mapgen.sim import aimstage
from mapgen.sim.trainer import TrainConfig

CONFIG = TrainConfig(
    hidden=8, rollout_episodes=8, exam_episodes=8, episode_seconds=1.0, bc_steps=1, ppo_iterations=2, ppo_epochs=1
)


def test_training_steps_upload_nothing_from_the_host() -> None:
    env = aimstage.AimEnvironment(CONFIG)
    trainer = env.trainer
    key = jax.random.key(1)
    state, _, _ = trainer.train_steps(env.start(None), key, 2)
    jax.block_until_ready(trainer.train_steps(state, key, 2)[0].params)  # type: ignore[no-untyped-call]
    with jax.transfer_guard("disallow"):
        jax.block_until_ready(trainer.train_steps(state, key, 2)[0].params)  # type: ignore[no-untyped-call]
