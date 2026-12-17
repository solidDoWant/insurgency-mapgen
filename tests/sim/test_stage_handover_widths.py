"""Every stage of the level-0 curriculum starts from the checkpoint of the stage before it, whichever stages read the
critic-only inputs."""

from __future__ import annotations

from pathlib import Path

import jax
import numpy as np
from flax import serialization

from mapgen.sim import aimstage, grenadestage, positionalstage, shootstage
from mapgen.sim.movementstage import MovementEnvironment
from mapgen.sim.trainer import CRITIC_CONTEXT_FEATURES, TrainConfig, level0_checkpoint
from tests.sim.test_grenadeexam import FLOOR, WALL
from tests.sim.test_grenadeexam import _config as _grenade_config

CONFIG = TrainConfig(hidden=8, rollout_episodes=8, exam_episodes=8, episode_seconds=1.0, ppo_iterations=2, ppo_epochs=1)


def _first_critic_rows(checkpoint: bytes) -> list[int]:
    params = jax.tree_util.tree_leaves_with_path(serialization.msgpack_restore(level0_checkpoint(checkpoint))["params"])
    return sorted(
        np.shape(leaf)[0] for path, leaf in params if "kernel" in jax.tree_util.keystr(path) and np.ndim(leaf) == 2
    )


def test_the_curriculum_stages_hand_a_checkpoint_on_in_order(tmp_path: Path) -> None:
    movement = MovementEnvironment(CONFIG, tmp_path)
    saved = movement.save(movement.start(None))

    aim = aimstage.AimEnvironment(CONFIG)
    state = aim.step(aim.start(saved), 0)
    saved_aim = aim.save(state)
    # The aim network has no critic-only inputs: the movement critic's extra rows are gone, the actor is the same.
    assert max(_first_critic_rows(saved)) == max(_first_critic_rows(saved_aim)) + CRITIC_CONTEXT_FEATURES

    shoot = shootstage.MoveAndShootEnvironment(CONFIG)
    saved_shoot = shoot.save(shoot.start(saved_aim))
    positional = positionalstage.PositionalEnvironment(CONFIG)
    saved_positional = positional.save(positional.start(saved_shoot))
    grenade = grenadestage.GrenadeEnvironment(CONFIG)
    grenade.train_config = _grenade_config(FLOOR, WALL)
    grenade.start(saved_positional)


def test_a_movement_stage_starts_from_a_checkpoint_without_critic_inputs(tmp_path: Path) -> None:
    aim = aimstage.AimEnvironment(CONFIG)
    saved = aim.save(aim.start(None))
    movement = MovementEnvironment(CONFIG, tmp_path)
    params = movement.trainer.params_from_bytes(level0_checkpoint(saved))
    assert max(_first_critic_rows(saved)) + CRITIC_CONTEXT_FEATURES == max(
        np.shape(leaf)[0] for leaf in jax.tree_util.tree_leaves(params) if np.ndim(leaf) == 2
    )
