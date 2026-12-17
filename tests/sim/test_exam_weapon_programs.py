"""The held-out weapons of an exam share one compiled reset and one compiled rollout."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import jax
import jax.numpy as jnp

from mapgen.sim import aimexam, level0weapons
from mapgen.sim.level0env import Level0Config, scripted_policy

NO_ERROR = {
    "reaction_time": (0.0, 0.0),
    "aim_spread": (0.0, 0.0),
    "tracking_lag": (0.0, 0.0),
    "decision_noise": (0.0, 0.0),
}
CONFIG = Level0Config(
    batch=4,
    episode_seconds=0.7,
    knob_ranges=NO_ERROR,
    guns="full",
    map_seeds=1,
    target_health=True,
    episode_loadout=True,
    weapon_draw=True,
)


def cache_size(program: Any) -> int:
    size: int = program._cache_size()
    return size


def test_every_held_out_weapon_shares_one_reset_and_one_rollout_program() -> None:
    lengths = {replace(CONFIG, exam_weapon=w).steps for w in level0weapons.held_out()}
    assert len(lengths) > 2  # the weapons really differ in episode length
    resets = len(aimexam._RESETS)
    rollouts = cache_size(aimexam._scan_views)
    for weapon in level0weapons.held_out():
        config = replace(CONFIG, exam_weapon=weapon)
        played, views = aimexam.rollout_with_views(
            jax.random.key(1), config, scripted_policy, jnp.zeros(config.batch, jnp.int32)
        )
        assert played.rewards.shape[0] == config.steps
        assert views.yaw.shape[0] == config.steps
    assert len(aimexam._RESETS) == resets + 1
    assert cache_size(aimexam._scan_views) == rollouts + 1
