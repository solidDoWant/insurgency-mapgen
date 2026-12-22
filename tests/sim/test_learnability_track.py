"""Firing on a moving target can be learned in the simulator."""

from __future__ import annotations

from tests.sim.learnability_shared import assert_learnable


def test_firing_on_a_moving_target_is_learned_by_every_seed() -> None:
    assert_learnable("track")
