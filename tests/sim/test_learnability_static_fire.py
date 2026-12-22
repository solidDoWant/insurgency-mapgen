"""Firing on a target that stands still can be learned in the simulator."""

from __future__ import annotations

from tests.sim.learnability_shared import assert_learnable


def test_firing_on_a_static_target_is_learned_by_every_seed() -> None:
    assert_learnable("static-fire")
