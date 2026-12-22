"""Walking to an ordered point can be learned in the simulator."""

from __future__ import annotations

from tests.sim.learnability_shared import assert_learnable


def test_walking_to_an_ordered_point_is_learned_by_every_seed() -> None:
    assert_learnable("walk")
