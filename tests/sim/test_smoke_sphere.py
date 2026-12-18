"""The smoke blocker is the engine's growing sphere: its radius follows its age and it ends at its life."""

from __future__ import annotations

import numpy as np

from mapgen.sim.explosive_use import smoke_blocks, smoke_radii


def test_the_smoke_sphere_grows_from_the_start_radius_to_the_peak_and_back_and_ends_at_its_life() -> None:
    life = 600  # 60 s at 10 ticks per second
    until = np.array([1000])
    start = until - life - 1

    def radius(tick: int) -> float:
        return float(smoke_radii(np, until, peak=270.0, tick=tick, life=life)[0])

    assert radius(int(start[0])) == 67.5
    assert radius(int(start[0]) + 25) == 67.5 + (270.0 - 67.5) / 2  # halfway through the 5 s growth
    assert radius(int(start[0]) + 50) == 270.0
    assert radius(int(start[0]) + 300) == 270.0
    assert radius(int(until[0]) - 25) == 67.5 + (270.0 - 67.5) / 2  # halfway through the 5 s shrink
    assert radius(int(until[0]) - 1) == 67.5 + (270.0 - 67.5) / 50  # one tick of the shrink is left


def test_a_target_behind_the_sphere_edge_is_blocked_at_full_radius_and_not_at_the_start_radius() -> None:
    life = 600
    eyes = np.array([[-400.0, 0.0, 0.0], [400.0, 0.0, 0.0]])
    # The line runs 150 units from the cloud centre: outside the start radius, inside the full one.
    eyes[:, 1] = 150.0
    centers = np.zeros((1, 3))
    until = np.array([1000])
    start = 1000 - life - 1

    def blocked(tick: int) -> bool:
        return bool(smoke_blocks(np, eyes, centers, until, radius=270.0, tick=tick, life=life)[0, 1])

    assert not blocked(start + 1), "the new cloud is still a small sphere"
    assert blocked(start + 100), "the full-size cloud blocks the line"
    assert not blocked(1000 - 1), "the cloud is a small sphere again at the end of its life"
    assert not blocked(1000), "a cloud older than its life blocks nothing"
    assert not blocked(1000 + 500)
