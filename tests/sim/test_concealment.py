"""Cover that hides without blocking: the depth of a line through it, and what a bot observes of a target in it."""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim.concealment import depth_through
from mapgen.sim.settings import Concealment, PositionNoise, SettingsError
from tests.sim.test_position_noise import _positions

EYE = np.array([[0.0, 0.0, 0.0]])
TARGET = np.array([[100.0, 0.0, 0.0]])


def _depth(centre: tuple[float, float, float], radius: float, density: float, target: Any = TARGET) -> float:
    got = depth_through(
        np,
        EYE,
        target,
        centers=np.array([centre]),
        radii=np.array([radius]),
        density=np.array([density]),
    )
    return float(got[0, 0])


def test_the_depth_is_the_length_of_the_line_inside_the_ball_times_its_density() -> None:
    assert _depth((50.0, 0.0, 0.0), 10.0, 1.0) == pytest.approx(20.0)
    assert _depth((50.0, 0.0, 0.0), 10.0, 0.5) == pytest.approx(10.0)
    assert _depth((50.0, 6.0, 0.0), 10.0, 1.0) == pytest.approx(16.0)  # a chord, 6 units off the centre


def test_the_depth_counts_only_the_part_of_the_line_between_the_eye_and_the_target() -> None:
    assert _depth((100.0, 0.0, 0.0), 10.0, 1.0) == pytest.approx(10.0)  # the target is at the ball's centre
    assert _depth((200.0, 0.0, 0.0), 10.0, 1.0) == 0.0  # the ball is behind the target
    assert _depth((50.0, 11.0, 0.0), 10.0, 1.0) == 0.0  # the line misses the ball
    assert _depth((50.0, 0.0, 0.0), 10.0, 0.0) == 0.0  # a density of 0 switches it off


def test_concealment_values_that_are_not_numbers_are_refused() -> None:
    with pytest.raises(SettingsError):
        Concealment(per_depth=-1.0)
    with pytest.raises(SettingsError):
        Concealment(foliage=((0.0, 0.0, 0.0, 0.0, 1.0),))


EVERYWHERE = ((0.0, 0.0, 0.0, 1e5, 1.0),)


def test_an_enemy_deep_in_cover_may_be_missed_but_is_seen_without_it() -> None:
    plain = _positions(PositionNoise(near=0.0, per_range=0.0, fire_time=0.0))
    assert np.any(plain != 0.0)
    hidden = _positions(
        PositionNoise(
            near=0.0, per_range=0.0, fire_time=0.0, concealment=Concealment(miss_per_depth=1.0, foliage=EVERYWHERE)
        )
    )
    assert np.all(hidden == 0.0)  # the team never observed an enemy in sight


def test_cover_adds_error_to_the_position_of_a_seen_enemy() -> None:
    base = PositionNoise(near=0.0, per_range=0.0, fire_time=0.0)
    exact = _positions(base)
    cover = Concealment(per_depth=0.05, miss_per_depth=0.0, foliage=EVERYWHERE)
    noisy = _positions(PositionNoise(near=0.0, per_range=0.0, fire_time=0.0, concealment=cover))
    assert np.all(np.abs(exact[:, 1] - exact[0, 1]) < 1e-3)
    assert np.std(noisy[:, 1] - exact[:, 1]) > 1.0
    assert jnp.isfinite(noisy).all()
