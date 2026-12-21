"""A bot walks at a fraction of its speed to the side and backward, measured against the view."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim.jaxmotor import idle_intents, motor_state, motor_step

DT = 1.0  # one long step: the distance is the speed in units per second
FAR = 10000.0


def _speed(angle: float, *, crouch: bool = False, request: float | None = None, owns_view: bool = True) -> float:
    """The units per second a bot looking along +x covers walking toward the point `angle` degrees left of its view.
    The bot owns its view when it aims at a point."""
    state = motor_state((0.0, 0.0, 0.0), yaw=0.0)
    one = jax.tree.map(lambda x: x[0], idle_intents(1))
    goal = jnp.asarray([FAR * np.cos(np.radians(angle)), FAR * np.sin(np.radians(angle)), 0.0], jnp.float32)
    one = one._replace(has_move_point=jnp.bool_(True), move_point=goal, crouch=jnp.bool_(crouch))
    if owns_view:
        one = one._replace(has_aim_point=jnp.bool_(True), aim_point=jnp.asarray([FAR, 0.0, 0.0], jnp.float32))
    if request is not None:
        one = one._replace(speed=jnp.float32(request))
    agents = np.zeros((1, 3), np.float32)
    out = motor_step(
        state, one, 0.0, DT, agents, np.zeros(1, bool), jnp.zeros(3, jnp.float32), False, jax.random.key(0)
    )
    return float(np.linalg.norm(np.asarray(out.position)[:2]))


@pytest.mark.parametrize(
    ("angle", "crouch", "expected"),
    [
        (0.0, False, 170.0),
        (90.0, False, 102.0),
        (-90.0, False, 102.0),
        (180.0, False, 110.5),
        (0.0, True, 108.0),
        (90.0, True, 64.8),
        (180.0, True, 70.2),
    ],
)
def test_straight_forward_side_and_back_walk_at_the_measured_speeds(
    angle: float, crouch: bool, expected: float
) -> None:
    assert _speed(angle, crouch=crouch) == pytest.approx(expected, abs=0.01)


def test_a_diagonal_forward_and_back_walk_bend_toward_the_axis_that_keeps_more_speed() -> None:
    assert _speed(45.0) == pytest.approx(
        170.0 * np.hypot(np.cos(np.radians(45)), 0.6 * np.sin(np.radians(45))), abs=0.01
    )
    back = 170.0 * np.hypot(0.65 * np.cos(np.radians(135)), 0.6 * np.sin(np.radians(135)))
    assert _speed(135.0) == pytest.approx(back, abs=0.01)


def test_the_request_is_cut_to_the_stance_top_speed_before_the_side_fraction() -> None:
    # Scaling first would give 600 units/s sideways, and the cut after would leave the stance's 108.
    assert _speed(90.0, crouch=True, request=1000.0) == pytest.approx(64.8, abs=0.01)
    assert _speed(180.0, crouch=True, request=1000.0) == pytest.approx(70.2, abs=0.01)


def test_a_bot_that_owns_no_view_keeps_the_full_speed_in_every_direction() -> None:
    assert _speed(90.0, owns_view=False) == pytest.approx(170.0, abs=0.01)
    assert _speed(180.0, owns_view=False) == pytest.approx(170.0, abs=0.01)


def test_a_bot_with_a_view_change_walks_by_its_view() -> None:
    state = motor_state((0.0, 0.0, 0.0), yaw=0.0)
    one = jax.tree.map(lambda x: x[0], idle_intents(1))
    goal = jnp.asarray([0.0, FAR, 0.0], jnp.float32)
    one = one._replace(has_move_point=jnp.bool_(True), move_point=goal, view_change=jnp.zeros(2, jnp.float32))
    agents = np.zeros((1, 3), np.float32)
    out = motor_step(
        state, one, 0.0, DT, agents, np.zeros(1, bool), jnp.zeros(3, jnp.float32), False, jax.random.key(0)
    )
    assert float(np.linalg.norm(np.asarray(out.position)[:2])) == pytest.approx(102.0, abs=0.01)
