"""The network input holds the view error to the seen target."""

import jax.numpy as jnp
import numpy as np

from mapgen.sim import level0env, level0io
from mapgen.sim.trainer import features


def _observation(yaw: float, pitch: float, target: tuple[float, float, float]) -> level0env.Observation:
    zeros3 = jnp.zeros((1, 3), jnp.float32)
    return level0env.Observation(
        time=jnp.zeros(1, jnp.float32),
        position=zeros3,
        yaw=jnp.full(1, yaw, jnp.float32),
        pitch=jnp.full(1, pitch, jnp.float32),
        knobs=jnp.zeros((1, len(level0env.KNOBS)), jnp.float32),
        skill=jnp.ones((1, len(level0io.SKILLS)), jnp.float32),
        waypoint=zeros3,
        route_point=zeros3,
        target_position=jnp.asarray([target], jnp.float32),
        target_visible=jnp.ones(1, jnp.bool_),
        target_seen=jnp.asarray([target], jnp.float32),
        target_velocity=zeros3,
        target_age=jnp.zeros(1, jnp.float32),
        target_never_seen=jnp.zeros(1, jnp.bool_),
        view_rate=jnp.zeros((1, 2), jnp.float32),
        ray_dist=jnp.zeros((1, 0), jnp.float32),
        ray_floor=jnp.zeros((1, 0), jnp.float32),
        ray_low=jnp.zeros((1, 0), jnp.float32),
        speed=jnp.zeros(1, jnp.float32),
        on_ground=jnp.ones(1, jnp.bool_),
        exposure=jnp.zeros(1, jnp.float32),
        last_choices=jnp.zeros((1, 4), jnp.float32),
    )


def _error(yaw: float, pitch: float, target: tuple[float, float, float]) -> np.ndarray:
    x = np.asarray(features(_observation(yaw, pitch, target)))[0]
    # After the three relative points, the five view angles and the knobs.
    start = 3 * 3 + 5 + len(level0env.KNOBS) + len(level0env.SKILL_RANGES)
    return np.asarray(x[start : start + 3])


def test_the_features_hold_the_view_error_to_the_seen_target() -> None:
    # The target is straight ahead and level: no error.
    assert np.allclose(_error(0.0, 0.0, (100.0, 0.0, 0.0)), [0.0, 1.0, 0.0], atol=1e-6)
    # The target is 90 degrees to the left of the view.
    assert np.allclose(_error(0.0, 0.0, (0.0, 100.0, 0.0)), [1.0, 0.0, 0.0], atol=1e-6)
    # The view is already turned to the target.
    assert np.allclose(_error(90.0, 0.0, (0.0, 100.0, 0.0)), [0.0, 1.0, 0.0], atol=1e-6)
    # The target is 45 degrees above the level view.
    assert np.allclose(_error(0.0, 0.0, (100.0, 0.0, 100.0))[2], 0.5, atol=1e-6)
