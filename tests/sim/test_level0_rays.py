from __future__ import annotations

import functools
from dataclasses import replace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import level0env, rays
from mapgen.sim.hullfield import STEP_HEIGHT, HullField, build_field
from mapgen.sim.jaxmotor import idle_intents
from mapgen.sim.trainer import FEATURES, TrainConfig, features
from tests.sim.level0_shared import reset_shapes
from tests.sim.test_hullfield import BOX, GROUND, _boxes

N = 8
# The one environment with a ring whose reset and step the tests compile.
RINGED = level0env.Level0Config(batch=4, rays=N, ray_refresh=2)


def _cast(field: HullField, position: list[float], yaw: float = 0.0, count: int = N) -> tuple[np.ndarray, ...]:
    grid = (jnp.asarray(field.floors), jnp.asarray(field.free), jnp.asarray(field.origin))
    out = rays.cast(grid, jnp.asarray(position, jnp.float32), jnp.float32(yaw), count)
    return tuple(np.asarray(a) for a in out)


def _field(*boxes: tuple[float, float, float, float, float, float], ground: bool = True) -> HullField:
    base = (GROUND,) if ground else ()
    return build_field(_boxes(*base, *boxes), BOX, (-100.0, 300.0))


def test_a_wall_ahead_shortens_only_the_ray_that_points_at_it() -> None:
    dist, _, _ = _cast(_field((100.0, -150.0, 0.0, 120.0, 150.0, 120.0)), [0.0, 0.0, 0.0])
    walk = (100.0 - 17.0) / rays.RANGE
    assert dist[0] == pytest.approx(walk, abs=rays.STEP / rays.RANGE)
    assert dist[N // 2] > 0.4  # straight behind: open ground (to the edge of the field)
    assert dist[0] < dist[N // 2]


def test_the_ring_turns_with_the_yaw() -> None:
    field = _field((100.0, -150.0, 0.0, 120.0, 150.0, 120.0))
    ahead = _cast(field, [0.0, 0.0, 0.0], yaw=0.0)[0]
    turned = _cast(field, [0.0, 0.0, 0.0], yaw=90.0)[0]
    # A quarter turn left moves the wall from slot 0 to the slot a quarter ring to the right of the view.
    assert turned[N - N // 4] == pytest.approx(ahead[0], abs=1e-3)
    assert turned[0] > ahead[0]


def test_after_a_quarter_turn_on_the_spot_the_kept_wall_is_at_once_in_the_right_slot() -> None:
    field = _field((100.0, -150.0, 0.0, 120.0, 150.0, 120.0))
    kept = _cast(field, [0.0, 0.0, 0.0])[0]
    for yaw in (90.0, -90.0, 450.0):
        fresh = _cast(field, [0.0, 0.0, 0.0], yaw=yaw)[0]
        np.testing.assert_allclose(np.asarray(rays.turned(kept, jnp.float32(yaw))), fresh, atol=1e-3)
    # Between two rays, slot 0 is the nearest: a ring of 8 has one each 45 degrees.
    assert rays.turned(jnp.arange(N), jnp.float32(20.0))[0] == 0
    assert rays.turned(jnp.arange(N), jnp.float32(25.0))[0] == 1
    assert rays.turned(jnp.arange(N), jnp.float32(-25.0))[0] == N - 1


def test_level_0s_input_turns_the_kept_ring_and_casts_no_ray_for_it() -> None:
    state, _ = level0env.reset(jax.random.key(0), RINGED)
    kept = jnp.broadcast_to(jnp.arange(N, dtype=jnp.float32), state.ray_dist.shape)
    motors = state.motors._replace(
        yaw=state.motors.yaw.at[:, level0env.LEARNER].set(jnp.array([0.0, 45.0, 90.0, 270.0]))
    )
    state = state._replace(ray_dist=kept, motors=motors)
    seen = jax.vmap(lambda s: level0env.knowledge(s).perception.ray_dist, in_axes=(level0env.EPISODE_AXES,))(state)
    assert np.asarray(seen)[:, 0].tolist() == [0.0, 1.0, 2.0, 6.0]


def test_a_drop_ahead_reads_as_a_negative_floor_and_a_step_up_is_not_a_drop() -> None:
    ledge = _field((-300.0, -300.0, -20.0, 60.0, 300.0, 0.0), (60.0, -300.0, -80.0, 300.0, 300.0, -60.0), ground=False)
    floor = _cast(ledge, [0.0, 0.0, 0.0])[1]
    assert floor[0] < -0.3
    assert floor[N // 2] == pytest.approx(0.0, abs=1e-6)
    step = _cast(_field((60.0, -300.0, 0.0, 300.0, 300.0, STEP_HEIGHT)), [0.0, 0.0, 0.0])[1]
    assert step[0] == pytest.approx(0.0, abs=1e-6)  # the lowest floor on the way is where it started


def test_a_low_ceiling_blocks_the_standing_ray_but_not_the_crouched_one() -> None:
    field = _field((60.0, -150.0, 60.0, 300.0, 150.0, 90.0))
    dist, _, low = _cast(field, [0.0, 0.0, 0.0])
    assert low[0] > 0.2
    assert low[N // 2] == 0.0
    assert dist[0] < dist[N // 2]


@pytest.mark.parametrize("refresh", [1, 2, 4])
def test_each_ray_is_refreshed_only_on_its_own_decisions(refresh: int) -> None:
    steps = 4 * refresh
    seen = np.stack([np.asarray(rays.refreshed(N, refresh, s)) for s in range(steps)])
    for slot in range(N):
        assert list(np.flatnonzero(seen[:, slot])) == list(range(slot % refresh, steps, refresh))
    assert np.array_equal(seen, np.stack([np.asarray(rays.refreshed(N, refresh, s)) for s in range(steps)]))


def test_the_default_ring_meets_the_trace_budget() -> None:
    assert rays.traces_per_second(16, 2) == 7680
    assert rays.traces_per_second(16, 2) < rays.TRACE_BUDGET
    assert rays.traces_per_second(16, 1) > rays.TRACE_BUDGET


def test_the_default_ray_setting_is_32_rays_refresh_8_step_32_without_crouch() -> None:
    for config in (level0env.Level0Config(), TrainConfig()):
        assert (config.ray_refresh, config.ray_step, config.ray_crouch) == (8, 32.0, False)
        assert config.rays == 0
    assert rays.traces_per_second(32, 8, crouch=False) == 2560
    assert rays.traces_per_second(32, 8, crouch=False) < rays.TRACE_BUDGET


def test_a_ring_adds_its_runs_to_the_features_and_none_leaves_them_as_before() -> None:
    plain_state, plain = reset_shapes(replace(RINGED, rays=0))
    ringed_state, ringed = level0env.reset(jax.random.key(0), RINGED)
    assert jax.eval_shape(features, plain).shape == (4, FEATURES)
    assert features(ringed).shape == (4, FEATURES + rays.ray_features(N))
    assert ringed.ray_dist.shape == (4, N)
    assert plain_state.ray_dist.shape == (4, 0)
    assert ringed_state.ray_refresh.tolist() == [2] * 4


def test_the_ring_is_the_same_on_every_run() -> None:
    state, _ = level0env.reset(jax.random.key(3), RINGED)
    first = level0env.step(state, idle_intents(4)).observation
    again = level0env.step(state, idle_intents(4)).observation
    assert np.asarray(features(first)).tobytes() == np.asarray(features(again)).tobytes()


def test_a_ring_must_divide_into_its_refresh_parts() -> None:
    with pytest.raises(level0env.Level0EnvError):
        level0env.Level0Config(rays=6, ray_refresh=4)


@pytest.mark.parametrize("refresh", [1, 2, 4])
def test_a_decision_casts_only_the_rays_it_refreshes(refresh: int, monkeypatch: pytest.MonkeyPatch) -> None:
    casts: list[int] = []
    real = rays.cast

    def counting(*args: Any, **kwargs: Any) -> Any:
        slots: Any = kwargs["slots"]
        casts.append(int(slots.shape[-1]))
        return real(*args, **kwargs)

    state, _ = reset_shapes(replace(RINGED, ray_refresh=refresh))
    monkeypatch.setattr(rays, "cast", counting)
    # Traced, not played: the number of rays of a cast is the shape of its slots. A new function each time, as JAX
    # keeps the trace of one it has seen.
    step: Any = level0env._step_batch
    jax.eval_shape(functools.partial(step.__wrapped__), state, idle_intents(4))
    assert casts
    assert set(casts) == {N // refresh}


@pytest.mark.parametrize("refresh", [1, 2, 4])
def test_the_slots_cast_are_the_slots_refreshed(refresh: int) -> None:
    for step in range(2 * refresh):
        due = np.asarray(rays.due(rays.stride(N, refresh), refresh, step))
        assert due.tolist() == np.flatnonzero(np.asarray(rays.refreshed(N, refresh, step))).tolist()


def test_a_coarser_ray_samples_fewer_distances_and_reads_the_same_wall_to_within_a_step() -> None:
    field = _field((100.0, -150.0, 0.0, 120.0, 150.0, 120.0))
    grid = (jnp.asarray(field.floors), jnp.asarray(field.free), jnp.asarray(field.origin))
    reach = rays.reach_samples(32.0)
    assert reach.shape == (rays.SAMPLES // 2,)
    fine = np.asarray(rays.cast(grid, jnp.zeros(3), jnp.float32(0.0), N)[0])
    coarse = np.asarray(rays.cast(grid, jnp.zeros(3), jnp.float32(0.0), N, reach=reach)[0])
    assert np.all(coarse * rays.RANGE % 32.0 == 0.0)
    assert np.all(np.abs(fine - coarse) <= 32.0 / rays.RANGE)


def test_a_ring_without_the_crouched_hull_reads_the_same_distance_and_no_low_run() -> None:
    field = _field((60.0, -150.0, 60.0, 300.0, 150.0, 90.0))
    grid = (jnp.asarray(field.floors), jnp.asarray(field.free), jnp.asarray(field.origin))
    both = rays.cast(grid, jnp.zeros(3), jnp.float32(0.0), N)
    stand = rays.cast(grid, jnp.zeros(3), jnp.float32(0.0), N, heights=rays.stance_heights(False))
    assert np.asarray(both[2]).max() > 0.0
    assert np.array_equal(np.asarray(both[0]), np.asarray(stand[0]))
    assert np.array_equal(np.asarray(both[1]), np.asarray(stand[1]))
    assert not np.asarray(stand[2]).any()


def test_the_ray_cost_settings_reach_the_state() -> None:
    full, _ = reset_shapes(replace(RINGED, ray_step=rays.STEP, ray_crouch=True))
    cheap, _ = reset_shapes(replace(RINGED, ray_step=48.0, ray_crouch=False))
    assert full.ray_reach.shape == (rays.SAMPLES,)
    assert full.ray_heights.shape == (2,)
    assert cheap.ray_reach.shape == (rays.SAMPLES // 3,)
    assert cheap.ray_heights.shape == (1,)
    with pytest.raises(level0env.Level0EnvError):
        level0env.Level0Config(rays=N, ray_step=20.0)


def test_a_reset_casts_the_ring_once_not_once_per_setup_draw(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []
    real = rays.cast

    def counting(*args: Any, **kwargs: Any) -> Any:
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(rays, "cast", counting)
    jax.eval_shape(lambda k: level0env.reset_counted(k, RINGED)[0], jax.random.key(1))
    assert len(calls) == 1
    calls.clear()
    jax.eval_shape(lambda k: level0env.reset_counted(k, RINGED, lambda s, _: s)[0], jax.random.key(1))
    # With a setup the ring is cast on every draw: the first draw and the one loop body that serves the rest.
    assert len(calls) == 2


def test_a_reset_ring_is_the_same_as_one_cast_on_every_draw() -> None:
    key = jax.random.key(5)
    deferred = level0env.reset(key, RINGED)[0]
    every = jax.jit(lambda k: level0env.reset_counted(k, RINGED, lambda s, _: s)[0])(key)
    for name in ("ray_dist", "ray_floor", "ray_low"):
        assert np.asarray(getattr(deferred, name)).tobytes() == np.asarray(getattr(every, name)).tobytes()
