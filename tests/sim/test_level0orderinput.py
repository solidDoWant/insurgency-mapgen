"""The order in level 0's observation, the order each stage samples and the refusal of an observation without it."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import fingerprint
from mapgen.sim import level0orderinput as oi
from mapgen.sim.explosive_use import KINDS
from mapgen.sim.jaxmotor import NO_PRIMITIVE, PEEK, PIE_CORNER
from mapgen.sim.level0env import Level0Config, reset
from mapgen.sim.level0order import Order
from mapgen.sim.movement import RUN_SPEED, WALK_SPEED
from mapgen.sim.trainer import TrainConfig, feature_count, features

SMALL = Level0Config(batch=16, episode_seconds=1.0, map_seeds=2, orders=True)


def _sample(stage: str, batch: int = 64) -> tuple[Order, np.ndarray, np.ndarray]:
    keys = jax.random.split(jax.random.key(7), batch)
    position = jnp.zeros((batch, 3), jnp.float32)
    goal = jnp.tile(jnp.asarray([300.0, 40.0, 0.0]), (batch, 1))
    target = jnp.tile(jnp.asarray([-200.0, 90.0, 10.0]), (batch, 1))
    order = oi.sample_orders(
        stage, keys, position=position, goal=goal, target=target, throw_area=jnp.full(batch, 3, jnp.int32)
    )
    return order, np.asarray(goal), np.asarray(target)


def test_the_movement_stage_orders_a_move_to_the_goal_and_nothing_else() -> None:
    order, goal, _ = _sample("movement")
    assert bool(np.all(order.has_move_point))
    np.testing.assert_array_equal(order.move_point, goal)
    assert not bool(np.any(order.fire | order.reload | order.has_aim_point | order.has_pickup))
    assert bool(np.all(order.primitive == NO_PRIMITIVE))
    assert bool(np.all(order.throw_kind == -1))
    assert set(np.asarray(order.speed).tolist()) == {np.float32(WALK_SPEED), np.float32(RUN_SPEED)}
    assert set(np.asarray(order.crouch).tolist()) == {False, True}


def test_the_aim_stage_orders_the_target_aimed_at_and_fired_on() -> None:
    order, goal, target = _sample("aim")
    np.testing.assert_array_equal(order.move_point, goal)
    np.testing.assert_array_equal(order.aim_point, target)
    assert bool(np.all(order.has_aim_point & order.fire))
    assert not bool(np.any(order.reload))


def test_the_move_and_shoot_stage_also_draws_reloads() -> None:
    order, _, target = _sample("move-and-shoot")
    np.testing.assert_array_equal(order.aim_point, target)
    assert set(np.asarray(order.reload).tolist()) == {False, True}


def test_the_positional_stage_orders_a_primitive_with_a_hold_and_no_move() -> None:
    order, _, target = _sample("positional")
    assert set(np.asarray(order.primitive).tolist()) == {PEEK, PIE_CORNER}
    assert set(np.asarray(order.primitive_side).tolist()) == {-1, 1}
    assert set(np.asarray(order.primitive_hold).tolist()) == {float(np.float32(h)) for h in oi.PRIMITIVE_HOLDS}
    np.testing.assert_array_equal(order.primitive_point, target)
    assert not bool(np.any(order.has_move_point))
    assert set(np.asarray(order.fire).tolist()) == {False, True}


def test_the_grenade_stage_orders_a_throw_of_every_kind_into_the_target_area() -> None:
    order, _, _ = _sample("grenades", 256)
    assert set(np.asarray(order.throw_kind).tolist()) == set(range(len(KINDS)))
    assert bool(np.all(order.throw_area == 3))
    assert not bool(np.any(order.fire | order.has_move_point))


@pytest.mark.parametrize("stage", oi.STAGES)
def test_the_same_keys_give_the_same_orders(stage: str) -> None:
    first, second = _sample(stage), _sample(stage)
    for a, b in zip(jax.tree.leaves(first[0]), jax.tree.leaves(second[0]), strict=True):
        assert np.asarray(a).tobytes() == np.asarray(b).tobytes()


def test_an_unknown_stage_has_no_sampler() -> None:
    with pytest.raises(ValueError, match="no order sampler"):
        _sample("nonsense")


def test_the_features_read_the_points_as_offsets_and_the_gait_as_a_one_hot() -> None:
    order, goal, _ = _sample("movement", 4)
    position = jnp.asarray([[100.0, 0.0, 0.0]] * 4)
    out = np.asarray(oi.order_features(order, position))
    assert out.shape == (4, oi.ORDER_FEATURES)
    assert bool(np.all(out[:, 0] == 1.0))
    np.testing.assert_allclose(out[:, 1:4] * oi.POINT_SCALE, goal - np.asarray(position), rtol=1e-5)
    speed_one_hot = out[:, 4:8]
    assert bool(np.all(speed_one_hot.sum(axis=1) == 1.0))
    walking = np.asarray(order.speed) == np.float32(WALK_SPEED)
    assert bool(np.all(speed_one_hot[walking, 1] == 1.0))
    assert bool(np.all(speed_one_hot[~walking, 2] == 1.0))


def test_a_speed_above_run_is_a_sprint_and_no_speed_is_none() -> None:
    classes = oi.speed_class(jnp.asarray([jnp.nan, WALK_SPEED, RUN_SPEED, RUN_SPEED + 1.0]))
    assert classes.tolist() == [0, 1, 2, 3]


def test_a_reset_with_orders_gives_each_episode_its_order_in_the_observation() -> None:
    _, obs = reset(jax.random.key(1), SMALL)
    assert obs.order is not None
    assert obs.order.move_point.shape == (SMALL.batch, 3)
    config = TrainConfig(orders=True)
    width = features(obs, config.senses).shape[-1]
    assert width == feature_count(orders=True) + obs.ray_dist.shape[-1] * 3


def test_a_reset_without_orders_has_none_and_the_old_width() -> None:
    _, obs = reset(jax.random.key(1), replace(SMALL, orders=False))
    assert obs.order is None
    assert features(obs, False).shape[-1] == feature_count() + obs.ray_dist.shape[-1] * 3
    assert feature_count(orders=True) - feature_count() == oi.ORDER_FEATURES


def test_the_stage_changes_the_episodes_order() -> None:
    _, movement = reset(jax.random.key(1), replace(SMALL, order_stage="movement"))
    _, aim = reset(jax.random.key(1), replace(SMALL, order_stage="aim"))
    assert not bool(np.any(movement.order.fire))
    assert bool(np.all(aim.order.fire))


def test_the_same_key_gives_the_same_observation_bytes() -> None:
    _, first = reset(jax.random.key(3), SMALL)
    _, second = reset(jax.random.key(3), SMALL)
    assert np.asarray(features(first, False)).tobytes() == np.asarray(features(second, False)).tobytes()


def _sidecar(tmp_path: Path, order_interface: int | None) -> Path:
    checkpoint = tmp_path / "step-00000001.msgpack"
    if order_interface is not None:
        document = fingerprint.level0_fingerprint(TrainConfig())
        document["layout"]["order_interface"] = order_interface
        fingerprint.write_sidecar(checkpoint, document)
    return checkpoint


def test_a_run_with_orders_refuses_a_checkpoint_of_the_observation_without_them(tmp_path: Path) -> None:
    config = TrainConfig(orders=True)
    assert fingerprint.order_interface_refusal(_sidecar(tmp_path, 0), config) is not None
    assert fingerprint.order_interface_refusal(_sidecar(tmp_path / "none", None), config) is not None


def test_a_run_with_orders_loads_a_checkpoint_that_has_them(tmp_path: Path) -> None:
    config = TrainConfig(orders=True)
    checkpoint = tmp_path / "step-00000001.msgpack"
    fingerprint.write_sidecar(checkpoint, fingerprint.level0_fingerprint(config))
    assert fingerprint.order_interface_refusal(checkpoint, config) is None


def test_a_run_without_orders_is_not_refused(tmp_path: Path) -> None:
    assert fingerprint.order_interface_refusal(_sidecar(tmp_path, 0), TrainConfig()) is None


def test_the_fingerprint_records_the_order_input() -> None:
    plain = fingerprint.level0_fingerprint(TrainConfig())
    ordered = fingerprint.level0_fingerprint(TrainConfig(orders=True))
    assert plain["layout"]["order_interface"] == 0
    assert ordered["layout"]["order_interface"] == fingerprint.ORDER_INTERFACE_VERSION
    assert fingerprint.compare(plain, ordered) == fingerprint.Verdict("retrain", ("observation",))
