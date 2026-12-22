"""The order in level 0's observation, the order each stage samples and the refusal of an observation without it."""

from __future__ import annotations

import functools
from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import fingerprint
from mapgen.sim import level0orderinput as oi
from mapgen.sim.explosive_use import FIRE_KINDS, KINDS
from mapgen.sim.jaxmotor import (
    FIRE_AUTO,
    FIRE_BURST,
    FIRE_MODES,
    FIRE_SEMI,
    FIRE_WEAPON,
    NO_PRIMITIVE,
    PEEK,
    PIE_CORNER,
)
from mapgen.sim.level0env import Level0Config, reset
from mapgen.sim.level0io import LOOKAHEAD_FEATURES, OWN_FEATURES
from mapgen.sim.level0order import Order, ordered_speed
from mapgen.sim.movement import CROUCH_RUN_SPEED, CROUCH_WALK_SPEED, PRONE_SPEED, RUN_SPEED, SPRINT_SPEED, WALK_SPEED
from mapgen.sim.trainer import TrainConfig, feature_count, features
from tests.sim.level0_shared import reset_shapes

SMALL = Level0Config(batch=16, episode_seconds=1.0, map_seeds=2, orders=True)


GOAL = np.asarray([300.0, 40.0, 0.0], np.float32)
BIPOD = 1  # the last column
AIM = np.asarray([-200.0, 90.0, 10.0], np.float32)
WAYPOINT = np.asarray([50.0, 60.0, 0.0], np.float32)
LINE = np.asarray([450.0, 60.0, 0.0], np.float32)


def _placed(batch: int, *, corner: bool = False, can_load: bool = True, by_round: bool = False) -> oi.Placed:
    def rows(point: np.ndarray) -> jax.Array:
        return jnp.tile(jnp.asarray(point), (batch, 1))

    return oi.Placed(
        position=jnp.zeros((batch, 3), jnp.float32),
        goal=rows(GOAL),
        waypoint=rows(WAYPOINT),
        aim_point=rows(AIM),
        throw_area=jnp.full(batch, 3, jnp.int32),
        line_point=rows(LINE),
        corner=jnp.full(batch, corner),
        side=jnp.where(jnp.arange(batch) % 2 == 0, 1.0, -1.0),
        can_load=jnp.full(batch, can_load),
        round_by_round=jnp.full(batch, by_round),
    )


@functools.partial(jax.jit, static_argnums=(0, 1, 2))
def _drawn(stage: str, batch: int, placed: tuple[tuple[str, bool], ...]) -> Order:
    keys = jax.random.split(jax.random.key(7), batch)
    return oi.sample_orders(stage, keys, _placed(batch, **dict(placed)))


def _sample(stage: str, batch: int = 64, **placed: bool) -> Order:
    return jax.tree.map(np.asarray, _drawn(stage, batch, tuple(placed.items())))  # type: ignore[no-any-return]


def test_the_movement_stage_orders_a_move_to_the_goal_and_nothing_else() -> None:
    order = _sample("movement")
    assert bool(np.all(order.has_move_point))
    np.testing.assert_array_equal(order.move_point, np.tile(GOAL, (64, 1)))
    assert not bool(np.any(order.fire | order.reload | order.has_aim_point | order.has_pickup))
    assert bool(np.all(order.primitive == NO_PRIMITIVE))
    assert bool(np.all(order.throw_kind == -1))
    assert order.prone is not None
    assert _gaits(order) == {
        ("stand", WALK_SPEED),
        ("stand", RUN_SPEED),
        ("stand", SPRINT_SPEED),
        # A crouch turns a walk into a crouch walk and a run into a crouch run (the conflict rows).
        ("crouch", CROUCH_WALK_SPEED),
        ("crouch", CROUCH_RUN_SPEED),
        ("prone", WALK_SPEED),
        ("prone", RUN_SPEED),
    }
    # A third of the orders sprint; the rest stand, crouch and crawl in equal parts.
    many = _sample("movement", 3000)
    assert np.mean(many.speed == SPRINT_SPEED) == pytest.approx(1 / 3, abs=0.04)
    assert np.mean(many.crouch) == pytest.approx(2 / 9, abs=0.04)
    assert np.mean(many.prone) == pytest.approx(2 / 9, abs=0.04)


def _gaits(order: Order) -> set[tuple[str, float]]:
    stances = np.where(order.prone, "prone", np.where(order.crouch, "crouch", "stand"))
    return {(str(stance), float(speed)) for stance, speed in zip(stances, np.asarray(order.speed), strict=True)}


def test_an_order_to_shoot_never_sprints_and_a_peek_never_lies_down() -> None:
    aim = _gaits(_sample("aim", 256))
    assert {stance for stance, _ in aim} == {"stand", "crouch", "prone"}
    assert max(speed for _, speed in aim) == RUN_SPEED
    peek = _gaits(_sample("positional", 256))
    assert {stance for stance, _ in peek} == {"stand", "crouch"}
    assert max(speed for _, speed in peek) == RUN_SPEED


def test_the_features_say_whether_the_order_asks_for_prone() -> None:
    order = jax.tree.map(lambda leaf: leaf[0], _sample("movement", 4))._replace(prone=np.bool_(False))
    out = [np.asarray(oi.order_features(order._replace(prone=p), jnp.zeros(3))) for p in (None, False, True)]
    np.testing.assert_array_equal(out[0], out[1])
    changed = np.flatnonzero(out[1] != out[2])
    assert changed.tolist() == [10]
    assert out[2][10] == 1.0


def test_a_crawl_is_timed_at_the_prone_speed() -> None:
    order = jax.tree.map(lambda leaf: leaf[0], _sample("movement", 4))
    for speed in (WALK_SPEED, RUN_SPEED, np.nan):
        asked = order._replace(speed=np.float32(speed), crouch=np.bool_(False), prone=np.bool_(True))
        assert float(ordered_speed(asked)) == PRONE_SPEED


def test_the_shooting_stages_draw_every_fire_mode_and_the_movement_stage_none() -> None:
    drawn = {int(m) for m in np.asarray(_sample("aim").fire_mode)}
    assert drawn == {FIRE_WEAPON, FIRE_AUTO, FIRE_SEMI, FIRE_BURST}
    assert {int(m) for m in np.asarray(_sample("positional").fire_mode)} == drawn
    assert {int(m) for m in np.asarray(_sample("movement").fire_mode)} == {FIRE_WEAPON}


def test_the_features_hold_the_fire_mode_as_a_one_hot_with_the_weapons_own_first() -> None:
    order = _sample("aim", 32)
    out = np.asarray(oi.order_features(order, jnp.zeros((32, 3), jnp.float32)))
    one_hot = out[:, -FIRE_MODES - BIPOD : -BIPOD]
    assert one_hot.shape == (32, 4)
    np.testing.assert_array_equal(one_hot.argmax(axis=1), np.asarray(order.fire_mode) + 1)
    assert bool(np.all(one_hot.sum(axis=1) == 1.0))


def test_the_aim_stage_orders_the_targets_area_aimed_at_and_fired_on() -> None:
    order = _sample("aim")
    np.testing.assert_array_equal(order.aim_point, np.tile(AIM, (64, 1)))
    assert bool(np.all(order.has_aim_point & order.fire))
    assert not bool(np.any(order.reload))


def test_the_move_and_shoot_stage_draws_no_reload() -> None:
    # The environment adds the reload step by step (`level0env.practice_reload`), as level 1 orders it.
    order = _sample("move-and-shoot", 128)
    assert not bool(np.any(order.reload))
    assert bool(np.all(order.fire))


def test_a_gun_that_cannot_load_is_never_ordered_to_reload() -> None:
    order = _sample("move-and-shoot", 128, can_load=False)
    assert not bool(np.any(order.reload))
    assert bool(np.all(order.fire))


def test_a_round_by_round_reload_keeps_the_fire_and_drops_the_reload() -> None:
    order = _sample("move-and-shoot", 128, by_round=True)
    assert bool(np.all(order.fire))


def test_a_pie_corner_scenario_orders_a_pie_around_the_opening() -> None:
    order = _sample("positional", corner=True)
    assert bool(np.all(order.primitive == PIE_CORNER))
    np.testing.assert_array_equal(order.primitive_point, np.tile(WAYPOINT, (64, 1)))
    np.testing.assert_array_equal(order.move_point, np.tile(WAYPOINT, (64, 1)))


def test_a_peek_scenario_orders_a_peek_along_its_line_on_the_scenarios_side() -> None:
    order = _sample("positional")
    assert bool(np.all(order.primitive == PEEK))
    np.testing.assert_array_equal(order.primitive_point, np.tile(LINE, (64, 1)))
    np.testing.assert_array_equal(order.primitive_side, np.where(np.arange(64) % 2 == 0, 1, -1))
    np.testing.assert_array_equal(order.aim_point, np.tile(AIM, (64, 1)))
    assert set(np.asarray(order.primitive_hold).tolist()) == {float(np.float32(h)) for h in oi.PRIMITIVE_HOLDS}
    assert set(np.asarray(order.fire).tolist()) == {False, True}


def test_a_grenade_order_is_the_throw_it_plays() -> None:
    kinds = jnp.asarray([2, 0, 1])
    origin = jnp.asarray([[10.0, 0.0, 60.0]] * 3)
    target = jnp.asarray([[210.0, 0.0, 0.0]] * 3)
    order = jax.vmap(oi.grenade_order)(kinds, origin, target)
    assert order.throw_kind.tolist() == [2, 0, 1]
    out = np.asarray(oi.order_features(order, origin))
    assert out.shape == (3, oi.ORDER_FEATURES)
    # The throw point's offset is the throw's target relative to the hand.
    start = oi.ORDER_FEATURES - BIPOD - FIRE_MODES - oi.PICKUP_STATES - 4 - 4
    np.testing.assert_allclose(out[:, start + 1 : start + 4] * oi.POINT_SCALE, np.asarray(target - origin), rtol=1e-5)


def test_the_throw_kind_one_hot_has_room_for_every_explosive_and_fire_kind() -> None:
    width = 1 + len(KINDS) + len(FIRE_KINDS)
    assert len(KINDS) + len(FIRE_KINDS) == oi.THROW_CHOICES
    for kind in range(oi.THROW_CHOICES):
        order = oi.grenade_order(kind, jnp.zeros(3), jnp.zeros(3))
        out = np.asarray(oi.order_features(order, jnp.zeros(3)))
        tail = oi.PICKUP_STATES + 4 + 4 + FIRE_MODES + BIPOD
        block = out[-tail - width : -tail]
        assert block.argmax() == kind + 1
        assert block.sum() == 1.0


@pytest.mark.parametrize("stage", oi.STAGES)
def test_the_same_keys_give_the_same_orders(stage: str) -> None:
    first, second = _sample(stage), _sample(stage)
    for a, b in zip(jax.tree.leaves(first[0]), jax.tree.leaves(second[0]), strict=True):
        assert np.asarray(a).tobytes() == np.asarray(b).tobytes()


def test_an_unknown_stage_has_no_sampler() -> None:
    with pytest.raises(ValueError, match="no order sampler"):
        _sample("nonsense")


def test_the_features_read_the_points_as_offsets_and_the_gait_as_a_one_hot() -> None:
    order, goal = _sample("movement", 4), np.tile(GOAL, (4, 1))
    position = jnp.asarray([[100.0, 0.0, 0.0]] * 4)
    out = np.asarray(oi.order_features(order, position))
    assert out.shape == (4, oi.ORDER_FEATURES)
    assert bool(np.all(out[:, 0] == 1.0))
    np.testing.assert_allclose(out[:, 1:4] * oi.POINT_SCALE, goal - np.asarray(position), rtol=1e-5)
    speed_one_hot = out[:, 4:8]
    assert bool(np.all(speed_one_hot.sum(axis=1) == 1.0))
    speeds = np.asarray(order.speed)
    np.testing.assert_array_equal(speed_one_hot.argmax(axis=1), 1 + (speeds > WALK_SPEED) + (speeds > RUN_SPEED))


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
    # Only shapes are read, so the reset is not compiled.
    _, obs = reset_shapes(replace(SMALL, orders=False))
    assert obs.order is None
    assert jax.eval_shape(lambda o: features(o, False), obs).shape[-1] == feature_count() + obs.ray_dist.shape[-1] * 3
    assert feature_count(orders=True) == OWN_FEATURES + LOOKAHEAD_FEATURES + oi.ORDER_FEATURES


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


def test_a_run_with_orders_refuses_a_checkpoint_of_the_first_order_interface(tmp_path: Path) -> None:
    refusal = fingerprint.order_interface_refusal(_sidecar(tmp_path, 1), TrainConfig(orders=True))
    assert refusal is not None
    assert "order interface 1" in refusal
    first = fingerprint.level0_fingerprint(TrainConfig(orders=True))
    first["layout"]["order_interface"] = 1
    now = fingerprint.level0_fingerprint(TrainConfig(orders=True))
    assert fingerprint.compare(first, now) == fingerprint.Verdict("retrain", ("order_interface",))


def _throw_block(out: np.ndarray) -> np.ndarray:
    start = oi.ORDER_FEATURES - BIPOD - FIRE_MODES - oi.PICKUP_STATES - 4 - 4
    return out[..., start : start + 4]


def test_a_throw_to_an_area_reads_the_centre_of_that_area() -> None:
    position = jnp.asarray([10.0, 0.0, 60.0])
    aim = jnp.asarray([210.0, 0.0, 0.0])
    centre = jnp.asarray([410.0, 80.0, 20.0])
    base = oi.grenade_order(1, position, aim)
    named = base._replace(throw_area=jnp.int32(7))
    out = np.asarray(oi.order_features(named, position, centre))
    block = _throw_block(out)
    assert block[0] == 1.0
    np.testing.assert_allclose(block[1:] * oi.POINT_SCALE, np.asarray(centre - position), rtol=1e-5)


def test_a_throw_with_only_an_aim_point_is_unchanged_by_the_hook_point() -> None:
    position = jnp.asarray([10.0, 0.0, 60.0])
    aim = jnp.asarray([210.0, 0.0, 0.0])
    order = oi.grenade_order(1, position, aim)
    plain = np.asarray(oi.order_features(order, position))
    with_point = np.asarray(oi.order_features(order, position, jnp.asarray([999.0, 9.0, 9.0])))
    assert plain.tobytes() == with_point.tobytes()
    np.testing.assert_allclose(_throw_block(plain)[1:] * oi.POINT_SCALE, np.asarray(aim - position), rtol=1e-5)
