"""The order each level-0 stage gives its episodes, through the stages' own resets, loads and runs."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import aimexam, fingerprint, grenadeenv, grenadestage, level0env, positionalexam
from mapgen.sim import level0orderinput as oi
from mapgen.sim.curriculum import LEVEL0_MOVEMENT
from mapgen.sim.curriculum_trainer import CurriculumError, CurriculumTrainer
from mapgen.sim.explosive_use import ALL_KINDS
from mapgen.sim.jaxmotor import PEEK, PEEK_OFFSET, PIE_CORNER, _primitive_position, look_at
from mapgen.sim.level0env import Level0Config
from mapgen.sim.movement import RUN_SPEED
from mapgen.sim.movementstage import MovementEnvironment
from mapgen.sim.trainer import ORDER_FEATURES, TrainConfig
from tests.sim.test_aimexam import _training as aim_training
from tests.sim.test_grenadeexam import FLOOR, WALL, _config
from tests.sim.test_positionalexam import _training as positional_training


def _centres_of_targets(state: level0env.Level0State) -> np.ndarray:
    """The centre of the nav area each episode's placed target stands in (the nearest centre on its map)."""
    centers = np.asarray(state.centers)[np.asarray(state.map_id)]
    target = np.asarray(state.motors.position)[:, level0env.TARGET]
    count = np.asarray(state.area_count)
    out = np.zeros_like(target)
    for i in range(len(target)):
        gap = np.linalg.norm(centers[i, : count[i], :2] - target[i, :2], axis=-1)
        out[i] = centers[i, int(np.argmin(gap))]
    return out


@pytest.mark.parametrize("kind", positionalexam.KINDS)
def test_a_positional_reset_orders_the_scenario_it_placed(kind: str) -> None:
    config = positionalexam.positional_config(
        replace(positional_training(batch=16, holdout=True), orders=True, order_stage="positional")
    )
    kinds = jnp.full(16, positionalexam.KINDS.index(kind), jnp.int32)
    state, obs = positionalexam.reset_kinds(jax.random.key(5), config, kinds)
    order = obs.order
    assert order is not None
    # The move point is the opening the scenario put in the route; the aim point is the placed target's area.
    # Level 0 reads the opening only for a corner, which goes round it: a peek replaces the move.
    np.testing.assert_array_equal(order.has_move_point, np.full(16, kind == "corner"))
    np.testing.assert_allclose(order.move_point, obs.waypoint, atol=1e-3)
    np.testing.assert_allclose(order.aim_point, _centres_of_targets(state), atol=1e-3)
    # The order's side is the side the exam drew for the placed start, not a guess from the start's position.
    # Measured from the placed start: a peek stands to one side of the line from the opening to the target, a pie
    # corner a quarter turn the other way round.
    line = np.asarray(state.motors.position[:, level0env.TARGET] - obs.waypoint)[:, :2]
    line = line / np.linalg.norm(line, axis=-1, keepdims=True)
    right = np.stack([line[:, 1], -line[:, 0]], axis=-1)
    to_open = np.asarray(obs.waypoint - obs.position)[:, :2]
    along_right = np.sign(np.sum(right * to_open, axis=-1)).astype(np.int32)
    np.testing.assert_array_equal(order.primitive_point, order.aim_point)
    placed_side = along_right if kind == "peek" else -along_right
    np.testing.assert_array_equal(np.asarray(order.primitive_side), placed_side)
    assert -1 in placed_side
    assert 1 in placed_side
    if kind == "corner":
        assert bool(np.all(order.primitive == PIE_CORNER))
    else:
        assert bool(np.all(order.primitive == PEEK))
        # The order, played as the motor plays it, brings the bot out to the opening.
        yaw = jax.vmap(lambda a, b: look_at(a, b)[0])(obs.position, order.primitive_point)
        out = jax.vmap(lambda *order: _primitive_position(*order[:4], RUN_SPEED, PEEK_OFFSET / RUN_SPEED, order[4]))(
            order.primitive, order.primitive_point, order.primitive_side, obs.position, yaw
        )
        missed = np.linalg.norm(np.asarray(out - obs.waypoint)[:, :2], axis=-1)
        assert missed.max() < PEEK_OFFSET / 4, missed


def test_an_aim_reset_orders_the_target_area_where_the_exam_placed_it() -> None:
    config = replace(aim_training(batch=16), holdout=True, orders=True, order_stage="aim", min_height_span=64.0)
    kinds = jnp.full(16, aimexam.KINDS.index("above"), jnp.int32)
    state, obs = aimexam.reset_kinds(jax.random.key(3), config, kinds)
    np.testing.assert_allclose(obs.order.aim_point, _centres_of_targets(state), atol=1e-3)
    # The order moves along the route that the exam placed, not along the one that was drawn first.
    stops = np.concatenate([np.asarray(state.route), np.asarray(state.goal)[:, None]], axis=1)
    off_route = np.linalg.norm(stops - np.asarray(obs.order.move_point)[:, None], axis=-1).min(axis=1)
    np.testing.assert_allclose(off_route, 0.0, atol=1e-3)


def test_the_order_does_not_follow_a_target_that_has_not_been_seen() -> None:
    config = replace(positional_training(batch=8), orders=True, order_stage="aim")
    state, _ = level0env.reset(jax.random.key(2), config)
    centres = _centres_of_targets(state)
    # Nudge each target inside its own area: an order that read the target's true position would move.
    moved = state.motors.position.at[:, level0env.TARGET, :2].add(0.5)
    again = level0env.with_orders(
        state._replace(motors=state.motors._replace(position=moved)), config, jax.random.key(9)
    )
    still = level0env.with_orders(state, config, jax.random.key(9))
    np.testing.assert_array_equal(np.asarray(again.order.aim_point), np.asarray(still.order.aim_point))
    np.testing.assert_allclose(again.order.aim_point, centres, atol=1e-3)


def test_the_grenade_stage_input_carries_each_throws_order() -> None:
    ep = grenadeenv.reset(0, replace(_config(FLOOR, WALL), batch=8), np.zeros(8, np.int64))
    plain = grenadestage.features(ep)
    ordered = grenadestage.features(ep, True)
    assert ordered.shape[1] == plain.shape[1] + ORDER_FEATURES
    np.testing.assert_array_equal(ordered[:, : plain.shape[1]], plain)
    kinds = np.asarray(grenadestage.throw_orders(ep).throw_kind)
    assert kinds.tolist() == [grenadestage.ORDER_KINDS[g] for g in np.asarray(ep.grenade)]
    named = {grenadeenv.GRENADES[g]: ALL_KINDS[k] for g, k in zip(np.asarray(ep.grenade), kinds, strict=True)}
    assert named == {**{k: k for k in ("frag", "smoke", "flash", "incendiary", "bundle", "c4")}, "molotov": "fire"}


def test_a_throw_goes_to_its_area_while_the_order_aims_elsewhere_or_nowhere() -> None:
    ep = grenadeenv.reset(0, replace(_config(FLOOR, WALL), batch=32), np.zeros(32, np.int64))
    # The map has one open throw. Each one lands a unit further than the one before.
    further = np.asarray(ep.target) + np.arange(32.0)[:, None] * np.array([1.0, 0.0, 0.0])
    ep = ep._replace(target=further, distance=np.linalg.norm((further - np.asarray(ep.origin))[:, :2], axis=1))
    order = grenadestage.throw_orders(ep)
    aims = np.asarray(order.has_aim_point)
    assert 0 < aims.sum() < 32
    apart = np.linalg.norm(np.asarray(order.aim_point) - np.asarray(ep.target), axis=-1)[aims]
    assert np.median(apart) > 200.0
    # The input still holds the target, as the throw's own point and nowhere else.
    block = grenadestage.features(ep, True)[:, -ORDER_FEATURES:]
    offset = (np.asarray(ep.target) - np.asarray(ep.origin)) / oi.POINT_SCALE
    gaps = np.abs(np.lib.stride_tricks.sliding_window_view(block, 3, axis=1) - offset[:, None]).max(axis=-1)
    assert (gaps.max(axis=0) < 1e-4).sum() == 1


def test_a_run_with_orders_refuses_a_starting_checkpoint_without_them(tmp_path: Path) -> None:
    config = TrainConfig(orders=True, hidden=8, episode_seconds=1.0)
    env = MovementEnvironment(config, tmp_path / "env")
    checkpoint = tmp_path / "step-1.msgpack"
    checkpoint.write_bytes(b"x")
    fingerprint.write_sidecar(checkpoint, fingerprint.level0_fingerprint(config.model_copy(update={"orders": False})))
    trainer = CurriculumTrainer(tmp_path / "run", {LEVEL0_MOVEMENT.name: env})
    with pytest.raises(CurriculumError, match="order interface"):
        trainer.run(start=LEVEL0_MOVEMENT.name, checkpoint=checkpoint)


def test_orders_and_urgency_cannot_both_be_on() -> None:
    with pytest.raises(ValueError, match="orders and urgency"):
        TrainConfig(orders=True, urgency=True)


def test_the_fingerprint_names_orders_only_when_they_are_on() -> None:
    assert "orders" not in fingerprint.level0_fingerprint(TrainConfig())["layout"]["observation"]
    assert fingerprint.level0_fingerprint(TrainConfig(orders=True))["layout"]["observation"]["orders"] is True


def test_every_sampler_stage_has_an_order_width() -> None:
    assert oi.STAGES == ("movement", "turn", "static-fire", "track", "aim", "move-and-shoot", "positional")
    assert Level0Config().orders is False
