"""The bipod order: where it deploys, what folds it, and what it changes."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import bipod, level0order, level0recoil
from mapgen.sim.hullfield import HullField
from mapgen.sim.jaxmotor import (
    NEVER,
    STAND_EYE_HEIGHT,
    MotorState,
    idle_intents,
    motor_state,
    motor_step,
)
from mapgen.sim.level0env import Level0Config, reset, step
from mapgen.sim.level0hook import Level0Hook, _order_of
from mapgen.sim.level1env import _with_orders, carry_out_throw, no_orders
from tests.sim.test_hullfield import _field

DT = 0.1
FOLDED = -1


def _ledge(top: float) -> tuple[Any, ...]:
    """A wall with its top at `top`, from 16 to 40 units ahead of a bot at the origin that looks along x."""
    return _grid(_field((16.0, -100.0, 0.0, 40.0, 100.0, top)))


def _grid(field: HullField) -> tuple[Any, ...]:
    return (jnp.asarray(field.floors), jnp.asarray(field.free), jnp.asarray(field.origin))


def _can(grid: tuple[Any, ...], prone: bool = False, yaw: float = 0.0) -> bool:
    return bool(bipod.can_deploy(grid, jnp.zeros(3), jnp.float32(yaw), jnp.bool_(prone)))


@pytest.mark.parametrize(("top", "deploys"), [(20.0, False), (32.0, True), (40.0, True), (52.0, True), (60.0, False)])
def test_a_standing_bot_deploys_only_on_a_ledge_in_the_height_band(top: float, deploys: bool) -> None:
    assert _can(_ledge(top)) is deploys


def test_a_bot_that_looks_away_from_the_ledge_does_not_deploy() -> None:
    assert not _can(_ledge(40.0), yaw=180.0)


def test_a_prone_bot_deploys_on_the_ground_unless_the_way_ahead_is_blocked() -> None:
    assert _can(_grid(_field()), prone=True)
    assert not _can(_grid(_field()))
    assert not _can(_ledge(40.0), prone=True)


def _motor() -> MotorState:
    return motor_state([0.0, 0.0, 0.0])._replace(
        eye=jnp.float32(STAND_EYE_HEIGHT),
        stance=jnp.int32(0),
        stance_until=jnp.float32(NEVER),
        bipod_stance=jnp.int32(FOLDED),
    )


def _step(state: MotorState, now: float, surface: bool, **fields: Any) -> MotorState:
    intent = jax.tree.map(lambda a: a[0], idle_intents(1))._replace(**fields)
    nowhere = jnp.zeros((1, 3), jnp.float32)
    return motor_step(
        state, intent, jnp.float32(now), DT, nowhere, jnp.zeros(1, jnp.bool_), nowhere[0], jnp.bool_(False),
        jax.random.key(0), bipod_surface=jnp.bool_(surface),
    )  # fmt: skip


ORDERED = {"bipod": jnp.bool_(True)}
AHEAD = {"has_move_point": jnp.bool_(True), "move_point": jnp.asarray([1000.0, 0.0, 0.0])}


def test_the_order_deploys_only_with_a_surface_and_folds_when_it_ends() -> None:
    assert int(_step(_motor(), 0.0, False, **ORDERED).bipod_stance) == FOLDED
    assert int(_step(_motor(), 0.0, True).bipod_stance) == FOLDED
    on = _step(_motor(), 0.0, True, **ORDERED)
    assert int(on.bipod_stance) == 0
    # The surface is not tested again while the bipod is down.
    assert int(_step(on, DT, False, **ORDERED).bipod_stance) == 0
    assert int(_step(on, DT, True, bipod=jnp.bool_(False)).bipod_stance) == FOLDED


def test_a_move_or_a_change_of_stance_folds_a_bipod_that_is_not_prone() -> None:
    on = _step(_motor(), 0.0, True, **ORDERED)
    moved = _step(on, DT, False, **ORDERED, **AHEAD)
    assert int(moved.bipod_stance) == FOLDED
    assert float(moved.position[0]) > 0.0
    assert int(_step(on, DT, True, **ORDERED, crouch=jnp.bool_(True)).bipod_stance) == 1
    assert int(_step(on, DT, False, **ORDERED, crouch=jnp.bool_(True)).bipod_stance) == FOLDED
    assert int(_step(_motor(), 0.0, True, **ORDERED, **AHEAD).bipod_stance) == FOLDED


def test_a_prone_bot_with_the_bipod_down_cannot_move_while_it_fires() -> None:
    prone = {**ORDERED, "prone": jnp.bool_(True)}
    state = _step(_motor(), 0.0, True, **prone)
    for i in range(30):
        state = _step(state, DT * (i + 1), True, **prone)
    assert int(state.bipod_stance) == 2
    held = _step(state, 4.0, True, **prone, **AHEAD, fire=jnp.bool_(True))
    assert int(held.bipod_stance) == 2
    assert float(held.position[0]) == 0.0
    crawls = _step(state, 4.0, True, **prone, **AHEAD)
    assert int(crawls.bipod_stance) == 2
    assert float(crawls.position[0]) > 0.0


def test_a_deployed_bipod_sways_less() -> None:
    assert float(bipod.sway_radius_factor(jnp.bool_(True))) == 0.25
    assert float(bipod.sway_radius_factor(jnp.bool_(False))) == 1.0
    assert float(bipod.sway_speed_factor(jnp.bool_(True))) == 0.5


# The theater's own `RecoilBipodFracByWeight` of each weapon, not the base weapon's.
@pytest.mark.parametrize(("weapon", "factor"), [("weapon_m249", 0.2), ("weapon_rpk", 0.35)])
def test_only_a_deployed_bipod_scales_the_kick_of_a_bipod_weapon(weapon: str, factor: float) -> None:
    table = level0recoil.table_of(weapon)
    assert bool(table.has_bipod)

    def kick(deployed: bool) -> np.ndarray[Any, Any]:
        start = level0recoil.initial(1)
        state = jax.tree.map(lambda a: a[0], start)
        _, turn = level0recoil.after_shots(table, state, jnp.int32(1), jax.random.key(3), DT, deployed=deployed)
        return np.asarray(turn)

    np.testing.assert_allclose(kick(True), factor * kick(False), rtol=1e-6)
    assert np.abs(kick(False)).max() > 0.0


def test_a_weapon_without_a_built_in_bipod_has_none() -> None:
    table = level0recoil.table_of("weapon_m4a1")
    assert not bool(table.has_bipod)
    assert float(table.bipod) == 1.0


def test_the_level_one_order_reaches_the_level_zero_order_and_the_motor() -> None:
    intents = idle_intents(2)
    orders = no_orders(2)._replace(active=jnp.array([True, False]), bipod=jnp.array([True, True]))
    told = _with_orders(intents, orders)
    np.testing.assert_array_equal(np.asarray(told.bipod), [True, False])
    order = level0order.Order(*[None] * len(level0order.Order._fields))._replace(bipod=jnp.bool_(True))
    assert bool(level0order.gait_fields(order)["bipod"])
    # A one-shot throw order leaves the intents without a bipod field, as they were.
    throw = carry_out_throw(intents, jnp.zeros(2), jnp.zeros(2), jnp.array([True, False]))
    assert throw.bipod is None


def test_a_bipod_learner_in_the_environment_deploys_and_takes_less_recoil() -> None:
    config = Level0Config(batch=8, guns="aim", orders=True, weapon="weapon_m249", crouch=True)
    state, _ = reset(jax.random.key(1), config)
    assert np.all(np.asarray(state.motors.bipod_stance) == FOLDED)
    assert state.order.bipod is not None
    idle = idle_intents(config.batch)

    def kicks(ordered: bool) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
        order = state.order._replace(
            bipod=jnp.full(config.batch, ordered),
            prone=jnp.ones(config.batch, jnp.bool_),
            crouch=jnp.zeros(config.batch, jnp.bool_),
            move_to=jnp.full(config.batch, -1, jnp.int32),
            has_move_point=jnp.zeros(config.batch, jnp.bool_),
            fire=jnp.ones(config.batch, jnp.bool_),
            aim_at=jnp.full(config.batch, -1, jnp.int32),
            has_aim_point=jnp.zeros(config.batch, jnp.bool_),
        )
        now = state._replace(order=order)
        turned = np.zeros(config.batch)
        deployed = np.zeros(config.batch, bool)
        for _ in range(15):
            before = np.asarray(now.motors.pitch)[:, 0]
            now = step(now, idle._replace(fire=jnp.ones(config.batch, jnp.bool_))).state
            turned += np.abs(np.asarray(now.motors.pitch)[:, 0] - before)
            deployed |= np.asarray(now.motors.bipod_stance)[:, 0] >= 0
        return turned, deployed

    free, none_down = kicks(False)
    rested, down = kicks(True)
    assert not none_down.any()
    assert down.any()
    assert free[down].sum() > 0.0
    assert rested[down].sum() < 0.6 * free[down].sum()


def test_a_learner_without_a_bipod_weapon_has_no_bipod_state() -> None:
    config = Level0Config(batch=2, guns="aim", orders=True)
    state, _ = reset(jax.random.key(1), config)
    assert state.motors.bipod_stance is None
    on, _ = reset(jax.random.key(1), replace(config, weapon="weapon_m249"))
    assert on.motors.bipod_stance is not None


def test_a_bot_at_a_ledge_in_the_hook_takes_the_order_from_level_one() -> None:
    ledge = _field((16.0, -100.0, 0.0, 40.0, 100.0, 40.0))
    hook = Level0Hook(
        None,  # type: ignore[arg-type]
        team=2,
        level0=lambda *_: None,  # type: ignore[arg-type]
        carry=None,
        latency=0,
        field=ledge,
        own_weapons=["weapon_m249", "weapon_m4a1"],
    )
    hook._learners = 2
    motors = jax.tree.map(lambda a: jnp.stack([a, a]), _motor())
    intents = idle_intents(2)._replace(bipod=jnp.ones(2, jnp.bool_))
    np.testing.assert_array_equal(np.asarray(hook._bipod_surface(motors, intents)), [True, False])
    order = _order_of(jax.tree.map(lambda a: a[0], intents))
    assert bool(order.bipod)
    assert not bool(_order_of(jax.tree.map(lambda a: a[0], idle_intents(1))).bipod)


@pytest.mark.parametrize(("top", "deploys", "sway"), [(40.0, True, 0.25), (20.0, False, 1.0), (60.0, False, 1.0)])
def test_a_bot_ordered_at_a_ledge_deploys_and_sways_less_only_at_the_right_height(
    top: float, deploys: bool, sway: float
) -> None:
    motor = _motor()
    surface = bipod.can_deploy(_ledge(top), motor.position, motor.yaw, jnp.bool_(False))
    after = _step(motor, 0.0, bool(surface), **ORDERED)
    assert bool(after.bipod_stance >= 0) is deploys
    assert float(bipod.sway_radius_factor(after.bipod_stance >= 0)) == sway
