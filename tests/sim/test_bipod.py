"""The bipod order: where it deploys, what folds it, and what it changes."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import bipod, level0order, level0recoil
from mapgen.sim.hullfield import HullField, build_field
from mapgen.sim.jaxbatch import JaxPolicies
from mapgen.sim.jaxmotor import (
    BIPOD_EYE_SPEED,
    NEVER,
    PEEK,
    PIE_CORNER,
    STAND_EYE_HEIGHT,
    STRAFE_SHOOT,
    MotorState,
    idle_intents,
    low_stance,
    motor_state,
    motor_step,
)
from mapgen.sim.kit_draw import DrawnGun
from mapgen.sim.level0env import Level0Config, reset, step, with_order
from mapgen.sim.level0hook import Level0Hook, _order_of, gun_recoils
from mapgen.sim.level1env import Level1Env, _with_orders, carry_out_throw, no_orders
from mapgen.sim.settings import DEFAULT_KNOBS
from mapgen.sim.sightfield import CELL, grid_of, line_clear
from tests.sim import parity_world
from tests.sim.test_hullfield import _boxes, _field

DT = 0.1
FOLDED = -1


def _ledge(top: float, side: float = 100.0) -> tuple[Any, ...]:
    """A wall with its top at `top`, from 16 to 40 units ahead of a bot at the origin that looks along x, and `side`
    units long to its left and to its right."""
    return _grid(_field((16.0, -side, 0.0, 40.0, side, top)))


def _grid(field: HullField) -> tuple[Any, ...]:
    return grid_of(field)


def _can(grid: tuple[Any, ...], prone: bool = False, yaw: float = 0.0) -> bool:
    return bool(bipod.can_deploy(grid, jnp.zeros(3), jnp.float32(yaw), jnp.bool_(prone)))


@pytest.mark.parametrize(("top", "deploys"), [(20.0, False), (28.0, True), (40.0, True), (52.0, True), (56.0, False)])
def test_a_standing_bot_deploys_only_on_a_ledge_in_the_height_band(top: float, deploys: bool) -> None:
    assert _can(_ledge(top)) is deploys


@pytest.mark.parametrize("top", [28.0, 40.0, 52.0])
def test_the_eye_goes_to_fourteen_units_above_the_ledge_and_the_body_keeps_its_stance(top: float) -> None:
    can, eye = bipod.deploy(_ledge(top), jnp.zeros(3), jnp.float32(0.0), jnp.bool_(False))
    assert bool(can)
    # The field knows a height to 4 units, the search for the ledge to one.
    assert float(eye) == pytest.approx(top + 14.0, abs=1.0)
    state = _step(_motor(), 0.0, True, bipod_eye=eye, **ORDERED)
    assert abs(float(state.eye) - STAND_EYE_HEIGHT) <= BIPOD_EYE_SPEED * DT + 1e-3
    for i in range(3):
        # The height is not read again while the bipod is down.
        state = _step(state, DT * (i + 1), False, bipod_eye=jnp.float32(0.0), **ORDERED)
    assert float(state.eye) == pytest.approx(float(eye))
    assert not bool(low_stance(state))
    folded = state
    for i in range(20):
        folded = _step(folded, 1.0 + DT * i, False)
    assert float(folded.eye) == STAND_EYE_HEIGHT


def _by_lines(grid: Any, feet: Any) -> tuple[Any, Any]:
    """`bipod.deploy` of a bot that is not prone and looks along x, with a whole line of the field for each question."""

    def ahead(height: float) -> Any:
        gun = feet + jnp.array([0.0, 0.0, height])
        return line_clear(grid, gun, gun + jnp.array([2.0 * bipod.LENGTH, 0.0, 0.0]))

    def down(top: float, bottom: float) -> Any:
        return line_clear(grid, *(feet + jnp.array([bipod.LENGTH, 0.0, z]) for z in (top, bottom)))

    can, eye = jnp.bool_(False), jnp.float32(0.0)
    for gun in reversed(bipod._HEIGHTS):
        box = gun - bipod.BOX_HALF
        depths = [down(box, box - depth) for depth in range(1, 7)]
        rests = ahead(gun) & down(gun + bipod.BOX_HALF, box) & ~depths[-1]
        fell = jnp.argmin(jnp.stack(depths))
        can, eye = can | rests, jnp.where(rests, box - fell + bipod.EYE_ABOVE_LEDGE, eye)
    return can, eye


@pytest.mark.parametrize("top", [22.0, 37.0, 50.0])
def test_the_search_for_the_ledge_reads_few_points_and_finds_what_whole_lines_find(top: float) -> None:
    solid, origin = _ledge(top, side=300.0)
    rises = jnp.arange(-14.0, 14.0, 0.7)
    # In the middle, and across the rim of the field on both sides: outside it nothing is solid.
    ends = np.asarray(origin)[1] + np.array([0.0, solid.shape[1] - 1.0]) * CELL
    sides = np.array([0.0, *(end + off for end in ends for off in (-12.0, -3.0, 3.0, 12.0))])
    y, z = (jnp.asarray(leaf.ravel(), jnp.float32) for leaf in np.meshgrid(sides, np.asarray(rises)))
    feet = jnp.stack([jnp.zeros_like(y), y, z], axis=-1)
    can, eye = jax.vmap(lambda at: _by_lines((solid, origin), at))(feet)
    assert bool(can.any())
    assert not bool(can.all())
    inside = np.asarray((y >= ends[0] - CELL / 2) & (y <= ends[1] + CELL / 2))
    assert not np.asarray(can)[~inside].any()
    assert np.asarray(can)[inside & np.asarray(y != 0.0)].any()
    # The second form is the field of several maps with the map's index, as level 0 passes it.
    for grid in ((solid, origin), (jnp.stack([jnp.zeros_like(solid), solid]), jnp.stack([origin, origin]), 1)):
        found, height = jax.vmap(lambda at, grid=grid: bipod.deploy(grid, at, 0.0, False))(feet)
        np.testing.assert_array_equal(np.asarray(found), np.asarray(can))
        np.testing.assert_allclose(np.asarray(height)[np.asarray(can)], np.asarray(eye)[np.asarray(can)])
    assert bipod.READS < 200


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
        stance_from=jnp.int32(0),
        bipod_stance=jnp.int32(FOLDED),
        bipod_yaw=jnp.float32(0.0),
        bipod_eye=jnp.float32(STAND_EYE_HEIGHT),
    )


def _step(
    state: MotorState,
    now: float,
    surface: bool,
    *,
    seconds: Any = (0.0, 0.0),
    bipod_eye: Any = STAND_EYE_HEIGHT,
    **fields: Any,
) -> MotorState:
    intent = jax.tree.map(lambda a: a[0], idle_intents(1))._replace(**fields)
    nowhere = jnp.zeros((1, 3), jnp.float32)
    return motor_step(
        state, intent, jnp.float32(now), DT, nowhere, jnp.zeros(1, jnp.bool_), nowhere[0], jnp.bool_(False),
        jax.random.key(0), bipod_surface=jnp.bool_(surface), bipod_seconds=seconds, bipod_eye=bipod_eye,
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


@pytest.mark.parametrize(
    "primitive",
    [PEEK, STRAFE_SHOOT, PIE_CORNER],
)
def test_a_pinned_bot_does_not_move_on_a_primitive(primitive: int) -> None:
    prone = {**ORDERED, "prone": jnp.bool_(True)}
    state = _step(_motor(), 0.0, True, **prone)
    for i in range(30):
        state = _step(state, DT * (i + 1), True, **prone)
    act = {
        **prone,
        "primitive": jnp.int32(primitive),
        "primitive_side": jnp.int32(1),
        "primitive_point": jnp.asarray([200.0, 0.0, 0.0]),
        "speed": jnp.float32(200.0),
    }
    held = _step(state, 4.0, True, **act, fire=jnp.bool_(True))
    held = _step(held, 4.0 + DT, True, **act, fire=jnp.bool_(True))
    assert int(held.bipod_stance) == 2
    np.testing.assert_array_equal(np.asarray(held.position), np.asarray(state.position))
    # The same primitive moves the bot when it does not fire.
    free = _step(state, 4.0, True, **act)
    free = _step(free, 4.0 + DT, True, **act)
    assert float(jnp.linalg.norm((free.position - state.position)[:2])) > 0.0


def test_the_gun_fires_no_round_while_the_bipod_goes_down_or_comes_up() -> None:
    down, up = level0recoil.bipod_seconds("weapon_rpk")
    assert 0.0 < down < up
    free = motor_state([0.0, 0.0, 0.0], knobs=replace(DEFAULT_KNOBS, reaction_time=0.0, aim_spread=0.0))
    state = _motor()._replace(
        bipod_ready_at=jnp.float32(0.0), reaction_time=free.reaction_time, aim_spread=free.aim_spread
    )
    ahead = {"fire": jnp.bool_(True), "has_aim_point": jnp.bool_(True), "aim_point": jnp.asarray([1000.0, 0.0, 0.0])}
    fired = []
    for i in range(400):
        order = jnp.bool_(20 <= i < 200)
        state = _step(state, i * DT, True, seconds=(down, up), **ahead, bipod=order)
        fired.append(bool(state.fired))
    silent = [i for i, shot in enumerate(fired) if not shot]
    # The first round leaves in the step that the bipod's time ends in.
    first = [start + math.ceil(round(seconds / DT, 3)) - 1 for start, seconds in ((20, down), (200, up))]
    assert silent == [*range(20, first[0]), *range(200, first[1])]


@pytest.mark.parametrize("prone", [False, True])
def test_the_view_stops_at_the_limits_of_a_bipod_and_the_bipod_stays_down(prone: bool) -> None:
    order = {**ORDERED, "prone": jnp.bool_(prone)}

    def turned(change: tuple[float, float], start: float, **fields: Any) -> tuple[float, float, int]:
        state = _motor()._replace(yaw=jnp.float32(start), bipod_yaw=jnp.float32(0.0))
        state = _step(state, 0.0, True, **(order | fields))
        for i in range(60):
            view = jnp.asarray(change, jnp.float32)
            state = _step(state, DT * (i + 1), True, **(order | fields), view_change=view)
        return float(state.yaw), float(state.pitch), int(state.bipod_stance)

    # The theater's limits, from a deploy that looks along 170 degrees: the range passes the end of the circle.
    left, down, stance = turned((10.0, 5.0), 170.0)
    assert (left, down) == pytest.approx((-145.0, 35.0), abs=1e-3)
    right, up, _ = turned((-10.0, -5.0), 170.0)
    assert (right, up) == pytest.approx((125.0, -20.0), abs=1e-3)
    assert stance == (2 if prone else 0)
    # Folded, the same turns go on.
    _, down, stance = turned((10.0, 5.0), 170.0, bipod=jnp.bool_(False))
    assert (down, stance) == (89.0, FOLDED)


def test_a_bot_that_the_motor_aims_stops_at_the_limit_of_its_bipod_too() -> None:
    state = _step(_motor(), 0.0, True, **ORDERED)
    behind = {"has_aim_point": jnp.bool_(True), "aim_point": jnp.asarray([-1000.0, 1000.0, 0.0])}
    for i in range(60):
        state = _step(state, DT * (i + 1), True, **ORDERED, **behind)
    assert float(state.yaw) == pytest.approx(45.0, abs=1e-3)
    assert not bool(state.fired)


def test_a_move_point_straight_above_the_feet_is_no_move() -> None:
    above = {"has_move_point": jnp.bool_(True), "move_point": jnp.asarray([0.0, 0.0, 50.0])}
    assert int(_step(_motor(), 0.0, True, **ORDERED, **above).bipod_stance) == 0
    on = _step(_motor(), 0.0, True, **ORDERED)
    assert int(_step(on, DT, False, **ORDERED, **above).bipod_stance) == 0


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


@pytest.mark.parametrize(
    ("weapon", "upgrade", "seconds"),
    [
        ("weapon_m14", "underbarrel_bipod", (1.1718, 1.1718)),
        ("weapon_m1918bar", "underbarrel_bipodbar", (0.8437, 1.3125)),
    ],
)
def test_an_attached_bipod_works_as_a_built_in_one(weapon: str, upgrade: str, seconds: tuple[float, float]) -> None:
    bare, fitted = gun_recoils([DrawnGun(weapon), DrawnGun(weapon, (upgrade,))]).has_bipod
    assert not bool(bare)
    assert bool(fitted)
    table = gun_recoils([DrawnGun(weapon, (upgrade,))])
    assert float(table.bipod[0]) < 1.0
    np.testing.assert_allclose(np.asarray(table.bipod_seconds)[0], seconds, atol=1e-4)
    # An upgrade of another gun gives nothing.
    assert not level0recoil.has_bipod("weapon_m4a1", (upgrade,))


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
        now = with_order(state, order)
        turned = np.zeros(config.batch)
        deployed = np.zeros(config.batch, bool)
        for k in range(30):
            before = np.asarray(now.motors.pitch)[:, 0]
            now = step(now, idle._replace(fire=jnp.ones(config.batch, jnp.bool_))).state
            # The gun fires no round while its bipod goes down.
            if k >= 15:
                turned += np.abs(np.asarray(now.motors.pitch)[:, 0] - before)
            deployed |= np.asarray(now.motors.bipod_stance)[:, 0] >= 0
        return turned, deployed

    free, none_down = kicks(False)
    rested, down = kicks(True)
    assert not none_down.any()
    assert down.any()
    assert free[down].sum() > 0.0
    assert rested[down].sum() < 0.6 * free[down].sum()


def test_only_a_bot_that_draws_a_bipod_weapon_takes_the_bipod_order() -> None:
    config = Level0Config(
        batch=64,
        episode_seconds=3.0,
        guns="full",
        orders=True,
        order_stage="aim",
        episode_loadout=True,
        weapon_draw=True,
        target_health=True,
        crouch=True,
    )
    state, _ = reset(jax.random.key(0), config)
    has = np.asarray(state.drawn_recoil_table.has_bipod, bool)
    assert has.any()
    assert not has.all()
    yes, no = jnp.ones(config.batch, jnp.bool_), jnp.zeros(config.batch, jnp.bool_)
    lying = state.order._replace(bipod=yes, prone=yes, crouch=no, has_move_point=no, has_aim_point=no)
    now, down = with_order(state, lying), np.zeros(config.batch, bool)
    for _ in range(25):
        now = step(now, idle_intents(config.batch)).state
        down |= np.asarray(now.motors.bipod_stance)[:, 0] >= 0
    assert down[has].any()
    assert not down[~has].any()


def test_a_learner_without_a_bipod_weapon_has_no_bipod_state() -> None:
    config = Level0Config(batch=2, guns="aim", orders=True)
    state, _ = reset(jax.random.key(1), config)
    assert state.motors.bipod_stance is None
    on, _ = reset(jax.random.key(1), replace(config, weapon="weapon_m249"))
    assert on.motors.bipod_stance is not None


def test_a_bot_at_a_ledge_in_the_hook_takes_the_order_from_level_one() -> None:
    ledge = _field((16.0, -100.0, 0.0, 40.0, 100.0, 40.0))
    hook = Level0Hook(
        mock.Mock(spec=JaxPolicies),
        team=2,
        level0=mock.Mock(return_value=None),
        carry=None,
        latency=0,
        field=ledge,
        gun_catalogue=["weapon_m249", "weapon_m4a1"],
    )
    hook._learners = 2
    hook._players = jnp.arange(2)
    motors = jax.tree.map(lambda a: jnp.stack([a, a]), _motor())
    intents = idle_intents(2)._replace(bipod=jnp.ones(2, jnp.bool_))
    np.testing.assert_array_equal(np.asarray(hook._bipod_surface({}, motors, intents)[0]), [True, False])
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


def _level_one(
    monkeypatch: pytest.MonkeyPatch,
    *,
    ordered: bool,
    prone: bool,
    steps: bool = False,
    guns: tuple[str, ...] = ("weapon_m249",) * 2,
) -> Level1Env:
    """A level-1 world of one learner with the first of `guns` and one enemy it sees with the second. The learner's
    level 0 stays where it stands, holds the trigger and passes on a bipod order when `ordered`. With `steps` it steps
    aside at every tick, as a learned level 0 does."""
    monkeypatch.setattr("mapgen.sim.level1env.attacker_weapons", lambda count: list(guns)[:count])

    def hold(params: Any, carry: Any, own: Any, order: Any) -> tuple[Any, Any]:
        del params
        position = own.position
        intents = level0order.to_intents(order)._replace(
            fire=jnp.bool_(True),
            view_change=jnp.zeros(2, jnp.float32),
            move_to=jnp.int32(-1),
            has_move_point=jnp.bool_(steps),
            move_point=position + jnp.array([0.0, 5.0, 0.0]),
            bipod=jnp.bool_(ordered),
            prone=jnp.bool_(prone),
            crouch=jnp.bool_(False),
        )
        return intents, carry

    return parity_world.level1_env(parity_world.yard(sees=True), parity_world.FLOOR_START, hold, ahead=True)


def _ticks(env: Level1Env, ticks: int) -> None:
    stay = parity_world.move_to_area(
        env, parity_world.nearest_area(parity_world.yard(sees=True), parity_world.FLOOR_START)
    )
    for _ in range(ticks):
        # An enemy that cannot die keeps the trigger held.
        health = np.asarray(env.batch.state["health"]).copy()
        health[:, 1] = 1e6
        env.batch.state["health"] = health
        env.step(stay)


def _down(env: Level1Env) -> bool:
    hook = env._level0_hook
    assert hook is not None
    state = env.batch.hook_state[env.batch.hooks.index(hook)]
    mine = jax.tree_util.tree_unflatten(hook._tree, [state[n] for n in hook._names])
    stance = mine["motor"].bipod_stance
    return stance is not None and bool(np.asarray(stance)[0, 0] >= 0)


@pytest.mark.parametrize(("top", "deploys"), [(40.0, True), (20.0, False)])
def test_a_standing_learner_in_level_one_deploys_on_the_ledge_ahead_of_it(
    monkeypatch: pytest.MonkeyPatch, top: float, deploys: bool
) -> None:
    env = _level_one(monkeypatch, ordered=True, prone=False)
    hook = env._level0_hook
    assert hook is not None
    x = parity_world.FLOOR_START[0]
    mesh = _boxes((-200.0, -200.0, -20.0, 600.0, 600.0, 0.0), (x + 16.0, -100.0, 0.0, x + 40.0, 100.0, top))
    hook.field = build_field(mesh, np.asarray([0.0, -200.0, 400.0, 200.0]), (-100.0, 300.0))
    _ticks(env, 2)
    assert _down(env) is deploys


def _at_a_ledge(env: Level1Env) -> Level1Env:
    """`env` with a ledge of the right height ahead of the learner's start."""
    hook = env._level0_hook
    assert hook is not None
    x = parity_world.FLOOR_START[0]
    mesh = _boxes((-200.0, -200.0, -20.0, 600.0, 600.0, 0.0), (x + 16.0, -100.0, 0.0, x + 40.0, 100.0, 40.0))
    hook.field = build_field(mesh, np.asarray([0.0, -200.0, 400.0, 200.0]), (-100.0, 300.0))
    return env


@pytest.mark.parametrize("ordered", [True, False])
def test_a_bipod_order_holds_a_bot_whose_level_0_steps_at_every_tick(
    monkeypatch: pytest.MonkeyPatch, ordered: bool
) -> None:
    env = _at_a_ledge(_level_one(monkeypatch, ordered=ordered, prone=False, steps=True))
    start = np.asarray(env.batch.positions)[0, 0].copy()
    _ticks(env, 3)
    walked = float(np.linalg.norm(np.asarray(env.batch.positions)[0, 0, :2] - start[:2]))
    assert _down(env) is ordered
    assert (walked < 1e-3) is ordered
    choices = env.gun_choices()
    assert np.asarray(choices["has_bipod"]).all()
    assert bool(np.asarray(choices["own_bipod_down"])[0, 0]) is ordered


def test_a_deployed_bipod_in_level_one_takes_the_kick_down(monkeypatch: pytest.MonkeyPatch) -> None:
    def climbed(ordered: bool) -> float:
        env = _level_one(monkeypatch, ordered=ordered, prone=True)
        _ticks(env, 20)
        assert _down(env) is ordered
        start, fired = float(np.asarray(env.batch.state["view"])[0, 0, 1]), 0
        for _ in range(12):
            _ticks(env, 1)
            fired += int(np.asarray(env.batch.state["shots_fired"])[0, 0])
        assert fired > 0
        return (float(np.asarray(env.batch.state["view"])[0, 0, 1]) - start) / fired

    free = climbed(False)
    assert free > 0.0
    assert climbed(True) < 0.5 * free


def test_a_learner_in_level_one_holds_its_fire_while_the_bipod_goes_down(monkeypatch: pytest.MonkeyPatch) -> None:
    def held(ordered: bool) -> list[bool]:
        env = _level_one(monkeypatch, ordered=ordered, prone=True)
        out = []
        for _ in range(25):
            _ticks(env, 1)
            out.append(bool(np.asarray(env.batch.state["fire_hold"])[0, 0]))
        return out

    free, down = held(False), held(True)
    longer = [i for i in range(25) if down[i] and not free[i]]
    seconds = level0recoil.bipod_seconds("weapon_m249")[0]
    assert len(longer) == pytest.approx(seconds / 0.1, abs=1)
    assert not down[-1]


def _hold(env: Level1Env, row: int) -> None:
    """The learner has the gun of catalogue row `row` in its hand, as after a switch or a pickup, ready to fire."""
    state = env.batch.hook_state[env.batch.hooks.index(env._engagement)]
    held = np.array(state["gun_kit"])
    held[:, 0] = row
    state["gun_kit"] = held
    for name, value in (("gun_racked", True), ("gun_wait", 0.0)):
        ready = np.array(state[name])
        ready[:, 0] = value
        state[name] = ready
    env.batch.state["gun_row"] = held.copy()


def test_the_view_climbs_by_the_recoil_of_the_gun_in_hand(monkeypatch: pytest.MonkeyPatch) -> None:
    def climbed(guns: tuple[str, str], row: int) -> float:
        env = _level_one(monkeypatch, ordered=False, prone=False, guns=guns)
        _hold(env, row)
        # The view has no value before the first tick, and no round leaves in it.
        _ticks(env, 1)
        start = float(np.asarray(env.batch.state["view"])[0, 0, 1])
        _ticks(env, 4)
        return float(np.asarray(env.batch.state["view"])[0, 0, 1]) - start

    rifle, machine_gun = "weapon_m4a1", "weapon_m249"
    taken = climbed((machine_gun, rifle), 1)
    assert taken == climbed((rifle, machine_gun), 0)
    assert taken != climbed((machine_gun, rifle), 0)


def test_a_learner_that_takes_a_gun_without_a_bipod_folds_the_bipod(monkeypatch: pytest.MonkeyPatch) -> None:
    env = _level_one(monkeypatch, ordered=True, prone=True, guns=("weapon_m249", "weapon_m4a1"))
    _ticks(env, 20)
    assert _down(env)
    assert np.asarray(env.gun_choices()["has_bipod"]).all()
    _hold(env, 1)
    assert not np.asarray(env.gun_choices()["has_bipod"]).any()
    _ticks(env, 2)
    assert not _down(env)


def test_a_learner_whose_weapon_has_no_bipod_cannot_deploy_beside_one_that_can(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = _level_one(monkeypatch, ordered=True, prone=True)
    hook = env._level0_hook
    assert hook is not None
    assert hook.recoil_tables is not None
    # The bipod state is there for a squad with a bipod weapon; this learner's own gun is another one.
    hook.recoil_tables = hook.recoil_tables._replace(has_bipod=jnp.zeros_like(hook.recoil_tables.has_bipod))
    _ticks(env, 20)
    assert not _down(env)


def test_a_drawn_weapon_with_no_bipod_in_level_zero_does_not_deploy_when_it_goes_prone() -> None:
    config = Level0Config(batch=2, guns="aim", orders=True, weapon="weapon_m249", crouch=True)
    state, _ = reset(jax.random.key(1), config)
    idle = idle_intents(config.batch)
    assert state.order is not None
    order = state.order._replace(
        bipod=jnp.ones(config.batch, jnp.bool_),
        prone=jnp.ones(config.batch, jnp.bool_),
        crouch=jnp.zeros(config.batch, jnp.bool_),
        move_to=jnp.full(config.batch, -1, jnp.int32),
        has_move_point=jnp.zeros(config.batch, jnp.bool_),
    )
    assert state.recoil_table is not None

    def deploys(has: bool) -> bool:
        table = state.recoil_table._replace(has_bipod=jnp.full_like(state.recoil_table.has_bipod, has))
        now = with_order(state, order)._replace(recoil_table=table)
        now = step(now, idle).state
        return bool(np.any(np.asarray(now.motors.bipod_stance)[:, 0] >= 0))

    assert deploys(True)
    assert not deploys(False)
