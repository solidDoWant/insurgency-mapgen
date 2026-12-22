"""The level-0 order and its conflict rows, each on one bot's order built in code."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import level0order as lo
from mapgen.sim.jaxmotor import NO_PRIMITIVE, PEEK, PIE_CORNER, idle_intents
from mapgen.sim.movement import SPRINT_SPEED

ITEM = (40.0, 0.0, 0.0)
FAR_ITEM = (400.0, 0.0, 0.0)
CROUCH_WALK, CROUCH_RUN, WALK, RUN = 46.0, 108.0, 80.0, 170.0
SPRINT = SPRINT_SPEED
THROW_POINT = (300.0, 50.0, 0.0)


def _order(**fields: Any) -> lo.Order:
    one = idle_intents(1)
    intents = one._replace(**{name: getattr(one, name)[0] for name in one._fields if getattr(one, name) is not None})
    base = lo.order_from_intents(
        intents,
        primitive_hold=jnp.float32(1.0),
        has_pickup=jnp.bool_(False),
        pickup_point=jnp.zeros(3, jnp.float32),
        pickup_status=jnp.int32(lo.PICKUP_NONE),
    )
    values = {k: (jnp.asarray(v, jnp.float32) if isinstance(v, tuple) else jnp.asarray(v)) for k, v in fields.items()}
    return base._replace(**values)


def _ctx(**fields: Any) -> lo.OrderContext:
    base = lo.OrderContext(
        now=jnp.float32(10.0),
        position=jnp.zeros(3, jnp.float32),
        round_by_round=jnp.bool_(False),
        weapon_lowered=jnp.bool_(False),
        draw_ready_at=jnp.float32(-1e9),
        throw_point=jnp.asarray(THROW_POINT, jnp.float32),
        sprint_time=jnp.float32(0.0),
        throwing=jnp.bool_(False),
        throw_kind=jnp.int32(-1),
        throw_area=jnp.int32(-1),
        reloading=jnp.bool_(False),
        allow_reload_sprint=jnp.bool_(False),
        sprint_released=jnp.bool_(False),
    )
    return base._replace(**{k: jnp.asarray(v) for k, v in fields.items()})


def _equal(x: Any, y: Any) -> bool:
    a, b = np.asarray(x), np.asarray(y)
    return a.dtype == b.dtype and np.array_equal(a, b, equal_nan=a.dtype.kind == "f")


def _same(a: lo.Order, b: lo.Order) -> bool:
    return all(
        (x is None and y is None) or (x is not None and y is not None and _equal(x, y))
        for x, y in zip(a, b, strict=True)
    )


def _run(row: int, order: lo.Order, ctx: lo.OrderContext | None = None) -> tuple[lo.Order, int]:
    out, flag = lo.ROW_RULES[row - 1](order, _ctx() if ctx is None else ctx)
    return out, int(flag)


# Rows whose table flag is "-": the order goes on as given whatever pair it holds.
NO_CONFLICT_ROWS = [
    (1, {"fire": True, "speed": RUN}),
    (7, {"primitive": PEEK, "speed": WALK}),
    (8, {"primitive": PEEK, "crouch": True}),
    (9, {"primitive": PEEK, "fire": False}),
    (10, {"primitive": PEEK, "reload": True}),
    (12, {"aim_at": 2, "has_move_point": True, "move_point": (0.0, 500.0, 0.0)}),
    (13, {"fire": True}),
    (14, {"throw_kind": 0, "throw_area": 3, "has_move_point": True, "move_point": (100.0, 0.0, 0.0), "speed": RUN}),
    (27, {"has_pickup": True, "pickup_point": FAR_ITEM, "crouch": True, "speed": WALK}),
    *[(held, {"fire": True}) for held in range(31, 36)],
]


@pytest.mark.parametrize(("row", "fields"), NO_CONFLICT_ROWS)
def test_rows_without_conflict_leave_the_order_and_set_no_flag(row: int, fields: dict[str, Any]) -> None:
    order = _order(**fields)
    out, flag = _run(row, order)
    assert flag == lo.KEPT
    assert _same(out, order)


@pytest.mark.parametrize(("speed", "expected"), [(WALK, CROUCH_WALK), (RUN, CROUCH_RUN)])
def test_a_crouched_walk_or_run_goes_at_the_crouch_gait(speed: float, expected: float) -> None:
    out, flag = _run(2, _order(crouch=True, speed=speed))
    assert float(out.speed) == expected
    assert flag == lo.KEPT
    standing, _ = _run(2, _order(crouch=False, speed=speed))
    assert float(standing.speed) == speed


def test_a_magazine_reload_wins_over_fire_and_fire_interrupts_a_round_by_round_reload() -> None:
    order = _order(fire=True, reload=True)
    mag, flag = _run(3, order, _ctx(round_by_round=False))
    assert (bool(mag.fire), bool(mag.reload), flag) == (False, True, lo.CHANGED)
    shells, flag = _run(3, order, _ctx(round_by_round=True))
    assert (bool(shells.fire), bool(shells.reload), flag) == (True, False, lo.CHANGED)


def test_a_throw_wins_over_fire_until_the_gun_is_drawn() -> None:
    out, flag = _run(4, _order(fire=True, throw_kind=0, throw_area=3))
    assert (bool(out.fire), flag) == (False, lo.CHANGED)
    drawing, flag = _run(4, _order(fire=True), _ctx(now=10.0, draw_ready_at=10.0 + lo.DRAW_SECONDS))
    assert (bool(drawing.fire), flag) == (False, lo.CHANGED)
    drawn, flag = _run(4, _order(fire=True), _ctx(now=10.0, draw_ready_at=10.0))
    assert (bool(drawn.fire), flag) == (True, lo.KEPT)


def test_a_throw_cancels_the_reload_whatever_point_it_has_reached() -> None:
    out, flag = _run(5, _order(reload=True, throw_kind=0, throw_area=3))
    assert (int(out.throw_kind), int(out.throw_area), bool(out.reload), flag) == (0, 3, False, lo.CHANGED)
    under_way, flag = _run(5, _order(throw_kind=0, throw_area=3), _ctx(reloading=True))
    assert (int(under_way.throw_kind), bool(under_way.reload), flag) == (0, False, lo.CHANGED)
    no_reload, flag = _run(5, _order(throw_kind=0, throw_area=3))
    assert (int(no_reload.throw_kind), flag) == (0, lo.KEPT)


def test_a_reload_under_way_goes_on_unless_the_order_throws() -> None:
    goes_on, _, rows = lo.resolve(_order(), _ctx(reloading=True))
    assert (bool(goes_on.reload), bool(rows[29])) == (True, True)
    throws, _, rows = lo.resolve(_order(throw_kind=0, throw_area=3), _ctx(reloading=True))
    assert (bool(throws.reload), int(throws.throw_kind), bool(rows[29]), bool(rows[5])) == (False, 0, False, True)


def test_a_reload_does_not_put_off_a_throw_already_pressed() -> None:
    order = _order(reload=True, throw_kind=0, throw_area=3)
    ctx = _ctx(throwing=True, throw_kind=0, throw_area=3)
    out, _, _ = lo.resolve(order, ctx)
    assert (int(out.throw_kind), int(out.throw_area), bool(out.reload)) == (0, 3, False)


def test_a_primitive_replaces_the_move() -> None:
    out, flag = _run(6, _order(primitive=PEEK, has_move_point=True, move_point=(100.0, 0.0, 0.0), move_to=4))
    assert (bool(out.has_move_point), int(out.move_to), int(out.primitive), flag) == (False, -1, PEEK, lo.CHANGED)
    # A pie corner goes round its move point, so it keeps it.
    corner = _order(primitive=PIE_CORNER, has_move_point=True, move_point=(100.0, 0.0, 0.0), move_to=4)
    out, flag = _run(6, corner)
    assert _same(out, corner)
    assert flag == lo.KEPT
    out, flag = _run(6, _order(primitive=PIE_CORNER, move_to=4))
    assert (bool(out.has_move_point), int(out.move_to), flag) == (False, -1, lo.CHANGED)
    walk, flag = _run(6, _order(has_move_point=True, move_point=(100.0, 0.0, 0.0), move_to=4))
    assert (bool(walk.has_move_point), int(walk.move_to), flag) == (True, 4, lo.KEPT)


def test_a_throw_takes_the_view_and_trigger_from_a_primitive_that_goes_on() -> None:
    out, flag = _run(11, _order(primitive=PEEK, throw_kind=0, throw_area=3, fire=True, aim_at=2))
    assert (bool(out.fire), int(out.aim_at), int(out.primitive), int(out.throw_kind)) == (False, -1, PEEK, 0)
    assert (bool(out.has_aim_point), flag) == (True, lo.CHANGED)
    np.testing.assert_array_equal(np.asarray(out.aim_point), np.asarray(THROW_POINT, np.float32))


def test_a_lowered_weapon_fires_no_round() -> None:
    out, flag = _run(15, _order(fire=True), _ctx(weapon_lowered=True))
    assert (bool(out.fire), flag) == (False, lo.CHANGED)
    raised, flag = _run(15, _order(fire=True), _ctx(weapon_lowered=False))
    assert (bool(raised.fire), flag) == (True, lo.KEPT)


def test_fire_ends_a_sprint_and_changes_nothing_at_a_run() -> None:
    out, flag = _run(16, _order(fire=True, speed=SPRINT))
    assert (bool(out.fire), float(out.speed), flag) == (True, RUN, lo.CHANGED)
    run, flag = _run(16, _order(fire=True, speed=RUN))
    assert (bool(run.fire), float(run.speed), flag) == (True, RUN, lo.KEPT)


def test_a_sprint_drops_to_a_run_for_a_primitive() -> None:
    out, flag = _run(19, _order(speed=SPRINT, primitive=PEEK))
    assert (float(out.speed), flag) == (RUN, lo.CHANGED)
    walking, flag = _run(19, _order(speed=WALK, primitive=PEEK))
    assert (float(walking.speed), flag) == (WALK, lo.KEPT)


def test_a_throw_in_a_sprint_is_refused_and_the_sprint_goes_on() -> None:
    out, flag = _run(20, _order(speed=SPRINT, throw_kind=0, throw_area=3))
    assert (int(out.throw_kind), int(out.throw_area), float(out.speed), flag) == (-1, -1, SPRINT, lo.DROPPED)
    run, flag = _run(20, _order(speed=RUN, throw_kind=0, throw_area=3))
    assert (int(run.throw_kind), flag) == (0, lo.KEPT)
    pressed, flag = _run(20, _order(speed=SPRINT, throw_kind=0, throw_area=3), _ctx(throwing=True))
    assert (int(pressed.throw_kind), flag) == (0, lo.KEPT)


def test_a_refused_throw_leaves_the_reload_under_way_and_the_pickup_alone() -> None:
    order = _order(speed=SPRINT, throw_kind=0, throw_area=3, has_pickup=True, pickup_point=(5000.0, 0.0, 0.0))
    out, _, rows = lo.resolve(order, _ctx(reloading=True))
    assert (int(out.throw_kind), bool(out.reload), bool(out.has_pickup)) == (-1, True, True)
    assert (bool(rows[20]), bool(rows[5]), bool(rows[25])) == (True, False, False)


def test_a_reload_in_a_stock_sprint_is_dropped_and_the_sprint_goes_on() -> None:
    out, flag = _run(17, _order(speed=SPRINT, reload=True))
    assert (bool(out.reload), float(out.speed), flag) == (False, SPRINT, lo.DROPPED)
    run, flag = _run(17, _order(speed=RUN, reload=True))
    assert (bool(run.reload), flag) == (True, lo.KEPT)
    under_way, flag = _run(17, _order(speed=SPRINT, reload=True), _ctx(reloading=True))
    assert (bool(under_way.reload), flag) == (True, lo.KEPT)


def test_a_reload_in_a_sprint_where_the_theater_allows_it_runs_at_the_capped_speed() -> None:
    allowed = _ctx(allow_reload_sprint=True)
    out, flag = _run(17, _order(speed=SPRINT, reload=True), allowed)
    assert (bool(out.reload), float(out.speed), flag) == (True, lo.RELOAD_SPRINT_SPEED, lo.CHANGED)
    assert lo.RELOAD_SPRINT_SPEED == 216.0
    held, flag = _run(17, _order(speed=SPRINT), _ctx(allow_reload_sprint=True, reloading=True))
    assert (float(held.speed), flag) == (216.0, lo.CHANGED)
    slow, flag = _run(17, _order(speed=200.0, reload=True), allowed)
    assert (float(slow.speed), flag) == (200.0, lo.KEPT)
    none, flag = _run(17, _order(speed=SPRINT), allowed)
    assert (float(none.speed), flag) == (SPRINT, lo.KEPT)


def test_a_crouch_from_a_long_sprint_slides_and_from_a_short_one_crouch_runs() -> None:
    order = _order(speed=SPRINT, crouch=True)
    long_sprint, flag = _run(18, order, _ctx(sprint_time=1.5))
    assert (bool(long_sprint.slide), float(long_sprint.speed), flag) == (True, SPRINT, lo.CHANGED)
    short, flag = _run(18, order, _ctx(sprint_time=1.4))
    assert (bool(short.slide), float(short.speed), flag) == (False, CROUCH_RUN, lo.CHANGED)


def test_a_pickup_in_reach_stops_fire() -> None:
    out, flag = _run(21, _order(fire=True, has_pickup=True, pickup_point=ITEM))
    assert (bool(out.fire), flag) == (False, lo.CHANGED)
    far, flag = _run(21, _order(fire=True, has_pickup=True, pickup_point=FAR_ITEM))
    assert (bool(far.fire), flag) == (True, lo.KEPT)


def test_a_pickup_in_reach_stops_the_reload() -> None:
    out, flag = _run(22, _order(reload=True, has_pickup=True, pickup_point=ITEM))
    assert (bool(out.reload), flag) == (False, lo.CHANGED)
    far, flag = _run(22, _order(reload=True, has_pickup=True, pickup_point=FAR_ITEM))
    assert (bool(far.reload), flag) == (True, lo.KEPT)


def test_a_primitive_puts_the_pickup_off() -> None:
    out, flag = _run(23, _order(primitive=PEEK, has_pickup=True, pickup_point=ITEM))
    assert (bool(out.has_pickup), int(out.primitive), flag) == (False, PEEK, lo.CHANGED)
    plain, flag = _run(23, _order(has_pickup=True, pickup_point=ITEM))
    assert (bool(plain.has_pickup), flag) == (True, lo.KEPT)


def test_a_pickup_in_reach_turns_the_aim_to_the_item() -> None:
    out, flag = _run(24, _order(aim_at=2, has_pickup=True, pickup_point=ITEM))
    assert (int(out.aim_at), bool(out.has_aim_point), flag) == (-1, True, lo.CHANGED)
    np.testing.assert_array_equal(np.asarray(out.aim_point), np.asarray(lo.item_aim_point(ITEM)))
    far, flag = _run(24, _order(aim_at=2, has_pickup=True, pickup_point=FAR_ITEM))
    assert (int(far.aim_at), flag) == (2, lo.KEPT)
    unaimed, flag = _run(24, _order(has_pickup=True, pickup_point=ITEM))
    assert (bool(unaimed.has_aim_point), flag) == (True, lo.KEPT)
    np.testing.assert_array_equal(np.asarray(unaimed.aim_point), np.asarray(lo.item_aim_point(ITEM)))


def test_a_throw_puts_the_pickup_off() -> None:
    out, flag = _run(25, _order(throw_kind=0, throw_area=3, has_pickup=True, pickup_point=ITEM))
    assert (bool(out.has_pickup), int(out.throw_kind), flag) == (False, 0, lo.CHANGED)
    plain, flag = _run(25, _order(has_pickup=True, pickup_point=ITEM))
    assert (bool(plain.has_pickup), flag) == (True, lo.KEPT)


def test_a_pickup_replaces_the_move_point() -> None:
    out, flag = _run(26, _order(has_move_point=True, move_point=(0.0, 900.0, 0.0), has_pickup=True, pickup_point=ITEM))
    assert (bool(out.has_move_point), flag) == (True, lo.CHANGED)
    np.testing.assert_array_equal(np.asarray(out.move_point), np.asarray(ITEM, np.float32))
    unmoved, flag = _run(26, _order(has_pickup=True, pickup_point=ITEM))
    assert (bool(unmoved.has_move_point), flag) == (True, lo.KEPT)
    np.testing.assert_array_equal(np.asarray(unmoved.move_point), np.asarray(ITEM, np.float32))


def test_a_pressed_throw_is_kept_and_a_new_throw_is_dropped() -> None:
    ctx = _ctx(throwing=True, throw_kind=1, throw_area=5)
    none, flag = _run(28, _order(), ctx)
    assert (int(none.throw_kind), int(none.throw_area), flag) == (1, 5, lo.CHANGED)
    other, flag = _run(28, _order(throw_kind=0, throw_area=3), ctx)
    assert (int(other.throw_kind), int(other.throw_area), flag) == (1, 5, lo.DROPPED)
    released, flag = _run(28, _order(), _ctx(throwing=False, throw_kind=1, throw_area=5))
    assert (int(released.throw_kind), flag) == (-1, lo.KEPT)


def test_a_reload_under_way_goes_on_unless_fire_interrupts_a_round_by_round_reload() -> None:
    out, flag = _run(29, _order(), _ctx(reloading=True))
    assert (bool(out.reload), flag) == (True, lo.CHANGED)
    shells, flag = _run(29, _order(fire=True), _ctx(reloading=True, round_by_round=True))
    assert (bool(shells.reload), flag) == (False, lo.KEPT)
    asked, flag = _run(29, _order(reload=True), _ctx(reloading=True))
    assert (bool(asked.reload), flag) == (True, lo.KEPT)


def test_a_bot_stands_and_runs_to_a_link_that_only_a_jump_passes() -> None:
    crouched, lying, walks = _order(crouch=True), _order(prone=True), _order(speed=lo.WALK_SPEED)
    for order in (crouched, lying, walks):
        out, flag = _run(36, order, _ctx(jump_ahead=True))
        assert not bool(out.crouch)
        assert out.prone is None or not bool(out.prone)
        assert not float(out.speed) < RUN
        assert int(flag) == lo.CHANGED
        _, flag = _run(36, order, _ctx(jump_ahead=False))
        assert int(flag) == lo.KEPT
    # A run and a sprint are fast enough as they are.
    for speed in (RUN, 1.5 * RUN):
        _, flag = _run(36, _order(speed=speed), _ctx(jump_ahead=True))
        assert int(flag) == lo.KEPT


def test_a_crouch_with_a_ladder_ahead_stands_the_bot_up() -> None:
    crouched = _order(crouch=True, speed=RUN)
    out, flag = _run(36, crouched, _ctx(ladder_ahead=True))
    assert (bool(out.crouch), flag) == (False, lo.CHANGED)
    lying = _order(prone=jnp.bool_(True), speed=RUN)
    out, flag = _run(36, lying, _ctx(ladder_ahead=True))
    assert (bool(out.prone), flag) == (False, lo.CHANGED)
    for order, ladder in ((crouched, False), (lying, False), (_order(speed=RUN), True)):
        same, flag = _run(36, order, _ctx(ladder_ahead=ladder))
        assert (_same(same, order), flag) == (True, lo.KEPT)
    # The crouch gait row reads the stance this row leaves: the bot runs to the ladder.
    out, _, _ = lo.resolve(crouched, _ctx(ladder_ahead=True))
    assert float(out.speed) == RUN


def test_same_primitive_includes_the_hold() -> None:
    last = _order(primitive=PEEK, primitive_point=ITEM, primitive_hold=1.0)
    assert bool(lo.same_primitive(_order(primitive=PEEK, primitive_point=ITEM, primitive_hold=1.0), last))
    assert not bool(lo.same_primitive(_order(primitive=PEEK, primitive_point=ITEM, primitive_hold=2.0), last))
    assert not bool(lo.same_primitive(_order(primitive=PEEK, primitive_point=FAR_ITEM, primitive_hold=1.0), last))
    idle = _order(primitive=NO_PRIMITIVE, primitive_hold=4.0)
    assert bool(lo.same_primitive(idle, _order(primitive=NO_PRIMITIVE, primitive_hold=0.4)))


def test_the_row_vector_is_sized_for_the_final_table_with_none_first() -> None:
    assert lo.ROW_WIDTH == 37
    _, flag, rows = lo.resolve(_order(), _ctx())
    assert int(flag) == lo.KEPT
    np.testing.assert_array_equal(np.asarray(rows), np.asarray(lo.row_one_hot(0)))
    _, flag, rows = lo.resolve(_order(fire=True, speed=SPRINT), _ctx())
    assert int(flag) == lo.CHANGED
    np.testing.assert_array_equal(np.asarray(rows), np.asarray(lo.row_one_hot(16)))
    assert rows.shape == (37,)


def test_resolve_applies_every_row_that_can_change_an_order() -> None:
    unchanged = {row for row, _ in NO_CONFLICT_ROWS}
    assert len(lo.ROW_RULES) == lo.ROWS == 36
    assert sorted(set(lo.APPLY_ORDER) | unchanged) == list(range(1, 37))
    assert not set(lo.APPLY_ORDER) & unchanged


def test_an_order_round_trips_through_the_motor_intents() -> None:
    order = _order(primitive=PEEK, speed=WALK, fire=True, has_pickup=True, pickup_point=ITEM)
    back = lo.order_from_intents(
        lo.to_intents(order),
        primitive_hold=order.primitive_hold,
        has_pickup=order.has_pickup,
        pickup_point=order.pickup_point,
        pickup_status=order.pickup_status,
    )
    assert _same(back, order)


def test_fire_during_a_pressed_throw_fires_no_round() -> None:
    out, flag, rows = lo.resolve(_order(fire=True), _ctx(throwing=True, throw_kind=1, throw_area=5))
    assert (bool(out.fire), int(out.throw_kind), int(flag)) == (False, 1, lo.CHANGED)
    assert (bool(rows[28]), bool(rows[4])) == (True, True)


def test_fire_during_a_magazine_reload_under_way_fires_no_round() -> None:
    out, _, rows = lo.resolve(_order(fire=True), _ctx(reloading=True, round_by_round=False))
    assert (bool(out.fire), bool(out.reload)) == (False, True)
    assert (bool(rows[29]), bool(rows[3])) == (True, True)


def test_a_crouch_from_a_long_sprint_slides_through_resolve() -> None:
    out, _, rows = lo.resolve(_order(speed=SPRINT, crouch=True), _ctx(sprint_time=2.0))
    assert bool(out.slide)
    assert bool(rows[18])


def _stack(items: list[Any]) -> Any:
    return jax.tree.map(lambda *leaves: jnp.stack(leaves), *items)


def test_resolve_under_jit_and_vmap_matches_each_bot() -> None:
    orders = [
        _order(fire=True, speed=SPRINT),
        _order(fire=True, reload=True),
        _order(primitive=PEEK, throw_kind=0, throw_area=3, has_pickup=True, pickup_point=ITEM),
    ]
    ctxs = [_ctx(), _ctx(round_by_round=True), _ctx(position=(10.0, 0.0, 0.0), reloading=True)]
    batched = jax.jit(jax.vmap(lo.resolve))(_stack(orders), _stack(ctxs))
    for bot, (order, ctx) in enumerate(zip(orders, ctxs, strict=True)):
        one = lo.resolve(order, ctx)
        for got, want in zip(jax.tree.leaves(batched), jax.tree.leaves(one), strict=True):
            assert _equal(np.asarray(got)[bot], want), bot


def test_an_order_carries_no_urgency() -> None:
    assert "urgency" not in lo.Order._fields
