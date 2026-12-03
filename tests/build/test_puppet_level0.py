"""The puppets' per-tick level 0: aim between the brain's 10 Hz intents follows the aim model."""

import math
from itertools import pairwise

import pytest
from hypothesis import given
from hypothesis import strategies as st

from mapgen.build.puppet_level0 import (
    RECOVER_SECONDS,
    STUCK_SECONDS,
    STUCK_SPEED,
    AimErrors,
    StuckGuard,
    TickAim,
    aim_key,
    recovery_direction,
    stuck_from_input,
    view_frame_move,
    wrap,
)
from mapgen.sim.intent import PEEK, Intent, Primitive
from mapgen.sim.kinematics import look_at
from mapgen.sim.limits import MIN_REACTION, TURN_RATE

TICK = 1.0 / 64.0
DECISION = 0.1


def _run(intents: list[Intent], positions: dict[int, tuple[float, float, float]], seconds: float) -> list[float]:
    """Tick through 10 Hz intents at 64 Hz from the origin; the yaw after each tick."""
    errors = AimErrors(5)
    aim = TickAim()
    yaws = []
    for n in range(round(seconds / TICK)):
        now = n * TICK
        intent = intents[min(int(now / DECISION + 1e-9), len(intents) - 1)]
        target = positions.get(intent.aim_at) if intent.aim_at is not None else intent.aim_point
        wanted = None if target is None else look_at((0.0, 0.0, 0.0), target)
        yaw, _ = aim.tick(aim_key(intent), wanted, errors.error(1, intent), now, TICK)
        yaws.append(yaw)
    return yaws


def test_per_tick_aim_between_two_intents_turns_no_faster_than_the_turn_rate() -> None:
    # The target flips from east to west every half second, so each tick after the reaction wants a half turn.
    east, west = Intent(aim_point=(1000.0, 0.0, 0.0)), Intent(aim_point=(-1000.0, 10.0, 0.0))
    intents = [east if (i // 5) % 2 else west for i in range(40)]
    yaws = _run(intents, {}, 4.0)
    steps = [abs(wrap(b - a)) for a, b in pairwise(yaws)]

    assert TURN_RATE * TICK * 0.99 < max(steps) <= TURN_RATE * TICK + 1e-9


def test_a_held_target_is_reached_without_a_snap_after_the_reaction_time() -> None:
    intents = [Intent(aim_at=4)] * 30
    yaws = _run(intents, {4: (0.0, 1000.0, 0.0)}, 3.0)
    react = math.ceil(MIN_REACTION / TICK - 1e-9)

    assert all(y == 0.0 for y in yaws[:react])
    assert 0.0 < abs(yaws[react]) <= TURN_RATE * TICK + 1e-9
    assert abs(wrap(yaws[-1] - 90.0)) < 10.0


def test_a_new_aim_target_waits_the_reaction_time_before_the_view_turns() -> None:
    first = [Intent(aim_point=(1000.0, 0.0, 0.0))] * 10
    second = [Intent(aim_point=(0.0, -1000.0, 0.0))] * 20
    yaws = _run(first + second, {}, 3.0)
    switch = round(1.0 / TICK)
    react = math.ceil(MIN_REACTION / TICK - 1e-9)

    held = yaws[switch - 1]
    assert all(y == held for y in yaws[switch : switch + react])
    assert yaws[switch + react] != held


@given(
    st.lists(st.tuples(st.floats(-2000, 2000), st.floats(-2000, 2000), st.floats(-500, 500)), min_size=2, max_size=12)
)
def test_any_intent_stream_turns_at_most_the_turn_rate_per_tick(points: list[tuple[float, float, float]]) -> None:
    # Each target is held for half a second, longer than the reaction time, so the view does turn.
    intents = [Intent(aim_point=p) if p[:2] != (0.0, 0.0) else Intent() for p in points for _ in range(5)]
    yaws = _run(intents, {}, DECISION * len(intents))
    steps = [abs(wrap(b - a)) for a, b in pairwise(yaws)]

    assert max(steps, default=0.0) <= TURN_RATE * TICK + 1e-9


def test_the_brain_draws_one_aim_error_per_new_target() -> None:
    errors = AimErrors(3)
    peek = Intent(primitive=Primitive(PEEK, (5.0, 5.0, 0.0)))

    first = errors.error(1, Intent(aim_at=4))
    assert errors.error(1, Intent(aim_at=4, fire=True)) == first
    assert errors.error(1, peek) != first
    assert errors.error(1, Intent()) == (0.0, 0.0)
    assert AimErrors(3).error(1, Intent(aim_at=4)) == first


@pytest.mark.parametrize(
    ("yaw", "move", "expected"),
    [
        (0.0, (1.0, 0.0), (1.0, 0.0)),  # facing east, walking east: straight ahead
        (90.0, (1.0, 0.0), (0.0, 1.0)),  # facing north, walking east: to the right
        (90.0, (-1.0, 0.0), (0.0, -1.0)),  # facing north, walking west: to the left
        (90.0, (0.0, -1.0), (-1.0, 0.0)),  # facing north, walking south: backward
        (180.0, (0.0, 1.0), (0.0, 1.0)),  # facing west, walking north: to the right
        (45.0, (math.sqrt(0.5), math.sqrt(0.5)), (1.0, 0.0)),
    ],
)
def test_a_wished_move_goes_into_the_user_command_in_the_frame_of_its_view(
    yaw: float, move: tuple[float, float], expected: tuple[float, float]
) -> None:
    ahead, side = view_frame_move(move[0], move[1], yaw)

    assert ahead == pytest.approx(expected[0], abs=1e-9)
    assert side == pytest.approx(expected[1], abs=1e-9)


def _sample(uid: int, t: float, vel: tuple[float, float], read: tuple[float, float]) -> str:
    return (
        f"L 12/02/2026 - 22:28:06: mapgen_puppet input uid={uid} move=point stance=stand aim=none fire=0 "
        f"usercmds=64 runcmds=64 buttons=528 vel={vel[0]:.1f},{vel[1]:.1f},0.0 angles=0.0,20.0 "
        f"read_vel={read[0]:.1f},{read[1]:.1f},0.0 read_angles=0.0,20.0 t={t:.2f}"
    )


def test_a_puppet_whose_wished_move_does_not_move_it_is_stuck_after_the_stuck_time() -> None:
    blocked = [_sample(8, 10.0 + n * 0.5, (358.7, -176.9), (0.0, 0.0)) for n in range(4)]

    started = stuck_from_input(blocked)

    assert started == [(8, 10.0 + STUCK_SECONDS)]


def test_a_puppet_that_moves_or_wishes_no_move_is_never_stuck() -> None:
    walking = [_sample(8, 10.0 + n, (400.0, 0.0), (STUCK_SPEED + 0.1, 0.0)) for n in range(10)]
    standing = [_sample(9, 10.0 + n, (0.0, 0.0), (0.0, 0.0)) for n in range(10)]

    assert stuck_from_input(walking + standing) == []


def test_a_read_speed_at_the_floor_counts_as_moving_and_just_below_it_as_stuck() -> None:
    at_floor = [_sample(8, 10.0 + n, (400.0, 0.0), (STUCK_SPEED, 0.0)) for n in range(3)]
    below = [_sample(9, 10.0 + n, (400.0, 0.0), (STUCK_SPEED - 0.1, 0.0)) for n in range(3)]

    assert stuck_from_input(at_floor) == []
    assert stuck_from_input(below) == [(9, 11.0)]


def test_one_blocked_sample_short_of_the_stuck_time_is_not_stuck() -> None:
    guard = StuckGuard()

    assert guard.tick(0.0, 400.0, 0.0) is None
    assert guard.tick(STUCK_SECONDS - 0.01, 400.0, 0.0) is None
    assert guard.tick(STUCK_SECONDS - 0.01 + 0.5, 400.0, 30.0) is None
    assert guard.tick(STUCK_SECONDS + 0.6, 400.0, 0.0) is None


def test_a_stuck_puppet_jumps_once_steps_aside_and_then_tries_the_other_side() -> None:
    guard = StuckGuard()
    tick = 1.0 / 64.0
    plan = []
    now = 0.0
    while now < 2 * (STUCK_SECONDS + RECOVER_SECONDS) + 4 * tick:
        plan.append((now, guard.tick(now, 400.0, 0.0)))
        now += tick
    recoveries = [(t, r) for t, r in plan if r is not None]
    jumps = [(t, r.side) for t, r in recoveries if r.jump]

    assert len(jumps) == 2
    assert jumps[0][0] == pytest.approx(STUCK_SECONDS, abs=tick)
    assert {side for _, side in jumps} == {-1, 1}
    first = [t for t, r in recoveries if r.side == jumps[0][1] and t < jumps[1][0]]
    assert max(first) - min(first) == pytest.approx(RECOVER_SECONDS, abs=tick)


def test_a_recovering_puppet_walks_half_ahead_and_half_aside() -> None:
    right = recovery_direction(0.0, 1.0, 1)
    left = recovery_direction(0.0, 1.0, -1)

    assert right == pytest.approx((math.sqrt(0.5), math.sqrt(0.5)))
    assert left == pytest.approx((-math.sqrt(0.5), math.sqrt(0.5)))
    # Facing the wished move, the recovery is half to the asked side.
    assert view_frame_move(*right, 90.0) == pytest.approx((math.sqrt(0.5), math.sqrt(0.5)))
