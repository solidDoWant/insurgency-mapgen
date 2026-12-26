"""The puppets' per-tick level 0: aim between the brain's 10 Hz intents follows the aim model."""

import json
import math
import os
import statistics
import subprocess
import sys
from itertools import pairwise
from typing import Any, cast

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from scipy import stats

from mapgen.build.puppet_level0 import (
    LATERAL_SPACING,
    LINE_OF_FIRE_RADIUS,
    LINE_OF_FIRE_RELEASE_MARGIN,
    RECOVER_SECONDS,
    SHOTGUN_LINE_OF_FIRE_RADIUS,
    SPACING_AHEAD,
    STUCK_SECONDS,
    STUCK_SPEED,
    AimErrors,
    AimKnobs,
    DecisionLag,
    FireDecision,
    LineOfFireHold,
    StuckGuard,
    TargetHistory,
    TickAim,
    aim_key,
    aimed_barrel,
    fire_cone,
    fire_decision,
    line_of_fire_blocker,
    recovery_direction,
    spaced_move_point,
    stuck_from_input,
    turn_limits,
    turn_state,
    view_frame_move,
    wrap,
)
from mapgen.sim import weapon_stats
from mapgen.sim.intent import PEEK, Intent, Primitive
from mapgen.sim.limits import AIM_TAIL_DF, MIN_REACTION, TURN_RATE, aim_hold_at
from mapgen.sim.lookat import look_at
from mapgen.sim.policy import CarriedGun, Contact, GunCount, Observation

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


def test_per_tick_aim_between_two_intents_turns_no_faster_than_the_standing_turn_limit() -> None:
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


def _hold(aim: TickAim, wanted: tuple[float, float], barrel: tuple[float, float], ticks: int) -> list[float]:
    """Tick a held target from the end of the reaction time; the barrel sits `barrel` degrees off the view."""
    yaws = []
    for n in range(ticks):
        yaw, _ = aim.tick(("point", (0.0, 0.0, 0.0)), wanted, (0.0, 0.0), MIN_REACTION + n * TICK, TICK, barrel=barrel)
        yaws.append(yaw)
    return yaws


def test_the_view_turns_until_the_barrel_not_the_view_points_at_the_target() -> None:
    # Free aim and sway hold the barrel 7 degrees of yaw and -3 degrees of pitch off the view.
    aim = TickAim()
    aim.tick(("point", (0.0, 0.0, 0.0)), (0.0, 0.0), (0.0, 0.0), 0.0, TICK)
    barrel = (7.0, -3.0)
    for n in range(64):
        aim.tick(("point", (0.0, 0.0, 0.0)), (0.0, 0.0), (0.0, 0.0), MIN_REACTION + n * TICK, TICK, barrel=barrel)

    assert abs(wrap(aim.yaw + barrel[0])) < 0.1
    assert abs(aim.pitch + barrel[1]) < 0.1


def test_the_turn_toward_the_barrel_error_is_limited_to_the_turn_limit() -> None:
    aim = TickAim()
    aim.tick(("point", (0.0, 0.0, 0.0)), (0.0, 0.0), (0.0, 0.0), 0.0, TICK)
    # The target is straight back: the largest turn there is.
    yaws = [0.0, *_hold(aim, (179.0, 0.0), (2.0, 0.0), 32)]
    steps = [abs(wrap(b - a)) for a, b in pairwise(yaws)]

    assert TURN_RATE * TICK * 0.99 < max(steps) <= TURN_RATE * TICK + 1e-9


def test_a_small_barrel_error_is_closed_over_several_ticks_not_at_once() -> None:
    aim = TickAim()
    aim.tick(("point", (0.0, 0.0, 0.0)), (0.0, 0.0), (0.0, 0.0), 0.0, TICK)
    first = _hold(aim, (0.0, 0.0), (2.0, 0.0), 1)[0]

    # Within one tick's turn, yet the view turns only part of the way.
    assert TURN_RATE * TICK > 2.0
    assert -2.0 < first < 0.0


def _lagged(
    start: tuple[float, float], target: tuple[float, float], ticks: int, *, lag: int = 2, deadzone: float = 5.0
) -> tuple[list[float], list[float]]:
    """Steer at `target` while the game's barrel is the view of `lag` ticks ago plus `deadzone` degrees on each axis.

    Returns the barrel's error from the target after each tick and the view pitch after each tick.
    """
    aim = TickAim(yaw=start[0], pitch=start[1])
    key = ("point", (0.0, 0.0, 0.0))
    aim.tick(key, None, (0.0, 0.0), 0.0, TICK)
    views = [(aim.yaw, aim.pitch)] * (lag + 1)
    errors = []
    pitches = []
    for n in range(ticks):
        barrel_yaw, barrel_pitch = views[-1 - lag][0] + deadzone, views[-1 - lag][1] + deadzone
        read = (wrap(barrel_yaw - aim.yaw), wrap(barrel_pitch - aim.pitch))
        aim.tick(key, target, (0.0, 0.0), MIN_REACTION + n * TICK, TICK, barrel=read)
        views.append((aim.yaw, aim.pitch))
        barrel_yaw, barrel_pitch = views[-1 - lag][0] + deadzone, views[-1 - lag][1] + deadzone
        errors.append(max(abs(wrap(target[0] - barrel_yaw)), abs(wrap(target[1] - barrel_pitch))))
        pitches.append(aim.pitch)
    return errors, pitches


@pytest.mark.parametrize(
    ("start", "target"),
    [
        ((0.0, 0.0), (20.0, -10.0)),
        ((0.0, 0.0), (-25.0, 12.0)),
        # Across the seam where yaw jumps from 180 to -180.
        ((175.0, 0.0), (-170.0, 3.0)),
        ((-178.0, 0.0), (179.0, -4.0)),
    ],
)
def test_a_lagging_barrel_with_a_deadzone_offset_settles_on_the_target_within_the_reaction_window(
    start: tuple[float, float], target: tuple[float, float]
) -> None:
    window = round(0.3 / TICK)
    errors, _ = _lagged(start, target, window + 64)

    assert max(errors[window:]) < 1.5


def test_a_lagging_barrel_never_drives_the_view_past_the_pitch_clamp() -> None:
    # The target sits near the top of the clamp, and the deadzone holds the barrel below the view, so the
    # view would have to go past the clamp to put the barrel on the target.
    _, pitches = _lagged((0.0, 80.0), (0.0, 88.0), 128, deadzone=-5.0)

    assert max(abs(p) for p in pitches) <= 89.0
    _, pitches = _lagged((0.0, -80.0), (0.0, -88.0), 128)

    assert max(abs(p) for p in pitches) <= 89.0


@pytest.mark.parametrize(("start", "target"), [(0.0, 83.0), (-170.0, 175.0)])
def test_a_barrel_reading_far_off_the_view_is_ignored_and_the_view_aims_itself(start: float, target: float) -> None:
    # The game reads the barrel along +x whatever the view: no free aim moves it that far.
    aim = TickAim(yaw=start)
    key = ("point", (0.0, 0.0, 0.0))
    aim.tick(key, None, (0.0, 0.0), 0.0, TICK)
    for n in range(64):
        aim.tick(
            key, (target, 2.0), (0.0, 0.0), MIN_REACTION + n * TICK, TICK, barrel=(wrap(0.0 - aim.yaw), -aim.pitch)
        )

    assert abs(wrap(aim.yaw - target)) < 1e-6
    assert abs(aim.pitch - 2.0) < 1e-6


def test_a_barrel_reading_past_the_trust_limit_does_not_move_the_offset_estimate() -> None:
    # The reading stays 31 degrees off the view while the target is 35 degrees away: close enough to
    # the reading that only the trust limit keeps it out of the estimate.
    aim = TickAim()
    key = ("point", (0.0, 0.0, 0.0))
    aim.tick(key, None, (0.0, 0.0), 0.0, TICK)
    for n in range(64):
        aim.tick(key, (35.0, 0.0), (0.0, 0.0), MIN_REACTION + n * TICK, TICK, barrel=(31.0, 0.0))

    assert aim.offset_yaw == 0.0
    assert abs(aim.yaw - 35.0) < 1e-6


def test_the_offset_estimate_never_grows_past_the_deadzone() -> None:
    aim = TickAim()
    key = ("point", (0.0, 0.0, 0.0))
    aim.tick(key, None, (0.0, 0.0), 0.0, TICK)
    for n in range(64):
        aim.tick(key, (0.0, 0.0), (0.0, 0.0), MIN_REACTION + n * TICK, TICK, barrel=(25.0, -25.0))

    assert aim.offset_yaw == 10.0
    assert aim.offset_pitch == -10.0


def test_the_offset_estimate_restarts_with_each_new_target() -> None:
    aim = TickAim()
    aim.tick(("point", (0.0, 0.0, 0.0)), None, (0.0, 0.0), 0.0, TICK)
    for n in range(32):
        aim.tick(("point", (0.0, 0.0, 0.0)), (0.0, 0.0), (0.0, 0.0), MIN_REACTION + n * TICK, TICK, barrel=(5.0, 5.0))
    assert aim.offset_yaw > 4.0
    aim.tick(("agent", 7), (0.0, 0.0), (0.0, 0.0), 2.0, TICK, barrel=(5.0, 5.0))

    assert (aim.offset_yaw, aim.offset_pitch) == (0.0, 0.0)


@pytest.mark.parametrize(
    ("angle", "wrapped"), [(180.0, 180.0), (-180.0, 180.0), (540.0, 180.0), (184.2, -175.8), (-179.9, -179.9)]
)
def test_angles_wrap_into_minus_180_exclusive_to_180_inclusive(angle: float, wrapped: float) -> None:
    assert wrap(angle) == pytest.approx(wrapped)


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


def test_the_brain_corrects_an_aim_error_as_often_as_the_simulator() -> None:
    errors = AimErrors(3)
    distance, step, seconds = 100.0, 0.1, 400.0
    drawn = {errors.error(1, Intent(aim_at=4), distance, k * step) for k in range(int(seconds / step))}
    # Within one step two corrections count as one.
    expected = seconds / step * (1 - math.exp(-step / aim_hold_at(distance)))
    assert len(drawn) == pytest.approx(expected, rel=0.1)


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


def _aiming(ally: tuple[float, float, float], pellets: int | None = None) -> Observation:
    """A puppet at the origin that sees enemy 90 at (500, 0) and teammate 13 at `ally`. With `pellets` it holds a gun
    of a made-up name that fires so many in a round, and has one of the other kind on its back."""
    full = GunCount(5, 2, 6, False)
    guns = (
        None
        if pellets is None
        else (
            CarriedGun("weapon_of_tomorrow", full, 1, pellets=1 if pellets > 1 else 9),
            CarriedGun("weapon_never_seen", full, 0, held=True, pellets=pellets),
        )
    )
    return Observation(
        time=1.0,
        player=12,
        position=(0.0, 0.0, 0.0),
        nav_area=0,
        view=(0.0, 0.0),
        health=100,
        enemies=(Contact(90, (500.0, 0.0, 0.0)),),
        allies=(Contact(13, ally),),
        guns=guns,
    )


def test_a_teammate_on_the_line_of_fire_stops_the_shot_and_the_puppet_steps_sideways_away_from_it() -> None:
    decision = fire_decision(90, _aiming((200.0, 10.0, 0.0)))

    assert not decision.fire
    assert decision.step is not None
    dx, dy = decision.step
    assert dx == pytest.approx(0.0, abs=1e-9)
    assert dy == pytest.approx(-1.0)


@pytest.mark.parametrize(
    ("offset", "pellets", "fires"),
    [
        (LINE_OF_FIRE_RADIUS - 0.5, 1, False),
        (LINE_OF_FIRE_RADIUS, 1, True),
        (LINE_OF_FIRE_RADIUS + 0.5, 1, True),
        (SHOTGUN_LINE_OF_FIRE_RADIUS - 0.5, 2, False),
        (SHOTGUN_LINE_OF_FIRE_RADIUS - 0.5, 25, False),
        (SHOTGUN_LINE_OF_FIRE_RADIUS, 25, True),
        (SHOTGUN_LINE_OF_FIRE_RADIUS - 0.5, 1, True),
    ],
)
def test_a_teammate_outside_the_weapons_line_of_fire_radius_lets_the_puppet_fire(
    offset: float, pellets: int, fires: bool
) -> None:
    decision = fire_decision(90, _aiming((200.0, -offset, 0.0), pellets))

    assert decision.fire is fires
    assert (decision.step is None) is fires


@pytest.mark.parametrize("ally", [(-100.0, 0.0, 0.0), (600.0, 0.0, 0.0)])
def test_a_teammate_behind_the_puppet_or_beyond_the_target_does_not_block_the_shot(
    ally: tuple[float, float, float],
) -> None:
    assert fire_decision(90, _aiming(ally)) == FireDecision(fire=True)


@pytest.mark.parametrize("eye_height", [64.0, 40.0], ids=["standing", "crouched"])
def test_a_teammate_pressed_against_the_shooter_blocks_the_shot(eye_height: float) -> None:
    # The teammate stands a few units behind and beside the shooter, so its body is where the shot starts.
    ally = Contact(13, (-4.0, 6.0, 0.0))

    blocker = line_of_fire_blocker(
        (0.0, 0.0, 64.0), (800.0, 0.0, 64.0), [ally], LINE_OF_FIRE_RADIUS, {13: (-4.0, 6.0, eye_height)}
    )

    assert blocker == ally


def test_a_teammate_whose_body_crosses_the_line_below_its_eyes_blocks_the_shot() -> None:
    # The line of fire runs low, 40 units under the teammate's eyes but through its chest.
    ally = Contact(13, (300.0, 0.0, 0.0))

    blocker = line_of_fire_blocker(
        (0.0, 0.0, 24.0), (800.0, 0.0, 24.0), [ally], LINE_OF_FIRE_RADIUS, {13: (300.0, 0.0, 64.0)}
    )

    assert blocker == ally


def test_a_teammate_beside_the_shooter_outside_the_radius_does_not_block_the_shot() -> None:
    ally = Contact(13, (-4.0, LINE_OF_FIRE_RADIUS + 0.5, 0.0))

    blocker = line_of_fire_blocker(
        (0.0, 0.0, 64.0),
        (800.0, 0.0, 64.0),
        [ally],
        LINE_OF_FIRE_RADIUS,
        {13: (-4.0, LINE_OF_FIRE_RADIUS + 0.5, 64.0)},
    )

    assert blocker is None


def _beside_the_shot(offset: float) -> list[Contact]:
    return [Contact(13, (300.0, offset, 64.0))]


def test_a_blocked_puppet_holds_fire_until_the_teammate_clears_the_release_margin() -> None:
    hold = LineOfFireHold()
    eye, target = (0.0, 0.0, 64.0), (800.0, 0.0, 64.0)
    release = LINE_OF_FIRE_RADIUS + LINE_OF_FIRE_RELEASE_MARGIN

    # A teammate at the edge of the radius blocks; one step out it still blocks, as the puppet holds.
    assert hold.check(eye, target, _beside_the_shot(LINE_OF_FIRE_RADIUS - 0.5)) is not None
    assert hold.check(eye, target, _beside_the_shot(LINE_OF_FIRE_RADIUS + 0.5)) is not None
    assert hold.check(eye, target, _beside_the_shot(release - 0.5)) is not None
    # Clear of the margin, the puppet fires again, and the plain radius applies to the next block.
    assert hold.check(eye, target, _beside_the_shot(release)) is None
    assert hold.check(eye, target, _beside_the_shot(LINE_OF_FIRE_RADIUS + 0.5)) is None


def test_a_puppet_never_blocked_fires_past_the_plain_radius() -> None:
    hold = LineOfFireHold()

    assert hold.check((0.0, 0.0, 64.0), (800.0, 0.0, 64.0), _beside_the_shot(LINE_OF_FIRE_RADIUS + 0.5)) is None


def test_a_shotgun_holds_fire_past_its_wider_radius_plus_the_margin() -> None:
    hold = LineOfFireHold()
    eye, target = (0.0, 0.0, 64.0), (800.0, 0.0, 64.0)

    assert hold.check(eye, target, _beside_the_shot(SHOTGUN_LINE_OF_FIRE_RADIUS - 0.5), 25) is not None
    release = SHOTGUN_LINE_OF_FIRE_RADIUS + LINE_OF_FIRE_RELEASE_MARGIN
    assert hold.check(eye, target, _beside_the_shot(release - 0.5), 25) is not None
    assert hold.check(eye, target, _beside_the_shot(release), 25) is None


def test_a_shotgun_has_a_wider_line_of_fire_than_a_rifle() -> None:
    assert SHOTGUN_LINE_OF_FIRE_RADIUS > LINE_OF_FIRE_RADIUS


def test_the_theater_gives_more_than_one_pellet_to_its_shotguns_and_to_no_other_gun() -> None:
    table = weapon_stats.load()
    several = {w for w, row in table["weapons"].items() if weapon_stats.pellets_of(table, row["ammo"]) > 1}
    assert several == {w for w, row in table["weapons"].items() if row["class"] == "shotgun"}
    assert {"weapon_ksg", "weapon_m590", "weapon_spas12", "weapon_toz"} < several


def _lateral(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return abs(a[1] - b[1])


def test_puppets_in_single_file_down_a_corridor_spread_out_sideways() -> None:
    # Four puppets walk east in single file, 80 units apart, down a corridor toward (3000, 0).
    goal = (3000.0, 0.0, 0.0)
    positions = [(400.0 - 80.0 * n, 0.0, 0.0) for n in range(4)]
    speed = 20.0
    for _ in range(60):
        moved = []
        for n, here in enumerate(positions):
            allies = [Contact(m, p) for m, p in enumerate(positions) if m != n]
            point = spaced_move_point(here, goal, allies)
            dx, dy = point[0] - here[0], point[1] - here[1]
            length = math.hypot(dx, dy)
            moved.append((here[0] + speed * dx / length, here[1] + speed * dy / length, 0.0))
        positions = moved

    for n, a in enumerate(positions):
        for b in positions[n + 1 :]:
            assert _lateral(a, b) >= LATERAL_SPACING - 1.0 or abs(a[0] - b[0]) > SPACING_AHEAD


def test_a_walk_with_no_teammate_close_ahead_keeps_its_point() -> None:
    here = (0.0, 0.0, 0.0)
    goal = (1000.0, 0.0, 0.0)
    beside = Contact(2, (100.0, LATERAL_SPACING, 0.0))
    behind = Contact(3, (-50.0, 0.0, 0.0))
    far = Contact(4, (SPACING_AHEAD + 1.0, 0.0, 0.0))

    assert spaced_move_point(here, goal, [beside, behind, far]) == goal
    point = spaced_move_point(here, goal, [Contact(5, (SPACING_AHEAD, 0.0, 0.0))])
    line_at_ally = point[1] * SPACING_AHEAD / point[0]
    assert abs(line_at_ally) == pytest.approx(LATERAL_SPACING)


def _approach(aim: TickAim, appear: float, seconds: float, target: tuple[float, float]) -> list[tuple[float, float]]:
    """Tick an agent target that is out of sight until `appear` and then in sight; the view after each tick."""
    views = []
    for n in range(round(seconds / TICK)):
        now = n * TICK
        views.append(aim.tick(("agent", 7), target if now >= appear - 1e-9 else None, (0.0, 0.0), now, TICK))
    return views


@pytest.mark.parametrize("reaction", [0.15, 0.3, 0.6])
def test_a_target_that_comes_into_sight_is_not_turned_to_before_the_reaction_time(reaction: float) -> None:
    appear = 1.0
    views = _approach(TickAim(knobs=AimKnobs(reaction_time=reaction)), appear, 2.5, (40.0, 0.0))
    first = round(appear / TICK)
    react = math.ceil(reaction / TICK - 1e-9)

    # The aim key was held the whole time: only sight starts the reaction time.
    assert all(v == (0.0, 0.0) for v in views[: first + react])
    assert views[first + react] != (0.0, 0.0)


def test_a_target_that_leaves_sight_waits_the_reaction_time_again_when_it_comes_back() -> None:
    aim = TickAim()
    for n in range(64):
        aim.tick(("agent", 7), (40.0, 0.0), (0.0, 0.0), n * TICK, TICK)
    held = (aim.yaw, aim.pitch)
    aim.tick(("agent", 7), None, (0.0, 0.0), 64 * TICK, TICK)
    back = [aim.tick(("agent", 7), (-40.0, 0.0), (0.0, 0.0), (65 + n) * TICK, TICK) for n in range(40)]
    react = math.ceil(MIN_REACTION / TICK - 1e-9)

    assert all(v == held for v in back[: react - 1])
    assert back[react] != held


# Standing, the measured limit of people caps the turn at 580 degrees per second, whatever the knob.
@pytest.mark.parametrize(("rate", "limit"), [(90.0, 90.0), (580.0, 580.0), (581.0, 580.0), (900.0, 580.0)])
def test_the_view_turns_no_faster_than_the_turn_rate_knob_or_the_theater_limit(rate: float, limit: float) -> None:
    aim = TickAim(knobs=AimKnobs(reaction_time=0.0, turn_rate=rate))
    yaws = [aim.tick(("point", (0.0, 0.0, 0.0)), (170.0, 0.0), (0.0, 0.0), n * TICK, TICK)[0] for n in range(32)]
    steps = [abs(wrap(b - a)) for a, b in pairwise([0.0, *yaws])]

    assert max(steps) == pytest.approx(limit * TICK)


def test_the_view_settles_on_the_target_plus_the_aim_error() -> None:
    aim = TickAim(knobs=AimKnobs(reaction_time=0.0))
    for n in range(128):
        view = aim.tick(("agent", 7), (30.0, 5.0), (2.5, -1.25), n * TICK, TICK)

    assert view == pytest.approx((32.5, 3.75))


@pytest.mark.parametrize(
    ("wanted", "error"),
    [((30.0, 5.0), (2.5, -1.25)), ((179.0, -10.0), (3.0, 2.0)), ((-178.5, 0.0), (-2.0, 0.5))],
)
def test_a_barrel_on_the_target_plus_the_aim_error_checks_the_shot_on_the_target(
    wanted: tuple[float, float], error: tuple[float, float]
) -> None:
    # A target 3400 units away has the narrowest fire cone; an error of a few degrees puts the bullets
    # 100 units or more wide of it. The check that a bullet can reach the target must still pass, or a
    # puppet with a drawn error never fires at a far target.
    aim = TickAim(knobs=AimKnobs(reaction_time=0.0))
    for n in range(128):
        barrel = aim.tick(("agent", 7), wanted, error, n * TICK, TICK)
    checked = aimed_barrel(barrel, error)

    assert math.hypot(wrap(checked[0] - wanted[0]), checked[1] - wanted[1]) <= fire_cone(3400.0)


@pytest.mark.parametrize("spread", [0.5, 1.5, 4.0])
def test_the_aim_errors_spread_as_the_aim_spread_knob(spread: float) -> None:
    errors = AimErrors(11, spread)
    draws = [errors.error_for(1, ("agent", n)) for n in range(40000)]
    # The middle size of the draws, because the tail is heavy: it is that of the t distribution times the scale.
    middle = stats.t.ppf(0.75, AIM_TAIL_DF)

    assert statistics.median(abs(d[0]) for d in draws) == pytest.approx(middle * spread, rel=0.05)
    assert statistics.median(abs(d[1]) for d in draws) == pytest.approx(middle * spread, rel=0.05)


@pytest.mark.parametrize(("lag", "seen"), [(0.0, 64.0), (TICK, 63.0), (0.1, 57.0), (2.0, 1.0)])
def test_the_view_aims_at_where_the_target_was_the_tracking_lag_ago(lag: float, seen: float) -> None:
    history = TargetHistory()
    # The target walks one unit along x per tick; at tick 64 it stands at x = 64.
    for n in range(65):
        history.record(n * TICK, (float(n), 0.0, 0.0))

    # Tick 0 is no longer kept: 64 samples reach back to tick 1.
    assert history.at(64 * TICK, lag) == (seen, 0.0, 0.0)


def test_the_aim_knobs_set_the_plugin_settings_and_default_to_the_simulator_s_values() -> None:
    knobs = AimKnobs()

    assert knobs.to_dict() == {
        "reaction_time": 0.3,
        "aim_spread": 1.42,
        "tracking_lag": 0.05,
        "turn_rate": 580.0,
        "decision_noise": 0.0,
    }
    assert AimKnobs(reaction_time=0.25, tracking_lag=0.05, turn_rate=180.0, decision_noise=0.2).convar_lines() == [
        "mapgen_puppet_reaction_time 0.25",
        "mapgen_puppet_tracking_lag 0.05",
        "mapgen_puppet_turn_rate 180.0",
        "mapgen_puppet_decision_noise 0.2",
        "mapgen_puppet_turn_limit_stand 580.0",
        "mapgen_puppet_turn_limit_crouch 580.0",
        "mapgen_puppet_turn_limit_prone 580.0",
        "mapgen_puppet_turn_limit_sprint 493.0",
        "mapgen_puppet_turn_limit_crawl 290.0",
        "mapgen_puppet_sprint_speed 170.17",
    ]


# The turn limits in degrees per second: 580 (measured of people) standing, crouching and prone, 493 sprinting
# (the theater's frac_turn_sprint 0.85) and 290 crawling (frac_turn_crawl 0.5).
@pytest.mark.parametrize(
    ("rate", "expected"),
    [
        (900.0, {"stand": 580.0, "crouch": 580.0, "prone": 580.0, "sprint": 493.0, "crawl": 290.0}),
        (500.0, {"stand": 500.0, "crouch": 500.0, "prone": 500.0, "sprint": 493.0, "crawl": 290.0}),
        (60.0, {"stand": 60.0, "crouch": 60.0, "prone": 60.0, "sprint": 60.0, "crawl": 60.0}),
    ],
)
def test_the_turn_limit_of_each_state_is_the_smaller_of_the_turn_rate_and_the_theater_limit(
    rate: float, expected: dict[str, float]
) -> None:
    assert turn_limits(AimKnobs(turn_rate=rate)) == expected


@pytest.mark.parametrize(
    ("stance", "speed", "sprinting", "state"),
    [
        ("stand", 0.0, False, "stand"),
        ("stand", 170.0, False, "stand"),
        ("stand", 170.17, False, "stand"),
        ("stand", 170.18, False, "sprint"),
        ("stand", 0.0, True, "sprint"),
        ("crouch", 170.0, False, "crouch"),
        ("prone", 0.0, False, "prone"),
        ("prone", 1.0, False, "prone"),
        ("prone", 1.1, False, "crawl"),
    ],
)
def test_the_turn_state_follows_the_stance_and_the_speed_as_the_simulator_s_motor(
    stance: str, speed: float, sprinting: bool, state: str
) -> None:
    assert turn_state(stance, speed, sprinting=sprinting) == state


@pytest.mark.parametrize(("state", "limit"), [("stand", 580.0), ("sprint", 493.0), ("crawl", 290.0)])
def test_the_view_turns_no_faster_than_the_theater_limit_of_its_state(state: str, limit: float) -> None:
    aim = TickAim(knobs=AimKnobs(reaction_time=0.0, turn_rate=900.0))
    yaws = [
        aim.tick(("point", (0.0, 0.0, 0.0)), (170.0, 0.0), (0.0, 0.0), n * TICK, TICK, state=state)[0]
        for n in range(32)
    ]
    steps = [abs(wrap(b - a)) for a, b in pairwise([0.0, *yaws])]

    assert max(steps) == pytest.approx(limit * TICK)


@pytest.mark.parametrize(("noise", "most"), [(0.0, 0), (0.1, 1), (0.19, 1), (0.2, 2)])
def test_decision_noise_holds_the_aim_back_by_whole_decisions_up_to_the_noise(noise: float, most: int) -> None:
    lag = DecisionLag(noise, np.random.default_rng(5))
    draws = [lag.draw() for _ in range(2000)]

    assert {round(d / DECISION) for d in draws} == set(range(most + 1))
    assert all(d == pytest.approx(round(d / DECISION) * DECISION) for d in draws)


def test_decision_noise_never_goes_back_to_an_older_decision() -> None:
    lag = DecisionLag(0.5, np.random.default_rng(9))
    steps = [round(lag.draw() / DECISION) for _ in range(2000)]

    # Each decision step the held-back aim moves on by one decision or more: its lag grows by one at most.
    assert all(b <= a + 1 for a, b in pairwise([0, *steps]))
    assert max(steps) == 5


_LIMITS_PROBE = """
import json
from mapgen.build.puppet_level0 import AimKnobs
from mapgen.sim import limits, settings
print(json.dumps({
    "puppet": [AimKnobs().aim_spread, AimKnobs().turn_rate],
    "settings": [settings.Level0Knobs().aim_spread, settings.Level0Knobs().turn_rate],
    "simulator": [limits.AIM_ERROR_DEG, limits.TURN_RATE],
    "offset": settings.HUMAN_LIMITS_VERSION_OFFSET,
}))
"""


def _limits_with(switch: str | None) -> dict[str, Any]:
    env = {k: v for k, v in os.environ.items() if k != "MAPGEN_HUMAN_LIMITS"}
    if switch is not None:
        env["MAPGEN_HUMAN_LIMITS"] = switch
    done = subprocess.run([sys.executable, "-c", _LIMITS_PROBE], env=env, capture_output=True, text=True, check=True)
    return cast(dict[str, Any], json.loads(done.stdout))


@pytest.mark.parametrize("switch", ["all", "1", None])
def test_the_human_limits_switch_gives_the_simulator_and_the_puppets_the_same_values(switch: str) -> None:
    on = _limits_with(switch)
    assert on["puppet"] == on["settings"] == on["simulator"] == [1.42, 580.0]
    assert on["offset"] == 3200


@pytest.mark.parametrize(("switch", "expected", "offset"), [("turn", [1.5, 580.0], 1000), ("aim", [1.42, 360.0], 2200)])
def test_each_part_of_the_switch_changes_only_its_own_limit(switch: str, expected: list[float], offset: int) -> None:
    result = _limits_with(switch)
    assert result["puppet"] == result["settings"] == result["simulator"] == expected
    assert result["offset"] == offset


def test_the_human_limits_switch_can_give_the_values_of_before() -> None:
    for off in ("off", "0"):
        result = _limits_with(off)
        assert result["puppet"] == result["settings"] == result["simulator"] == [1.5, 360.0]
        assert result["offset"] == 0
