"""The puppets' per-tick level 0: aim between the brain's 10 Hz intents follows the aim model."""

import math
from itertools import pairwise

from hypothesis import given
from hypothesis import strategies as st

from mapgen.build.puppet_level0 import AimErrors, TickAim, aim_key, wrap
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
