"""The same situation in level 0, level 1 and level 2 gives the same outcome.

One learner and one enemy on a small map built in code: the same start, the same goal and the same order in level 0's
environment, in level 1's world (`JaxBatch` with `Level0Hook`) and in level 2's world (`Level2Env`). Each rule is
its own case for each of the two upper levels, with level 0 as the reference. A case where an upper level disagrees
today is `xfail(strict=True)`: the change that makes the worlds agree makes the case pass, so it must
remove the marker."""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import Literal

import numpy as np
import pytest

from mapgen.sim.regions import RegionSource
from tests.sim import parity_world as world
from tests.sim.parity_world import Point, Trace

pytestmark = pytest.mark.xdist_group("heavy-sim-files")

Level = Literal["level1", "level2"]
LEVELS: tuple[Level, ...] = ("level1", "level2")
ARRIVED = 2.0  # units from the goal that count as there
FLAT_START: Point = (192.0, 0.0, 0.0)
FLAT_GOAL: Point = (192.0, 192.0, 0.0)
PLATEAU_START: Point = (96.0, 0.0, world.PLATEAU)
TOP: Point = (96.0, 0.0, world.STAIR_TOP)
FLOOR: Point = (192.0, 0.0, 0.0)


@functools.cache
def _yard(kind: str) -> RegionSource:
    if kind == "stairs":
        return world.yard(world.STAIR_TOP, stairs=True)
    return world.yard(ladder=kind == "ladder")


@functools.cache
def _trace(kind: str, level: str, start: Point, goal: Point, steps: int) -> Trace:
    source = _yard(kind)
    target = world.center_of(source, goal)
    if level == "level0":
        return world.run_level0(source, start, target, steps, ladder=kind == "ladder")
    if level == "level1":
        return world.run_level1(source, start, target, steps)
    if level == "level1_opponent":
        return world.run_level1_opponent(source, start, target, steps)
    return world.run_level2(source, start, target, steps)


def _steps_to_arrive(trace: Trace, goal: Point) -> float:
    """The first step at which the learner is within `ARRIVED` of `goal` in the plane; one past the last when never."""
    gap = np.linalg.norm(trace.positions[:, :2] - np.asarray(goal[:2]), axis=-1)
    return float(np.argmax(gap <= ARRIVED)) if (gap <= ARRIVED).any() else float(len(gap))


def _first_step(mask: np.ndarray) -> float:
    return float(np.argmax(mask)) if mask.any() else float(len(mask))


def _flat_walk(level: str) -> float:
    """The flat distance walked in one second on a flat floor."""
    trace = _trace("flat", level, FLAT_START, FLAT_GOAL, 12)
    return float(np.linalg.norm(trace.positions[9, :2] - np.asarray(FLAT_START[:2])))


def _stair_up(level: str) -> float:
    """The steps to walk up a flight of steps to the plateau."""
    return _steps_to_arrive(_trace("stairs", level, FLOOR, TOP, 40), TOP)


def _stair_down(level: str) -> float:
    return _steps_to_arrive(_trace("stairs", level, TOP, FLOOR, 40), FLOOR)


def _drop_damage(level: str) -> float:
    """The health lost walking off the plateau."""
    return float(_trace("flat", level, PLATEAU_START, FLOOR, 40).lost[-1])


def _drop_landing(level: str) -> float:
    """The steps from the start to standing on the floor below the plateau."""
    return _first_step(_trace("flat", level, PLATEAU_START, FLOOR, 40).positions[:, 2] <= 1.0)


def _ladder_mounts(level: str) -> float:
    """The height reached up a ladder in eight seconds."""
    return float(_trace("ladder", level, FLOOR, (96.0, 0.0, world.PLATEAU), 80).height())


def _ladder_climb(level: str) -> float:
    """The steps until the learner stands at the top of the ladder."""
    trace = _trace("ladder", level, FLOOR, (96.0, 0.0, world.PLATEAU), 80)
    return _first_step(trace.positions[:, 2] >= world.PLATEAU - 1.0)


def _shot(level: str, armour: str, yaw: float) -> float:
    return _shot_at(level, armour, yaw, world.SHOT_DISTANCE)


def _shot_at(level: str, armour: str, yaw: float, distance: float) -> float:
    if level == "level0":
        return world.shot_level0(armour, yaw, distance)
    if level == "level2" and not world.shot_level2_models_health():
        # Level 2's engagement takes no health by hitbox, so there is no damage to compare.
        return float("nan")
    return world.shot_level1(armour, yaw, distance)


def _shot_bare(level: str) -> float:
    """The health a round 0.6 degrees off the chest takes from a target in no armour."""
    return _shot(level, "none", world.SHOT_YAW_DEGREES)


def _shot_armoured(level: str) -> float:
    """The health a round on the chest takes from a target in light armour."""
    return _shot(level, "sec_light_armor", 0.0)


def _shot_far(level: str) -> float:
    """The health a round on the chest takes from a target in light armour 3000 units away."""
    return _shot_at(level, "sec_light_armor", 0.0, 3000.0)


def _shot_far_and_off_aim(level: str) -> float:
    """The health a round 0.5 degrees off the aim point takes at 1500 units: the same angle that lands at 100 units
    misses there."""
    return _shot_at(level, "sec_light_armor", 0.5, 1500.0)


def _shot_off_chest(level: str) -> float:
    """The health a round 1 degree off the chest takes from a target in light armour: it lands on another hit group."""
    return _shot(level, "sec_light_armor", 1.0)


def _shot_kills_from_full_health(level: str) -> float:
    """The health a round on the chest takes from a target in no armour: all of it."""
    return _shot(level, "none", 0.0)


# Each rule: what is measured in a world, and how far two worlds may differ (in the unit of the measure).
RULES: dict[str, tuple[Callable[[str], float], float]] = {
    "flat_walk_distance": (_flat_walk, 1.0),
    "stair_up_steps": (_stair_up, 0.0),
    "stair_down_steps": (_stair_down, 0.0),
    "drop_damage": (_drop_damage, 0.01),
    "drop_landing_steps": (_drop_landing, 0.0),
    "ladder_height": (_ladder_mounts, 1.0),
    "ladder_climb_steps": (_ladder_climb, 0.0),
    "shot_damage_no_armour": (_shot_bare, 0.01),
    "shot_damage_with_armour": (_shot_armoured, 0.01),
    "shot_damage_far": (_shot_far, 0.01),
    "shot_damage_off_chest": (_shot_off_chest, 0.01),
    "shot_misses_far_off_aim": (_shot_far_and_off_aim, 0.01),
    "shot_kills_from_full_health": (_shot_kills_from_full_health, 0.01),
}

# The cases where a level disagrees with level 0 today, and why. A fix removes its entry.
WALK_BY_EDGES = "level 2 walks the nav edges at fixed timings: no hull, no motor, no stairs"
FALL_AT_ONCE = "the fall lands in one tick instead of falling for the time the height takes"
NO_HITBOX_DAMAGE = "level 2 kills by a chance per round: no hitbox, no health taken by a shot"
DISAGREE: dict[tuple[str, Level], str] = {
    ("flat_walk_distance", "level2"): WALK_BY_EDGES,
    ("stair_up_steps", "level2"): WALK_BY_EDGES,
    ("stair_down_steps", "level2"): WALK_BY_EDGES,
    ("drop_damage", "level2"): "level 2 charges no fall damage on a drop edge",
    ("drop_landing_steps", "level2"): FALL_AT_ONCE,
    (
        "ladder_climb_steps",
        "level2",
    ): "level 2 climbs on the edge's timing, not level 0's mount, climb and dismount times",
    ("shot_damage_no_armour", "level2"): NO_HITBOX_DAMAGE,
    ("shot_damage_with_armour", "level2"): NO_HITBOX_DAMAGE,
    ("shot_damage_far", "level1"): "at 3000 units level 1 takes 39.6 health where level 0 takes 40",
    ("shot_damage_far", "level2"): NO_HITBOX_DAMAGE,
    ("shot_damage_off_chest", "level2"): NO_HITBOX_DAMAGE,
    ("shot_misses_far_off_aim", "level2"): NO_HITBOX_DAMAGE,
    ("shot_kills_from_full_health", "level2"): NO_HITBOX_DAMAGE,
}


def _cases() -> list[object]:
    cases: list[object] = []
    for rule in RULES:
        for level in LEVELS:
            reason = DISAGREE.get((rule, level))
            marks = [pytest.mark.xfail(strict=True, reason=reason)] if reason else []
            cases.append(pytest.param(rule, level, marks=marks, id=f"{rule}-{level}"))
    return cases


@pytest.mark.parametrize(("rule", "level"), _cases())
def test_a_level_gives_the_outcome_level_0_gives_for_the_same_situation(rule: str, level: Level) -> None:
    measure, tolerance = RULES[rule]
    reference, other = measure("level0"), measure(level)
    assert other == pytest.approx(reference, abs=tolerance), f"{rule}: level 0 {reference}, {level} {other}"


# The rules of how a bot moves, which level 1's scripted team obeys too.
MOVEMENT_RULES = (
    "flat_walk_distance",
    "stair_up_steps",
    "stair_down_steps",
    "drop_damage",
    "drop_landing_steps",
    "ladder_height",
    "ladder_climb_steps",
)


@pytest.mark.parametrize("rule", MOVEMENT_RULES)
def test_level_1s_scripted_team_moves_as_level_0_does(rule: str) -> None:
    measure, tolerance = RULES[rule]
    reference, other = measure("level0"), measure("level1_opponent")
    assert other == pytest.approx(reference, abs=tolerance), f"{rule}: level 0 {reference}, opponent {other}"


PITCH_LIMIT = 89.0


@pytest.mark.parametrize("level", ["level0", "level1"])
def test_a_long_look_up_stops_at_the_pitch_limit(level: str) -> None:
    """Level 2 has no view: its bots go from skills to `command` to the batch with no level 0 hook, so no case."""
    pitch = world.pitch_level0() if level == "level0" else world.pitch_level1()
    assert pitch == pytest.approx(PITCH_LIMIT, abs=0.01)
