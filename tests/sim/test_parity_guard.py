"""The same situation in level 0, level 1 and level 2 gives the same outcome.

One learner and one enemy on a small map built in code: the same start, the same goal and the same order in level 0's
environment, in level 1's world (`JaxBatch` with `Level0Hook`) and in level 2's world (`Level2Env`). Each rule is
its own case for each of the two upper levels, with level 0 as the reference. A case where an upper level disagrees
today is `xfail(strict=True)`: the change that makes the worlds agree makes the case pass, so it must
remove the marker."""

from __future__ import annotations

import functools
import math
from collections.abc import Callable
from dataclasses import replace
from typing import Any, Literal

import numpy as np
import pytest

from mapgen.sim.guns import Gun
from mapgen.sim.jaxguns import NONE
from mapgen.sim.regions import RegionSource
from tests.sim import parity_world as world
from tests.sim.parity_world import Point, Trace

pytestmark = pytest.mark.xdist_group("heavy-sim-files")

Level = Literal["level1", "level2"]
Samples = np.ndarray[Any, Any]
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


def _across(level: str, source: RegionSource, start: Point, target: Point, steps: int) -> Trace:
    if level == "level0_across":
        return world.run_level0(source, start, target, steps, across=True)
    return world.run_level1_across(source, start, target, steps)


@functools.cache
def _trace(kind: str, level: str, start: Point, goal: Point, steps: int) -> Trace:
    source = _yard(kind)
    target = world.center_of(source, goal)
    if level == "level0":
        return world.run_level0(source, start, target, steps, ladder=kind == "ladder")
    if level == "level1":
        return world.run_level1(source, start, target, steps)
    if level in ("level0_across", "level1_across"):
        return _across(level, source, start, target, steps)
    if level == "level1_opponent":
        return world.run_level1_opponent(source, start, target, steps)
    if level == "level2_defender":
        return world.run_level2(source, start, target, steps, side="defend")
    return world.run_level2(source, start, target, steps)


def _steps_to_arrive(trace: Trace, goal: Point) -> float:
    """The first step at which the learner is within `ARRIVED` of `goal` in the plane; one past the last when never."""
    gap = np.linalg.norm(trace.positions[:, :2] - np.asarray(goal[:2]), axis=-1)
    return float(np.argmax(gap <= ARRIVED)) if (gap <= ARRIVED).any() else float(len(gap))


def _recoil_climb(level: str) -> float:
    return world.climb_level0() if level == "level0" else world.climb_level1()


def _recoil_punch(level: str) -> float:
    """The degrees that the aim punch turns a learner's rounds up after a held burst."""
    return world.punch_level0() if level == "level0" else world.punch_level1()


def _first_step(mask: np.ndarray) -> float:
    return float(np.argmax(mask)) if mask.any() else float(len(mask))


def _flat_walk(level: str) -> float:
    """The flat distance walked in one second on a flat floor."""
    trace = _trace("flat", level, FLAT_START, FLAT_GOAL, 12)
    return float(np.linalg.norm(trace.positions[9, :2] - np.asarray(FLAT_START[:2])))


def _side_walk(level: str) -> float:
    """The flat distance walked in one second by a bot that owns its view and keeps it at a right angle to its walk."""
    trace = _trace("flat", "level0_across" if level == "level0" else level + "_across", FLAT_START, FLAT_GOAL, 12)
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
    shot = {"level0": world.shot_level0, "level1": world.shot_level1, "level2": world.shot_level2}[level]
    return shot(armour, yaw, distance)


def _shot_bare(level: str) -> float:
    """The health a round 0.6 degrees off the chest takes from a target in no armour."""
    return _shot(level, "none", world.SHOT_YAW_DEGREES)


def _shot_armoured(level: str) -> float:
    """The health a round on the chest takes from a target in light armour."""
    return _shot(level, "sec_light_armor", 0.0)


def _hit_two_degrees_off(level: str) -> float:
    """1 when a round 2 degrees to the side of the aim point at 400 units takes health, else 0. Level 0 without a hit
    model tests a disc round the target; level 1 tests the target's silhouette."""
    if level == "level0":
        return world.disc_level0(2.0, world.SHOT_DISTANCE)
    return float(_shot_at(level, "none", 2.0, world.SHOT_DISTANCE) > 0.0)


def _shot_far(level: str) -> float:
    """The health a round on the chest takes from a target in light armour 3000 units away."""
    return _shot_at(level, "sec_light_armor", 0.0, 3000.0)


def _shot_off_chest(level: str) -> float:
    """The health a round 1 degree off the chest takes from a target in light armour: it lands on another hit group."""
    return _shot(level, "sec_light_armor", 1.0)


def _shot_from_the_side(level: str) -> float:
    """The health a round 1.4 degrees off the aim point takes from a target in light armour that stands with its left
    side to the shooter. From the front, and on the other side of the aim point, the round takes another value."""
    shot = {"level0": world.side_shot_level0, "level1": world.side_shot_level1, "level2": world.side_shot_level2}[level]
    return shot(1.4, "sec_light_armor")


def _shot_kills_from_full_health(level: str) -> float:
    """The health a round on the chest takes from a target in no armour: all of it."""
    return _shot(level, "none", 0.0)


# One gun for each rule, with the trigger held and level 0's learner and level 1's learner playing the same gun.
MAGAZINE_GUN = Gun(cycle=0.25, magazine=5, spares=2, chamber=False, tactical=1.0, empty=1.5)
BURST_GUN = Gun(
    cycle=0.1,
    magazine=9,
    spares=1,
    chamber=False,
    tactical=1.0,
    empty=1.5,
    burst_rounds=3,
    burst_delay=0.5,
    burst_only=True,
)
TUBE_GUN = Gun(
    cycle=0.3,
    magazine=4,
    spares=6,
    chamber=False,
    round_by_round=True,
    first_round=0.5,
    per_round=0.3,
    chamber_time=0.4,
    interrupt=0.2,
    no_interrupt=True,
)
GAP_GUN = Gun(cycle=0.25, magazine=5, spares=2, chamber=False, tactical=1.0, empty=1.5, reload_fire_gap=0.5)
SEMI_GUN = replace(MAGAZINE_GUN, has_semi=True, semi_only=True)
WINDOW = 8  # steps after the first round, in which the rounds fired are counted


def _gun(level: str, gun: Gun, steps: int = 60, *, reload_when_dry: bool = True) -> world.GunTrace:
    """The learner's gun in a world, holding the trigger. Level 1's learner sees an enemy a little after the start,
    so each measure begins at its own first round."""
    play = world.run_gun_level0 if level == "level0" else world.run_gun_level1
    return play(gun, steps, reload_when_dry=reload_when_dry)


def _rounds_fired(trace: world.GunTrace, gun: Gun, window: int = WINDOW) -> float:
    """The rounds fired in the `window` steps from the first round."""
    first = int(_first_step(trace.clip < gun.magazine))
    return float(gun.magazine - trace.clip[first + window])


def _first_reload(trace: world.GunTrace) -> tuple[int, int]:
    """The step the first reload starts and the step after it ends."""
    start = int(_first_step(trace.kind != NONE))
    return start, start + int(_first_step(trace.kind[start:] == NONE))


def _reload_steps(trace: world.GunTrace) -> float:
    start, end = _first_reload(trace)
    return float(end - start)


def _fire_cycle(level: str) -> float:
    return _rounds_fired(_gun(level, MAGAZINE_GUN), MAGAZINE_GUN)


def _semi_only(level: str) -> float:
    """The rounds a semi-only gun fires in the window from its first round while the trigger stays held."""
    return _rounds_fired(_gun(level, SEMI_GUN), SEMI_GUN)


def _burst(level: str) -> float:
    return _rounds_fired(_gun(level, BURST_GUN), BURST_GUN, 10)


def _magazines(level: str) -> float:
    """The rounds in the spare magazines at the start, and the rounds a first reload takes from them."""
    trace = _gun(level, MAGAZINE_GUN)
    return float(trace.spares[0] * 100 + trace.spares[0] - trace.spares[-1])


def _reload_time(level: str) -> float:
    return _reload_steps(_gun(level, MAGAZINE_GUN))


def _reload_start(level: str) -> float:
    """The steps a gun reloads in 60 when nothing asks, and the rounds it holds at the end."""
    trace = _gun(level, MAGAZINE_GUN, reload_when_dry=False)
    return float((trace.kind != NONE).sum() * 100 + trace.clip[-1])


def _round_by_round_reload(level: str) -> float:
    trace = _gun(level, TUBE_GUN, 90)
    return _reload_steps(trace) * 100 + float(trace.clip[_first_reload(trace)[1]])


def _reload_to_fire_gap(level: str) -> float:
    """The steps from the end of the first reload to the next round."""
    trace = _gun(level, GAP_GUN)
    ended = _first_reload(trace)[1]
    return _first_step(trace.clip[ended:] < trace.clip[ended])


def _count_after_reload(level: str) -> float:
    """The bot's count of its gun minus the rounds in it, at the end of the first reload."""
    trace = _gun(level, MAGAZINE_GUN)
    ended = _first_reload(trace)[1]
    return float(trace.estimate[ended] - trace.clip[ended])


def _lean_standing(level: str) -> float:
    """How far a standing bot holding a right lean moves its shot start from its position."""
    return world.lean_level0(False) if level == "level0" else world.lean_level1(False)


def _lean_crouched(level: str) -> float:
    return world.lean_level0(True) if level == "level0" else world.lean_level1(True)


def _sight(level: str) -> float:
    source = _yard("plain")
    return {"level0": world.sight_level0, "level1": world.sight_level1, "level2": world.sight_level2}[level](source)


def _obscured(kind: str, level: str) -> float:
    """Sight past the obscurant `kind`: one bit for a pair it lets through, one for a pair it hides."""
    source = _yard("plain")
    look = {"level0": world.obscured_level0, "level1": world.obscured_level1, "level2": world.obscured_level2}
    return look[level](source, kind)


def _own_health(health: float, level: str) -> float:
    """The bot's own health as its observation reads it, after it took `100 - health` damage."""
    read = {"level0": world.health_reading_level0, "level1": world.health_reading_level1}
    return (read.get(level) or world.health_reading_level2)(health)


def _rack_wait(level: str) -> float:
    """The steps a spawned gun is ready after its rack time."""
    wait = {"level0": world.rack_wait_level0, "level1": world.rack_wait_level1, "level2": world.rack_wait_level2}
    return wait[level]()


# Rounds at the chest of a standing target. At the rifle's distances a bit under half of the rounds hit, so a wider or a
# narrower error changes the share.
SPREAD_CASE = world.RoundCase("weapon_m4a1", 8000.0, 0.0, True)
AIM_ERROR_CASE = world.RoundCase("weapon_m4a1", 400.0, 2.0, False)
PELLETS_CASE = world.RoundCase("weapon_m590", 600.0, 0.0, True)


def _round_damage(case: world.RoundCase, level: str) -> Samples:
    """The health each of many seeded rounds takes."""
    return world.rounds_level0(case) if level == "level0" else world.rounds_level1(case)


def _round_hits(case: world.RoundCase, level: str) -> Samples:
    """1 for each of many seeded rounds that hits, 0 for each that misses: the damage tables of the levels do not
    count."""
    return (_round_damage(case, level) > 0.0).astype(np.float64)


def _pickup_search(level: str) -> float:
    """Which of the items around a bot that looks along +x its use takes, one bit for each place."""
    found = world.pickup_level0 if level == "level0" else world.pickup_level1
    return float(sum(int(found(offset)) << i for i, offset in enumerate(world.PICKUP_OFFSETS)))


# A random rule gives many seeded samples instead of one number. The means of two worlds may differ by this many
# standard errors of their difference.
STANDARD_ERRORS = 4.0
# Each rule: what is measured in a world, and how far two worlds may differ (in the unit of the measure). A rule of
# samples has no tolerance here: its samples give it.
RULES: dict[str, tuple[Callable[[str], float | Samples], float | None]] = {
    "flat_walk_distance": (_flat_walk, 1.0),
    "side_walk_distance": (_side_walk, 1.0),
    "stair_up_steps": (_stair_up, 0.0),
    "stair_down_steps": (_stair_down, 0.0),
    "drop_damage": (_drop_damage, 0.01),
    "drop_landing_steps": (_drop_landing, 0.0),
    "ladder_height": (_ladder_mounts, 1.0),
    "ladder_climb_steps": (_ladder_climb, 0.0),
    "shot_damage_no_armour": (_shot_bare, 0.01),
    "shot_damage_with_armour": (_shot_armoured, 0.01),
    "shot_damage_far": (_shot_far, 0.01),
    "disc_hit_off_aim": (_hit_two_degrees_off, 0.0),
    "shot_damage_off_chest": (_shot_off_chest, 0.01),
    "shot_damage_from_the_side": (_shot_from_the_side, 0.01),
    "shot_kills_from_full_health": (_shot_kills_from_full_health, 0.01),
    "fire_cycle": (_fire_cycle, 0.0),
    "burst_fire": (_burst, 0.0),
    "semi_only_fire": (_semi_only, 0.0),
    "magazines": (_magazines, 0.0),
    "reload_time": (_reload_time, 0.0),
    "reload_start": (_reload_start, 0.0),
    "round_by_round_reload": (_round_by_round_reload, 0.0),
    "reload_to_fire_gap": (_reload_to_fire_gap, 0.0),
    "ammo_count_after_reload": (_count_after_reload, 0.0),
    "pickup_search": (_pickup_search, 0.0),
    "spawn_rack_wait": (_rack_wait, 0.0),
    "spread_cone": (functools.partial(_round_hits, SPREAD_CASE), None),
    "aim_error": (functools.partial(_round_hits, AIM_ERROR_CASE), None),
    "shotgun_pellets": (functools.partial(_round_damage, PELLETS_CASE), None),
    "recoil_view_climb": (_recoil_climb, 0.3),
    "recoil_aim_punch": (_recoil_punch, 0.0),
    "lean_shot_start_standing": (_lean_standing, 0.01),
    "lean_shot_start_crouched": (_lean_crouched, 0.01),
    "sight": (_sight, 0.0),
    "own_health_unhurt": (functools.partial(_own_health, 100.0), 0.0),
    "own_health_one_point_hurt": (functools.partial(_own_health, 99.0), 0.0),
    "own_health_nearly_dead": (functools.partial(_own_health, 1.0), 0.0),
    "sight_through_smoke": (functools.partial(_obscured, "smoke"), 0.0),
    "sight_through_fire": (functools.partial(_obscured, "fire"), 0.0),
    "sight_fog_at_range": (functools.partial(_obscured, "fog"), 0.0),
}
# Level 2's bots fire and reload by their scripted skills, not on an order to hold the trigger, so the gun rules are
# played in level 0 and level 1 only.
GUN_RULES = (
    "fire_cycle",
    "semi_only_fire",
    "burst_fire",
    "magazines",
    "reload_time",
    "reload_start",
    "round_by_round_reload",
    "reload_to_fire_gap",
    "ammo_count_after_reload",
)
# Level 2 builds its guns with no spread and one pellet, and the ledger does not list it for the aim error.
ROUND_RULES = ("spread_cone", "aim_error", "shotgun_pellets")
# Level 2's bots have no lean: their skills give no lean order.
NO_LEVEL_2 = (
    *GUN_RULES,
    *ROUND_RULES,
    "recoil_view_climb",
    "recoil_aim_punch",
    "disc_hit_off_aim",
    "lean_shot_start_standing",
    "lean_shot_start_crouched",
)

# The cases where a level disagrees with level 0 today, and why. A fix removes its entry.
NO_VIEW = "level 2 has no view: its bots walk at the full speed in every direction"
DISAGREE: dict[tuple[str, Level], str] = {
    ("side_walk_distance", "level2"): NO_VIEW,
    ("shot_damage_far", "level1"): "at 3000 units level 1 takes 39.6 health where level 0 takes 40",
    ("shot_damage_far", "level2"): "at 3000 units level 2 takes 39.6 health where level 0 takes 40",
    (
        "disc_hit_off_aim",
        "level1",
    ): "level 0's hit disc is wider than level 1's silhouette: 2 degrees off hits at 400 units",
    (
        "shotgun_pellets",
        "level1",
    ): "a weapon_m590 round is TUG's 25 pellets of 35 damage at level 0, but 12 of the stock 27 at level 1",
}


def _means(reference: float | Samples, other: float | Samples) -> tuple[float, float, float]:
    """The means of two worlds' samples, and how far they may differ: `STANDARD_ERRORS` of their difference."""
    first, second = np.asarray(reference, np.float64), np.asarray(other, np.float64)
    error = math.sqrt(first.var(ddof=1) / len(first) + second.var(ddof=1) / len(second))
    assert error > 0.0, "every sample is the same, so the samples say nothing about the rule"
    return float(first.mean()), float(second.mean()), STANDARD_ERRORS * error


def _cases() -> list[object]:
    cases: list[object] = []
    for rule in RULES:
        for level in LEVELS:
            if rule in NO_LEVEL_2 and level == "level2":
                continue
            reason = DISAGREE.get((rule, level))
            marks = [pytest.mark.xfail(strict=True, reason=reason)] if reason else []
            cases.append(pytest.param(rule, level, marks=marks, id=f"{rule}-{level}"))
    return cases


@pytest.mark.parametrize(("rule", "level"), _cases())
def test_a_level_gives_the_outcome_level_0_gives_for_the_same_situation(rule: str, level: Level) -> None:
    measure, tolerance = RULES[rule]
    reference, other = measure("level0"), measure(level)
    if tolerance is None:
        reference, other, tolerance = _means(reference, other)
    assert other == pytest.approx(reference, abs=tolerance), f"{rule}: level 0 {reference}, {level} {other}"


@pytest.mark.parametrize("level", ["level0", "level1"])
def test_the_aim_punch_turns_no_round_of_a_learner(level: str) -> None:
    assert _recoil_punch(level) == 0.0


# The rules of how a bot moves, which level 1's scripted team and level 2's scripted defenders obey too.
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


@pytest.mark.parametrize("rule", MOVEMENT_RULES)
def test_level_2s_defender_moves_as_level_0_does(rule: str) -> None:
    measure, tolerance = RULES[rule]
    reference, other = measure("level0"), measure("level2_defender")
    assert other == pytest.approx(reference, abs=tolerance), f"{rule}: level 0 {reference}, defender {other}"


PITCH_LIMIT = 89.0


@pytest.mark.parametrize("level", ["level0", "level1"])
def test_a_long_look_up_stops_at_the_pitch_limit(level: str) -> None:
    """Level 2 has no view: its bots go from skills to `command` to the batch with no level 0 hook, so no case."""
    pitch = world.pitch_level0() if level == "level0" else world.pitch_level1()
    assert pitch == pytest.approx(PITCH_LIMIT, abs=0.01)


@pytest.mark.parametrize("kind", ["smoke", "fire", "fog"])
@pytest.mark.parametrize("level", ["level0", "level1", "level2"])
def test_smoke_fire_and_fog_hide_the_far_pair_and_let_the_open_pair_through(kind: str, level: str) -> None:
    """The open pair is seen (bit 0) and the pair past the obscurant is not (bit 1), at every level."""
    assert _obscured(kind, level) == 1.0
