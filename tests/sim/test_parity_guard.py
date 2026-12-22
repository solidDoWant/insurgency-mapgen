"""The same situation in level 0, level 1 and level 2 gives the same outcome.

One learner and one enemy on a small map built in code: the same start, the same goal and the same order in level 0's
environment, in level 1's world (`JaxBatch` with `Level0Hook`) and in level 2's world (`Level2Env`). Each rule is
its own case for each of the two upper levels, with level 0 as the reference. A case where an upper level disagrees
today is `xfail(strict=True)`: the change that makes the worlds agree makes the case pass, so it must
remove the marker.

The tables of all rules are here. `OTHER_FILES` names the files that play a part of them (`test_parity_*.py`)."""

from __future__ import annotations

import functools
import math
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pytest

from mapgen.sim.hullfield import CELL, HULL_HALF_WIDTH
from mapgen.sim.jaxguns import NONE
from mapgen.sim.movement import RUN_SPEED, SPRINT_SPEED
from mapgen.sim.regions import RegionSource
from tests.sim import parity_puppets as puppets
from tests.sim import parity_world as world
from tests.sim.parity_world import Point, Trace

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
    return world.yard(ladder=kind == "ladder", wall=kind == "wall")


def _across(level: str, source: RegionSource, start: Point, target: Point, steps: int) -> Trace:
    if level == "level0_across":
        return world.run_level0(source, start, target, steps, across=True)
    if level == "level2_across":
        return world.run_level2_across(world.yard(sees=True), start, target, steps)
    return world.run_level1_across(source, start, target, steps)


@functools.cache
def _trace(kind: str, level: str, start: Point, goal: Point, steps: int) -> Trace:
    source = _yard(kind)
    target = world.center_of(source, goal)
    if level == "level0":
        return world.run_level0(source, start, target, steps)
    if level == "level1":
        return world.run_level1(source, start, target, steps)
    if level.endswith("_across"):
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


def _recoil_corrected(ticks: int, level: str) -> float:
    """How far off the level line, on average, the rounds of a learner that corrects the pitch it reads leave."""
    off = world.corrected_level0(ticks) if level == "level0" else world.corrected_level1(ticks)
    assert len(off) >= 8
    return float(np.abs(off[1:9]).mean())


def _recoil_crouched(level: str) -> float:
    """The kick of a round fired crouched, as a share of the same round's standing."""
    return world.kick_share(level, "crouch")


def _recoil_prone(level: str) -> float:
    return world.kick_share(level, "prone")


def _first_step(mask: np.ndarray) -> float:
    return float(np.argmax(mask)) if mask.any() else float(len(mask))


def _flat_walk(level: str) -> float:
    """The flat distance walked in one second on a flat floor."""
    trace = _trace("flat", level, FLAT_START, FLAT_GOAL, 12)
    return float(np.linalg.norm(trace.positions[9, :2] - np.asarray(FLAT_START[:2])))


def _wall_walk(level: str) -> float:
    """How far a bot gets in two seconds towards a goal behind a wall."""
    trace = _trace("wall", level, FLAT_START, FLAT_GOAL, 20)
    reached = float(trace.positions[:, 1].max())
    # The field stops a hull to within one of its cells.
    assert reached <= world.WALL - HULL_HALF_WIDTH + CELL, "the bot is in the wall"
    return reached


def _side_walk(level: str) -> float:
    """The flat distance walked in one second by a bot that owns its view and keeps it at a right angle to its walk."""
    trace = _trace("flat", "level0_across" if level == "level0" else level + "_across", FLAT_START, FLAT_GOAL, 12)
    return float(np.linalg.norm(trace.positions[9, :2] - np.asarray(FLAT_START[:2])))


# Told to stand up again after 0.4 s, a bot still has to wait until the game lets it leave prone.
GAITS = {
    "sprint": world.Gait(SPRINT_SPEED),
    "crawl": world.Gait(RUN_SPEED, prone_for=60.0),
    "rise": world.Gait(RUN_SPEED, prone_for=0.4),
    "prone_fire": world.Gait(RUN_SPEED, prone_for=60.0, fire=True),
}
GAIT_GOAL: Point = (192.0, 288.0, 0.0)


def _gait(name: str, steps: int, level: str, *, roof: bool = False) -> float:
    """The flat distance that a bot of `GAITS` comes in `steps` steps, under a low ceiling with `roof`."""
    source = world.yard(roof=roof)
    goal = world.center_of(source, GAIT_GOAL)
    run = world.run_level0 if level == "level0" else world.run_level1_gait
    return run(source, FLAT_START, goal, steps, gait=GAITS[name]).walked(FLAT_START)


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


def _landing_view(level: str) -> float:
    """The degrees that the landing below the plateau throws the view of the learner up."""
    play = world.landing_view_level0 if level == "level0" else world.landing_view_level1
    return play(PLATEAU_START, FLOOR, 40)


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
    """1 when a round 2 degrees to the side of the aim point at 400 units takes health, else 0."""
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


WINDOW = 8  # steps after the first round, in which the rounds fired are counted


def _puppets(level: str) -> puppets.Puppets:
    return puppets.level0() if level == "level0" else puppets.level1()


def _gun(level: str, puppet: str) -> puppets.Puppets:
    """The gun of `puppet` in a world. Level 1's bot sees its enemy a little after the start, so each measure begins at
    its own first round."""
    return _puppets(level).of(puppet)


def _rounds_fired(trace: puppets.Puppets, window: int = WINDOW) -> float:
    """The rounds fired in the `window` steps from the first round."""
    first = int(_first_step(trace.clip < trace.clip[0]))
    return float(trace.clip[0] - trace.clip[first + window])


def _first_reload(trace: puppets.Puppets) -> tuple[int, int]:
    """The step the first reload starts and the step after it ends."""
    start = int(_first_step(trace.kind != NONE))
    return start, start + int(_first_step(trace.kind[start:] == NONE))


def _reload_steps(trace: puppets.Puppets) -> float:
    start, end = _first_reload(trace)
    return float(end - start)


def _fire_cycle(level: str) -> float:
    return _rounds_fired(_gun(level, "magazine"))


def _semi_only(level: str) -> float:
    """The rounds a semi-only gun fires in the window from its first round while the trigger stays held."""
    return _rounds_fired(_gun(level, "semi"))


def _burst(level: str) -> float:
    return _rounds_fired(_gun(level, "burst"), 10)


def _magazines(level: str) -> float:
    """The rounds in the spare magazines at the start, and the rounds the first reload takes from them."""
    trace = _gun(level, "magazine")
    return float(trace.spares[0] * 100 + trace.spares[0] - trace.spares[_first_reload(trace)[1]])


def _reload_time(level: str) -> float:
    return _reload_steps(_gun(level, "magazine"))


def _reload_start(level: str) -> float:
    """The steps a gun reloads when nothing asks, and the rounds it holds at the end."""
    trace = _gun(level, "never_reloads")
    return float((trace.kind != NONE).sum() * 100 + trace.clip[-1])


def _round_by_round_reload(level: str) -> float:
    trace = _gun(level, "tube")
    return _reload_steps(trace) * 100 + float(trace.clip[_first_reload(trace)[1]])


def _reload_to_fire_gap(level: str) -> float:
    """The steps from the end of the first reload to the next round."""
    trace = _gun(level, "gap")
    ended = _first_reload(trace)[1]
    return _first_step(trace.clip[ended:] < trace.clip[ended])


def _count_after_reload(level: str) -> float:
    """The bot's count of its gun minus the rounds in it, at the end of the first reload."""
    trace = _gun(level, "magazine")
    ended = _first_reload(trace)[1]
    return float(trace.estimate[ended] - trace.clip[ended])


def recoil_climb(level: str) -> Samples:
    """The degrees that the view of each bot climbs for each round of a whole magazine, with no turn asked."""
    sprays = [_gun(level, name) for name in puppets.SPRAYS]
    return np.asarray([(t.pitch[-1] - t.pitch[0]) / (t.clip[0] - t.clip[-1]) for t in sprays])


def _recoil_punch(level: str) -> float:
    """The most degrees that the aim punch turns a round of a bot up while it empties a magazine."""
    return float(max(np.abs(_gun(level, name).punch).max() for name in puppets.SPRAYS))


def _lean_standing(level: str) -> float:
    """How far a standing bot holding a right lean moves its shot start from its position."""
    return float(_gun(level, "leaning").leaned[-1])


def _lean_crouched(level: str) -> float:
    return float(_gun(level, "leaning_crouched").leaned[-1])


def _sight(level: str) -> float:
    source = _yard("plain")
    return {"level0": world.sight_level0, "level1": world.sight_level1, "level2": world.sight_level2}[level](source)


def _sight_door(level: str) -> float:
    """Sight through a closed door that a player can open (no), and past it (yes)."""
    look = {"level0": world.sight_level0, "level1": world.sight_level1, "level2": world.sight_level2}
    return look[level](world.door_yard(), world.DOOR_PAIRS)


def _sight_same_area(level: str) -> float:
    look = {"level0": world.sight_level0, "level1": world.sight_level1, "level2": world.sight_level2}
    seen = look[level](_yard("plain"), world.SAME_AREA_PAIRS)
    assert seen == 1.0, f"{level}: two bots in the open in one area do not see each other"
    return seen


@functools.cache
def obscured(kind: str, level: str) -> float:
    """Sight past the obscurant `kind`: one bit for a pair it lets through, one for a pair it hides."""
    source = _yard("plain")
    look = {"level0": world.obscured_level0, "level1": world.obscured_level1, "level2": world.obscured_level2}
    return look[level](source, kind)


def _own_health(health: float, level: str) -> float:
    """The bot's own health as its observation reads it, after it took `100 - health` damage."""
    read = {"level0": world.health_reading_level0, "level1": world.health_reading_level1}
    return (read.get(level) or world.health_reading_level2)(health)


def _rack_wait(level: str) -> float:
    """The rack time of the same spawned gun in seconds, plus 100 for each step the gun is ready after it."""
    if level == "level2":
        return world.rack_wait_level2()
    trace = _gun(level, "spawned")
    waits = iter(trace.wait[1:])
    return world.rack_measure(float(trace.wait[0]), lambda: float(next(waits)))


# Rounds at the chest of a standing target. At the rifle's distances a bit under half of the rounds hit, so a wider or a
# narrower error changes the share.
SPREAD_CASE = world.RoundCase("weapon_m4a1", 8000.0, 0.0, True)
AIM_ERROR_CASE = world.RoundCase("weapon_m4a1", 400.0, 2.0, False)
# Two rounds in one step: each lands on its own.
BURST_CASE = SPREAD_CASE._replace(rounds=2)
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
    "wall_walk_distance": (_wall_walk, 1.0),
    "side_walk_distance": (_side_walk, 1.0),
    "sprint_distance": (functools.partial(_gait, "sprint", 10), 1.0),
    "crawl_distance": (functools.partial(_gait, "crawl", 15), 1.0),
    "prone_rise_distance": (functools.partial(_gait, "rise", 25), 1.0),
    "prone_fire_distance": (functools.partial(_gait, "prone_fire", 15), 1.0),
    "low_ceiling_distance": (functools.partial(_gait, "rise", 30, roof=True), 1.0),
    "stair_up_steps": (_stair_up, 0.0),
    "stair_down_steps": (_stair_down, 0.0),
    "drop_damage": (_drop_damage, 0.01),
    "drop_landing_steps": (_drop_landing, 0.0),
    "landing_view": (_landing_view, 0.01),
    "ladder_height": (_ladder_mounts, 1.0),
    "ladder_climb_steps": (_ladder_climb, 0.0),
    "shot_damage_no_armour": (_shot_bare, 0.01),
    "shot_damage_with_armour": (_shot_armoured, 0.01),
    "shot_damage_far": (_shot_far, 0.01),
    "hit_off_aim": (_hit_two_degrees_off, 0.0),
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
    "spawn_rack_wait": (_rack_wait, 1e-5),
    "spread_cone": (functools.partial(_round_hits, SPREAD_CASE), None),
    "aim_error": (functools.partial(_round_hits, AIM_ERROR_CASE), None),
    "rounds_in_one_step": (functools.partial(_round_damage, BURST_CASE), None),
    "shotgun_pellets": (functools.partial(_round_damage, PELLETS_CASE), None),
    "recoil_view_climb": (recoil_climb, None),
    "recoil_corrected_6_ticks": (functools.partial(_recoil_corrected, 6), 0.05),
    "recoil_corrected_13_ticks": (functools.partial(_recoil_corrected, 13), 0.05),
    "recoil_crouched": (_recoil_crouched, 0.001),
    "recoil_prone": (_recoil_prone, 0.001),
    "recoil_aim_punch": (_recoil_punch, 0.0),
    "lean_shot_start_standing": (_lean_standing, 0.01),
    "lean_shot_start_crouched": (_lean_crouched, 0.01),
    "sight": (_sight, 0.0),
    "sight_closed_door": (_sight_door, 0.0),
    "sight_same_area": (_sight_same_area, 0.0),
    "own_health_unhurt": (functools.partial(_own_health, 100.0), 0.0),
    "own_health_one_point_hurt": (functools.partial(_own_health, 99.0), 0.0),
    "own_health_nearly_dead": (functools.partial(_own_health, 1.0), 0.0),
    "sight_through_smoke": (functools.partial(obscured, "smoke"), 0.0),
    "sight_through_fire": (functools.partial(obscured, "fire"), 0.0),
    "sight_fog_at_range": (functools.partial(obscured, "fog"), 0.0),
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
# Level 2 fires through level 1's engagement (`JaxEngagement`), so its cases would play the same code again.
ROUND_RULES = ("spread_cone", "aim_error", "rounds_in_one_step", "shotgun_pellets")
# Level 2's bots get no sprint and no prone order from their skills.
GAIT_RULES = (
    "sprint_distance",
    "crawl_distance",
    "prone_rise_distance",
    "prone_fire_distance",
    "low_ceiling_distance",
)
# Level 2's bots have no lean: their skills give no lean order.
NO_LEVEL_2 = (
    *GAIT_RULES,
    *GUN_RULES,
    *ROUND_RULES,
    # Level 2's bots read no view.
    "landing_view",
    "recoil_view_climb",
    "recoil_corrected_6_ticks",
    "recoil_corrected_13_ticks",
    "recoil_crouched",
    "recoil_prone",
    "recoil_aim_punch",
    "lean_shot_start_standing",
    "lean_shot_start_crouched",
)

# The cases where a level disagrees with level 0 today, and why. A fix removes its entry.
DISAGREE: dict[tuple[str, Level], str] = {}


def test_a_shot_case_names_both_guns_when_a_level_fires_another_one(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(world, "SHOT_WEAPON", "weapon_akm")
    with pytest.raises(AssertionError, match=r"weapon_mp5.*weapon_akm"):
        _shot_far("level1")


def _means(reference: float | Samples, other: float | Samples) -> tuple[float, float, float]:
    """The means of two worlds' samples, and how far they may differ: `STANDARD_ERRORS` of their difference."""
    first, second = np.asarray(reference, np.float64), np.asarray(other, np.float64)
    error = math.sqrt(first.var(ddof=1) / len(first) + second.var(ddof=1) / len(second))
    assert error > 0.0, "every sample is the same, so the samples say nothing about the rule"
    return float(first.mean()), float(second.mean()), STANDARD_ERRORS * error


# The rules by the file that plays them. The files run in parallel, and each keeps the worlds of its rules only.
MOVE_RULES = (
    "flat_walk_distance",
    "wall_walk_distance",
    "side_walk_distance",
    "stair_up_steps",
    "stair_down_steps",
    "drop_damage",
    "drop_landing_steps",
    "ladder_height",
    "ladder_climb_steps",
)
PUPPET_RULES = (
    *GUN_RULES,
    "spawn_rack_wait",
    "recoil_view_climb",
    "recoil_crouched",
    "recoil_prone",
    "recoil_aim_punch",
    "lean_shot_start_standing",
    "lean_shot_start_crouched",
)
SIGHT_RULES = (
    "sight",
    "sight_closed_door",
    "sight_through_smoke",
    "sight_through_fire",
    "sight_fog_at_range",
    "own_health_unhurt",
    "own_health_one_point_hurt",
    "own_health_nearly_dead",
)
OTHER_FILES: dict[str, tuple[str, ...]] = {
    "test_parity_moves.py": MOVE_RULES,
    "test_parity_puppets.py": PUPPET_RULES,
    "test_parity_sight.py": SIGHT_RULES,
}
# The rest is played here.
RULES_HERE = tuple(rule for rule in RULES if not any(rule in rules for rules in OTHER_FILES.values()))


def cases(rules: Iterable[str]) -> list[object]:
    """A test case for each of `rules` at each level that plays it."""
    found: list[object] = []
    for rule in rules:
        for level in LEVELS:
            if rule in NO_LEVEL_2 and level == "level2":
                continue
            reason = DISAGREE.get((rule, level))
            marks = [pytest.mark.xfail(strict=True, reason=reason)] if reason else []
            found.append(pytest.param(rule, level, marks=marks, id=f"{rule}-{level}"))
    return found


@functools.cache
def _reference(rule: str) -> float | Samples:
    """Level 0's outcome of `rule`, measured once for all the cases that compare with it."""
    return RULES[rule][0]("level0")


def check(rule: str, level: str) -> None:
    """Fail when `level` gives another outcome than level 0 for the situation of `rule`."""
    measure, tolerance = RULES[rule]
    reference, other = _reference(rule), measure(level)
    if tolerance is None:
        reference, other, tolerance = _means(reference, other)
    assert other == pytest.approx(reference, abs=tolerance), f"{rule}: level 0 {reference}, {level} {other}"


@pytest.mark.parametrize(("rule", "level"), cases(RULES_HERE))
def test_a_level_gives_the_outcome_level_0_gives_for_the_same_situation(rule: str, level: str) -> None:
    check(rule, level)


def test_each_rule_is_played_by_exactly_one_file_that_exists() -> None:
    elsewhere = [rule for rules in OTHER_FILES.values() for rule in rules]
    assert sorted([*elsewhere, *RULES_HERE]) == sorted(RULES)
    for name in OTHER_FILES:
        assert "cases(" in (Path(__file__).parent / name).read_text(encoding="utf-8"), name
