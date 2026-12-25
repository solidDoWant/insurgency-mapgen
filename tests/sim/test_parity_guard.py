"""The same situation in level 0, level 1 and level 2 gives the same outcome.

One learner and one enemy on a small map built in code: the same start, the same goal and the same order in level 0's
environment, in level 1's world (`JaxBatch` with `Level0Hook`) and in level 2's world (`Level2Env`). Each rule is
its own case for each of the two upper levels, with level 0 as the reference. A case where an upper level disagrees
today is `xfail(strict=True)`: the change that makes the worlds agree makes the case pass, so it must
remove the marker.

The tables of the rules are here, and in the modules `parity_cases_NAME.py`, which `CASE_MODULES` collects.
`OTHER_FILES` names the files that play a part of them (`test_parity_*.py`).

A module `parity_cases_NAME.py` has a table `RULES` as the one here, `NO_LEVEL_0` (the rules that level 0 does not play)
and `NO_LEVEL_2` (the rules that level 2 does not play, and why). It imports nothing from this file. A file of its
own, `test_parity_cases_NAME.py`, plays its cases."""

from __future__ import annotations

import contextlib
import functools
import importlib
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pytest

from mapgen.sim import jaxdrops, jaxguns
from mapgen.sim.hullfield import CELL, HULL_HALF_WIDTH
from mapgen.sim.mapkeys import with_hurts
from mapgen.sim.movement import RUN_SPEED, SPRINT_SPEED
from mapgen.sim.regions import RegionSource
from mapgen.sim.spawnpoints import HurtVolume
from tests.sim import parity_course as course
from tests.sim import parity_orders as orders
from tests.sim import parity_puppets as puppets
from tests.sim import parity_squads as squads
from tests.sim import parity_world as world
from tests.sim import test_live_grenades as live
from tests.sim.parity_world import Point, Trace

Level = Literal["level1", "level2"]
Samples = np.ndarray[Any, Any]
LEVELS: tuple[Level, ...] = ("level1", "level2")
ARRIVED = 2.0  # units from the goal that count as there


@functools.cache
def _yard() -> RegionSource:
    return world.yard()


def _steps_to_arrive(level: str, route: str) -> float:
    """The first step at which the walker is within `ARRIVED` of its goal in the plane; one past the last when never."""
    gap = np.linalg.norm(course.of(level)[route].positions[:, :2] - np.asarray(course.ROUTES[route].goal[:2]), axis=-1)
    return _first_step(gap <= ARRIVED)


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


def _recoil_sights(level: str) -> float:
    """The kick of a round fired with the sights up, as a share of the same round's from the hip."""
    return world.kick_share(level, "sights")


def _recoil_tired(level: str) -> float:
    """The kick of a round fired with an empty stamina bar, as a share of the same round's with a full one."""
    return world.kick_share(level, world.TIRED)


def _first_step(mask: np.ndarray) -> float:
    return float(np.argmax(mask)) if mask.any() else float(len(mask))


def _walked(level: str, route: str, steps: int = 10) -> float:
    """The flat distance from the start of `route` after `steps` steps (a second)."""
    start = np.asarray(course.ROUTES[route].start[:2])
    return float(np.linalg.norm(course.of(level)[route].positions[steps - 1, :2] - start))


def _flat_walk(level: str) -> float:
    """The flat distance walked in the first second on a flat floor."""
    return _walked(level, "flat")


def _wall_walk(level: str) -> float:
    """How far a bot gets in two seconds towards a goal behind a wall."""
    reached = course.farthest(level, "tall_wall", 20)
    # The field stops a hull to within one of its cells.
    assert reached <= course.TO_TALL_WALL - HULL_HALF_WIDTH + CELL, "the bot is in the wall"
    return reached


def _window_throw(level: str) -> float:
    """How far (x) a frag thrown at a window goes with the window whole, plus 1000 times how far with it broken."""
    whole, through = (float(t.blast[0]) for t in squads.window_throw(level))
    assert world.WINDOW.maxs[0] < whole < through - 20.0
    return whole + 1000.0 * round(through)


def _window_walk(level: str) -> float:
    """How far a bot gets at a window in the only doorway of a wall, plus 1000 times how far it gets in as many steps
    when the window is broken, in steps of a cell (levels differ by less in what they reach in a step)."""
    whole = world.window_walk(level, broken=False)
    through = world.window_walk(level, broken=True)
    assert whole < world.WINDOW.mins[0] < world.WINDOW.maxs[0] < through
    return whole + 1000.0 * round(through / (4 * CELL))


def _sight_board(level: str) -> float:
    """Who sees whom past a whole board and past the wall beside it, plus 100 times the same with the board broken."""
    return world.board_sight(level, broken=False) + 100.0 * world.board_sight(level, broken=True)


def _wade(route: str, level: str) -> float:
    """The flat distance walked in the first second on a flat floor under water, along `route`."""
    return _walked(level, route)


def _run(level: str) -> Callable[[RegionSource, Point, Point, int], Trace]:
    """How the bot of `level` walks on a map of its own."""
    return {
        "level0": world.run_level0,
        "level1": world.run_level1,
        "level1_opponent": world.run_level1_opponent,
        "level2": world.run_level2,
        "level2_defender": functools.partial(world.run_level2, side="defend"),
    }[level]


def _drowning(level: str) -> float:
    """The health lost in 13.5 seconds under water far over the head of a bot."""
    source = world.flooded(world.yard(), 300.0)
    goal = world.center_of(source, (FLAT_START[0], 2 * world.SPACING, 0.0))
    # A map of its own: a walk this long on the map of the other walks would end a round of level 2 by capture.
    return float(_run(level)(source, FLAT_START, goal, 135).lost[-1])


def _wire(level: str) -> float:
    """The health lost in 1.2 seconds by a bot that walks in barbed wire."""
    source = world.yard()
    goal = world.center_of(source, (FLAT_START[0], 2 * world.SPACING, 0.0))
    side = 2.0 * world.SIDE * world.SPACING
    wire = tuple(
        (nx, ny, nz, far)
        for (nx, ny, nz), far in zip(
            ((1.0, 0.0, 0.0), (-1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, 1.0), (0.0, 0.0, -1.0)),
            (side, side, side, side, 40.0, 20.0),
            strict=True,
        )
    )
    source = RegionSource(with_hurts(source.sim, (HurtVolume(15.0, (wire,)),)), source.mesh)
    return float(_run(level)(source, FLAT_START, goal, 12).lost[-1])


def _side_walk(level: str) -> float:
    """The flat distance walked in one second by a bot that owns its view and keeps it at a right angle to its walk."""
    if level == "level2":
        # A bot of level 2 looks at the enemy it sees, so its walk leads past one.
        start, goal = (2 * world.SPACING, 0.0, 0.0), (2 * world.SPACING, 2 * world.SPACING, 0.0)
        walk = world.run_level2_across(world.yard(sees=True), start, goal, 12)
        walk = course.from_first_move("across", start, walk)
        return float(np.linalg.norm(walk.positions[9, :2] - np.asarray(start[:2])))
    return _walked(level, "across")


FLAT_START: Point = (192.0, 0.0, 0.0)
FLOOR: Point = (192.0, 0.0, 0.0)
PLATEAU_START: Point = (96.0, 0.0, world.PLATEAU)
# What a hit in the leg leaves of the top speed.
LEG_FACTOR = 0.2
# Told to stand up again after 0.4 s, a bot still has to wait until the game lets it leave prone.
GAITS = {
    "sprint": world.Gait(SPRINT_SPEED),
    "crawl": world.Gait(RUN_SPEED, prone_for=60.0),
    "rise": world.Gait(RUN_SPEED, prone_for=0.4),
    "prone_fire": world.Gait(RUN_SPEED, prone_for=60.0, fire=True),
    "slide": world.Gait(SPRINT_SPEED, slide=True),
    "reload": world.Gait(RUN_SPEED, reload=True),
    "reload_in_sprint": world.Gait(SPRINT_SPEED, reload=True),
    "leg_hit": world.Gait(RUN_SPEED, slowed=LEG_FACTOR),
}
GAIT_GOAL: Point = (192.0, 288.0, 0.0)


def _gait(name: str, steps: int, level: str, *, roof: bool = False) -> float:
    """The flat distance that a bot of `GAITS` comes in `steps` steps, under a low ceiling with `roof`."""
    source = world.yard(roof=roof)
    goal = world.center_of(source, GAIT_GOAL)
    if level == "level2":
        assert GAITS[name].speed == RUN_SPEED, "level 2's skills give no other order"
        return world.run_level2(source, FLAT_START, goal, steps, slowed=GAITS[name].slowed).walked(FLAT_START)
    run = world.run_level0 if level == "level0" else world.run_level1_gait
    return run(source, FLAT_START, goal, steps, gait=GAITS[name]).walked(FLAT_START)


def _slide_up(level: str) -> float:
    """The flat distance of a slide that runs into a flight of steps, which ends it."""
    source = world.yard(stairs=True)
    goal = world.center_of(source, (world.SPACING, 0.0, world.PLATEAU))
    run = world.run_level0 if level == "level0" else world.run_level1_gait
    return run(source, FLAT_START, goal, 8, gait=GAITS["slide"]).walked(FLAT_START)


def _slide_window(level: str) -> float:
    """How far a slide at a whole window in the only doorway of a wall gets: it breaks it and goes on."""
    reached = world.window_slide(level, GAITS["slide"])
    assert reached > world.WINDOW.maxs[0] + 17.0, f"{level}: the slide ends at the window, at {reached:.0f}"
    return reached


def _stair_up(level: str) -> float:
    """The steps to walk up a flight of steps to the plateau."""
    return _steps_to_arrive(level, "stairs_up")


def _stair_down(level: str) -> float:
    return _steps_to_arrive(level, "stairs_down")


def _drop_damage(level: str) -> float:
    """The health lost walking off the plateau."""
    return float(course.of(level)["drop"].lost[-1])


def _drop_landing(level: str) -> float:
    """The steps from the start to standing on the floor below the plateau."""
    return _first_step(course.of(level)["drop"].positions[:, 2] <= 1.0)


def _landing_view(level: str) -> float:
    """The degrees that the landing below the plateau throws the view of the learner down."""
    play = world.landing_view_level0 if level == "level0" else world.landing_view_level1
    return play(PLATEAU_START, FLOOR, 40)


def _drop_drift(level: str) -> float:
    """How far past its goal, just under the plateau, the learner lands: nothing in the air stops it there."""
    source = world.yard()
    places = _run(level)(source, PLATEAU_START, world.center_of(source, FLOOR), 40).positions
    return float(places[int(np.argmax(places[:, 2] <= 1.0)), 0]) - FLOOR[0]


def _ladder_mounts(level: str) -> float:
    """The height up a ladder 7.5 s after the first move: the walker falls off its top and climbs it again."""
    return float(course.of(level)["ladder"].positions[74, 2])


def _ladder_not_looked_at(level: str) -> float:
    """The height reached by a bot that walks at the ladder and looks at a right angle to it: it does not get on."""
    return float(course.of(level)["ladder_aside"].positions[:40, 2].max())


def _ladder_climb(level: str) -> float:
    """The steps until the learner stands at the top of the ladder."""
    return _first_step(course.of(level)["ladder"].positions[:, 2] >= world.PLATEAU - 1.0)


def _step_height(level: str) -> float:
    """The height reached where a step of 18 units is in the way, plus 100 times that for a step of 19 units."""
    low, high = course.of(level)["low_step"], course.of(level)["high_step"]
    assert np.abs(high.positions[-1, 0] - course.ROUTES["high_step"].start[0]) > 10.0, "it walked to the step"
    return low.height() + 100.0 * high.height()


def _wall_slide(level: str) -> float:
    """How far a bot gets along its lane that a slanted wall crosses. It slides along the wall and past its end."""
    reached = course.progress(level, "slanted_wall")
    assert reached > 150.0, f"{level}: the bot is held at the wall, {reached:.0f} units from its start"
    return reached


def _shot(level: str, armour: str, yaw: float) -> float:
    return _shot_at(level, armour, yaw, world.SHOT_DISTANCE)


def _shot_at(level: str, armour: str, yaw: float, distance: float) -> float:
    shot = {"level0": world.shot_level0, "level1": world.shot_level1, "level2": world.shot_level2}[level]
    return shot(armour, yaw, distance)


def _shot_bare(level: str) -> float:
    """The health a round 0.6 degrees off the chest takes from a target in no armour."""
    return _shot(level, "none", world.SHOT_YAW_DEGREES)


def _shot_behind(level: str) -> float:
    """The health a round takes from a target in no armour straight ahead. The same target behind the shooter, or just
    behind its shoulder, loses nothing."""
    for yaw in (91.0, 180.0):
        behind = _shot(level, "none", yaw)
        assert behind == 0.0, f"{level}: a round takes {behind} health from a player {yaw} degrees off the shot"
    ahead = _shot(level, "none", 0.0)
    assert ahead > 0.0, f"{level}: the round misses the target straight ahead"
    return ahead


def _shot_armoured(level: str) -> float:
    """The health a round on the chest takes from a target in light armour."""
    return _shot(level, "sec_light_armor", 0.0)


def _hit_two_degrees_off(level: str) -> float:
    """1 when a round 2 degrees to the side of the aim point at 400 units takes health, else 0."""
    return float(_shot_at(level, "none", 2.0, world.SHOT_DISTANCE) > 0.0)


def _shot_far(level: str) -> float:
    """The health a round on the chest takes from a target in light armour 3000 units away."""
    return _shot_at(level, "sec_light_armor", 0.0, 3000.0)


WALL_FACTOR = {
    "level0": world.wall_factor_level0,
    "level1": world.wall_factor_level1,
    "level2": world.wall_factor_level2,
}


def _shot_through_sheet(level: str) -> float:
    """The same share behind an upright sheet of terrain, which has no thickness of its own: it never lets a round
    through unhurt."""
    kept = WALL_FACTOR[level](world.walled_yard(0.0))
    assert kept < 0.5
    return kept


def _shot_through(level: str, *, glass: bool = False) -> float:
    """The share of its damage that a rifle's round keeps behind a wall 4 units thick, half a cell of the hull field. It
    is neither all nor nothing."""
    kept = WALL_FACTOR[level](world.walled_yard(4.0, glass=glass))
    assert 0.0 < kept < 1.0
    return kept


def _shot_through_pane(level: str) -> float:
    """The same share behind a window as thick, for the round that breaks it, plus 10 times that of a later one."""
    first, later = (world.pane_factor(level, broken=broken) for broken in (False, True))
    assert 0.0 < first < 1.0
    assert later == 1.0
    return first + 10.0 * later


def _shot_off_chest(level: str) -> float:
    """The health a round 1 degree off the chest takes from a target in light armour: it lands on another hit group."""
    return _shot(level, "sec_light_armor", 1.0)


def _shot_from_the_side(level: str) -> float:
    """The health a round 1.4 degrees off the aim point takes from a target in light armour that stands with its left
    side to the shooter. From the front, and on the other side of the aim point, the round takes another value."""
    shot = {"level0": world.side_shot_level0, "level1": world.side_shot_level1, "level2": world.side_shot_level2}[level]
    return shot(1.4, "sec_light_armor")


def _knife_swing(level: str) -> float:
    """The health that one swing of a knife takes from the front plus that from behind. Levels 1 and 2 share the
    fight."""
    from tests.sim import knife_scenes  # noqa: PLC0415

    return knife_scenes.swing_damage_level0() if level == "level0" else knife_scenes.swing_damage_level1()


def _knife_charge(level: str) -> float:
    """The health that a bot with an empty gun takes with the first swing of its knife, after it drew it and ran to its
    enemy: a scripted bot of level 1, a bot of the server at level 2."""
    from tests.sim import knife_scenes  # noqa: PLC0415

    return knife_scenes.first_cut("scripted" if level == "level1" else "stock")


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


def _fired_under_water(level: str) -> float:
    """The rounds that leave the gun of a bot that holds the trigger in 9 seconds with the eyes far under water."""
    play = puppets.level0 if level == "level0" else puppets.level1
    clip = play(300.0).of("never_reloads").clip
    assert _rounds_fired(_gun(level, "never_reloads"), 1) > 0.0, "the same bot fires on dry land"
    return float(clip[0] - clip[-1])


def _first_reload(trace: puppets.Puppets) -> tuple[int, int]:
    """The step the first reload starts and the step after it ends."""
    start = int(_first_step(trace.kind != jaxguns.NONE))
    return start, start + int(_first_step(trace.kind[start:] == jaxguns.NONE))


def _reload_steps(trace: puppets.Puppets) -> float:
    start, end = _first_reload(trace)
    return float(end - start)


def _fire_cycle(level: str) -> float:
    return _rounds_fired(_gun(level, "magazine"))


def _blind_fire(level: str) -> float:
    """The rounds a gun fires at the sky in the window from its first round, with the trigger held and no enemy in
    view."""
    return _rounds_fired(_gun(level, "at_the_sky"))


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
    return float((trace.kind != jaxguns.NONE).sum() * 100 + trace.clip[-1])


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


def _lean_moving(level: str) -> float:
    """How far a walking bot holding a right lean moves its shot start: less than a standing one."""
    leaned = float(_gun(level, "leaning_on_the_move").leaned[-1])
    assert 0.0 < leaned < 0.7 * _lean_standing(level), "the lean of a walking bot is not the shorter one"
    return leaned


def _lean_waits(level: str) -> float:
    """The steps that a lean waits when the bot goes into a crouch at the same time, after the same bot standing."""
    crouched, standing = (_first_step(_gun(level, name).leaned > 0.01) for name in ("leaning_crouched", "leaning"))
    waits = int(crouched) - int(standing)
    assert waits > 0, "the change into the crouch did not hold the lean back"
    return float(waits)


def _sight(level: str) -> float:
    source = _yard()
    return {"level0": world.sight_level0, "level1": world.sight_level1, "level2": world.sight_level2}[level](source)


def _sight_door(level: str) -> float:
    """Sight through a closed door that a player can open (no), and past it (yes)."""
    look = {"level0": world.sight_level0, "level1": world.sight_level1, "level2": world.sight_level2}
    return look[level](world.door_yard(), world.DOOR_PAIRS)


def _sight_same_area(level: str) -> float:
    look = {"level0": world.sight_level0, "level1": world.sight_level1, "level2": world.sight_level2}
    seen = look[level](_yard(), world.SAME_AREA_PAIRS)
    assert seen == 1.0, f"{level}: two bots in the open in one area do not see each other"
    return seen


@functools.cache
def obscured(kind: str, level: str) -> float:
    """Sight past the obscurant `kind`: one bit for a pair it lets through, one for a pair it hides."""
    source = world.lit(_yard()) if kind == "darkness" else _yard()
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


def _lanes(level: str, *names: str) -> float:
    """The units that the walkers of these lanes get along them, plus 1000, 2000, 4000... for each lane whose two ends
    see each other."""
    walked = sum(course.progress(level, name) for name in names)
    return walked + sum(1000.0 * 2**k for k, name in enumerate(names) if course.seen(level, name))


def _sight_through(level: str) -> float:
    """The lanes whose two ends see each other, one bit each."""
    return float(sum(2**k for k, name in enumerate(course.LANES) if course.seen(level, name)))


def _walls(*names: str) -> tuple[Callable[[str], float], float]:
    """The case of the rule that these lanes play. A walker that a wall stops ends its lane at least 64 units short."""
    return lambda level: _lanes(level, *names), 30.0


def _players_block(level: str) -> float:
    """How far a bot has walked after 0.6 s toward an enemy who stands in its way. (A scripted bot that is stuck for
    longer steps aside, as a rule of its own.)"""
    return _walked(level, "blocked", 6)


def _draw_after_throw(level: str) -> float:
    """The steps from the start of a throw until the thrower's gun can fire again."""
    played = squads.of(level)["frag"]
    waits = played.guns["wait"][played.began :, squads.THROWER] > 0.0
    assert waits[0], "the gun of a thrower does not wait"
    return float(np.argmin(waits)) if not waits.all() else float(len(waits))


def _no_waves(level: str) -> float:
    """The bots alive at the end of the scene in which all defenders die."""
    return float((squads.of(level)["defenders_die"].health[-1] > 0.0).sum())


def _frag_damage(bot: int, level: str) -> float:
    """The health that a frag takes from `bot`, who stands `squads.SAFE` from it."""
    return squads.level0().damage if level == "level0" else float(squads.of(level)["frag"].lost()[bot])


def _impact_fuse(level: str) -> float:
    """The steps from the press until a molotov, which has no fuse, goes off."""
    if level == "level0":
        return float(squads.level0(grenade="molotov").steps)
    played = squads.of(level)["molotov"]
    return float(played.first_loss() - played.began)


def _fire_area(level: str) -> float:
    """The health that a molotov takes from an enemy when it goes off, plus 1000 times what its fire takes in the next
    2 s, plus 1e6 times the steps until the fire takes the first of it."""
    played = squads.of(level)["molotov"]
    health, first = played.health[:, squads.FOE], played.first_loss()
    burnt = health[first] - health[first:]
    assert health[first + 20] > 0.0, "the enemy is dead"
    return float(100.0 - health[first] + 1e3 * burnt[20] + 1e6 * np.argmax(burnt > 0.0))


# Rounds at the chest of a standing target. At the rifle's distances a bit under half of the rounds hit, so a wider or a
# narrower error changes the share.
SPREAD_CASE = world.RoundCase("weapon_m4a1", 8000.0, 0.0, True)
AIM_ERROR_CASE = world.RoundCase("weapon_m4a1", 400.0, 2.0, False)
# Two rounds in one step: the second leaves with the kick of the first. Far away it always misses for that. Near by most
# of them hit, so a level that loses the second round fails there.
BURST_CASE = SPREAD_CASE._replace(rounds=2)
NEAR_BURST_CASE = BURST_CASE._replace(distance=300.0)
PELLETS_CASE = world.RoundCase("weapon_m590", 600.0, 0.0, True)


def _aim_error_hold(level: str) -> Samples:
    """How often each of many bots that keep their target draw their aim error again."""
    return world.corrections_level0() if level == "level0" else world.corrections_level1()


def _round_damage(case: world.RoundCase, level: str) -> Samples:
    """The health each of many seeded rounds takes."""
    return world.rounds_level0(case) if level == "level0" else world.rounds_level1(case)


def _round_hits(case: world.RoundCase, level: str) -> Samples:
    """1 for each of many seeded rounds that hits, 0 for each that misses: the damage tables of the levels do not
    count."""
    return (_round_damage(case, level) > 0.0).astype(np.float64)


def _duel(first_ready: float, second_ready: float, level: str) -> Samples:
    """Who wins each of many duels: 1 the first gun, -1 the second one. A round leaves only while its shooter lives, so
    one of the two always dies and never both."""
    play = world.duel_level0 if level == "level0" else world.duel_level1
    alone = play(first_ready, world.NEVER), play(world.NEVER, second_ready)
    assert (alone[0] == 1.0).all(), "the first gun misses, so the duel says nothing"
    assert (alone[1] == -1.0).all(), "the second gun misses, so the duel says nothing"
    won = play(first_ready, second_ready)
    assert set(np.unique(won)) <= {-1.0, 1.0}
    return won


def _duel_decided(first_ready: float, second_ready: float, level: str) -> float:
    return float(_duel(first_ready, second_ready, level).mean())


def _pickup_search(level: str) -> float:
    """Which of the items around a bot that looks along +x its use takes, one bit for each place."""
    found = world.pickup_level0 if level == "level0" else world.pickup_level1
    return float(sum(int(found(offset)) << i for i, offset in enumerate(world.PICKUP_OFFSETS)))


# A random rule gives many seeded samples instead of one number. The means of two worlds may differ by this many
# standard errors of their difference.
STANDARD_ERRORS = 4.0


def _from_target(blast: squads.Played) -> float:
    """How far from the middle of the asked area the blast of a round went off."""
    off = np.linalg.norm(blast.blast_from[-1][:, :2] - np.asarray(squads.THERE[:2]), axis=1)
    return float(np.nanmin(off))


def _explosives_used(level: str) -> float:
    """The grenades that a thrower who asks at every step throws in the round: 1 of 1 (tens), then 2 of 2 (units)."""
    one, two = squads.of(level)["frag"], squads.of(level)["two_frags"]
    return 10.0 * (one.left[0] - one.left[-1]) + float(two.left[0] - two.left[-1])


def _throw_reaches_area(level: str) -> float:
    """How far from the middle of the asked area the grenade goes off, plus 1000 for a throw at an area that no
    throw gets into."""
    shed = squads.of(level)["at_the_shed"]
    return _from_target(squads.of(level)["frag"]) + 1000.0 * float(shed.left[0] - shed.left[-1])


def _throw_flight(level: str) -> float:
    """How far a grenade goes off from where it was thrown at, when its thrower runs as it leaves the hand: the aim
    leads for the run."""
    if level == "level0":
        return float(np.linalg.norm(squads.level0(squads.RUN).blast[:2] - np.asarray(squads.THERE[:2])))
    return _from_target(squads.of(level)["running"])


def _fuse_time(level: str) -> float:
    """The steps from the press to the blast of a cooked throw."""
    return float(squads.level0().steps if level == "level0" else squads.of(level)["frag"].went_off())


def _armed_grenade_at_death(level: str) -> float:
    """The steps from the press to the blast when the thrower dies after the fuse is lit, plus 1000 times the same for
    a thrower who dies before."""
    played = squads.of(level)
    for name in ("dies_with_it", "dies_before"):
        blast = played[name].blast_from[-1]
        assert np.nanmax(np.abs(blast[:, :2] - np.asarray(squads.HERE[:2]))) < 1.0, "it went off where the holder died"
    return played["dies_with_it"].went_off() + 1000.0 * played["dies_before"].went_off()


def _own_side_damage(level: str) -> float:
    """The health that a frag takes from the thrower's teammate, plus 1000 times what it takes from the thrower."""
    lost = squads.of(level)["frag"].lost()
    assert 0.0 < lost[squads.MATE] < lost[squads.FOE]
    return float(lost[squads.MATE] + 1000.0 * round(float(lost[squads.THROWER]), 1))


def _launcher_flight(level: str) -> Samples:
    """For each of many launcher rounds fired along y: where it goes off (to the side of the thrower, and along the
    line) and its steps in the air (rounds x 3). Both levels fire through one hook with the same draws, so they give
    the same numbers round for round: a mean over the rounds would hide a changed wobble or speed."""
    rounds = [squads.of(level)[name] for name in squads.LAUNCHER_ROUNDS]
    at = np.asarray([np.nanmax(shot.blast_from[-1], axis=0)[:2] for shot in rounds]) - np.asarray(squads.HERE[:2])
    assert np.isfinite(at).all(), "a round strikes nobody"
    return np.column_stack([at, [shot.went_off() for shot in rounds]])


def _areas_seen(level: str) -> float:
    """Which areas of a yard with a shed see each other, one bit for each ordered pair."""
    seen = squads.areas_seen(level)
    assert any(seen), "no area sees another one"
    assert not all(seen), "the shed hides nothing"
    return float(sum(2**k for k, bit in enumerate(seen) if bit))


def _drop_on_death(level: str) -> float:
    """What lies where the thrower died: its rounds in the gun, plus 100 for each gun, 1000 for each grenade item and
    10000 for each grenade in them."""
    scene = squads.of(level)["attackers_die"]
    items = {name: column[1] for name, column in scene.items.items()}
    here = (items["kind"] != jaxdrops.FREE) & (np.abs(items["pos"] - np.asarray(squads.HERE)).max(axis=-1) < 1.0)
    guns, grenades = here & (items["kind"] == jaxdrops.FIREARM), here & (items["kind"] == jaxdrops.GRENADE)
    assert scene.guns["clip"][1][squads.THROWER] == 0, "the dead bot has no rounds left"
    return float(
        items["rounds"][guns].sum() + 100 * guns.sum() + 1000 * grenades.sum() + 10000 * items["count"][grenades].sum()
    )


def _item_limit(level: str) -> float:
    """The items of a full world at the end of a scene in which a bot died, plus 100 for each that is a gun."""
    items = squads.of(level)["crowded"].items
    # The bot that died left its gun and its grenades where it stood, in the places of old items.
    old = (items["pos"][-1] == np.asarray(squads.HERE)).all(axis=-1)
    new = np.abs(items["pos"][-1] - np.asarray(squads.FAR_AWAY)).max(axis=-1) < 1.0
    assert (old | new).all(), "no item moves"
    assert old.any()
    assert new.any()
    return float((items["kind"][-1] != jaxdrops.FREE).sum() + 100 * (items["kind"][-1] == jaxdrops.FIREARM).sum())


def _pickup(level: str) -> float:
    """The seconds until a gun just picked up can fire, plus 10 for each round in it and 1000 for each round left with
    its new owner's old gun, for a gun that is racked and not being reloaded."""
    scene = squads.of(level)["picks_up"]
    taken = int(_first_step(scene.guns["clip"][:, squads.MATE] == squads.FOUND))
    gun = {name: column[taken][squads.MATE] for name, column in scene.guns.items()}
    assert gun["racked"]
    assert gun["kind"] == jaxguns.NONE
    left = scene.items["rounds"][taken][0]
    return float(gun["wait"] + 10.0 * (gun["clip"] + gun["mags"].sum()) + 1000.0 * left)


def _through_a_body(level: str) -> float:
    """The health a round takes from the enemy behind the one it hits."""
    first, second = squads.health_behind(level)
    assert 0.0 < second < first
    return second


def _round_end(level: str) -> float:
    """The step at which a round ends when nothing happens, plus 1000 times the step at which it ends when all attackers
    die and 1000000 times the step at which it ends when all defenders die."""
    ends = [_first_step(squads.of(level)[name].over) for name in ("quiet", "attackers_die", "defenders_die")]
    return ends[0] + 1000.0 * ends[1] + 1000000.0 * ends[2]


# Each rule: what is measured in a world, and how far two worlds may differ (in the unit of the measure). A rule of
# samples has no tolerance here: its samples give it.
def _charge_blast(level: str) -> float:
    """The health that a charge takes from the thrower's teammate. An enemy at the same distance loses more, and the
    thrower, who is out of its reach, nothing. Level 2's enemies crouch, so their loss is not compared."""
    lost = squads.of(level)["charge"].lost()
    assert lost[squads.THROWER] == 0.0
    assert 0.0 < lost[squads.MATE] < lost[squads.FOE] < squads.TOUGH
    return float(lost[squads.MATE])


def _charge_throw(level: str) -> float:
    """How far from the middle of the asked area a charge goes off."""
    blast = squads.of(level)["charge"].blast_from[-1][squads.FOE]
    off = float(np.linalg.norm(blast[:2] - np.asarray(squads.CHARGE_THERE[:2])))
    assert off < squads.SPACING, "the charge does not lie in the asked area"
    return off


def _charge_times(level: str) -> float:
    """The steps from the throw to the blast of a charge that its owner sets off as soon as they can."""
    return squads.of(level)["charge"].went_off()


def _charge_trigger(level: str) -> float:
    """The steps from the throw to the blast of a charge whose owner gets out of its reach long after the trigger is
    ready."""
    return squads.of(level)["late_charge"].went_off()


def _charge_owner_death(level: str) -> float:
    """The steps from the throw to the blast when the owner dies after the press, plus 1000 times the same for an owner
    who dies before it: that charge is gone."""
    before, after = (squads.of(level)[name] for name in ("dies_before_press", "dies_after_press"))
    assert before.charge.any(), "the charge never lay"
    assert not before.charge[-1]
    assert before.went_off() == squads.STEPS
    assert after.went_off() < squads.STEPS
    return after.went_off() + 1000.0 * before.went_off()


def _charges_out(level: str) -> float:
    """The charges that a thrower who asks at every step throws while none of them can go off, of three (tens), and
    when the first one goes off, of two (units)."""
    lies, goes = squads.of(level)["near_charge"], squads.of(level)["two_charges"]
    thrown = 10.0 * (lies.left[0] - lies.left[-1]) + float(goes.left[0] - goes.left[-1])
    assert thrown == 22.0
    return thrown


def _charge_set_off_by_blast(level: str) -> float:
    """The steps from the blast of the owner's frag to the blast of the charge beside it."""
    health = squads.of(level)["frag_at_charge"].health[:, squads.FOE]
    blasts = np.flatnonzero(np.diff(health) < 0.0)
    assert len(blasts) >= 2, "only the frag went off"
    return float(blasts[1] - blasts[0])


def _charge_plant(level: str) -> float:
    """The steps from the moment a charge sticks to the side of the plateau, at the height of the eye, to its blast."""
    scene = squads.of(level)["planted"]
    blast = scene.blast_from[-1][squads.FOE]
    assert abs(blast[0] - world.EDGE) < 10.0
    assert blast[2] > 40.0, "it was thrown, not planted"
    return scene.went_off()


def _charge_ordered(level: str) -> np.ndarray[Any, Any]:
    """What an order for the charge leads to, thrown at a nav area and planted: the steps from the start to the blast,
    and where it goes off."""
    scenes = [squads.of(level)[name] for name in ("charge", "planted")]
    return np.concatenate([[scene.went_off(), *scene.blast_from[-1][squads.FOE]] for scene in scenes])


def _charge_seen(level: str) -> np.ndarray[Any, Any]:
    """Which agents see a charge of the thrower that lies 100 units ahead of its teammate, then with the teammate
    turned away from it. Level 2 sees only over a learned level 1."""
    with world.learned_level_1(True) if level == "level2" else contextlib.nullcontext():
        env = squads._env_level1.__wrapped__(True) if level == "level1" else squads._env_level2.__wrapped__().level1
    spot = np.asarray(squads.HERE, np.float32) + np.asarray([100.0, 0.0, 0.0], np.float32)
    live._charge(env, squads.THROWER, spot, squads._area(squads.HERE))
    seen = []
    for yaw in (0.0, 180.0):
        places = np.asarray(env.batch.state["positions"]).copy()
        areas = np.asarray(env.batch.state["area_index"]).copy()
        places[:, squads.MATE], areas[:, squads.MATE] = squads.HERE, squads._area(squads.HERE)
        env.batch.state["positions"], env.batch.state["area_index"] = places, areas
        memory = next(s for s in env.batch.hook_state if "perceived.view_yaw" in s)
        view = np.array(memory["perceived.view_yaw"])
        view[:, squads.MATE] = np.radians(yaw)
        memory["perceived.view_yaw"] = view
        # The charge is the only thing that lies there.
        seen.append(np.asarray(env._hear())[:, squads.MATE])
    assert seen[0].all(), "the teammate does not see the charge ahead of it"
    assert not seen[1].any(), "it sees a charge behind it"
    return np.stack(seen).astype(np.float64)


def _charge_hold(level: str) -> float:
    """The health lost to a charge whose owner stands in its reach and asks for the blast at every step: none, and the
    charge still lies."""
    scene = squads.of(level)["near_charge"]
    assert scene.charge[-1]
    lost = float(scene.lost().sum())
    assert lost == 0.0
    return lost


def _ledge_jump(level: str) -> tuple[world.Trace, int]:
    """A bot's way onto a ledge that only a jump reaches, and the step in which it leaves the floor."""
    run = {"level0": world.run_level0, "level1": world.run_level1, "level2": world.run_level2}
    source = world.yard(world.LEDGE) if level == "level0" else world.ledge()
    start = (3 * world.SPACING, world.SPACING, 0.0)
    trace = run[level](source, start, (world.SPACING, world.SPACING, world.LEDGE), 60, jumping=True)
    off = int(np.argmax(trace.positions[:, 2] > 1.0))
    assert off > 0, f"no bot of {level} leaves the floor"
    return trace, off


def _jump_view_kick(level: str) -> Samples:
    """How far a take-off throws the view (yaw and pitch, degrees) in its step and the next."""
    trace, off = _ledge_jump(level)
    assert trace.punch is not None
    assert np.abs(trace.punch[off]).min() > 0.5
    return trace.punch[off : off + 2].ravel()


def _jump_onto_ledge(level: str) -> Samples:
    """The height of a bot at the end of the first three steps of its jump at a ledge that only a jump reaches, and
    where it stands at the end: the arc is the measured one at every level, and the way over the link is open."""
    trace, off = _ledge_jump(level)
    z = trace.positions[:, 2]
    return np.asarray([*z[off : off + 3], z[-1]])


RULES: dict[str, tuple[Callable[[str], float | Samples], float | None]] = {
    "jump_onto_ledge": (_jump_onto_ledge, 0.1),
    "jump_view_kick": (_jump_view_kick, 0.01),
    "flat_walk_distance": (_flat_walk, 1.0),
    "wall_walk_distance": (_wall_walk, 1.0),
    "window_walk": (_window_walk, 1.0),
    "sight_board": (_sight_board, 0.0),
    "window_throw": (_window_throw, 1.0),
    "side_walk_distance": (_side_walk, 1.0),
    "sprint_distance": (functools.partial(_gait, "sprint", 10), 1.0),
    "slide_distance": (functools.partial(_gait, "slide", 5), 1.0),
    "slide_on_a_rise": (_slide_up, 1.0),
    "slide_through_window": (_slide_window, 1.0),
    "crawl_distance": (functools.partial(_gait, "crawl", 15), 1.0),
    "prone_rise_distance": (functools.partial(_gait, "rise", 25), 1.0),
    "prone_fire_distance": (functools.partial(_gait, "prone_fire", 15), 1.0),
    "low_ceiling_distance": (functools.partial(_gait, "rise", 30, roof=True), 1.0),
    "reload_distance": (functools.partial(_gait, "reload", 12), 1.0),
    "reload_in_sprint_distance": (functools.partial(_gait, "reload_in_sprint", 12), 1.0),
    "hit_slowdown_distance": (functools.partial(_gait, "leg_hit", 15), 1.0),
    "hit_slowdown_by_a_shot": (world.slowed_by_a_shot, 0.0),
    "stair_up_steps": (_stair_up, 0.0),
    "stair_down_steps": (_stair_down, 0.0),
    "drop_damage": (_drop_damage, 0.01),
    "drop_landing_steps": (_drop_landing, 0.0),
    "wade_distance": (functools.partial(_wade, "wade"), 1.0),
    "deep_wade_distance": (functools.partial(_wade, "deep_wade"), 1.0),
    "drowning_health": (_drowning, 0.0),
    "wire_health": (_wire, 0.0),
    "fired_under_water": (_fired_under_water, 0.0),
    "landing_view": (_landing_view, 0.01),
    "drop_drift": (_drop_drift, 1.0),
    "ladder_height": (_ladder_mounts, 1.0),
    "ladder_not_looked_at_height": (_ladder_not_looked_at, 1.0),
    "ladder_climb_steps": (_ladder_climb, 0.0),
    "step_height": (_step_height, 0.5),
    "wall_slide": (_wall_slide, 30.0),
    "players_block": (_players_block, 3.0),
    "wall_toggle": _walls("wall_toggle", "wall_toggle_unseen"),
    "clip": _walls("clip_vphysics", "player_clip"),
    "breakable": _walls("breakable"),
    "door": _walls("door_closed", "door_starts_open"),
    "door_opens": (course.door_steps, 1.0),
    "tall_wall": _walls("tall_wall", "terrain_wall"),
    "glass": _walls("glass"),
    "fence": _walls("fence"),
    "floor_with_gaps": _walls("planks"),
    "inferred_link": _walls("seam"),
    "sight_through_walls": (_sight_through, 0.0),
    "shot_damage_no_armour": (_shot_bare, 0.01),
    "shot_damage_with_armour": (_shot_armoured, 0.01),
    "shot_damage_far": (_shot_far, 0.01),
    "shot_damage_through_wall": (_shot_through, 0.001),
    "shot_damage_through_glass": (functools.partial(_shot_through, glass=True), 0.001),
    "shot_damage_through_pane": (_shot_through_pane, 0.001),
    "shot_damage_through_terrain_sheet": (_shot_through_sheet, 0.0),
    "hit_off_aim": (_hit_two_degrees_off, 0.0),
    "shot_behind": (_shot_behind, 0.01),
    "shot_damage_off_chest": (_shot_off_chest, 0.01),
    "shot_damage_from_the_side": (_shot_from_the_side, 0.01),
    "shot_kills_from_full_health": (_shot_kills_from_full_health, 0.01),
    "fire_cycle": (_fire_cycle, 0.0),
    # Played in the daily test_parity_puppets.py: it needs the world of all puppets, which nothing else here builds.
    "blind_fire": (_blind_fire, 0.0),
    "burst_fire": (_burst, 0.0),
    "semi_only_fire": (_semi_only, 0.0),
    "magazines": (_magazines, 0.0),
    "reload_time": (_reload_time, 0.0),
    "reload_start": (_reload_start, 0.0),
    "round_by_round_reload": (_round_by_round_reload, 0.0),
    "reload_to_fire_gap": (_reload_to_fire_gap, 0.0),
    "ammo_count_after_reload": (_count_after_reload, 0.0),
    "pickup_search": (_pickup_search, 0.0),
    "ordered_pickup": (world.ordered_pickups, 0.0),
    "spawn_rack_wait": (_rack_wait, 1e-5),
    "spread_cone": (functools.partial(_round_hits, SPREAD_CASE), None),
    "aim_error": (functools.partial(_round_hits, AIM_ERROR_CASE), None),
    "knife_swing": (_knife_swing, 0.01),
    "knife_charge": (_knife_charge, 0.01),
    "rounds_in_one_step": (functools.partial(_round_damage, BURST_CASE), None),
    "rounds_in_one_step_near": (functools.partial(_round_damage, NEAR_BURST_CASE), None),
    "shotgun_pellets": (functools.partial(_round_damage, PELLETS_CASE), None),
    "recoil_view_climb": (recoil_climb, None),
    "recoil_corrected_6_ticks": (functools.partial(_recoil_corrected, 6), 0.05),
    "recoil_corrected_13_ticks": (functools.partial(_recoil_corrected, 13), 0.05),
    "recoil_crouched": (_recoil_crouched, 0.001),
    "recoil_prone": (_recoil_prone, 0.001),
    "recoil_sights": (_recoil_sights, 0.001),
    "recoil_low_stamina": (_recoil_tired, 0.001),
    "duel_first_gun_earlier": (functools.partial(_duel_decided, 0.0, 0.05), 0.0),
    "duel_second_gun_earlier": (functools.partial(_duel_decided, 0.05, 0.0), 0.0),
    "duel_same_moment": (functools.partial(_duel, 0.0, 0.0), None),
    "recoil_aim_punch": (_recoil_punch, 0.0),
    "lean_shot_start_standing": (_lean_standing, 0.01),
    "lean_shot_start_crouched": (_lean_crouched, 0.01),
    "lean_shot_start_moving": (_lean_moving, 0.01),
    "lean_waits_for_crouch": (_lean_waits, 0.0),
    "sight": (_sight, 0.0),
    "sight_closed_door": (_sight_door, 0.0),
    "sight_same_area": (_sight_same_area, 0.0),
    "own_health_unhurt": (functools.partial(_own_health, 100.0), 0.0),
    "own_health_one_point_hurt": (functools.partial(_own_health, 99.0), 0.0),
    "own_health_nearly_dead": (functools.partial(_own_health, 1.0), 0.0),
    "sight_through_smoke": (functools.partial(obscured, "smoke"), 0.0),
    "sight_through_smoke_of_a_stock_bot": (functools.partial(obscured, "stock_smoke"), 0.0),
    "sight_through_fire": (functools.partial(obscured, "fire"), 0.0),
    "sight_fog_at_range": (functools.partial(obscured, "fog"), 0.0),
    "sight_in_darkness": (functools.partial(obscured, "darkness"), 0.0),
    "explosives_used": (_explosives_used, 0.0),
    "throw_reaches_area": (_throw_reaches_area, 0.01),
    "throw_flight": (_throw_flight, 1.0),
    "throw_fuse_steps": (_fuse_time, 0.0),
    "armed_grenade_at_death": (_armed_grenade_at_death, 0.0),
    "frag_damage_own_side": (_own_side_damage, 0.01),
    "launcher_flight": (_launcher_flight, 0.01),
    "areas_seen": (_areas_seen, 0.0),
    "drop_on_death": (_drop_on_death, 0.0),
    "item_limit": (_item_limit, 0.0),
    "pickup": (_pickup, 1e-4),
    "round_end": (_round_end, 0.0),
    "frag_damage": (functools.partial(_frag_damage, squads.FOE), 0.1),
    "frag_damage_armoured": (functools.partial(_frag_damage, squads.ARMOURED_FOE), 0.1),
    "no_waves": (_no_waves, 0.0),
    "draw_after_throw": (_draw_after_throw, 0.0),
    "impact_fuse": (_impact_fuse, 0.0),
    "fire_area": (_fire_area, 0.1),
    "order_wait": (orders.order_wait, None),
    "route_links": (orders.route_links, 0.0),
    "through_a_body": (_through_a_body, 0.01),
    "aim_error_hold": (_aim_error_hold, None),
    "charge_blast": (_charge_blast, 0.01),
    "charge_throw": (_charge_throw, 0.01),
    "charge_times": (_charge_times, 0.0),
    "charge_trigger": (_charge_trigger, 0.0),
    "charge_owner_death": (_charge_owner_death, 0.0),
    "charges_out": (_charges_out, 0.0),
    "charge_set_off_by_blast": (_charge_set_off_by_blast, 0.0),
    "charge_hold": (_charge_hold, 0.0),
    "charge_plant": (_charge_plant, 0.0),
    "charge_ordered": (_charge_ordered, 0.01),
    "charge_seen": (_charge_seen, 0.0),
}
# Rules that level 0 does not play: level 2 is compared with level 1.
NO_LEVEL_0: tuple[str, ...] = (
    "explosives_used",
    "throw_reaches_area",
    "knife_charge",
    "armed_grenade_at_death",
    "frag_damage_own_side",
    "launcher_flight",
    "areas_seen",
    "drop_on_death",
    "item_limit",
    "pickup",
    "round_end",
    "through_a_body",
    "sight_through_walls",
    "charge_blast",
    "charge_throw",
    "charge_times",
    "charge_trigger",
    "charge_owner_death",
    "charges_out",
    "charge_set_off_by_blast",
    "charge_hold",
    "charge_ordered",
    "charge_seen",
    "no_waves",
    "draw_after_throw",
    "fire_area",
    "charge_plant",
)
GUN_RULES = (
    "fired_under_water",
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
DUEL_RULES = ("duel_first_gun_earlier", "duel_second_gun_earlier", "duel_same_moment")
ROUND_RULES = ("spread_cone", "aim_error", "rounds_in_one_step", "shotgun_pellets", *DUEL_RULES)
# Level 2's bots get no sprint and no prone order from their skills, and so no slide.
GAIT_RULES = (
    "sprint_distance",
    "slide_distance",
    "slide_on_a_rise",
    "slide_through_window",
    "crawl_distance",
    "prone_rise_distance",
    "prone_fire_distance",
    "low_ceiling_distance",
)
# They are walks too, over the same compiled programs as `GAIT_RULES`.
WALK_RULES = ("reload_distance", "reload_in_sprint_distance", "hit_slowdown_distance")
RECOIL_RULES = (
    "recoil_view_climb",
    "recoil_corrected_6_ticks",
    "recoil_corrected_13_ticks",
    "recoil_crouched",
    "recoil_prone",
    "recoil_sights",
    "recoil_low_stamina",
    "recoil_aim_punch",
)
# The rules with no case at level 2, and why.
NO_LEVEL_2: dict[str, str] = {
    **dict.fromkeys(GAIT_RULES, "no skill of level 2 gives a sprint or prone order"),
    **dict.fromkeys(("reload_distance", "reload_in_sprint_distance"), "a bot of level 2 reloads on no order"),
    **dict.fromkeys(("landing_view", "jump_view_kick"), "a bot of level 2 reads no view"),
    "ladder_not_looked_at_height": "a bot of level 2 turns its own view along its walk",
    **dict.fromkeys(GUN_RULES, "a bot of level 2 fires and reloads by its scripted skills, not on an order"),
    **dict.fromkeys(
        ROUND_RULES, "level 2 fires through level 1's engagement, so a case would play the same code again"
    ),
    **dict.fromkeys(
        RECOIL_RULES, "a bot of level 2 fires by its scripted skills, and nothing holds its trigger or view"
    ),
    **dict.fromkeys(
        ("lean_shot_start_standing", "lean_shot_start_crouched", "lean_shot_start_moving", "lean_waits_for_crouch"),
        "no skill of level 2 gives a lean order",
    ),
    "aim_error_hold": "level 2 moves its bots' motors with level 1's code (`Level0Hook`)",
}


@pytest.mark.parametrize("rule", NO_LEVEL_2)
def test_level_2_has_no_case_of_the_rule(rule: str) -> None:
    """Only a report: the skips name the rules that nothing compares at level 2."""
    pytest.skip(NO_LEVEL_2[rule])


# The cases where a level disagrees with level 0 today, and why. A fix removes its entry.
DISAGREE: dict[tuple[str, Level], str] = {}


def test_a_shot_case_names_both_guns_when_a_level_fires_another_one(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(world, "SHOT_WEAPON", "weapon_akm")
    with pytest.raises(AssertionError, match=r"weapon_mp5.*weapon_akm"):
        _shot_far("level1")


def _apart(reference: float | Samples, other: float | Samples) -> tuple[float, float, float]:
    """The means of two worlds' samples, and how far they may differ: `STANDARD_ERRORS` of their difference. Of samples
    with columns it gives the column whose means are the most standard errors apart."""
    first, second = (np.asarray(s, np.float64).reshape(len(np.asarray(s)), -1) for s in (reference, other))
    error = np.sqrt(first.var(axis=0, ddof=1) / len(first) + second.var(axis=0, ddof=1) / len(second))
    assert error.min() > 0.0, "every sample is the same, so the samples say nothing about the rule"
    means = first.mean(axis=0), second.mean(axis=0)
    worst = int(np.argmax(np.abs(means[0] - means[1]) / error))
    return float(means[0][worst]), float(means[1][worst]), STANDARD_ERRORS * float(error[worst])


# The rules by the file that plays them. The files run in parallel, and each keeps the worlds of its rules only.
MOVE_RULES = (
    "flat_walk_distance",
    "wall_walk_distance",
    "side_walk_distance",
    "stair_up_steps",
    "stair_down_steps",
    "drop_damage",
    "drop_landing_steps",
    "drop_drift",
    "ladder_height",
    "ladder_not_looked_at_height",
    "ladder_climb_steps",
    "wade_distance",
    "deep_wade_distance",
    "drowning_health",
    "wire_health",
    "step_height",
    "players_block",
)
# The rules of what a map's brushes and nav areas do to a walk and to sight (`parity_course.lanes`).
MAP_RULES = (
    "wall_slide",
    "fence",
    "wall_toggle",
    "clip",
    "breakable",
    "glass",
    "door",
    "door_opens",
    "tall_wall",
    "floor_with_gaps",
    "inferred_link",
    "sight_through_walls",
)
PUPPET_RULES = (
    *GUN_RULES,
    "blind_fire",
    "spawn_rack_wait",
    "recoil_view_climb",
    "recoil_crouched",
    "recoil_prone",
    "recoil_sights",
    "recoil_low_stamina",
    "recoil_aim_punch",
    "lean_shot_start_standing",
    "lean_shot_start_crouched",
    "lean_shot_start_moving",
    "lean_waits_for_crouch",
)
SIGHT_RULES = (
    "sight",
    "sight_closed_door",
    "sight_through_smoke",
    "sight_through_smoke_of_a_stock_bot",
    "sight_through_fire",
    "sight_fog_at_range",
    "sight_in_darkness",
    "own_health_unhurt",
    "own_health_one_point_hurt",
    "own_health_nearly_dead",
    "order_wait",
    "route_links",
)
SQUAD_RULES = (
    "explosives_used",
    "throw_reaches_area",
    "throw_flight",
    "throw_fuse_steps",
    "armed_grenade_at_death",
    "frag_damage_own_side",
    "launcher_flight",
    "areas_seen",
    "drop_on_death",
    "item_limit",
    "pickup",
    "round_end",
    "through_a_body",
    "charge_blast",
    "charge_throw",
    "charge_times",
    "charge_trigger",
    "charge_owner_death",
    "charges_out",
    "charge_set_off_by_blast",
    "charge_hold",
    "charge_ordered",
    "charge_seen",
    "frag_damage",
    "frag_damage_armoured",
    "no_waves",
    "draw_after_throw",
    "impact_fuse",
    "fire_area",
    "charge_plant",
)
PICKUP_RULES = ("pickup_search", "ordered_pickup")
OTHER_FILES: dict[str, tuple[str, ...]] = {
    "test_breakage.py": ("window_walk", "sight_board", "shot_damage_through_pane"),
    "test_window_throw.py": ("window_throw",),
    "test_parity_squads.py": SQUAD_RULES,
    "test_parity_gaits.py": (*GAIT_RULES, *WALK_RULES, *ROUND_RULES),
    "test_parity_moves.py": (*MOVE_RULES, *MAP_RULES),
    "test_parity_pickup.py": PICKUP_RULES,
    "test_parity_puppets.py": PUPPET_RULES,
    "test_parity_sight.py": SIGHT_RULES,
}
_FOUND = sorted(Path(__file__).parent.glob("parity_cases_*.py"))
CASE_MODULES = [importlib.import_module(f"tests.sim.{path.stem}") for path in _FOUND]
for _module in CASE_MODULES:
    assert not RULES.keys() & _module.RULES.keys(), f"{_module.__name__} has a rule that another table has"
    RULES |= _module.RULES
    NO_LEVEL_0 += tuple(_module.NO_LEVEL_0)
    NO_LEVEL_2 |= _module.NO_LEVEL_2
    OTHER_FILES[f"test_{_module.__name__.rpartition('.')[2]}.py"] = tuple(_module.RULES)
# The rest is played here.
RULES_HERE = tuple(rule for rule in RULES if not any(rule in rules for rules in OTHER_FILES.values()))


def reference_level(rule: str) -> str:
    """The level that the others are compared with: the lowest one that plays the rule."""
    return "level1" if rule in NO_LEVEL_0 else "level0"


def cases(rules: Iterable[str]) -> list[object]:
    """A test case for each of `rules` at each level that plays it."""
    found: list[object] = []
    for rule in rules:
        for level in LEVELS:
            if (rule in NO_LEVEL_2 and level == "level2") or level == reference_level(rule):
                continue
            reason = DISAGREE.get((rule, level))
            marks = [pytest.mark.xfail(strict=True, reason=reason)] if reason else []
            found.append(pytest.param(rule, level, marks=marks, id=f"{rule}-{level}"))
    return found


@functools.cache
def _reference(rule: str) -> float | Samples:
    """The outcome of `rule` at its lowest level, measured once for all the cases that compare with it."""
    return RULES[rule][0](reference_level(rule))


def check(rule: str, level: str) -> None:
    """Fail when `level` gives another outcome than the lowest level that plays `rule` for its situation."""
    measure, tolerance = RULES[rule]
    reference, other = _reference(rule), measure(level)
    if tolerance is None:
        reference, other, tolerance = _apart(reference, other)
    assert other == pytest.approx(reference, abs=tolerance), (
        f"{rule}: {reference_level(rule)} {reference}, {level} {other}"
    )


@pytest.mark.parametrize(("rule", "level"), cases(RULES_HERE))
def test_a_level_gives_the_outcome_level_0_gives_for_the_same_situation(rule: str, level: str) -> None:
    check(rule, level)


def test_a_rule_is_compared_with_the_lowest_level_that_plays_it() -> None:
    assert [case.values for case in cases(("sight", "launcher_flight", "aim_error"))] == [  # ty: ignore[missing-attribute]
        ("sight", "level1"),
        ("sight", "level2"),
        ("launcher_flight", "level2"),
        ("aim_error", "level1"),
    ]


def test_each_rule_is_played_by_exactly_one_file_that_exists() -> None:
    elsewhere = [rule for rules in OTHER_FILES.values() for rule in rules]
    assert sorted([*elsewhere, *RULES_HERE]) == sorted(RULES)
    for name in OTHER_FILES:
        path = Path(__file__).parent / name
        if path.is_file():
            assert "cases(" in path.read_text(encoding="utf-8"), name
