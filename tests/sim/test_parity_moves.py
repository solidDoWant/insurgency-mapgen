"""The movement and map rules of the parity guard: walks, stairs, drops, ladders and walls (`test_parity_guard.py`)."""

from __future__ import annotations

import pytest

from tests.sim import parity_course as course
from tests.sim import parity_world as world
from tests.sim import test_parity_guard as guard

# The rules of how a bot moves, which level 1's scripted team and level 2's scripted defenders obey too. A bot of
# theirs has no view of its own to hold at a right angle to its walk.
LOOKS_ASIDE = ("side_walk_distance", "ladder_not_looked_at_height")
BOT_RULES = tuple(rule for rule in guard.MOVE_RULES if rule not in LOOKS_ASIDE)


@pytest.mark.parametrize(("rule", "level"), guard.cases((*guard.MOVE_RULES, *guard.MAP_RULES)))
def test_a_level_plays_the_rule_as_level_0_does(rule: str, level: str) -> None:
    guard.check(rule, level)


@pytest.mark.parametrize("rule", BOT_RULES)
def test_level_1s_scripted_team_moves_as_level_0_does(rule: str) -> None:
    guard.check(rule, "level1_opponent")


@pytest.mark.parametrize("rule", BOT_RULES)
def test_level_2s_defender_moves_as_level_0_does(rule: str) -> None:
    guard.check(rule, "level2_defender")


# Where the game stops a walker: the distance from the start of the lane to the solid face, less half a player's width.
# Every other lane is open. Measured on this map in the game, except the fence and the last two walls,
# which are not on it.
GAME_STOPS = {
    "door_closed": 48.0,
    "door_starts_open": 112.0,
    "breakable": 48.0,
    "glass": 48.0,
    "fence": 48.0,
    "wall_toggle": 24.0,
    "player_clip": 48.0,
    "tall_wall": 40.0,
    "terrain_wall": 32.0,
}


@pytest.mark.parametrize("level", ["level0", "level1", "level1_opponent", "level2", "level2_defender"])
def test_a_walker_stops_where_the_game_stops_it(level: str) -> None:
    lengths = {
        name: abs(route.goal[0] - route.start[0]) + abs(route.goal[1] - route.start[1])
        for name, route in course.LANES.items()
        if name != "door_closed"
    }
    stops = {lane: course.progress(level, lane) for lane in lengths}
    assert stops == pytest.approx({lane: GAME_STOPS.get(lane, length) for lane, length in lengths.items()}, abs=10.0)


@pytest.mark.parametrize("level", ["level0", "level1", "level1_opponent", "level2", "level2_defender"])
def test_a_walker_waits_at_a_closed_door(level: str) -> None:
    """A bot that opens the door waits for it where its last step ended, so up to a step short of the door."""
    step = 170.0 * world.TICK
    assert GAME_STOPS["door_closed"] - step - 1.0 <= course.progress(level, "door_closed")
    assert course.progress(level, "door_closed") <= GAME_STOPS["door_closed"] + 10.0


@pytest.mark.parametrize("level", ["level0", "level1", "level2"])
def test_a_clip_brush_hides_nobody(level: str) -> None:
    assert course.seen(level, "player_clip")
    assert course.seen(level, "clip_vphysics")
    # A wall between two bots still does.
    assert not course.seen(level, "tall_wall")
