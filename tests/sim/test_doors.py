"""Closed doors and intact glass on a simulator map built in code."""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import networkx as nx
import pytest

from mapgen.model.exposure import CROUCH_EYE_HEIGHT
from mapgen.model.nav import AreaAttribute
from mapgen.model.spawnsafety import EYE_HEIGHT
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.doors import DOOR_TIMES, DoorFeatures, DoorRulesError, apply_doors
from mapgen.sim.features import CurriculumStage
from mapgen.sim.level2env import LEVEL2_STAGES
from mapgen.sim.map import SimArea, SimDoor, SimEdge, SimMap, read_sim_map, visibility_matrix, write_sim_map
from tests.sim.support import BACKENDS, batch_bytes, with_rays_like_nav

SPRINT = 220.0
OPENING = {"touch": 1.5, "use": 2.5}

# A corridor of three rooms along x, each 100 units long; a door stands at x = 100, between rooms 1 and 2.
# Room 4 sits north of room 2, and the line from it to room 1 passes north of the door.
ROOMS = {1: (0.0, 0.0), 2: (100.0, 0.0), 3: (200.0, 0.0), 4: (100.0, 200.0)}
LINKS = [(1, 2), (2, 1), (2, 3), (3, 2), (2, 4), (4, 2)]
DOOR_BOX = ((96.0, 0.0, 0.0), (104.0, 100.0, 112.0))


def _area(area_id: int) -> SimArea:
    x0, y0 = ROOMS[area_id]
    corners = ((x0, y0, 0.0), (x0 + 100, y0, 0.0), (x0 + 100, y0 + 100, 0.0), (x0, y0 + 100, 0.0))
    return SimArea(area_id, (x0 + 50, y0 + 50, 0.0), 0, corners, None)


def _door(**changes: object) -> SimDoor:
    door = SimDoor(1, "door", DOOR_BOX[0], DOOR_BOX[1], "touch", False, True, ((1, 2),))
    return replace(door, **changes)  # type: ignore[arg-type]


def _map(*doors: SimDoor) -> SimMap:
    areas = tuple(_area(i) for i in sorted(ROOMS))
    centers = {a.id: a.center for a in areas}
    edges = tuple(
        SimEdge(s, t, math.dist(centers[s], centers[t]), math.dist(centers[s], centers[t]) / SPRINT, "walk")
        for s, t in sorted(LINKS)
    )
    everyone = {i: [j for j in ROOMS if j != i] for i in ROOMS}
    visibility = visibility_matrix(sorted(ROOMS), everyone)
    return with_rays_like_nav(SimMap("door_map", 2, areas, edges, visibility, (), doors=doors))


def _path_seconds(sim: SimMap, source: int, target: int) -> float:
    return float(nx.shortest_path_length(sim.graph(), source, target, weight="time"))


ON = DoorFeatures(doors=True, opening_seconds=OPENING)


def test_closed_door_blocks_sight_through_it() -> None:
    sim = apply_doors(_map(_door()), ON)
    for a, b in [(1, 2), (2, 1), (1, 3), (3, 1)]:
        assert not sim.sees(a, b)
        assert not sim.ray_visible(a, b)
    for a, b in [(2, 3), (1, 4), (4, 1), (2, 4)]:
        assert sim.sees(a, b)
        assert sim.ray_visible(a, b)


def test_a_low_closed_door_blocks_sight_only_between_crouched_eyes() -> None:
    # The box top sits between the crouched and the standing eye height.
    low = _door(maxs=(104.0, 100.0, 50.0))
    assert CROUCH_EYE_HEIGHT < low.maxs[2] < EYE_HEIGHT
    standing = apply_doors(_map(low), ON)
    crouched = _map(low)
    areas = tuple(replace(a, attributes=AreaAttribute.CROUCH) if a.id in (1, 2) else a for a in crouched.areas)
    crouched = apply_doors(replace(crouched, areas=areas), ON)
    assert standing.sees(1, 2)
    assert standing.ray_visible(1, 2)
    assert not crouched.sees(1, 2)
    assert not crouched.ray_visible(1, 2)


def test_closed_door_adds_its_opening_time_to_the_path() -> None:
    plain = _map(_door())
    sim = apply_doors(plain, ON)
    assert _path_seconds(sim, 1, 3) == pytest.approx(_path_seconds(plain, 1, 3) + OPENING["touch"])
    assert _path_seconds(sim, 3, 1) == pytest.approx(_path_seconds(plain, 3, 1) + OPENING["touch"])
    assert _path_seconds(sim, 3, 4) == pytest.approx(_path_seconds(plain, 3, 4))


def test_opening_time_follows_the_door_mode() -> None:
    plain = _map(_door(opening_mode="use"))
    sim = apply_doors(plain, ON)
    assert _path_seconds(sim, 1, 2) == pytest.approx(_path_seconds(plain, 1, 2) + OPENING["use"])


@pytest.mark.parametrize("door", [_door(locked=True), _door(opening_mode="none")])
def test_door_no_player_can_open_cannot_be_passed(door: SimDoor) -> None:
    sim = apply_doors(_map(door), ON)
    assert not nx.has_path(sim.graph(), 1, 3)
    assert nx.has_path(sim.graph(), 3, 4)


@pytest.mark.parametrize(
    ("door", "features"),
    [
        (_door(closed=False), ON),
        (_door(), DoorFeatures(opening_seconds=OPENING)),
    ],
    ids=["open door", "doors flag off"],
)
def test_open_door_or_flag_off_changes_nothing(door: SimDoor, features: DoorFeatures) -> None:
    plain = _map(door)
    sim = apply_doors(plain, features)
    assert sim.edges == plain.edges
    assert sim.visibility.tobytes() == plain.visibility.tobytes()


def test_closed_door_needs_an_opening_time_for_its_mode() -> None:
    with pytest.raises(DoorRulesError):
        apply_doors(_map(_door()), DoorFeatures(doors=True, opening_seconds={"use": 2.0}))


def test_glass_lets_sight_and_movement_through_by_default() -> None:
    window = _door(kind="breakable", opening_mode="none")
    plain = _map(window)
    sim = apply_doors(plain, ON)
    assert sim.edges == plain.edges
    assert sim.sees(1, 3)


@pytest.mark.parametrize("glass", [False, True])
def test_a_breakable_blocks_its_crossing_connection_and_only_glass_lets_sight_through(glass: bool) -> None:
    window = _door(kind="breakable", opening_mode="none", glass=glass)
    sim = apply_doors(_map(window), DoorFeatures(glass_blocks=True))
    assert not sim.graph().has_edge(1, 2)
    assert not sim.graph().has_edge(2, 1)
    assert sim.sees(1, 3) is glass
    assert sim.sees(2, 3)


@pytest.mark.parametrize("backend", BACKENDS)
def test_rounds_with_closed_doors_are_byte_identical_for_the_same_seed(backend: str) -> None:
    sim = apply_doors(_map(_door()), ON)
    agents = [AgentSpec(team=2, routes=((1, 3), (1, 4))), AgentSpec(team=3, routes=((3, 1), (4, 1)))]
    first = batch_bytes(backend, sim, agents, rounds=8, seed=7, time_limit=30.0)
    assert first == batch_bytes(backend, sim, agents, rounds=8, seed=7, time_limit=30.0)
    assert first != batch_bytes(backend, _map(_door()), agents, rounds=8, seed=7, time_limit=30.0)


def test_doors_survive_writing_and_reading_the_map(tmp_path: Path) -> None:
    sim = _map(_door(), _door(entity=5, kind="breakable", opening_mode="none", crossings=((2, 4),), glass=True))
    back = read_sim_map(write_sim_map(sim, tmp_path))
    assert back.doors == sim.doors


def test_default_features_use_the_measured_times_of_each_mode() -> None:
    assert DOOR_TIMES["touch"].open == 1.20
    assert DOOR_TIMES["touch"].close_after == 3.63
    assert DOOR_TIMES["use"].open == 0.92
    assert DOOR_TIMES["use"].close_after == 3.91
    base = _path_seconds(_map(_door()), 1, 3)
    for mode in ("touch", "use"):
        times = DOOR_TIMES[mode]
        sim = apply_doors(_map(_door(opening_mode=mode)), DoorFeatures(doors=True))
        assert _path_seconds(sim, 1, 3) == pytest.approx(base + times.open + times.pass_through)


def test_a_door_costs_its_time_on_every_crossing_because_it_closes_again() -> None:
    sim = apply_doors(_map(_door()), DoorFeatures(doors=True))
    there = _path_seconds(sim, 1, 3)
    back = _path_seconds(sim, 3, 1)
    assert there == pytest.approx(back)
    # Crossing twice (there and back) pays the door twice: it does not stay open.
    assert there + back == pytest.approx(2 * (_path_seconds(_map(_door()), 1, 3) + 1.20 + 1.46))


@pytest.mark.parametrize("stage", LEVEL2_STAGES, ids=lambda s: s.name)
def test_no_level_2_route_goes_through_a_pane(stage: CurriculumStage) -> None:
    # A way round the pane between rooms 1 and 2: over room 4.
    plain = _map(_door(kind="breakable", opening_mode="none"))
    length = math.dist(plain.areas[0].center, plain.areas[3].center)
    detour = tuple(SimEdge(a, b, length, length / SPRINT, "walk") for a, b in ((1, 4), (4, 1)))
    played = replace(stage.features, objectives="none").play_map(replace(plain, edges=plain.edges + detour))
    assert nx.shortest_path(played.graph(), 1, 3, weight="time") == [1, 4, 2, 3]
