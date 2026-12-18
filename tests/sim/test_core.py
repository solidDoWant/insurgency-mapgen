"""The simulator core on maps built in code."""

from __future__ import annotations

import itertools
import json
import math

import pytest

from mapgen.analyze.output import dumps
from mapgen.geometry.collision import CollisionMesh
from mapgen.model.objectives import VERTICAL_TOLERANCE
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.core import Batch, run_batch
from mapgen.sim.map import SimArea, SimEdge, SimMap, visibility_matrix
from tests.sim.support import BACKENDS, batch_bytes, new_batch, with_rays_like_nav

Vec3 = tuple[float, float, float]

# Hammer units per second: the stock theater's speed_run, speed_walk and speed_crouch_run.
SPEEDS = {"run": 170.0, "walk": 80.0, "crouch": 108.0}

# Area id: (min x, min y, max x, max y, z at the north-west and north-east corners, z at the south side).
LAYOUT: dict[int, tuple[float, float, float, float, float, float]] = {
    1: (0, 0, 100, 100, 0, 0),
    2: (100, 0, 200, 100, 0, 0),
    3: (200, 0, 300, 100, 0, 0),
    4: (300, 0, 400, 100, 0, 0),
    5: (100, 100, 300, 260, 0, 40),  # a wide ramp north of 2 and 3
    6: (0, -150, 400, 0, -100, -100),  # a low yard south of the corridor
    7: (150, 300, 250, 400, 200, 200),  # a roof, apart from the ramp, reached by a ladder
    8: (420, 0, 520, 100, 0, 0),  # a ledge across a small gap east of 4
}
# (from, to, kind)
LINKS = [
    (1, 2, "walk"),
    (2, 1, "walk"),
    (2, 3, "walk"),
    (3, 2, "walk"),
    (3, 4, "walk"),
    (4, 3, "walk"),
    (2, 5, "walk"),
    (5, 2, "walk"),
    (5, 3, "walk"),
    (3, 5, "walk"),
    (1, 6, "drop"),
    (6, 4, "ladder"),
    (5, 7, "ladder"),
    (4, 8, "jump"),
    (7, 5, "ladder"),
]


def _area(area_id: int) -> SimArea:
    x0, y0, x1, y1, z_north, z_south = LAYOUT[area_id]
    corners = ((x0, y0, z_north), (x1, y0, z_north), (x1, y1, z_south), (x0, y1, z_south))
    center = ((x0 + x1) / 2, (y0 + y1) / 2, (z_north + z_south) / 2)
    return SimArea(area_id, center, 0, corners, None)


def _map() -> SimMap:
    areas = tuple(_area(i) for i in sorted(LAYOUT))
    centers = {a.id: a.center for a in areas}
    edges = tuple(
        SimEdge(s, t, math.dist(centers[s], centers[t]), math.dist(centers[s], centers[t]) / SPEEDS["run"], kind)
        for s, t, kind in sorted(LINKS)
    )
    ids = [a.id for a in areas]
    sees = {1: [4, 5], 4: [1], 5: [1, 6, 7], 6: [5], 7: [5]}
    return with_rays_like_nav(SimMap("code_map", 2, areas, edges, visibility_matrix(ids, sees), ()))


def _agents() -> list[AgentSpec]:
    return [
        AgentSpec(team=2, routes=((1, 4), (1, 5, 4), (1, 6, 4), (1, 8))),
        AgentSpec(team=2, routes=((1, 3), (1, 5)), gait="walk"),
        AgentSpec(team=3, routes=((4, 1), (4, 5, 1)), gait="crouch"),
        AgentSpec(team=3, routes=((5, 2), (5, 3, 1), (5, 7))),
    ]


@pytest.mark.parametrize("backend", BACKENDS)
def test_same_seed_gives_identical_bytes_and_another_seed_differs(backend: str) -> None:
    first = batch_bytes(backend, _map(), _agents(), seed=7, rounds=40, time_limit=60.0)
    second = batch_bytes(backend, _map(), _agents(), seed=7, rounds=40, time_limit=60.0)
    other = batch_bytes(backend, _map(), _agents(), seed=8, rounds=40, time_limit=60.0)
    assert first == second
    rounds = json.loads(first)["rounds"]
    assert len({json.dumps(r["agents"]) for r in rounds}) > 1, "the rounds of one batch differ"
    assert json.loads(other)["rounds"] != rounds
    assert json.loads(first)["schema"] == {"name": "sim_rounds", "version": 1}


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_round_gives_the_same_bytes_in_a_batch_of_one_and_of_a_thousand(backend: str) -> None:
    single = new_batch(backend, _map(), _agents(), seed=11, rounds=1, time_limit=60.0)
    single.run()
    many = new_batch(backend, _map(), _agents(), seed=11, rounds=1000, time_limit=60.0)
    many.run()
    alone = single.document()["rounds"]
    together = many.document()["rounds"]
    assert isinstance(alone, list)
    assert isinstance(together, list)
    assert dumps({"round": alone[0]}) == dumps({"round": together[0]})


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("gait", ["run", "walk", "crouch"])
def test_arrival_time_is_path_length_over_speed(backend: str, gait: str) -> None:
    sim = _map()
    batch = new_batch(backend, sim, [AgentSpec(team=2, routes=((1, 4),), gait=gait)], seed=0, rounds=1, time_limit=60.0)
    batch.run()
    agent = batch.document()["rounds"][0]["agents"][0]
    assert agent["route"] == [1, 2, 3, 4]
    distance = {(e.source, e.target): e.distance for e in sim.edges}
    length = sum(distance[pair] for pair in itertools.pairwise(agent["route"]))
    expected = length / SPEEDS[gait]
    assert agent["arrived_at"] == pytest.approx(expected, rel=0.05)


def _inside(area_id: int, position: Vec3) -> bool:
    x0, y0, x1, y1, z_north, z_south = LAYOUT[area_id]
    x, y, z = position
    if not (x0 <= x <= x1 and y0 <= y <= y1):
        return False
    return min(z_north, z_south) - VERTICAL_TOLERANCE <= z <= max(z_north, z_south) + VERTICAL_TOLERANCE


@pytest.mark.parametrize("backend", BACKENDS)
def test_no_agent_is_ever_outside_a_nav_area(backend: str) -> None:
    batch = new_batch(backend, _map(), _agents(), seed=3, rounds=30, time_limit=30.0)
    ticks = 0
    while not batch.finished:
        batch.step()
        ticks += 1
        for r, row in enumerate(batch.area_ids.tolist()):
            for a, area_id in enumerate(row):
                position = tuple(batch.positions[r, a].tolist())
                assert _inside(area_id, position), f"tick {ticks}, round {r}, agent {a} at {position} in {area_id}"
    assert ticks > 10


@pytest.mark.parametrize("backend", BACKENDS)
def test_an_agent_on_a_ladder_counts_as_inside_the_area_it_leaves(backend: str) -> None:
    batch = new_batch(backend, _map(), [AgentSpec(team=2, routes=((5, 7),))], seed=0, rounds=1, time_limit=30.0)
    areas = []
    while not batch.finished:
        batch.step()
        areas.append(int(batch.area_ids[0, 0]))
    assert areas[-1] == 7
    assert set(areas[:-1]) == {5}


def _climb(backend: str) -> tuple[list[float], list[float], list[int]]:
    """Climb the ladder from the ramp (area 5) to the roof (area 7): per tick, the z sight starts from,
    the position's z and the area the climber counts as inside."""
    batch = new_batch(backend, _map(), [AgentSpec(team=2, routes=((5, 7),))], seed=0, rounds=1, time_limit=30.0)
    eyes, feet, areas = [], [], []
    while not batch.finished:
        batch.step()
        eyes.append(float(batch.sight_positions[0, 0, 2]))
        feet.append(float(batch.positions[0, 0, 2]))
        areas.append(int(batch.area_ids[0, 0]))
    return eyes, feet, areas


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_climbers_sight_height_rises_along_the_ladder(backend: str) -> None:
    eyes, feet, areas = _climb(backend)
    climbing = [eye for eye, area in zip(eyes, areas, strict=True) if area == 5]
    # The ramp's south side is at 40 and the roof at 200; the climber starts at the foot of the ladder.
    assert climbing[0] <= 40.0 + 1e-3
    assert climbing[-1] > 150.0, "near the end of the climb the climber is near the roof"
    assert all(b >= a - 1e-3 for a, b in itertools.pairwise(climbing)), "the climb never goes down"
    # The climber still counts as inside the area it leaves, at that area's surface.
    assert max(f for f, area in zip(feet, areas, strict=True) if area == 5) <= 40.0 + 1e-3
    assert eyes[-1] == pytest.approx(200.0)


def test_both_backends_put_a_climbers_sight_at_the_same_height() -> None:
    numpy_eyes, _, numpy_areas = _climb("numpy")
    jax_eyes, _, jax_areas = _climb("jax")
    assert numpy_areas == jax_areas
    assert numpy_eyes == pytest.approx(jax_eyes, abs=1e-2)


def _wall_below_the_roof() -> CollisionMesh:
    """A wall across the ladder's top at y 280, up to z 230: it hides the roof from an eye low on the ladder."""
    vertices = [(-1000.0, 280.0, -1000.0), (1000.0, 280.0, -1000.0), (1000.0, 280.0, 230.0), (-1000.0, 280.0, 230.0)]
    return CollisionMesh(vertices, [(0, 1, 2), (0, 2, 3)])


def _climber_and_roof_guard() -> list[AgentSpec]:
    return [AgentSpec(team=2, routes=((5, 7),)), AgentSpec(team=3, routes=((7,),))]


def test_a_climber_sees_over_a_wall_once_its_eye_rises_above_it() -> None:
    batch = Batch(_map(), _climber_and_roof_guard(), seed=0, rounds=1, time_limit=30.0, mesh=_wall_below_the_roof())
    batch.run()
    rounds = batch.document()["rounds"]
    assert isinstance(rounds, list)
    climber, guard = rounds[0]["agents"]
    assert climber["first_seen"] is not None
    assert guard["first_seen"] is not None
    # Seen while still on the ladder: from the foot, both rays hit the wall.
    assert 0.0 < climber["first_seen"]["time"] < climber["arrived_at"]
    assert guard["first_seen"]["time"] == climber["first_seen"]["time"]


def test_a_climb_past_a_wall_gives_identical_bytes_for_the_same_seed() -> None:
    def play() -> bytes:
        return run_batch(
            _map(), _climber_and_roof_guard(), seed=5, rounds=3, time_limit=30.0, mesh=_wall_below_the_roof()
        )

    assert play() == play()
