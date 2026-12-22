"""Bots of every level walk through a door that a player opens: it takes its measured opening time, it stops no
bullet, and it hides what is behind it."""

from __future__ import annotations

import functools
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

import tests.sim.parity_world as world
from mapgen.sim import bullet_pierce, hullfield, hullroutes, level0tables, roundfield
from mapgen.sim.doors import DOOR_TIMES, DoorGates, gates_of, walk_through
from mapgen.sim.hullfield import HullField
from mapgen.sim.level0env import Level0Config
from mapgen.sim.level0tables import map_world, region_hull_field
from mapgen.sim.map import SimDoor
from mapgen.sim.regions import Region, RegionSource
from tests.sim.test_hull_clip import SIDE, SPACING, _box_mesh

WALL = 2.5 * SPACING
ROW = 1.0 * SPACING
FAR = SIDE * SPACING + 100.0
DOOR = SimDoor(1, "door", (WALL - 8.0, ROW - 40.0, 0.0), (WALL + 8.0, ROW + 40.0, 112.0), "touch", False, True, ())
START, GOAL = (SPACING, ROW, 0.0), (4.0 * SPACING, ROW, 0.0)
STEPS = 100
# Where a bot that touches the door stands: its box is 32 units wide.
TOUCH = WALL - 8.0 - 16.0 + 4.0
GOLDEN: dict[str, Any] = {
    v["name"]: v.get("expected")
    for v in json.loads((Path(__file__).parents[1] / "fixtures" / "engine_golden.json").read_text("utf-8"))["values"]
}


def _source(*doors: SimDoor) -> RegionSource:
    """The yard with a wall across it that has one doorway, with `doors` in it. The enemy's corner is walled off."""
    plain, corner = world.yard(), (SIDE - 1.5) * SPACING
    boxes: list[tuple[float, ...]] = [
        (-200.0, -200.0, -20.0, FAR, FAR, 0.0),
        (WALL - 8.0, -200.0, 0.0, WALL + 8.0, ROW - 40.0, 200.0),
        (WALL - 8.0, ROW + 40.0, 0.0, WALL + 8.0, FAR, 200.0),
        (WALL - 8.0, ROW - 40.0, 112.0, WALL + 8.0, ROW + 40.0, 200.0),
        (corner - 8.0, corner - 8.0, 0.0, corner, FAR, 200.0),
        (corner - 8.0, corner - 8.0, 0.0, FAR, corner, 200.0),
        *((*d.mins, *d.maxs) for d in doors),
    ]
    flat = tuple(
        replace(a, center=(*a.center[:2], 0.0), corners=tuple((x, y, 0.0) for x, y, _ in a.corners))
        for a in plain.sim.areas
    )
    return RegionSource(replace(plain.sim, areas=flat, doors=doors), _box_mesh(boxes))


@functools.cache
def _field(*doors: SimDoor) -> HullField:
    source = _source(*doors)
    areas = source.sim.areas
    corners = np.array([a.corners for a in areas], np.float32)
    region = Region(
        "door_yard",
        0,
        tuple(a.id for a in areas),
        np.array([a.center for a in areas], np.float32),
        ((),) * len(areas),
        np.eye(len(areas), dtype=np.bool_),
        bounds=np.concatenate([corners[..., :2].min(axis=1), corners[..., :2].max(axis=1)], axis=1),
    )
    built = region_hull_field(region, source)
    assert built is not None
    return built


@functools.cache
def _map_field(*doors: SimDoor) -> HullField:
    """The field of the whole map, which level 2 plays in training and in exams."""
    source = _source(*doors)
    assert source.mesh is not None
    built = map_world(source.sim, source.mesh).hull_field
    assert built is not None
    return built


def _arrival(level: int, monkeypatch: pytest.MonkeyPatch, *doors: SimDoor) -> float:
    """The seconds until the bot of `level` stands behind the wall, inf for never."""
    field = _field(*doors) if level == 1 else _map_field(*doors)
    monkeypatch.setattr(world, "field_of", lambda _: field)
    run = (world.run_level0, world.run_level1, world.run_level2)[level]
    x = run(_source(*doors), START, GOAL, STEPS).positions[:, 0]
    past = np.flatnonzero(x > WALL + 24.0)
    return float(past[0]) * world.TICK if len(past) else float("inf")


@pytest.mark.parametrize("level", [0, 1, 2])
def test_a_bot_walks_through_a_door_after_its_opening_time(level: int, monkeypatch: pytest.MonkeyPatch) -> None:
    empty = _arrival(level, monkeypatch)
    assert np.isfinite(empty)
    # It stops in front of the door, so it also has to speed up again.
    assert _arrival(level, monkeypatch, DOOR) - empty == pytest.approx(DOOR_TIMES["touch"].open, abs=0.35)
    assert _arrival(level, monkeypatch, replace(DOOR, locked=True)) == float("inf")


def _routes(*doors: SimDoor) -> level0tables.MapTables:
    """The tables of a level-0 stage on the yard and on a second map without a door."""
    sources = {"door_coop": _source(*doors), "plain_coop": _source()}
    config = Level0Config(batch=2, region_sources=sources, region_count=2, held_out=())
    return level0tables.map_tables(config)


def test_a_level_0_route_goes_through_a_door_that_a_player_opens() -> None:
    def ways(tables: level0tables.MapTables) -> int:
        """The links of the yard's routes that cross the wall."""
        x, routes = np.asarray(tables.centers)[0, :, 0], np.asarray(tables.routes)[0]
        return int(((routes >= 0) & ((x[:, None] < WALL) != (x[routes] < WALL))).sum())

    empty, door, locked = _routes(), _routes(DOOR), _routes(replace(DOOR, locked=True))
    assert ways(empty) == ways(door) > 0
    assert ways(locked) == 0
    # Only a stage with such a door holds the second field, and a map without one has a door that nobody touches.
    assert empty.passage is locked.passage is None
    assert np.isfinite(np.asarray(door.passage.gates.low)).all(axis=(1, 2)).tolist() == [True, False]


def test_a_closed_door_stops_the_eye_line_and_not_the_way_through() -> None:
    field = _field(DOOR)
    assert field.passage is not None
    eyes = jnp.array([[START[0], ROW, 69.0], [GOAL[0], ROW, 69.0]])
    for f, clear in ((field, False), (field.passage, True)):
        assert bool(hullfield.hull_sight((f.floors, f.free, f.origin), eyes[0], eyes[1])) is clear
    # A map without such a door keeps one field.
    assert _field().passage is None
    assert _field(replace(DOOR, locked=True)).gates is None


def test_a_pane_stays_in_the_field_of_the_open_doors() -> None:
    source = _source(replace(DOOR, kind="breakable", opening_mode="none"))
    assert source.mesh is not None
    assert len(hullroutes.without_doors(source.sim, source.mesh).faces) == len(source.mesh.faces)


def test_the_frame_round_a_door_stays_when_the_door_goes() -> None:
    source, empty = _source(DOOR), _source()
    assert source.mesh is not None
    assert empty.mesh is not None
    assert len(hullroutes.without_doors(source.sim, source.mesh).faces) == len(empty.mesh.faces)


def _push(door: SimDoor, x: float, open_from: float, now: float, *, live: bool = True) -> tuple[bool, float]:
    """Whether a bot that steps to `x` gets there at `now`, and from when the door stands open."""
    gates = gates_of(_source(door).sim, (-FAR,) * 3, (FAR,) * 3)
    assert gates is not None
    start, target = jnp.array([[x - 10.0, ROW, 0.0]]), jnp.array([[x, ROW, 0.0]])
    place, opened = walk_through(gates, jnp.array([open_from]), start, target, jnp.array([live]), now)
    return bool(place[0, 0] == target[0, 0]), float(opened[0])


@pytest.mark.parametrize(
    ("name", "cause", "door"),
    [
        ("door_sliding_touch", "bump", DOOR),
        ("door_rotating_touch", "bump", replace(DOOR, rotating=True)),
        ("door_rotating_use", "use", replace(DOOR, rotating=True, opening_mode="use")),
    ],
)
def test_a_door_opens_and_closes_in_the_measured_times(name: str, cause: str, door: SimDoor) -> None:
    opens, stays = (GOLDEN[f"door.{name}.{cause}.{key}"] for key in ("open_seconds", "close_seconds"))
    passed, opened = _push(door, TOUCH, -np.inf, 10.0)
    assert not passed
    assert opened - 10.0 == pytest.approx(opens, abs=0.01)
    assert not _push(door, TOUCH, opened, opened - 0.05)[0]
    assert _push(door, TOUCH, opened, opened + 0.05)[0]
    assert _push(door, TOUCH, opened, opened + stays - 0.1)[0]
    # Nobody used it for its whole time: it is closed, and the next bot waits again.
    assert not _push(door, TOUCH, opened, opened + stays + 0.1)[0]


def test_a_door_opens_for_a_player_who_walks_into_it_and_not_for_one_who_comes_near() -> None:
    assert GOLDEN["door.door_sliding_touch.bump.opened"] == "yes"
    assert np.isfinite(_push(DOOR, TOUCH, -np.inf, 10.0)[1])
    assert GOLDEN["door.door_sliding_touch.near.opened"] == "no"
    passed, opened = _push(DOOR, TOUCH - 10.0, -np.inf, 10.0)
    assert passed
    assert np.isneginf(opened)
    # A dead bot opens nothing.
    assert np.isneginf(_push(DOOR, TOUCH, -np.inf, 10.0, live=False)[1])


def test_a_bullet_pays_the_thickness_of_a_closed_door() -> None:
    # Bullets passed the measured doors, and behind one of them a rifle's bullet did a tenth of its damage.
    assert all(
        GOLDEN[f"door_shot.{name}.bullets_pass"] == "yes" for name in ("door_sliding_touch", "door_rotating_use")
    )
    line = jnp.array([START[0], ROW, 60.0]), jnp.array([GOAL[0], ROW, 60.0])

    def solid(field: hullfield.HullField) -> float:
        rounds = roundfield.solids_of(field)
        grid = jnp.asarray(rounds.floors), jnp.asarray(rounds.free), jnp.asarray(rounds.origin)
        return float(bullet_pierce.solid_on_line(grid, jnp.asarray(rounds.materials), *line, jnp.ones(256))[0])

    thin = replace(DOOR, mins=(WALL - 2.0, *DOOR.mins[1:]), maxs=(WALL + 2.0, *DOOR.maxs[1:]))
    assert solid(_field()) == 0.0
    assert solid(_field(DOOR)) == pytest.approx(16.0, abs=0.1)
    assert solid(_field(thin)) == pytest.approx(4.0, abs=0.1)


@pytest.mark.parametrize("step", [(17.0, 0.0, 0.0), (-17.0, 0.0, 0.0), (14.0, 9.0, 0.0)])
def test_a_bot_waits_against_the_closed_door(step: tuple[float, float, float]) -> None:
    gates = DoorGates(*(jnp.asarray([v], jnp.float32) for v in ([100.0, 0.0, 0.0], [108.0, 64.0, 96.0], 1.2, 3.6)))
    way = jnp.asarray([step], jnp.float32)
    # A step of 17 units from 10 units in front of the face, where the half width of a player ends.
    at = jnp.asarray([[74.0 if step[0] > 0 else 134.0, 32.0, 0.0]], jnp.float32)
    open_from = jnp.full(1, -jnp.inf, jnp.float32)
    places = []
    for tick in range(4):
        at, open_from = walk_through(gates, open_from, at, at + way, jnp.array([True]), jnp.float32(0.1 * tick))
        places.append(float(at[0, 0]))
    assert places == pytest.approx([84.0 if step[0] > 0 else 124.0] * 4, abs=0.4)
    assert float(open_from[0]) == pytest.approx(1.2)
