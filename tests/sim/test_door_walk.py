"""Bots of levels 1 and 2 walk through a door that a player opens: it takes its measured opening time, it stops no
bullet, and it hides what is behind it."""

from __future__ import annotations

import functools
from dataclasses import replace

import jax.numpy as jnp
import numpy as np
import pytest

import tests.sim.parity_world as world
from mapgen.sim import hullfield, hullroutes
from mapgen.sim.doors import DOOR_TIMES, DoorGates, walk_through
from mapgen.sim.hullfield import HullField
from mapgen.sim.level0tables import region_hull_field
from mapgen.sim.map import SimDoor
from mapgen.sim.regions import Region, RegionSource
from tests.sim.test_hull_clip import SIDE, SPACING, _box_mesh

WALL = 2.5 * SPACING
ROW = 1.0 * SPACING
FAR = SIDE * SPACING + 100.0
DOOR = SimDoor(1, "door", (WALL - 8.0, ROW - 40.0, 0.0), (WALL + 8.0, ROW + 40.0, 112.0), "touch", False, True, ())
START, GOAL = (SPACING, ROW, 0.0), (4.0 * SPACING, ROW, 0.0)
STEPS = 100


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


def _arrival(level: int, monkeypatch: pytest.MonkeyPatch, *doors: SimDoor) -> float:
    """The seconds until the bot of `level` stands behind the wall, inf for never."""
    field = _field(*doors)
    monkeypatch.setattr(world, "field_of", lambda _: field)
    run = world.run_level1 if level == 1 else world.run_level2
    x = run(_source(*doors), START, GOAL, STEPS).positions[:, 0]
    past = np.flatnonzero(x > WALL + 24.0)
    return float(past[0]) * world.TICK if len(past) else float("inf")


@pytest.mark.parametrize("level", [1, 2])
def test_a_bot_walks_through_a_door_after_its_opening_time(level: int, monkeypatch: pytest.MonkeyPatch) -> None:
    empty = _arrival(level, monkeypatch)
    assert np.isfinite(empty)
    # It stops in front of the door, so it also has to speed up again.
    assert _arrival(level, monkeypatch, DOOR) - empty == pytest.approx(DOOR_TIMES["touch"].open, abs=0.35)
    assert _arrival(level, monkeypatch, replace(DOOR, locked=True)) == float("inf")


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


def test_a_door_opens_after_its_time_stays_open_and_closes_again() -> None:
    gates = DoorGates(*(jnp.asarray(v, jnp.float32) for v in ([DOOR.mins], [DOOR.maxs], [1.2], [3.6])))
    before, inside = jnp.array([[WALL - 30.0, ROW, 0.0]]), jnp.array([[WALL - 20.0, ROW, 0.0]])
    live = jnp.ones(1, bool)

    def push(open_from: float, now: float) -> tuple[bool, float]:
        place, opened = walk_through(gates, jnp.array([open_from]), before, inside, live, now)
        return bool(place[0, 0] == inside[0, 0]), float(opened[0])

    passed, opened = push(-np.inf, 10.0)
    assert not passed
    assert opened == pytest.approx(11.2)
    assert push(11.2, 11.1) == (False, pytest.approx(11.2))
    assert push(11.2, 11.3)[0]
    # Nobody used it for its whole time: it is closed, and the next bot waits again.
    passed, opened = push(11.2, 15.0)
    assert not passed
    assert opened == pytest.approx(16.2)
    # A dead bot opens nothing.
    _, opened_by_dead = walk_through(gates, jnp.array([-np.inf]), before, inside, ~live, 10.0)
    assert np.isneginf(np.asarray(opened_by_dead)).all()
