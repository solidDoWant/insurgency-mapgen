"""The steps of the map export that look at a map part by part give the rows of the whole map."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from mapgen.geometry.collision import CollisionMesh, Openings, Solid, openings_among
from mapgen.sim import hullroutes
from mapgen.sim.hullfield import mesh_triangles, opening_cells, unended_columns
from mapgen.sim.map import SimArea
from mapgen.sim.mapparts import WORKERS_ENV, in_parts, map_workers
from tests.sim.test_field_walls import GROUND, _planes, _upright, _with

# Ends off the whole units, as those of a map whose areas do.
BOX = np.array([-70.3, -50.0, 74.6, 53.7])
WINDOWS = (-100.0, 256.0), (-100.0, 320.0)
WHOLE = 1 << 20
# Where a face lies beside a border of parts: on it, on a column of either grid, and just off them.
BESIDE = (0.0, 0.5, -0.5, 1.0, 4.0, -3.5, 3.99, -4.01, 8.0, 0.013)


def _some_map(seed: int, side: int) -> tuple[CollisionMesh, tuple[list[Solid], list[Solid]]]:
    """Boxes with ends about the borders of parts of `side` grid points, narrow cracks between some, displacements
    across them, and the faces that a brush can lose."""
    rng = np.random.default_rng(seed)

    def edge(axis: int) -> float:
        border = np.floor(BOX[axis]) - 0.5 + 8.0 * side * rng.integers(0, max(2, 150 // (8 * side) + 1))
        return float(border + rng.choice(BESIDE))

    boxes: list[tuple[float, ...]] = []
    for _ in range(int(rng.integers(3, 8))):
        x, y, z = edge(0), edge(1), float(rng.choice([-20.0, 0.0, 60.0, 150.0]))
        wide, deep = rng.choice([0.4, 1.0, 3.0, 8.0, 30.0], 2)
        tall = float(rng.choice([1.0, 40.0, 500.0]))
        boxes.append((x, y, z, x + wide, y + deep, z + tall))
        if rng.random() < 0.5:
            gap = float(rng.choice([0.0, 0.01, 0.9, 1.5]))
            boxes.append((x + wide + gap, y, z, x + wide + gap + 6.0, y + deep, z + tall))
    clip = int(rng.integers(0, 3))
    sheets = [_upright(edge(0), 90.0, lean=float(rng.choice([0.0, 0.3, 5.0]))) for _ in range(int(rng.integers(0, 3)))]
    mesh = _with(boxes, sheets, clip=clip)
    lost = (rng.random(len(mesh.faces)) < 0.25) & ~mesh.sheet_faces
    lost[:12] = False
    kept = hullroutes.with_faces(mesh, ~lost)
    solids = [_planes(box) for box in (GROUND, *boxes)]
    return kept, (solids[: len(solids) - clip], solids[len(solids) - clip :])


def _same(one: Openings, other: Openings) -> None:
    for name in ("keys", "low", "high", "mask", "clip"):
        assert getattr(one, name).tobytes() == getattr(other, name).tobytes()


@settings(max_examples=12, deadline=None)
@given(seed=st.integers(0, 2**32 - 1), side=st.sampled_from([3, 5, 9, 16]))
def test_parts_of_any_size_find_the_rows_of_the_whole_box(seed: int, side: int) -> None:
    mesh, solids = _some_map(seed, side)
    cells = opening_cells(mesh, BOX, WINDOWS, solids, side=WHOLE)
    np.testing.assert_array_equal(opening_cells(mesh, BOX, WINDOWS, solids, side=side), cells)
    left = unended_columns(mesh, BOX, WINDOWS, solids, side=WHOLE)
    np.testing.assert_array_equal(unended_columns(mesh, BOX, WINDOWS, solids, side=side), left)
    # With half of the openings some columns stay unended.
    mesh.openings = openings_among(*solids, cells[::2])
    left = unended_columns(mesh, BOX, WINDOWS, solids, side=WHOLE)
    np.testing.assert_array_equal(unended_columns(mesh, BOX, WINDOWS, solids, side=side), left)


def test_the_made_up_maps_hold_what_the_parts_could_get_wrong() -> None:
    """Without this the comparison above could pass on maps where nothing is found."""
    found = []
    for seed in range(12):
        mesh, solids = _some_map(seed, 5)
        found.append((len(opening_cells(mesh, BOX, WINDOWS, solids)), len(unended_columns(mesh, BOX, WINDOWS, solids))))
    assert sum(cells > 0 and columns > 0 for cells, columns in found) >= 6


def test_an_opening_that_is_missing_is_found_in_its_part() -> None:
    mesh, solids = next(
        (mesh, solids)
        for mesh, solids in (_some_map(seed, 5) for seed in range(100))
        if len(unended_columns(mesh, BOX, WINDOWS, solids))
    )
    cells = opening_cells(mesh, BOX, WINDOWS, solids, side=5)
    mesh.openings = openings_among(*solids, cells)
    assert len(unended_columns(mesh, BOX, WINDOWS, solids, side=5)) == 0
    column = unended_columns(_without_openings(mesh), BOX, WINDOWS, solids, side=5)[0]
    own = (cells == np.floor(column / 8)).all(axis=1)
    mesh.openings = openings_among(*solids, cells[~own])
    assert column.tolist() in unended_columns(mesh, BOX, WINDOWS, solids, side=5).tolist()


def _without_openings(mesh: CollisionMesh) -> CollisionMesh:
    out = hullroutes.with_faces(mesh, np.ones(len(mesh.faces), np.bool_))
    out.openings = None
    return out


@pytest.mark.parametrize(("text", "count"), [(None, 1), ("", 1), ("0", 1), ("3", 3), ("many", 1)])
def test_one_process_does_it_all_unless_the_setting_names_more(
    text: str | None, count: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    if text is None:
        monkeypatch.delenv(WORKERS_ENV, raising=False)
    else:
        monkeypatch.setenv(WORKERS_ENV, text)
    assert map_workers() == count


def _areas() -> dict[int, SimArea]:
    def area(number: int, x: float) -> SimArea:
        low, high = (x - 16.0, -16.0), (x + 16.0, 16.0)
        corners = ((*low, 0.0), (high[0], low[1], 0.0), (*high, 0.0), (low[0], high[1], 0.0))
        return SimArea(number, (x, 0.0, 0.0), 0, corners, None)

    return {k: area(k, 40.0 * k - 80.0) for k in range(5)}


def test_two_processes_give_what_one_gives(monkeypatch: pytest.MonkeyPatch) -> None:
    """The cells, the openings, the unended columns and the exact walks. The mesh has cast rays before it is sent."""
    mesh, solids = _some_map(3, 9)
    ground = _with([(-24.0, -200.0, 0.0, -16.0, 200.0, 90.0)])
    areas = _areas()
    links = [(a, b) for a in areas for b in areas if abs(a - b) == 1]
    monkeypatch.setattr(hullroutes, "_EXACT_PART", 3)
    out = []
    for workers in ("1", "2"):
        monkeypatch.setenv(WORKERS_ENV, workers)
        mesh.openings = None
        cells = opening_cells(mesh, BOX, WINDOWS, solids, side=9)
        found = openings_among(*solids, cells, each=hullroutes._shared_out)
        left = unended_columns(mesh, BOX, WINDOWS, solids, side=9)
        walked = hullroutes._walked_exactly(mesh_triangles(ground), areas, links)
        out.append((cells.tobytes(), found, left.tobytes(), walked))
    one, two = out
    assert (one[0], one[2], one[3]) == (two[0], two[2], two[3])
    assert 0 < len(one[3]) < len(links)
    _same(one[1], two[1])


def test_the_results_come_in_the_order_of_the_parts() -> None:
    assert in_parts(_times, [3, 1, 2], _just, (10,), workers=1) == [30, 10, 20]


def _just(value: int) -> int:
    return value


def _times(held: int, part: int) -> int:
    return held * part
