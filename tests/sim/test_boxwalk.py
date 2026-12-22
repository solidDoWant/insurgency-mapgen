"""The exact player box finds the ways that the 8-unit field misses, and no way through a wall."""

from __future__ import annotations

import numpy as np
import pytest

from mapgen.sim.boxwalk import box_walks

Box = tuple[float, float, float, float, float, float]


def _box(  # noqa: PLR0917
    x0: float, y0: float, z0: float, x1: float, y1: float, z1: float
) -> list[list[tuple[float, float, float]]]:
    """The twelve triangles of a box."""
    p = [(x, y, z) for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)]
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    return [[p[a], p[b], p[c]] for a, b, c, d in quads] + [[p[a], p[c], p[d]] for a, b, c, d in quads]


def _walks(*boxes: Box, rise: float = 0.0) -> bool:
    """From an area about (0, 0) to one about (100, 0), `rise` higher."""

    def area(x: float, z: float) -> np.ndarray:
        return np.array([(x - 20, -20, z), (x + 20, -20, z), (x + 20, 20, z), (x - 20, 20, z)], np.float64)

    return box_walks(np.array([t for box in boxes for t in _box(*box)], np.float64), area(0, 0), area(100, rise))


FLOOR: Box = (-200, -200, -16, 200, 200, 0)


def test_an_open_floor_is_walked_and_a_wall_across_it_is_not() -> None:
    assert _walks(FLOOR)
    assert not _walks(FLOOR, (50, -200, 0, 51, 200, 128))


@pytest.mark.parametrize(("width", "walks"), [(33.0, False), (34.0, True)])
def test_a_doorway_lets_the_box_through_only_if_it_is_as_wide_as_the_box(width: float, walks: bool) -> None:
    sides = [(50.0, -200.0, 0.0, 60.0, 0.0, 128.0), (50.0, width, 0.0, 60.0, 200.0, 128.0)]
    # The box moves in steps of 4 units, so the doorway starts at a place it can stand beside.
    shifted = [(x0, y0 + 3 - 20, z0, x1, y1 + 3 - 20, z1) for x0, y0, z0, x1, y1, z1 in sides]
    assert _walks(FLOOR, *shifted) == walks


@pytest.mark.parametrize(("height", "walks"), [(18.0, True), (19.0, False)])
def test_a_ledge_is_walked_up_only_if_it_is_a_step(height: float, walks: bool) -> None:
    assert _walks(FLOOR, (50, -200, 0, 200, 200, height), rise=height) == walks


@pytest.mark.parametrize(("height", "walks"), [(74.0, False), (75.0, True)])
def test_a_beam_is_passed_only_if_the_standing_box_fits_under_it(height: float, walks: bool) -> None:
    assert _walks(FLOOR, (50, -200, height, 60, 200, 200)) == walks


@pytest.mark.parametrize(("gap", "walks"), [(30.0, True), (40.0, False)])
def test_a_gap_in_the_floor_narrower_than_the_box_is_crossed(gap: float, walks: bool) -> None:
    left, right = (-200.0, -200.0, -900.0, 40.0, 200.0, 0.0), (40.0 + gap, -200.0, -900.0, 200.0, 200.0, 0.0)
    assert _walks(left, right) == walks


def test_a_deadly_drop_is_not_a_way() -> None:
    high: Box = (-200, -200, -400, 40, 200, 0)
    assert _walks(high, (40, -200, -420, 200, 200, -100), rise=-100)
    assert not _walks(high, (40, -200, -420, 200, 200, -390), rise=-390)
