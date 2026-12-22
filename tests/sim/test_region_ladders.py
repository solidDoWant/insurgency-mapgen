"""A ladder edge with no climb, or whose foot is off the floor of its area, is left out of the region data."""

from __future__ import annotations

import logging

import pytest

from mapgen.geometry.collision import CollisionMesh
from mapgen.sim import export_check
from mapgen.sim.export_check import check_export, failures
from mapgen.sim.map import SimArea, SimEdge, SimMap, visibility_matrix
from mapgen.sim.regions import LADDER_OFF_FLOOR, LADDER_TOO_SHORT, RegionSource


def _area(i: int, x: float, z: float) -> SimArea:
    corners = ((x - 50, -50, z), (x + 50, -50, z), (x + 50, 50, z), (x - 50, 50, z))
    return SimArea(i, (x, 0.0, z), 0, corners, None)


def _sim(low: float, high: float) -> SimMap:
    """Two overlapping areas joined by a ladder both ways, and a walk link to a third area."""
    areas = (_area(0, 0.0, low), _area(1, 60.0, high), _area(2, 400.0, low))
    edges = (
        SimEdge(0, 1, 100.0, 5.0, "ladder"),
        SimEdge(1, 0, 100.0, 5.0, "ladder"),
        SimEdge(0, 2, 400.0, 5.0, "walk"),
        SimEdge(2, 0, 400.0, 5.0, "walk"),
    )
    return SimMap("ladder_coop", None, areas, edges, visibility_matrix([0, 1, 2], {0: [0, 1, 2]}), ())


def _plane(z: float, x0: float, x1: float) -> tuple[list[tuple[float, float, float]], list[tuple[int, ...]]]:
    return [(x0, -60.0, z), (x1, -60.0, z), (x1, 60.0, z), (x0, 60.0, z)], [(0, 1, 2), (0, 2, 3)]


def _mesh(upper_floor: float) -> CollisionMesh:
    """The floor under the low area at 0 and, under the high area at 300, a floor at `upper_floor`."""
    v0, f0 = _plane(0.0, -60.0, 460.0)
    v1, f1 = _plane(upper_floor, -60.0, 70.0)
    return CollisionMesh([*v0, *v1], [*f0, *[tuple(i + 4 for i in f) for f in f1]])


def test_a_ladder_with_no_climb_is_left_out_in_both_directions(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING):
        source = RegionSource(_sim(100.0, 100.0))
    assert source.ladder_defects == {(0, 1): LADDER_TOO_SHORT, (1, 0): LADDER_TOO_SHORT}
    assert sorted(source._graph.edges) == [(0, 2), (2, 0)]
    assert "left out 2 ladder edges" in caplog.text


@pytest.mark.parametrize(("rise", "kept"), [(18.0, True), (17.0, False)])
def test_a_climb_of_a_step_is_the_shortest_ladder_kept(rise: float, kept: bool) -> None:
    source = RegionSource(_sim(100.0, 100.0 + rise))
    assert ((0, 1) in source._graph.edges) is kept


@pytest.mark.parametrize(("floor", "kept"), [(282.0, True), (281.0, False)])
def test_a_foot_more_than_a_step_below_its_area_surface_is_left_out(floor: float, kept: bool) -> None:
    # The high area's surface is at 300; its foot stands on the mesh floor at `floor`.
    source = RegionSource(_sim(0.0, 300.0), _mesh(floor))
    assert ((1, 0) in source._graph.edges) is kept
    if not kept:
        assert source.ladder_defects[(1, 0)] == LADDER_OFF_FLOOR


def _ladders(good: int, bad: int) -> SimMap:
    """`good` ladders of 100 units and `bad` of none, each between its own pair of areas (both directions)."""
    areas: list[SimArea] = []
    edges: list[SimEdge] = []
    for k in range(good + bad):
        top = 100.0 if k < good else 0.0
        areas += [_area(2 * k, 1000.0 * k, 0.0), _area(2 * k + 1, 1000.0 * k + 60, top)]
        edges += [SimEdge(2 * k, 2 * k + 1, 100.0, 5.0, "ladder"), SimEdge(2 * k + 1, 2 * k, 100.0, 5.0, "ladder")]
    ids = [a.id for a in areas]
    return SimMap("ladder_coop", None, tuple(areas), tuple(edges), visibility_matrix(ids, {ids[0]: ids}), ())


def _check(good: int, bad: int) -> dict[str, object]:
    return check_export(_ladders(good, bad), CollisionMesh(*_plane(0.0, -100.0, 20000.0)), {})


def test_the_export_fails_when_more_than_half_of_the_ladder_edges_cannot_be_climbed() -> None:
    half = _check(1, 1)
    assert half["ladder_defects"] == {"edges": 2, "ladder_edges": 4, "foot_off_floor": 0, "too_short": 2}
    assert not any("cannot be climbed" in r for r in failures(half))
    over = _check(1, 2)
    assert over["ladder_defects"]["edges"] == 4  # ty: ignore[not-subscriptable]
    assert any("4 of 6 ladder edges cannot be climbed" in r for r in failures(over))
    assert export_check.VERSION == 3
    assert not any("cannot be climbed" in r for r in failures(_check(3, 0)))
