"""A route does not lead up a ledge at the border of two areas, whatever the stored hull links say."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from mapgen.geometry.collision import CollisionMesh
from mapgen.sim import borderledges
from mapgen.sim.borderledges import border_ledges_path, without_border_ledges
from mapgen.sim.hullroutes import with_hull_links
from mapgen.sim.map import SimArea, SimEdge, SimMap, visibility_matrix
from tests.sim.test_hull_clip import _box_mesh

UP, DOWN = (0, 1), (1, 0)
type Box = tuple[float, ...]
STAIR: tuple[Box, ...] = ((150.0, -300.0, 0.0, 222.0, 300.0, 12.0), (186.0, -300.0, 12.0, 222.0, 300.0, 24.0))


def _area(key: int, low: float, high: float, z: float) -> SimArea:
    corners = ((low, -60.0, z), (high, -60.0, z), (high, 60.0, z), (low, 60.0, z))
    return SimArea(key, ((low + high) / 2, 0.0, z), 0, corners, None)


def _border(height: float, *steps: Box) -> tuple[SimMap, CollisionMesh]:
    """A floor and beside it one `height` higher, 22 units of the lower floor between their areas, as at the ledge of
    embassy where the attackers stood; both links are called a jump, as the map build does with every rise."""
    areas = (_area(0, -50.0, 200.0, 0.0), _area(1, 222.0, 278.0, height))
    edges = tuple(SimEdge(a, b, 175.0, 1.0, "jump") for a, b in (UP, DOWN))
    sim = SimMap("ledge_coop", 2, areas, edges, visibility_matrix([0, 1], {0: [0, 1], 1: [0, 1]}), ())
    boxes: list[Box] = [(-300.0, -300.0, -20.0, 600.0, 300.0, 0.0), *steps]
    if height:
        boxes.append((222.0, -300.0, 0.0, 600.0, 300.0, height))
    return sim, _box_mesh(boxes)


def test_a_ledge_is_closed_upward_and_open_downward() -> None:
    sim, mesh = _border(36.0)
    assert without_border_ledges(with_hull_links(sim, mesh), mesh).blocked_links == {UP}
    # A stored list that names no link, as an export made before this rule has it.
    assert without_border_ledges(sim, mesh).blocked_links == {UP}


@pytest.mark.parametrize(
    ("height", "steps"),
    [
        pytest.param(0.0, (), id="level"),
        pytest.param(16.0, (), id="step"),
        pytest.param(
            36.0, ((150.0, -300.0, 0.0, 222.0, 300.0, 12.0), (186.0, -300.0, 12.0, 222.0, 300.0, 24.0)), id="stair"
        ),
    ],
)
def test_a_link_called_a_jump_that_a_hull_walks_stays_open(height: float, steps: tuple[Box, ...]) -> None:
    sim, mesh = _border(height, *steps)
    assert without_border_ledges(with_hull_links(sim, mesh), mesh).blocked_links == frozenset()


def test_a_link_walked_only_round_a_post_stays_open_over_a_step_and_not_over_a_ledge() -> None:
    post: Box = (190.0, -14.0, 0.0, 200.0, 14.0, 160.0)
    for height, shut in ((16.0, frozenset()), (36.0, {UP})):
        sim, mesh = _border(height, post)
        assert without_border_ledges(replace(sim, blocked_links=frozenset()), mesh).blocked_links == shut


def test_the_route_takes_the_long_way_that_a_hull_walks() -> None:
    sim, mesh = _border(36.0)
    stairs = replace(sim.areas[0], id=2, center=(75.0, 200.0, 0.0))
    ways = [SimEdge(0, 2, 200.0, 5.0, "walk"), SimEdge(2, 1, 300.0, 5.0, "ladder")]
    seen = visibility_matrix([0, 1, 2], {k: [0, 1, 2] for k in range(3)})
    whole = replace(sim, areas=(*sim.areas, stairs), edges=(*sim.edges, *ways), visibility=seen)
    first, _ = whole.next_hops([1])
    assert whole.edges[int(np.asarray(first)[0, 0])].target == 1, "the ledge is the short way"
    closed = without_border_ledges(whole, mesh)
    first, _ = closed.next_hops([1])
    assert closed.edges[int(np.asarray(first)[0, 0])].target == 2


def test_the_closed_links_are_kept_beside_the_map_until_the_map_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sim, mesh = _border(36.0)
    assert without_border_ledges(sim, mesh, tmp_path).blocked_links == {UP}
    assert border_ledges_path(tmp_path, sim.map_name).is_file()
    walks = []
    monkeypatch.setattr(borderledges, "_ledges", lambda *_: walks.append(1) or frozenset())
    assert without_border_ledges(sim, mesh, tmp_path).blocked_links == {UP}
    assert not walks
    without_border_ledges(*_border(40.0), tmp_path)
    assert walks


def test_a_finished_export_that_nobody_may_write_to_keeps_them_in_the_simulators_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sim, mesh = _border(36.0)
    own = tmp_path / "own"
    monkeypatch.setattr(borderledges, "sim_cache_dir", lambda: own)
    sealed = tmp_path / "a file, not a folder"
    sealed.write_text("")
    assert without_border_ledges(sim, mesh, sealed).blocked_links == {UP}
    assert [path.name for path in own.iterdir()] == ["ledge_coop.borderledges.json"]
