"""Approaches and chokepoints on the fixture navs and on small graphs built in code."""

from __future__ import annotations

import json
from pathlib import Path

import networkx as nx
import pytest

from mapgen.analyze import registered, write
from mapgen.analyze.approaches import find_approaches, find_chokepoints
from mapgen.model.nav import load_nav
from mapgen.model.navgraph import build_nav_graph
from mapgen.model.regions import build_region_graph, merge_areas

FIXTURES = Path(__file__).parents[1] / "fixtures"


def _graph(edges: list[tuple[int, int, float]]) -> nx.DiGraph[int]:
    graph: nx.DiGraph[int] = nx.DiGraph()
    for a, b, distance in edges:
        for n in (a, b):
            graph.add_node(n, position=(float(n), 0.0, 0.0), areas=[n])
        graph.add_edge(a, b, distance=distance)
        graph.add_edge(b, a, distance=distance)
    return graph


def _rooms(merge_width: float) -> nx.DiGraph[int]:
    mesh = load_nav(FIXTURES / "fixture_rooms" / "fixture_rooms.nav")
    nav = build_nav_graph(mesh)
    return build_region_graph(nav, merge_areas(mesh, nav, merge_width))


def test_one_corridor_gives_one_approach_and_the_corridor_as_chokepoint() -> None:
    regions = _rooms(192.0)
    assert sorted(regions.nodes) == [1, 2, 17, 18]
    assert find_approaches(regions, [1], [2]) == [[1, 17, 18, 2]]
    chokes = find_chokepoints(regions, [1], [2])
    corridor = [c for c in chokes if c.kind == "region"]
    assert [c.regions for c in corridor] == [[18], [17]]  # nearer the objective first
    assert [(c.share, c.cut) for c in chokes] == [(1.0, True)] * len(chokes)


def test_areas_merge_only_across_borders_wider_than_the_threshold() -> None:
    # Every border in the rooms fixture is 100 units wide.
    assert sorted(_rooms(99.0).nodes) == [1]
    assert sorted(_rooms(100.0).nodes) == [1, 2, 17, 18]


def test_two_doorways_give_two_approaches_and_no_cut_region() -> None:
    regions = _graph([(1, 2, 10), (2, 4, 10), (1, 3, 10), (3, 4, 10)])
    assert find_approaches(regions, [1], [4]) == [[1, 2, 4], [1, 3, 4]]
    chokes = find_chokepoints(regions, [1], [4])
    assert {tuple(c.regions) for c in chokes if c.kind == "region"} == {(2,), (3,)}
    assert [(c.share, c.cut) for c in chokes] == [(0.5, False)] * len(chokes)


def test_paths_that_share_a_region_are_one_approach() -> None:
    # Two lanes from 1 meet in 4 before the goal 5.
    regions = _graph([(1, 2, 1), (1, 3, 1), (2, 4, 1), (3, 4, 1), (4, 5, 1)])
    assert len(find_approaches(regions, [1], [5])) == 1
    top = find_chokepoints(regions, [1], [5])[0]
    assert (top.regions, top.share, top.cut) == ([4], 1.0, True)


def test_a_share_below_half_is_not_a_chokepoint() -> None:
    regions = _graph([(1, 2, 1), (2, 5, 1), (1, 3, 1), (3, 5, 1), (1, 4, 1), (4, 5, 1)])
    assert find_chokepoints(regions, [1], [5]) == []


def test_only_shortest_walks_count_toward_the_share() -> None:
    regions = _graph([(1, 2, 1), (2, 4, 1), (1, 3, 5), (3, 4, 5)])
    shares = {tuple(c.regions): c.share for c in find_chokepoints(regions, [1], [4])}
    assert shares[(2,)] == 1.0
    assert (3,) not in shares


def test_unreachable_goal_gives_nothing() -> None:
    regions = _graph([(1, 2, 1), (3, 4, 1)])
    assert find_approaches(regions, [1], [4]) == []
    assert find_chokepoints(regions, [1], [4]) == []


def test_checkpoint_fixture_document_is_stable_and_has_the_second_stage_start_at_the_first_objective(
    tmp_path: Path,
) -> None:
    analyzer = registered()["approaches"]
    target = write(analyzer, FIXTURES, "fixture_checkpoint", tmp_path)
    document = json.loads(target.read_bytes())
    assert document["schema"] == {"name": "approaches", "version": 1}
    first, second = document["results"]["stages"]
    # The two doorway areas of the first stage are separate regions (each 25 wide).
    assert first["approach_count"] == 2
    assert second["approach_count"] == 1
    assert second["approaches"][0]["regions"][0] == 1
    assert second["approaches"][0]["regions"][-1] == 3
    assert [c["regions"] for c in second["chokepoints"] if c["kind"] == "region"] == [[5]]
    assert target.read_bytes() == write(analyzer, FIXTURES, "fixture_checkpoint", tmp_path).read_bytes()


@pytest.mark.parametrize("threshold", [0.0, 192.0, 1e9])
def test_region_ids_are_the_smallest_member_area(threshold: float) -> None:
    mesh = load_nav(FIXTURES / "fixture_checkpoint" / "fixture_checkpoint.nav")
    nav = build_nav_graph(mesh)
    for area, region in merge_areas(mesh, nav, threshold).items():
        assert region <= area
