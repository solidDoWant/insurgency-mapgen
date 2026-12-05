"""The next-hop tables the policies walk: every walk follows real edges and is a shortest path by edge time."""

from __future__ import annotations

import math

import networkx as nx
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from mapgen.sim import walks
from mapgen.sim.map import SimArea, SimEdge, SimMap, visibility_matrix


def _area(i: int) -> SimArea:
    x0 = i * 100.0
    corners = ((x0, 0.0, 0.0), (x0 + 100, 0.0, 0.0), (x0 + 100, 100.0, 0.0), (x0, 100.0, 0.0))
    return SimArea(i, (x0 + 50, 50.0, 0.0), 0, corners, None)


def _map(count: int, edges: list[SimEdge]) -> SimMap:
    ids = list(range(1, count + 1))
    return SimMap("code_map", 2, tuple(_area(i) for i in ids), tuple(edges), visibility_matrix(ids, {}), ())


def _two_way(s: int, t: int, seconds: float, kind: str = "walk") -> list[SimEdge]:
    return [SimEdge(s, t, seconds * 200, seconds, kind), SimEdge(t, s, seconds * 200, seconds, kind)]


def tied_map() -> SimMap:
    """Two tied ways from 1 to 4 (through 2 or 3), a ladder up to 5 and back, one-way drops from 5 into 4 and
    from 6 into 1, a cheaper drop beside a slower walk from 7, and an area (8) that nothing leads to or from."""
    edges = [
        *_two_way(1, 2, 1.0),
        *_two_way(1, 3, 1.0),
        *_two_way(2, 4, 1.0),
        *_two_way(3, 4, 1.0),
        *_two_way(4, 5, 3.0, "ladder"),
        SimEdge(5, 4, 60.0, 0.5, "drop"),
        SimEdge(6, 1, 60.0, 0.5, "drop"),
        *_two_way(6, 2, 2.0, "jump"),
        SimEdge(7, 3, 60.0, 0.25, "drop"),
        *_two_way(7, 1, 2.0),
    ]
    return _map(8, edges)


def walk_problems(sim: SimMap, targets: list[int]) -> list[str]:
    """What is wrong with the walks of `sim.next_hops(targets)`, checked one table entry at a time: an edge that
    does not start in its area or is not in the graph, an edge that is not on a shortest path (its time plus the
    rest of the walk from its end is more than the area's shortest-path time), an edge count that is not one more
    than the rest of the walk's, or a walk where there is no path (or none where there is one). Each entry's walk
    has one edge fewer than the walk it continues, so every walk ends at its target and is a shortest path."""
    first, hops = sim.next_hops(targets)
    graph = sim.graph()
    index = {a.id: i for i, a in enumerate(sim.areas)}
    problems: list[str] = []
    for row, target in enumerate(targets):
        lengths = nx.single_source_dijkstra_path_length(graph.reverse(copy=False), target, weight="time")
        for start, column in index.items():
            edge_number, count = int(first[row, column]), int(hops[row, column])
            where = f"{start}->{target}"
            if start not in lengths:
                if count != -1 or edge_number != -1:
                    problems.append(f"{where}: a walk where there is no path")
            elif start == target:
                if count != 0 or edge_number != -1:
                    problems.append(f"{where}: the walk at its target is not empty")
            elif edge_number < 0:
                problems.append(f"{where}: no walk where there is a path")
            else:
                edge = sim.edges[edge_number]
                if edge.source != start or not graph.has_edge(edge.source, edge.target):
                    problems.append(f"{where}: edge {edge.source}->{edge.target} is not a way out of {start}")
                    continue
                seconds = graph.edges[edge.source, edge.target]["time"] + lengths.get(edge.target, math.inf)
                if not math.isclose(seconds, lengths[start], rel_tol=1e-9, abs_tol=1e-9):
                    problems.append(f"{where}: {seconds} s walked, the shortest path is {lengths[start]} s")
                if count != hops[row, index[edge.target]] + 1:
                    problems.append(f"{where}: {count} edges, one more than {hops[row, index[edge.target]]} expected")
    return problems


def test_every_walk_on_a_map_with_ties_ladders_and_drops_is_a_shortest_path() -> None:
    sim = tied_map()
    assert walk_problems(sim, [1, 2, 3, 4, 5, 6, 7, 8]) == []


def test_walks_take_a_cheaper_drop_and_climb_a_ladder() -> None:
    sim = tied_map()
    first, hops = sim.next_hops([3, 5])
    # From 7, the drop into 3 (0.25 s) beats walking through 1 (3 s).
    assert sim.edges[first[0, 6]].kind == "drop"
    assert hops[0, 6] == 1
    # From 1, the only way up to 5 ends with the ladder.
    assert hops[1, 0] == 3
    # Nothing leads into 8 or out of it.
    assert hops[0, 7] == -1
    assert first[0, 7] == -1


@st.composite
def graphs(draw: st.DrawFn) -> SimMap:
    """Random directed maps with small whole-second edge times, so that tied shortest paths are common."""
    count = draw(st.integers(2, 9))
    pairs = draw(
        st.lists(
            st.tuples(
                st.integers(1, count),
                st.integers(1, count),
                st.integers(1, 3),
                st.sampled_from(("walk", "jump", "drop", "ladder")),
            ),
            max_size=30,
        )
    )
    edges = [SimEdge(s, t, float(c) * 200, float(c), kind) for s, t, c, kind in pairs if s != t]
    return _map(count, edges)


@settings(max_examples=150, deadline=None)
@given(graphs())
def test_every_walk_on_a_random_map_is_a_shortest_path(sim: SimMap) -> None:
    assert walk_problems(sim, [a.id for a in sim.areas]) == []


def test_a_map_builds_each_targets_walks_once_and_reuses_them(monkeypatch: pytest.MonkeyPatch) -> None:
    sim = tied_map()
    targets = [a.id for a in sim.areas]
    first, hops = sim.next_hops(targets)
    fresh = tied_map().next_hops(targets[::-1])

    def no_search(*args: object, **kwargs: object) -> None:
        raise AssertionError("the walks were searched again")

    monkeypatch.setattr(walks, "dijkstra", no_search)
    again_first, again_hops = sim.next_hops(targets[::-1])
    assert (again_first == first[::-1]).all()
    assert (again_hops == hops[::-1]).all()
    assert (again_first == fresh[0]).all()
    assert (again_hops == fresh[1]).all()
    subset = sim.next_hops(targets[:1])
    assert (subset[0] == first[:1]).all()
    assert (subset[1] == hops[:1]).all()
