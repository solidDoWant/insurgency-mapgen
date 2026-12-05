"""The walk tables built with scipy: shortest walks like networkx's, and kept in the simulator cache."""

from __future__ import annotations

import math
import shutil
import tempfile
from pathlib import Path

import networkx as nx
import numpy as np
import numpy.typing as npt
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from mapgen.sim.map import MOVEMENT_CLASSES, Movement, SimArea, SimEdge, SimMap, build_sim_map, visibility_matrix

FIXTURES = Path(__file__).parent.parent / "fixtures"
# The fixture maps with a map script the simulator map reads.
FIXTURE_MAPS = ("fixture_checkpoint",)


def _area(i: int) -> SimArea:
    x0 = i * 100.0
    corners = ((x0, 0.0, 0.0), (x0 + 100, 0.0, 0.0), (x0 + 100, 100.0, 0.0), (x0, 100.0, 0.0))
    return SimArea(i, (x0 + 50, 50.0, 0.0), 0, corners, None)


def _map(count: int, edges: list[SimEdge]) -> SimMap:
    ids = list(range(1, count + 1))
    return SimMap("code_map", 2, tuple(_area(i) for i in ids), tuple(edges), visibility_matrix(ids, {}), ())


def networkx_walks(sim: SimMap, movement: Movement) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.int32]]:
    """The walk tables of every area as a target, searched one target at a time with networkx."""
    index = {a.id: i for i, a in enumerate(sim.areas)}
    edge_index = {(e.source, e.target): i for i, e in sim.usable_edges(movement)}
    backwards = sim.graph(movement).reverse(copy=False)
    count = len(sim.areas)
    first = np.full((count, count), -1, dtype=np.int32)
    hops = np.full((count, count), -1, dtype=np.int32)
    for row, area in enumerate(sim.areas):
        paths: dict[int, list[int]] = nx.single_source_dijkstra_path(backwards, area.id, weight="time")
        for start, path in paths.items():
            hops[row, index[start]] = len(path) - 1
            if len(path) > 1:
                first[row, index[start]] = edge_index[(start, path[-2])]
    return first, hops


def walk_seconds(sim: SimMap, first: npt.NDArray[np.int32], row: int, column: int) -> tuple[float, int]:
    """The time and edge count of the walk the table gives from area `column` to target row `row`."""
    index = {a.id: i for i, a in enumerate(sim.areas)}
    seconds, count = 0.0, 0
    while first[row, column] >= 0 and count <= len(sim.areas):
        edge = sim.edges[int(first[row, column])]
        seconds += edge.seconds
        count += 1
        column = index[edge.target]
    return seconds, count


def tie_rows(sim: SimMap, movement: Movement) -> tuple[int, list[str]]:
    """Rows where scipy's tables differ from networkx's, and the differences that are not equal-time ties."""
    first, hops = sim.next_hops([a.id for a in sim.areas], movement)
    reference_first, reference_hops = networkx_walks(sim, movement)
    differing = 0
    problems: list[str] = []
    for row in range(len(sim.areas)):
        if (first[row] == reference_first[row]).all() and (hops[row] == reference_hops[row]).all():
            continue
        differing += 1
        for column in np.flatnonzero((first[row] != reference_first[row]) | (hops[row] != reference_hops[row])):
            mine, _ = walk_seconds(sim, first, row, int(column))
            theirs, _ = walk_seconds(sim, reference_first, row, int(column))
            reached = (hops[row, column] >= 0) == (reference_hops[row, column] >= 0)
            if not reached or not math.isclose(mine, theirs, rel_tol=1e-9, abs_tol=1e-9):
                problems.append(f"{sim.areas[int(column)].id}->{sim.areas[row].id}: {mine} s, networkx {theirs} s")
    return differing, problems


@pytest.mark.parametrize("name", FIXTURE_MAPS)
@pytest.mark.parametrize("movement", MOVEMENT_CLASSES)
def test_scipy_walks_match_networkx_on_the_fixture_maps_up_to_equal_time_ties(name: str, movement: Movement) -> None:
    sim = build_sim_map(FIXTURES / name / f"{name}.bsp")
    _, problems = tie_rows(sim, movement)
    assert problems == []


@st.composite
def graphs(draw: st.DrawFn) -> SimMap:
    """Random directed maps with parallel edges, zero-time edges, edges stock bots skip and many ties."""
    count = draw(st.integers(1, 9))
    pairs = draw(
        st.lists(
            st.tuples(st.integers(1, count), st.integers(1, count), st.integers(0, 3), st.booleans()),
            max_size=35,
        )
    )
    edges = [SimEdge(s, t, float(c) * 200, float(c), "walk", stock) for s, t, c, stock in pairs if s != t]
    return _map(count, edges)


def _check_walks(sim: SimMap, movement: Movement, first: npt.NDArray[np.int32], hops: npt.NDArray[np.int32]) -> None:
    graph = sim.graph(movement)
    for row, target in enumerate(sim.areas):
        lengths = nx.single_source_dijkstra_path_length(graph.reverse(copy=False), target.id, weight="time")
        for column, start in enumerate(sim.areas):
            if start.id not in lengths:
                assert hops[row, column] == -1
                assert first[row, column] == -1
                continue
            seconds, count = walk_seconds(sim, first, row, column)
            assert count == hops[row, column]
            assert math.isclose(seconds, lengths[start.id], rel_tol=1e-9, abs_tol=1e-9)
            if count:
                assert sim.edges[int(first[row, column])].source == start.id
                assert movement == "human" or sim.edges[int(first[row, column])].stock_bots


@settings(max_examples=150, deadline=None)
@given(graphs())
def test_every_walk_reaches_its_target_in_its_edge_count_and_the_shortest_time(sim: SimMap) -> None:
    for movement in MOVEMENT_CLASSES:
        first, hops = sim.next_hops([a.id for a in sim.areas], movement)
        _check_walks(sim, movement, first, hops)


@settings(max_examples=60, deadline=None)
@given(graphs())
def test_walk_tables_read_from_the_cache_equal_the_searched_ones(sim: SimMap) -> None:
    targets = [a.id for a in sim.areas][::-1]
    with tempfile.TemporaryDirectory() as root:
        built = _map(len(sim.areas), list(sim.edges))
        assert built.load_walks(Path(root)) is False
        read = _map(len(sim.areas), list(sim.edges))
        assert read.load_walks(Path(root)) is True
        for movement in MOVEMENT_CLASSES:
            searched = sim.next_hops(targets, movement)
            for loaded in (built, read):
                first, hops = loaded.next_hops(targets, movement)
                assert (first == searched[0]).all()
                assert (hops == searched[1]).all()


def test_a_zero_time_edge_is_walked() -> None:
    # From 1 to 3: the zero-time edge into 2 and on (1 s) beats the direct edge (2 s).
    sim = _map(3, [SimEdge(1, 2, 0.0, 0.0, "drop"), SimEdge(2, 3, 200.0, 1.0, "walk"), SimEdge(1, 3, 400, 2.0, "walk")])
    first, hops = sim.next_hops([3])
    assert first[0, 0] == 0
    assert hops[0, 0] == 2


def test_the_later_of_two_edges_between_the_same_areas_is_walked() -> None:
    # The later edge is the graph's, even when the earlier one is faster.
    sim = _map(2, [SimEdge(1, 2, 200.0, 1.0, "walk"), SimEdge(1, 2, 400.0, 2.0, "jump")])
    first, hops = sim.next_hops([2])
    assert first[0, 0] == 1
    assert hops[0, 0] == 1


def _copy_fixture(tmp_path: Path, name: str) -> Path:
    folder = tmp_path / "maps"
    folder.mkdir()
    for suffix in (".bsp", ".nav", ".txt"):
        shutil.copy(FIXTURES / name / f"{name}{suffix}", folder)
    return folder / f"{name}.bsp"


def test_the_second_load_reads_the_walk_tables_and_a_changed_bsp_or_nav_builds_them_again(tmp_path: Path) -> None:
    bsp = _copy_fixture(tmp_path, "fixture_checkpoint")
    cache = tmp_path / "cache"
    sim = build_sim_map(bsp)
    targets = [a.id for a in sim.areas]
    searched = {m: sim.next_hops(targets, m) for m in MOVEMENT_CLASSES}
    assert build_sim_map(bsp).load_walks(cache) is False
    again = build_sim_map(bsp)
    assert again.load_walks(cache) is True
    for movement in MOVEMENT_CLASSES:
        first, hops = again.next_hops(targets, movement)
        assert (first == searched[movement][0]).all()
        assert (hops == searched[movement][1]).all()

    for changed in (bsp, bsp.with_suffix(".nav")):
        changed.write_bytes(changed.read_bytes() + b"\0")
        # The map keeps its areas and edges; only the file on disk changed.
        assert again.load_walks(cache) is False
        assert again.load_walks(cache) is True


def test_a_change_to_an_edge_time_builds_the_walk_tables_again(tmp_path: Path) -> None:
    edges = [SimEdge(1, 2, 200.0, 1.0, "walk"), SimEdge(2, 3, 200.0, 1.0, "walk")]
    assert _map(3, edges).load_walks(tmp_path) is False
    assert _map(3, edges).load_walks(tmp_path) is True
    slower = [edges[0], SimEdge(2, 3, 200.0, 1.5, "walk")]
    assert _map(3, slower).load_walks(tmp_path) is False


def test_the_walk_tables_in_the_cache_are_byte_identical_across_builds(tmp_path: Path) -> None:
    sim_bytes = []
    for run in ("one", "two"):
        build_sim_map(FIXTURES / "fixture_checkpoint" / "fixture_checkpoint.bsp").load_walks(tmp_path / run)
        sim_bytes.append({p.name: p.read_bytes() for p in sorted((tmp_path / run).iterdir())})
    assert sim_bytes[0] == sim_bytes[1]
    assert sim_bytes[0]
