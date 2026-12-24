"""Where areas overlap a bot counts as standing in another area than the one it was sent to. The walks lead from one
such area to the next, so nobody walks in a circle."""

from __future__ import annotations

import math

import numpy as np
import pytest

from mapgen.sim import botpath, level2stage
from mapgen.sim.areafeatures import area_features
from mapgen.sim.countedareas import counted_in, lost_starts
from mapgen.sim.level1areas import path_lengths
from mapgen.sim.level2stage import refuse_circles
from mapgen.sim.map import SimArea, SimEdge, SimMap, SimObjective, SimStage, SimZone, visibility_matrix
from mapgen.sim.trainer import TrainConfig, TrainerError
from mapgen.sim.walks import seconds_to, walk_graph

START, UNDER, LAST, GOAL, OVER, SIDE = 1, 2, 3, 4, 5, 6
"""A street START, UNDER, LAST, GOAL along x. OVER lies ten units above the middle of UNDER, so a bot at the centre of
UNDER counts as in OVER, whose only way of its own leads back to START. SIDE is a longer way round."""


def _area(area_id: int, x: tuple[float, float], y: tuple[float, float] = (0.0, 100.0), z: float = 0.0) -> SimArea:
    corners = ((x[0], y[0], z), (x[1], y[0], z), (x[1], y[1], z), (x[0], y[1], z))
    return SimArea(area_id, (sum(x) / 2, sum(y) / 2, z), 0, corners, None)


def _map(
    *, goal: int = GOAL, broken: tuple[int, ...] = (), blocked: frozenset[tuple[int, int]] = frozenset()
) -> SimMap:
    areas = (
        _area(START, (0.0, 100.0)),
        _area(UNDER, (100.0, 300.0)),
        _area(LAST, (300.0, 400.0)),
        _area(GOAL, (400.0, 500.0)),
        _area(OVER, (150.0, 250.0), (20.0, 80.0), 10.0),
        _area(SIDE, (100.0, 300.0), (900.0, 1000.0)),
    )
    at = {a.id: a for a in areas}
    pairs = ((START, UNDER), (UNDER, LAST), (LAST, GOAL), (OVER, START), (START, SIDE), (SIDE, LAST), (UNDER, START))
    edges = tuple(SimEdge(a, b, d := math.dist(at[a].center, at[b].center), d / 200.0, "walk") for a, b in pairs)
    stage = SimStage(
        0,
        SimObjective("cache", at[goal].center, (goal,)),
        SimZone("attackers", 2, (at[START].center,), (START,)),
        None,
        broken_areas=broken,
    )
    blind = visibility_matrix([a.id for a in areas], {})
    return SimMap("code_map", 2, areas, edges, blind, (stage,), blocked_links=blocked, ray_visibility=blind)


def _followed(sim: SimMap, first: np.ndarray, start: int) -> list[tuple[int, int]]:
    """The edges a bot follows from `start` when it is read in the area it counts as standing in after each."""
    index, counted = {a.id: i for i, a in enumerate(sim.areas)}, counted_in(sim)
    area, out = index[start], []
    while first[area] >= 0 and len(out) < 20:
        edge = sim.edges[first[area]]
        out.append((edge.source, edge.target))
        area = counted[index[edge.target]]
    return out


STREET = [(START, UNDER), (UNDER, LAST), (LAST, GOAL)]


def test_a_bot_counts_as_in_the_highest_floor_at_the_centre() -> None:
    sim = _map()
    assert [sim.areas[i].id for i in counted_in(sim)] == [START, OVER, LAST, GOAL, OVER, SIDE]


def test_the_walk_goes_on_from_the_area_a_bot_counts_as_in() -> None:
    sim = _map()
    first, hops = sim.next_hops([GOAL])
    assert _followed(sim, first[0], START) == STREET
    assert _followed(sim, first[0], UNDER) == STREET[1:]
    assert _followed(sim, first[0], OVER) == STREET[1:]
    assert hops[0].tolist() == [3, 2, 1, 0, 2, 2]
    towards = sim.objective_walks(0)
    assert towards is not None
    assert _followed(sim, towards[0], START) == STREET


def test_a_walk_to_an_area_ends_where_a_bot_counts_as_in_it() -> None:
    sim = _map(goal=UNDER)
    first, hops = sim.next_hops([UNDER])
    assert _followed(sim, first[0], START) == [(START, UNDER)]
    assert hops[0].tolist()[:2] == [1, 0]
    assert (first[0, 4], hops[0, 4]) == (-1, 0)
    towards = sim.objective_walks(0)
    assert towards is not None
    assert sim.areas[towards[2][0]].id == UNDER
    seconds = seconds_to(walk_graph(sim, "human"), 1)
    assert seconds[1] == seconds[4] == 0.0
    assert np.isfinite(seconds[0])
    assert np.isinf(seconds[3])


def test_a_stage_that_lost_the_lower_area_goes_round_it() -> None:
    first, _ = (sim := _map(broken=(UNDER,))).stage_next_hops([GOAL], 0)
    assert _followed(sim, first[0], START) == [(START, SIDE), (SIDE, LAST), (LAST, GOAL)]


def test_the_check_finds_circles_and_spawn_areas_that_are_cut_off(monkeypatch) -> None:  # noqa: ANN001
    assert lost_starts(_map()) == ()
    (cut,) = lost_starts(_map(blocked=frozenset({(LAST, GOAL)})))
    assert (cut.stage, cut.starts, cut.circles, cut.cut) == (0, 1, (), (START,))
    # The tables as they were: from area to area, whatever a bot counts as in. SIDE is shut, or START goes that way.
    sim = _map()
    old = np.array([0, 1, 2, -1, 3, 5], np.int32)
    monkeypatch.setattr(SimMap, "stage_next_hops", lambda *_: (old[None], old[None]))
    (ring,) = lost_starts(sim)
    assert (ring.circles, ring.cut) == ((START,), ())


def test_level2_refuses_a_map_with_a_circle(monkeypatch) -> None:  # noqa: ANN001
    cut = _map(blocked=frozenset({(LAST, GOAL)}))
    refuse_circles({"code_map": _map(), "cut_map": cut})
    old = np.array([0, 1, 2, -1, 3, 5], np.int32)
    monkeypatch.setattr(SimMap, "stage_next_hops", lambda *_: (old[None], old[None]))
    with pytest.raises(TrainerError, match=rf"code_map stage 0 \(human\): 1 of 1 spawn areas, such as {START}"):
        refuse_circles({"code_map": _map()})


def test_a_level2_run_checks_the_maps_it_loads(monkeypatch, tmp_path) -> None:  # noqa: ANN001
    monkeypatch.setattr(level2stage, "_load", lambda names, *_, **__: {name: _map() for name in names})
    monkeypatch.setattr(level2stage, "refuse_routeless_stages", lambda *_: None)
    checked: list[str] = []
    monkeypatch.setattr(level2stage, "refuse_circles", checked.extend)
    config = TrainConfig(curriculum="level2", level2_train_maps=("one",), level2_holdout_maps=("two",))
    level2stage.Level2Environment(config, tmp_path, 0).maps()
    assert checked == ["one", "two"]


def test_the_lengths_the_learned_bots_read_are_those_of_the_same_walks() -> None:
    length = path_lengths(area_features(_map()))
    # START to OVER 151 units, on to the centre of UNDER 10, LAST 150 and GOAL 100: the ways a bot walks.
    assert length[0, 1] == 200.0 - 50.0 + 10.0
    assert length[4, 3] == 10.0 + 150.0 + 100.0
    assert length[0, 3] == 150.0 + length[4, 3]


def test_the_path_search_of_the_stock_bots_reads_the_same_links() -> None:
    sim = _map()
    tables = botpath.path_tables(sim, lambda table, *_: table)
    leaves = {
        sim.areas[k].id: {sim.edges[e].target for e in row if e >= 0} for k, row in enumerate(np.asarray(tables.edges))
    }
    assert leaves[OVER] == {START, LAST}
    assert np.asarray(tables.target)[0] == 4
