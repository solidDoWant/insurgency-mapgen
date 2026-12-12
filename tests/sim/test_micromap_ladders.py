from __future__ import annotations

import itertools

import networkx as nx
import numpy as np

from mapgen.sim.curriculum import TERRAIN_KINDS
from mapgen.sim.level0env import Level0Config
from mapgen.sim.level0tables import map_tables
from mapgen.sim.micromaps import LADDER_RISE, is_holdout, micro_map, micro_maps, split
from mapgen.sim.terrain import edge_terrain

SIZES = {"corridor": (4, 8, 16), "corner": (4, 8, 16), "rooms": (2, 3)}


def test_a_ladder_map_has_a_ladder_link_between_two_heights() -> None:
    m = micro_map("ladder", 4, 0)
    links = [pair for pair, kind in m.edge_kinds.items() if kind == "ladder"]
    assert len(links) == 2
    for a, b in links:
        assert b in m.neighbors[a]
        assert abs(float(m.centers[b][2] - m.centers[a][2])) == LADDER_RISE
        assert edge_terrain("ladder", float(m.centers[b][2] - m.centers[a][2]), 128.0) == "ladder"


def test_a_walk_over_the_area_graph_crosses_the_ladder() -> None:
    m = micro_map("ladder", 3, 1)
    graph = nx.Graph([(a, b) for a, near in enumerate(m.neighbors) for b in near])
    low = int(np.argmin(m.centers[:, 2]))
    high = int(np.argmax(m.centers[:, 2]))
    path = nx.shortest_path(graph, low, high)
    assert any(m.edge_kinds.get(pair) == "ladder" for pair in itertools.pairwise(path))


def test_the_same_name_gives_the_same_ladder_map() -> None:
    a, b = micro_map("ladder", 4, 2), micro_map("ladder", 4, 2)
    assert a.centers.tobytes() == b.centers.tobytes()
    assert a.edge_kinds == b.edge_kinds


def test_ladder_training_puts_ladder_maps_in_training_and_in_the_holdout() -> None:
    train = Level0Config(ladder_training=True).maps()
    held = Level0Config(ladder_training=True, holdout=True).maps()
    assert any(m.name.startswith("ladder") for m in train)
    assert any(m.name.startswith("ladder") for m in held)
    assert all(is_holdout(m.name) for m in held)


def test_ladder_training_off_keeps_the_micro_map_set() -> None:
    expected = split(micro_maps(SIZES, 4))
    assert [m.name for m in Level0Config().maps()] == [m.name for m in expected[0]]
    assert [m.name for m in Level0Config(holdout=True).maps()] == [m.name for m in expected[1]]
    assert not any(m.name.startswith("ladder") for m in Level0Config().maps())


def test_the_tables_of_a_ladder_map_keep_the_ladder_as_a_terrain_kind() -> None:
    config = Level0Config(ladder_training=True, fixed_maps=(micro_map("ladder", 4, 0),))
    tables = map_tables(config)
    kinds = {int(k) for k in np.asarray(tables.terrain).ravel() if k >= 0}
    assert TERRAIN_KINDS.index("ladder") in kinds
