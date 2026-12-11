"""The per-area features of the level-1 input: map structure a policy can read on a map it has not seen."""

from __future__ import annotations

import numpy as np

from mapgen.sim.areafeatures import FEATURES, area_features
from mapgen.sim.map import SimArea, SimEdge, SimMap, visibility_matrix

# Areas 1-3 are an open room that sees itself; 4-6 are a corridor that goes on from area 3, where each area sees
# only its neighbours along the corridor. Ids are shuffled so that no order of ids matches the order of the map.
ROOM, CORRIDOR = (70, 12, 33), (45, 8, 91)
LINKS = [(70, 12), (12, 33), (70, 33), (33, 45), (45, 8), (8, 91)]
HEIGHTS = {91: 192.0}


def _map() -> SimMap:
    ids = [*ROOM, *CORRIDOR]
    x = {i: n * 100.0 for n, i in enumerate(ids)}
    areas = tuple(
        SimArea(
            i,
            (x[i] + 50, 50.0, HEIGHTS.get(i, 0.0)),
            0,
            ((x[i], 0, 0), (x[i] + 100, 0, 0), (x[i] + 100, 100, 0), (x[i], 100, 0)),
            None,
        )
        for i in ids
    )
    edges = tuple(SimEdge(s, t, 100.0, 0.5, "walk") for a, b in LINKS for s, t in ((a, b), (b, a)))
    sees = {i: [j for j in ROOM if j != i] for i in ROOM}
    sees[33] += [45]
    sees[45] = [33, 8]
    sees[8] = [45, 91]
    sees[91] = [8]
    return SimMap("code_map", None, areas, edges, visibility_matrix(ids, sees), ())


def _column(name: str) -> int:
    return FEATURES.index(name)


def _cover(sim: SimMap) -> dict[int, float]:
    cache = area_features(sim)
    return {i: float(cache.static[k, _column("cover")]) for k, i in enumerate(cache.ids)}


def _room_only() -> SimMap:
    full = _map()
    keep = [a for a in full.areas if a.id in ROOM]
    edges = tuple(e for e in full.edges if e.source in ROOM and e.target in ROOM)
    ids = [a.id for a in keep]
    return SimMap(
        "code_map", None, tuple(keep), edges, visibility_matrix(ids, {i: [j for j in ids if j != i] for i in ids}), ()
    )


def test_an_open_room_has_no_cover_and_the_far_end_of_a_corridor_has_some() -> None:
    assert set(_cover(_room_only()).values()) == {0.0}
    cover = _cover(_map())
    assert cover[91] == 0.5  # of the two areas within two links, one cannot see it
    assert cover[91] > cover[12]


def test_the_view_has_the_bot_s_area_first_and_orders_the_rest_by_path_length() -> None:
    cache = area_features(_map())
    view = cache.view(bot_area=70, goal_area=33, rows=4)
    assert list(view.ids[:4]) == [70, 12, 33, 45]
    walk = view.features[:, _column("from_bot")] * 128.0
    assert list(walk) == [0.0, 100.0, 100.0, 200.0]
    to_goal = view.features[:, _column("to_goal")] * 128.0
    assert float(to_goal[0]) == 100.0


def test_a_slot_with_no_area_is_masked_and_zero() -> None:
    cache = area_features(_map())
    view = cache.view(bot_area=70, goal_area=91, rows=10)
    assert view.mask.tolist() == [True] * 6 + [False] * 4
    assert not view.features[6:].any()


def test_the_goal_area_stays_in_the_view_even_when_far() -> None:
    cache = area_features(_map())
    view = cache.view(bot_area=70, goal_area=91, rows=2)
    assert 91 in list(view.ids[:2])


def test_height_is_relative_to_the_bot_and_the_neighbour_count_is_the_links() -> None:
    cache = area_features(_map())
    view = cache.view(bot_area=70, goal_area=91, rows=6)
    row = list(view.ids).index(91)
    assert view.features[row, _column("height")] * 128.0 == 192.0
    assert view.features[row, _column("neighbours")] == 1 / 4  # one link, divided by a count of 4
    assert view.features[list(view.ids).index(33), _column("neighbours")] == 3 / 4


def test_the_same_map_gives_the_same_bytes() -> None:
    a = area_features(_map()).view(bot_area=12, goal_area=8, rows=6)
    b = area_features(_map()).view(bot_area=12, goal_area=8, rows=6)
    assert a.features.tobytes() == b.features.tobytes()
    assert a.ids.tobytes() == b.ids.tobytes()


def test_the_view_feature_columns_hold_no_area_id() -> None:
    cache = area_features(_map())
    view = cache.view(bot_area=70, goal_area=91, rows=6)
    assert np.isin(view.features, [70.0, 12.0, 33.0, 45.0, 8.0, 91.0]).sum() == 0
