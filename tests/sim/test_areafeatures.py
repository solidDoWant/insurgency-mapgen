"""The per-area features of the level-1 input: map structure a policy can read on a map it has not seen."""

from __future__ import annotations

from typing import Any, NamedTuple

import jax.numpy as jnp
import networkx as nx
import numpy as np

from mapgen.sim.areafeatures import FEATURES, UNITS, AreaFeatures, area_features
from mapgen.sim.level1areas import Known, area_tables, area_views, map_areas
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


class View(NamedTuple):
    """What one bot reads: the area of each row (-1: empty), its features and whether it holds an area."""

    ids: Any
    features: Any
    mask: Any


WAYPOINTS = 3


def view_of(
    cache: AreaFeatures,
    bot_area: int,
    goal_area: int,
    rows: int,
    *,
    enemies: tuple[int, ...] = (),
    mates: tuple[int, ...] = (),
    throws: tuple[int, ...] = (),
    order: tuple[int, ...] = (),
) -> View:
    """The rows of one bot in the middle of `bot_area`; `order` holds the goal of its order and the next waypoints."""
    row = {a: k for k, a in enumerate(cache.ids)}
    size, bot = len(cache.ids), row[bot_area]
    where = cache.centers[bot]
    foes = np.asarray([cache.centers[row[a]] - where for a in enemies]).reshape(-1, 3)
    known = Known(
        reads=np.ones((1, 1), bool),
        area=np.full((1, 1), bot),
        goal=np.full((1, 1), row[goal_area]),
        ordered=np.asarray([row.get(a, -1) for a in order] + [-1] * (WAYPOINTS + 1 - len(order)))[None, None],
        has_order=np.full((1, 1), bool(order)),
        position=where[None, None].astype(np.float32),
        enemy=foes[None, None].astype(np.float32),
        enemy_known=np.ones((1, 1, len(enemies)), bool),
        mate_area=np.asarray([row[a] for a in mates], np.int32)[None, None],
        mate_known=np.ones((1, 1, len(mates)), bool),
        mate_goal=np.full((1, 1), -1),
        zone=np.zeros((1, size), bool),
    )
    matrix = np.zeros((size, size), bool)
    matrix[bot, [row[a] for a in throws]] = True
    number = jnp.arange(size)
    tables = area_tables(cache, rows, WAYPOINTS)
    got = area_views(tables, known, number, (jnp.asarray(matrix), number, None), rows=rows, contract=False)
    return View(*(np.asarray(v)[0, 0] for v in got))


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
    view = view_of(cache, 70, 33, 4)
    assert list(view.ids[:4]) == [70, 12, 33, 45]
    walk = view.features[:, _column("from_bot")] * 128.0
    assert list(walk) == [0.0, 100.0, 100.0, 200.0]
    to_goal = view.features[:, _column("to_goal")] * 128.0
    assert float(to_goal[0]) == 100.0


def test_a_slot_with_no_area_is_masked_and_zero() -> None:
    cache = area_features(_map())
    view = view_of(cache, 70, 91, 10)
    assert view.mask.tolist() == [True] * 6 + [False] * 4
    assert not view.features[6:].any()


def test_the_goal_area_stays_in_the_view_even_when_far() -> None:
    cache = area_features(_map())
    view = view_of(cache, 70, 91, 2)
    assert 91 in list(view.ids[:2])


def test_height_is_relative_to_the_bot_and_the_neighbour_count_is_the_links() -> None:
    cache = area_features(_map())
    view = view_of(cache, 70, 91, 6)
    row = list(view.ids).index(91)
    assert view.features[row, _column("height")] * 128.0 == 192.0
    assert view.features[row, _column("neighbours")] == 1 / 4  # one link, divided by a count of 4
    assert view.features[list(view.ids).index(33), _column("neighbours")] == 3 / 4


def test_the_same_map_gives_the_same_bytes() -> None:
    a = view_of(area_features(_map()), 12, 8, 6)
    b = view_of(area_features(_map()), 12, 8, 6)
    assert a.features.tobytes() == b.features.tobytes()
    assert a.ids.tobytes() == b.ids.tobytes()


def test_the_view_feature_columns_hold_no_area_id() -> None:
    cache = area_features(_map())
    view = view_of(cache, 70, 91, 6)
    assert np.isin(view.features, [70.0, 12.0, 33.0, 45.0, 8.0, 91.0]).sum() == 0


def _row(view: object, area: int, name: str) -> float:
    ids = list(view.ids)  # ty: ignore[missing-attribute]
    return float(view.features[ids.index(area), _column(name)])  # ty: ignore[missing-attribute]


def test_without_a_situation_the_dynamic_columns_are_zero() -> None:
    view = view_of(area_features(_map()), 12, 8, 6)
    for name in ("seen_from_enemy", "throw_reach", "under_fire", "mate_here", "enemy_here"):
        assert _row(view, 70, name) == 0.0
        assert not view.features[:, _column(name)].any()


def test_an_area_is_seen_from_the_enemy_when_the_last_known_enemy_area_sees_it() -> None:
    view = view_of(area_features(_map()), 12, 8, 6, enemies=(45,))
    assert {a: _row(view, a, "seen_from_enemy") for a in (33, 8, 45, 70, 91)} == {33: 1, 8: 1, 45: 0, 70: 0, 91: 0}
    assert _row(view, 45, "enemy_here") == 1.0
    assert _row(view, 33, "enemy_here") == 0.0


def test_the_teammate_and_throw_columns_follow_what_the_bot_knows() -> None:
    view = view_of(area_features(_map()), 12, 8, 6, mates=(33,), throws=(8, 45))
    assert [_row(view, a, "mate_here") for a in (33, 70)] == [1.0, 0.0]
    assert [_row(view, a, "throw_reach") for a in (8, 45, 33)] == [1.0, 1.0, 0.0]


def test_the_dynamic_columns_hold_no_area_id_and_repeat() -> None:
    a = view_of(area_features(_map()), 70, 91, 6, enemies=(91,), mates=(12,))
    b = view_of(area_features(_map()), 70, 91, 6, enemies=(91,), mates=(12,))
    assert a.features.tobytes() == b.features.tobytes()
    assert np.isin(a.features, [70.0, 12.0, 33.0, 45.0, 8.0, 91.0]).sum() == 0


def test_the_tables_of_a_map_are_built_once() -> None:
    sim = _map()
    assert map_areas(sim, 6, WAYPOINTS) is map_areas(sim, 6, WAYPOINTS)
    assert map_areas(sim, 6, WAYPOINTS) is not map_areas(_map(), 6, WAYPOINTS)


def _random_map(rng: np.random.Generator, count: int) -> SimMap:
    """Areas at whole coordinates, some of them out of reach of others and some equally far."""
    ids = [int(i) for i in rng.permutation(1000)[:count]]
    centers = rng.integers(-2000, 2000, (count, 3)).astype(float)
    areas = tuple(
        SimArea(i, (c := (x, y, z)), 0, (c, c, c, c), None) for i, (x, y, z) in zip(ids, centers, strict=True)
    )
    links = {(int(a), int(b)) for a, b in rng.integers(0, count, (2 * count, 2)) if a != b}
    edges = tuple(SimEdge(ids[a], ids[b], 100.0 * int(rng.integers(1, 5)), 0.5, "walk") for a, b in sorted(links))
    sees = {a: [int(b) for b in rng.choice(ids, min(8, count), replace=False)] for a in ids}
    return SimMap("code_map", None, areas, edges, visibility_matrix(ids, sees), ())


def _by_sorting(cache: AreaFeatures, bot: int, goal: int, rows: int, **known: tuple[int, ...]) -> View:
    """The rule of the rows in plain steps: every area of the map sorted by its path length."""
    from_bot = nx.single_source_dijkstra_path_length(cache.graph, bot, weight="distance")
    to_goal = nx.single_source_dijkstra_path_length(cache.graph.reverse(), goal, weight="distance")
    order = sorted(cache.ids, key=lambda a: (from_bot.get(a, np.inf), a))
    if known["order"]:
        wanted = [a for a in dict.fromkeys(known["order"]) if a != bot][: rows - 1]
        nearest = [a for a in order if a not in wanted and a != bot][: rows - 1 - len(wanted)]
        chosen = [bot, *nearest, *wanted]
    else:
        chosen = order[:rows] if goal in order[:rows] else [*order[: rows - 1], goal]
    row = {a: k for k, a in enumerate(cache.ids)}
    ids, features = np.full(rows, -1), np.zeros((rows, len(FEATURES)), np.float32)
    for k, area in enumerate(chosen):
        ids[k] = area
        features[k] = cache.static[row[area]]
        away = (cache.centers[row[area]] - cache.centers[row[bot]]) / UNITS
        columns = {
            "from_bot": from_bot.get(area, 0.0) / UNITS,
            "to_goal": to_goal.get(area, 0.0) / UNITS,
            "height": away[2],
            **dict(zip(("rel_x", "rel_y", "rel_z"), away, strict=True)),
            "seen_from_enemy": any(cache.visible[row[e], row[area]] for e in known["enemies"]),
            "throw_reach": area in known["throws"],
            "mate_here": area in known["mates"],
            "enemy_here": area in known["enemies"],
        }
        for name, value in columns.items():
            features[k, _column(name)] = value
    return View(ids, features, ids != -1)


def test_the_rows_are_those_of_sorting_the_whole_map() -> None:
    rng = np.random.default_rng(5)
    for count, rows in ((40, 6), (40, 3), (7, 10)):
        cache = area_features(_random_map(rng, count))
        for k in range(12):
            bot, goal, *some = (int(a) for a in rng.choice(cache.ids, 6))
            # Every second bot has an order: a goal and waypoints, repeats and its own area among them.
            order = (goal, some[0], some[k % 2], bot if k % 3 == 0 else some[1]) if k % 2 else ()
            known = {"enemies": tuple(some[:2]), "mates": tuple(some[1:]), "throws": tuple(some), "order": order}
            got, want = view_of(cache, bot, goal, rows, **known), _by_sorting(cache, bot, goal, rows, **known)
            assert got.ids.tolist() == want.ids.tolist()
            assert got.mask.tolist() == want.mask.tolist()
            assert np.array_equal(got.features, want.features)
