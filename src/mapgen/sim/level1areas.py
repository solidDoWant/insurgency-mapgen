"""The area rows of level 1's input for many bots at once, as one compiled function.

A bot reads the areas nearest its own by path length (ties by id), its own first, and the goal area always: in the
last row when it is not near. With an order it reads its own area, then the nearest others, then the order's goal and
the next waypoints, each once; with too few rows the last waypoints are dropped. An area is seen from the enemy when
it is seen from an area where the bot knows an enemy to have been. Areas are rows of `AreaFeatures.ids` (`-1`: none),
for R rounds x L bots. Nothing here sorts the map's areas in a step: which are near each area is worked out once per
map (`area_tables`).
"""

from __future__ import annotations

import functools
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from scipy.sparse import csr_array
from scipy.sparse.csgraph import dijkstra

from mapgen.sim.areafeatures import FEATURES, UNITS, AreaFeatures, area_features
from mapgen.sim.countedareas import center_gaps, counted_links
from mapgen.sim.map import SimMap

NONE = -1
_AT = {name: k for k, name in enumerate(FEATURES)}


class AreaTables(NamedTuple):
    """What the rows read of a map with A areas."""

    ids: Any  # A
    centers: Any  # A x 3
    static: Any  # A x len(FEATURES)
    # A x K: the areas nearest each area by path length (ties by id), itself included; those out of reach come last.
    near: Any
    length: Any  # A x A: the path length from one area to another in `UNITS`, 0 with no path
    visible: Any  # A x A / 8: whether one area sees another, as bits
    links: Any  # A x most links of an area: the areas a bot walks to from each area, `NONE` past the last
    link_length: Any  # as `links`: how far each is, in `UNITS`
    counted: Any  # A: the area that a bot counts as standing in at the centre of each (`countedareas`)


class Known(NamedTuple):
    """What each bot (R x L) knows when it reads its rows. `throws` and `zones` have one row per round, bot or area."""

    reads: Any  # R x L: alive and in an area of the map
    area: Any  # R x L
    goal: Any  # R x L: without an order the area it goes to
    # R x L x W: the goal of the order it holds and the next waypoints; the goal is `NONE` without an order.
    ordered: Any
    has_order: Any  # R x L
    position: Any  # R x L x 3
    enemy: Any  # R x L x E x 3, relative to `position`
    enemy_known: Any  # R x L x E
    mate_area: Any  # R x L x M
    mate_known: Any  # R x L x M
    mate_goal: Any  # R x L: the goal area of each bot as its teammates know it
    zone: Any  # R x A: where a bot gets a new kit


def _walked(cache: AreaFeatures) -> tuple[Any, Any, Any, Any, Any]:
    """The links as bots are counted (`countedareas.counted_links`): the area each leaves, the area it goes to, the area
    a bot then counts as in and the length; and how far each area's centre is from that of the area it counts as."""
    row = {a: k for k, a in enumerate(cache.ids)}
    links = np.array([(row[a], row[b], d) for a, b, d in cache.graph.edges(data="distance")], np.float64).reshape(-1, 3)
    source, target = links[:, 0].astype(np.int64), links[:, 1].astype(np.int64)
    gap = center_gaps(cache.centers, cache.counted)
    number, leaves, leads, length = counted_links(source, target, links[:, 2], cache.counted, gap)
    return leaves, target[number], leads, length, gap


def path_lengths(cache: AreaFeatures) -> np.ndarray[Any, np.dtype[np.float64]]:
    """A x A: the length of the shortest path from each area to each other (inf: none), as bots are counted."""
    leaves, _, leads, length, gap = _walked(cache)
    size = len(cache.ids)
    # Of several links between two areas the shortest; a sparse matrix would add them up.
    order = np.lexsort((length, leads, leaves))
    order = order[np.unique(leaves[order] * size + leads[order], return_index=True)[1]]
    graph = csr_array((np.asarray(length[order], np.float64), (leaves[order], leads[order])), shape=(size, size))
    found = np.asarray(dijkstra(graph))
    entered = np.zeros(size, bool)
    entered[[k for k, a in enumerate(cache.ids) if cache.graph.in_degree(a)]] = True
    # The way to an area where a bot counts as in another one is the way to that one and on to its centre.
    for area in np.flatnonzero(entered & (cache.counted != np.arange(size))):
        found[:, area] = found[:, cache.counted[area]] + gap[area]
        found[area, area] = 0.0
    return found


def _links(cache: AreaFeatures) -> tuple[Any, Any]:
    """`AreaTables.links` and `AreaTables.link_length`."""
    leaves, target, _, far, _ = _walked(cache)
    size = len(cache.ids)
    order = np.argsort(leaves, kind="stable")
    count = np.bincount(leaves, minlength=size)
    slot = np.arange(len(order)) - (np.cumsum(count) - count)[leaves[order]]
    links = np.full((size, max(int(count.max(initial=0)), 1)), NONE, np.int32)
    length = np.zeros(links.shape, np.float32)
    links[leaves[order], slot], length[leaves[order], slot] = target[order], far[order] / UNITS
    return jnp.asarray(links), jnp.asarray(length)


def area_tables(cache: AreaFeatures, rows: int, waypoints: int) -> AreaTables:
    """The tables for views of `rows` areas with orders of `waypoints` next waypoints."""
    length = path_lengths(cache)
    # A view leaves out the bot's own area and what the order names, and still fills its rows.
    room = min(rows + waypoints + 2, len(cache.ids))
    near = np.stack([np.argsort(line, kind="stable")[:room] for line in length])
    return AreaTables(
        jnp.asarray(cache.ids, jnp.int32),
        jnp.asarray(cache.centers, jnp.float32),
        jnp.asarray(cache.static, jnp.float32),
        jnp.asarray(near, jnp.int32),
        jnp.asarray(np.where(np.isfinite(length), length / UNITS, 0.0), jnp.float32),
        jnp.asarray(np.packbits(cache.visible, axis=1, bitorder="little")),
        *_links(cache),
        jnp.asarray(cache.counted, jnp.int32),
    )


class MapAreas(NamedTuple):
    """The area cache of one map with its tables on the device."""

    source: SimMap  # kept, so that the ids in the key stay its own
    cache: AreaFeatures
    tables: AreaTables


MAPS_KEPT = 32
_MAPS: dict[tuple[int, ...], MapAreas] = {}


def map_areas(sim: SimMap, rows: int, waypoints: int) -> MapAreas:
    """The cache and the tables of `sim`, built once per process for all maps that share its areas and links."""
    key = (*(id(part) for part in (sim.areas, sim.edges, sim.visibility, sim.blocked_links)), rows, waypoints)
    found = _MAPS.get(key)
    if found is None:
        cache = area_features(sim)
        found = MapAreas(sim, cache, area_tables(cache, rows, waypoints))
        if len(_MAPS) >= MAPS_KEPT:
            _MAPS.pop(next(iter(_MAPS)))
        _MAPS[key] = found
    return found


def _chosen(near: Any, area: Any, goal: Any, *, ordered: Any, has_order: Any, rows: int) -> Any:
    """`rows`: the areas one bot reads, `NONE` in an empty row."""
    empty = jnp.full(rows, NONE, jnp.int32)
    # Without an order: the nearest areas, and the goal in the last row when it is not one of them.
    plain = empty.at[: near.shape[0]].set(near[:rows])
    plain = plain.at[rows - 1].set(jnp.where((plain == goal).any(), plain[rows - 1], goal))
    # With one: its own area, the nearest others, then the goal and the waypoints, each once.
    earlier = jnp.tril(ordered[:, None] == ordered[None, :], -1).any(axis=1)
    wanted = (ordered != NONE) & (ordered != area) & ~earlier
    wanted &= jnp.cumsum(wanted) <= rows - 1
    count = wanted.sum()
    others = (near != area) & ~((near[:, None] == ordered) & wanted).any(axis=1)
    others &= jnp.cumsum(others) <= rows - 1 - count
    out = empty.at[0].set(area)
    out = out.at[jnp.where(others, jnp.cumsum(others), rows)].set(near, mode="drop")
    out = out.at[jnp.where(wanted, others.sum() + jnp.cumsum(wanted), rows)].set(ordered, mode="drop")
    return jnp.where(has_order, out, plain)


def _view(tables: AreaTables, k: Known, *, rows: int, contract: bool) -> tuple[Any, Any, Any]:
    """One bot's (areas, features, mask); `k` holds its own row of everything but `mate_goal` (its round's, with `NONE`
    for itself) and `zone` (its round's)."""
    chosen = _chosen(tables.near[k.area], k.area, k.goal, ordered=k.ordered, has_order=k.has_order, rows=rows)
    mask = k.reads & (chosen != NONE)
    at = jnp.maximum(chosen, 0)
    goal = jnp.where(k.has_order, k.ordered[0], k.goal)
    away = tables.centers[None] - (k.position + k.enemy)[:, None]
    enemy = jnp.argmin((away**2).sum(axis=-1), axis=-1)
    seen = (tables.visible[enemy][:, at >> 3] >> (at & 7)) & 1  # E x rows
    away = (tables.centers[at] - tables.centers[k.area]) / UNITS
    columns = {
        "from_bot": tables.length[k.area, at],
        "to_goal": tables.length[at, goal],
        "height": away[:, 2],
        **{name: away[:, axis] for axis, name in enumerate(("rel_x", "rel_y", "rel_z"))},
        "seen_from_enemy": ((seen == 1) & k.enemy_known[:, None]).any(axis=0),
        "mate_here": ((k.mate_area[:, None] == at) & k.mate_known[:, None]).any(axis=0),
        "enemy_here": ((enemy[:, None] == at) & k.enemy_known[:, None]).any(axis=0),
    }
    features = tables.static[at]
    for name, column in columns.items():
        features = features.at[:, _AT[name]].set(column.astype(jnp.float32))
    if contract:
        # In the order of `level1contract.AREA_COLUMNS`.
        told = ((k.mate_goal[:, None] == at) & (k.mate_goal[:, None] != NONE)).any(axis=0)
        features = jnp.concatenate([features, jnp.stack([k.zone[at], told], axis=1).astype(jnp.float32)], axis=1)
    return jnp.where(mask, chosen, NONE), jnp.where(mask[:, None], features, 0.0), mask


@jax.jit
def throw_reaches(throws: tuple[Any, ...], source: Any, target: Any) -> Any:
    """R x L x N: whether a throw from the areas `source` (R x L x 1) reaches the areas `target` (R x L x N, or an axis
    of 1) in its round, by their numbers in the batch. `throws` is (the throw matrix, the column of each target in it,
    the pairs that a window keeps apart or None)."""
    matrix, column, windows = throws
    reach = matrix[source, column[target]]
    if windows is not None:
        near, far, clear = windows  # W, W and R x W: whether the panes between a pair are gone
        pair = (near == source[..., None]) & (far == target[..., None])
        reach |= (pair & clear[:, None, None, :]).any(axis=-1)
    return reach


@functools.partial(jax.jit, static_argnames=("rows", "contract"))
def area_views(
    tables: AreaTables, known: Known, number: Any, throws: Any, *, rows: int, contract: bool
) -> tuple[Any, Any, Any]:
    """(ids R x L x rows, features R x L x rows x columns, mask R x L x rows) of what every bot reads. `number` (A)
    is the number of each area in the batch and `throws` what `throw_reaches` reads (None: no throws)."""
    bots = known.area.shape[1]
    apart = jnp.where(jnp.eye(bots, dtype=bool), NONE, known.mate_goal[:, None, :])  # R x L x L
    each = Known(*(None if name == "zone" else 0 for name in Known._fields))
    view = functools.partial(_view, tables, rows=rows, contract=contract)
    chosen, features, mask = jax.vmap(jax.vmap(view, in_axes=(each,)))(known._replace(mate_goal=apart))
    at = jnp.maximum(chosen, 0)
    if throws is not None:
        reach = throw_reaches(throws, number[known.area][..., None], number[at])
        features = features.at[..., _AT["throw_reach"]].set(jnp.where(mask, reach, False).astype(jnp.float32))
    return jnp.where(mask, tables.ids[at], NONE), features, mask


__all__ = [
    "NONE",
    "AreaTables",
    "Known",
    "MapAreas",
    "area_tables",
    "area_views",
    "map_areas",
    "path_lengths",
    "throw_reaches",
]
