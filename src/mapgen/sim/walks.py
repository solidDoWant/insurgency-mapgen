"""The walk tables: the fastest walk (by edge time) from every area to each target area, and their cache.

`shortest_walks` runs scipy's Dijkstra (`scipy.sparse.csgraph.dijkstra`) from many targets at once on the
reversed graph of a movement class. The predecessor of an area in the tree of a target is the area its walk
enters next, so the first edge is the edge between the two, and the edge count is the area's depth in the
tree (found by pointer jumping). With two edges between the same areas the later one is the graph's, as in
`SimMap.graph`. An edge time of 0 stays an edge: the sparse matrix keeps it as an explicit entry.

Equal-time ties: when two walks from an area take the same time, the tree scipy's search builds picks one.
The pick depends only on the graph's arrays, which are built in a fixed order (by area index, then target
area index), so the same map always gives the same bytes. It may differ from the walk networkx picks, but
both walks take the same time.

`cached_walk_table` keeps the tables of every area as a target in the simulator cache, next to the map's
other files, in a compact form: for each target and area the slot of the first edge among the area's
outgoing edges (in the order above) and the edge count, each in the smallest unsigned type that holds them
with room for a "none" value. A stamp next to the table holds a sha256 of everything the walks depend on:
the BSP and `.nav` on disk, the movement class and the usable edges (index, ends and time), so a change to
any of them builds the table again.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final

import networkx as nx
import numpy as np
import numpy.typing as npt
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from mapgen.analyze.output import dumps

if TYPE_CHECKING:
    from mapgen.sim.map import Movement, SimMap

# Bump when the table's layout or the way it is built changes, so older cache files are built again.
WALK_FORMAT: Final = 1
_SUFFIX: Final = ".simwalk.npy"
_STAMP_SUFFIX: Final = ".simwalk.json"
# Targets searched in one scipy call: bounds the float64 distance and predecessor arrays it returns.
_CHUNK: Final = 256


class WalkError(ValueError):
    """A walk table cannot be built or stored."""


@dataclass(frozen=True)
class WalkGraph:
    """The edges a movement class walks, one per (area, area) pair, sorted by source then target area index."""

    area_count: int
    edge_of: npt.NDArray[np.int64]  # index into `SimMap.edges`
    source: npt.NDArray[np.int64]  # area index
    target: npt.NDArray[np.int64]  # area index
    seconds: npt.NDArray[np.float64]
    out_start: npt.NDArray[np.int64]  # area i's edges are [out_start[i], out_start[i + 1])


def walk_graph(sim: SimMap, movement: Movement) -> WalkGraph:
    """The graph of the movement class as arrays, with each pair's later edge kept."""
    index = {area.id: i for i, area in enumerate(sim.areas)}
    usable = sim.usable_edges(movement)
    count = len(sim.areas)
    edge_of = np.array([i for i, _ in usable], dtype=np.int64)
    source = np.array([index[e.source] for _, e in usable], dtype=np.int64)
    target = np.array([index[e.target] for _, e in usable], dtype=np.int64)
    seconds = np.array([e.seconds for _, e in usable], dtype=np.float64)
    key = source * count + target
    # np.unique gives the first of equal keys; on the reversed list that is the later edge.
    _, last = np.unique(key[::-1], return_index=True)
    keep = np.sort(len(key) - 1 - last)
    order = keep[np.argsort(key[keep], kind="stable")]
    source, target = source[order], target[order]
    out_start = np.searchsorted(source, np.arange(count + 1)).astype(np.int64)
    return WalkGraph(count, edge_of[order], source, target, seconds[order], out_start)


def _slot_dtype(limit: int) -> np.dtype[np.unsignedinteger]:
    """The smallest unsigned type whose largest value is above `limit`; that largest value means none."""
    for dtype in (np.uint8, np.uint16, np.uint32):
        if limit < np.iinfo(dtype).max:
            return np.dtype(dtype)
    raise WalkError(f"{limit} does not fit a walk table")


def shortest_slots(
    graph: WalkGraph, targets: npt.NDArray[np.int64]
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """T x N for the target area indices: the position in `graph`'s edge arrays of each area's first edge
    towards each target (-1 at the target or with no walk), and the walk's edge count (-1 with no walk)."""
    count = graph.area_count
    shape = (len(targets), count)
    positions = np.full(shape, -1, dtype=np.int64)
    hops = np.full(shape, -1, dtype=np.int64)
    if count == 0 or len(targets) == 0:
        return positions, hops
    if graph.seconds.size and not bool(np.all(graph.seconds >= 0)):
        raise WalkError("an edge has a negative or undefined time")
    backwards = csr_matrix((graph.seconds, (graph.target, graph.source)), shape=(count, count))
    pair_key = graph.source * count + graph.target
    columns = np.arange(count, dtype=np.int64)
    for begin in range(0, len(targets), _CHUNK):
        chunk = targets[begin : begin + _CHUNK]
        distance, predecessor = dijkstra(backwards, directed=True, indices=chunk, return_predecessors=True)
        reached = np.isfinite(distance)
        step = predecessor >= 0
        before = np.where(step, predecessor, columns[None, :]).astype(np.int64)
        # The pair (area, next area) is an edge of the graph; its position is the edge's.
        where = np.searchsorted(pair_key, columns[None, :] * count + before)
        positions[begin : begin + len(chunk)] = np.where(step, where, -1)
        # Pointer jumping: each pass adds the depth of the area `ahead` points to and doubles the jump.
        depth = step.astype(np.int64)
        ahead = before
        while True:
            further = np.take_along_axis(ahead, ahead, axis=1)
            if np.array_equal(further, ahead):
                break
            depth = depth + np.take_along_axis(depth, ahead, axis=1)
            ahead = further
        hops[begin : begin + len(chunk)] = np.where(reached, depth, -1)
    return positions, hops


def shortest_walks(
    graph: WalkGraph, targets: npt.NDArray[np.int64]
) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.int32]]:
    """`SimMap.next_hops`' two tables for the target area indices: the index into `SimMap.edges` of each
    area's first edge towards each target (-1 at the target or with no walk) and the edge count (-1 with no
    walk)."""
    shape = (len(targets), graph.area_count)
    first = np.full(shape, -1, dtype=np.int32)
    hops = np.full(shape, -1, dtype=np.int32)
    edges = graph.edge_of.astype(np.int32) if graph.edge_of.size else np.full(1, -1, dtype=np.int32)
    # One chunk at a time, so only the int32 results are held whole.
    for begin in range(0, len(targets), _CHUNK):
        positions, chunk_hops = shortest_slots(graph, targets[begin : begin + _CHUNK])
        rows = slice(begin, begin + len(positions))
        first[rows] = np.where(positions >= 0, edges[np.maximum(positions, 0)], -1)
        hops[rows] = chunk_hops
    return first, hops


def without_entries(graph: WalkGraph, removed: npt.NDArray[np.int64]) -> WalkGraph:
    """The graph without the edges that enter a `removed` area (by index): a walk never steps onto one, but an
    agent that stands on one can still walk off it."""
    keep = ~np.isin(graph.target, removed)
    source = graph.source[keep]
    out_start = np.searchsorted(source, np.arange(graph.area_count + 1)).astype(np.int64)
    return WalkGraph(graph.area_count, graph.edge_of[keep], source, graph.target[keep], graph.seconds[keep], out_start)


def nearest_reachable(graph: WalkGraph, rank: npt.NDArray[np.int64]) -> npt.NDArray[np.int64]:
    """For each area (by index), the area a walk from it reaches (itself included) with the lowest `rank`.

    Every area of a strongly connected component reaches the same areas, so the components' condensation
    (networkx) is walked from its sinks up, each taking the best of its own areas and its successors'."""
    count = graph.area_count
    digraph: nx.DiGraph[int] = nx.DiGraph()
    digraph.add_nodes_from(range(count))
    digraph.add_edges_from(zip(graph.source.tolist(), graph.target.tolist(), strict=True))
    condensed = nx.condensation(digraph)
    members: dict[int, set[int]] = nx.get_node_attributes(condensed, "members")
    best: dict[int, int] = {}
    for component in reversed(list(nx.lexicographical_topological_sort(condensed))):
        candidates = [min(members[component], key=lambda a: int(rank[a]))]
        candidates += [best[s] for s in condensed.successors(component)]
        best[component] = min(candidates, key=lambda a: int(rank[a]))
    mapping: dict[int, int] = condensed.graph["mapping"]
    return np.array([best[mapping[a]] for a in range(count)], dtype=np.int64)


def stage_walks(
    graph: WalkGraph,
    targets: npt.NDArray[np.int64],
    removed: npt.NDArray[np.int64],
    rank: npt.NDArray[np.int64] | None,
) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.int32], npt.NDArray[np.int32]]:
    """`shortest_walks`' tables for one stage, plus the area index each walk ends in (-1 with no walk).

    The walks leave out the edges into the `removed` areas (`without_entries`). With a `rank` of the areas
    (by distance to the stage's objective), an area with no walk to a target walks instead to the area it
    reaches with the lowest rank (`nearest_reachable`), so an agent cut off from its goal heads for the
    objective rather than standing still. Following such a walk edge by edge keeps the same end area: an
    area on it reaches no more than the area before it, and still reaches that end."""
    stage_graph = without_entries(graph, removed) if removed.size else graph
    first, hops = shortest_walks(stage_graph, targets)
    ends = np.where(hops >= 0, targets[:, None], -1).astype(np.int32)
    lost = hops < 0
    if rank is None or not lost.any():
        return first, hops, ends
    nearest = nearest_reachable(stage_graph, rank)
    needed = np.unique(nearest[np.flatnonzero(lost.any(axis=0))])
    near_first, near_hops = shortest_walks(stage_graph, needed)
    # Only the lost columns read these rows; the others' nearest area may have no row.
    row = np.minimum(np.searchsorted(needed, nearest), len(needed) - 1)
    columns = np.arange(graph.area_count)
    fallback_first = near_first[row, columns]
    fallback_hops = near_hops[row, columns]
    first = np.where(lost, fallback_first[None, :], first).astype(np.int32)
    hops = np.where(lost, fallback_hops[None, :], hops).astype(np.int32)
    ends = np.where(lost, nearest.astype(np.int32)[None, :], ends).astype(np.int32)
    return first, hops, ends


def encode(graph: WalkGraph, positions: npt.NDArray[np.int64], hops: npt.NDArray[np.int64]) -> npt.NDArray[np.void]:
    """The compact form (`table_dtype`) of `shortest_slots`' output: each first edge as its slot among the
    area's edges."""
    dtype = table_dtype(graph)
    table = np.empty(positions.shape, dtype=dtype)
    starts = graph.out_start[:-1][None, :]
    table["slot"] = np.where(positions >= 0, positions - starts, np.iinfo(dtype["slot"]).max)
    table["hops"] = np.where(hops >= 0, hops, np.iinfo(dtype["hops"]).max)
    return table


def decode(
    graph: WalkGraph, table: npt.NDArray[np.void], rows: npt.NDArray[np.int64]
) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.int32]]:
    """`shortest_walks`' tables for the rows (target area indices) of a compact table, decoded a chunk of rows
    at a time so a large table never needs more than the two results in memory."""
    shape = (len(rows), graph.area_count)
    first = np.full(shape, -1, dtype=np.int32)
    hops = np.full(shape, -1, dtype=np.int32)
    no_slot, no_hop = np.iinfo(table.dtype["slot"]).max, np.iinfo(table.dtype["hops"]).max
    edges = graph.edge_of.astype(np.int32) if graph.edge_of.size else np.full(1, -1, dtype=np.int32)
    starts = graph.out_start[:-1].astype(np.int32)[None, :]
    for begin in range(0, len(rows), _CHUNK):
        part = np.asarray(table[rows[begin : begin + _CHUNK]])
        slot = part["slot"].astype(np.int32)
        absent = slot == no_slot
        slot[absent] = 0
        slot += starts
        np.minimum(slot, len(edges) - 1, out=slot)
        picked = edges[slot]
        picked[absent] = -1
        first[begin : begin + len(part)] = picked
        hop = part["hops"].astype(np.int32)
        hop[part["hops"] == no_hop] = -1
        hops[begin : begin + len(part)] = hop
    return first, hops


def table_dtype(graph: WalkGraph) -> np.dtype[np.void]:
    """The compact table's record: the first edge's slot and the edge count, each with room for "none"."""
    degree = int(np.diff(graph.out_start).max(initial=0))
    # Every walk has fewer edges than there are areas.
    return np.dtype([("slot", _slot_dtype(degree)), ("hops", _slot_dtype(graph.area_count))])


def build_table(graph: WalkGraph, out: npt.NDArray[np.void]) -> None:
    """Fill `out` (N x N, `table_dtype`) with the compact table of every area as a target, row i for area i."""
    count = graph.area_count
    for begin in range(0, count, _CHUNK):
        rows = np.arange(begin, min(begin + _CHUNK, count), dtype=np.int64)
        out[begin : begin + len(rows)] = encode(graph, *shortest_slots(graph, rows))


def _file_sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def walk_stamp(sim: SimMap, movement: Movement, graph: WalkGraph) -> dict[str, object]:
    """What the walks of the movement class depend on: the source files and the usable edges."""
    edges = hashlib.sha256()
    edges.update(np.array([a.id for a in sim.areas], dtype="<i8").tobytes())
    for values, dtype in ((graph.edge_of, "<i8"), (graph.source, "<i8"), (graph.target, "<i8")):
        edges.update(values.astype(dtype).tobytes())
    edges.update(graph.seconds.astype("<f8").tobytes())
    bsp = sim.bsp_path
    return {
        "format": WALK_FORMAT,
        "movement": movement,
        "bsp_sha256": None if bsp is None else _file_sha256(bsp),
        "nav_sha256": sim.nav_sha256 if bsp is None else _file_sha256(bsp.with_suffix(".nav")),
        "edges_sha256": edges.hexdigest(),
        "dtype": str(table_dtype(graph).descr),
        "areas": graph.area_count,
    }


def walk_table_path(cache: Path, map_name: str, movement: Movement) -> Path:
    """The cache file of a map's walk table for the movement class."""
    if not map_name or Path(map_name).name != map_name or map_name in {".", ".."}:
        raise WalkError(f"map name {map_name!r} cannot name a cache file")
    return cache / f"{map_name}.{movement}{_SUFFIX}"


def cached_walk_table(sim: SimMap, movement: Movement, cache: Path) -> tuple[WalkGraph, npt.NDArray[np.void], bool]:
    """The graph and compact table of the movement class with every area as a target (memory-mapped from
    `cache`), and whether the cache already held it. A table whose stamp differs is built again and written."""
    graph = walk_graph(sim, movement)
    path = walk_table_path(cache, sim.map_name, movement)
    stamp_path = path.with_name(path.name.removesuffix(_SUFFIX) + _STAMP_SUFFIX)
    stamp = walk_stamp(sim, movement, graph)
    count = graph.area_count
    try:
        if json.loads(stamp_path.read_text(encoding="utf-8")) == stamp:
            table = np.load(path, mmap_mode="r", allow_pickle=False)
            if table.shape == (count, count) and table.dtype == table_dtype(graph):
                return graph, table, True
    except (OSError, ValueError):
        pass
    cache.mkdir(parents=True, exist_ok=True)
    stamp_path.unlink(missing_ok=True)
    partial = path.with_name(path.name + ".partial")
    out = np.lib.format.open_memmap(partial, mode="w+", dtype=table_dtype(graph), shape=(count, count))
    build_table(graph, out)
    out.flush()
    del out
    partial.replace(path)
    stamp_path.write_bytes(dumps(stamp))
    return graph, np.load(path, mmap_mode="r", allow_pickle=False), False
