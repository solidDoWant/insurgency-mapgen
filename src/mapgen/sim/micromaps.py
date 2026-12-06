"""Training micro-maps: small area graphs in the shape of corridors, corners and room clusters.

The level-0 curriculum trains movement and aim on maps much smaller than a real map. Our own code
makes them in memory: each is a networkx graph of areas whose centres sit on a grid `SPACING` units
apart, jittered by a seeded generator. The shape, the size and the seed name the map, and the same name
always gives the same map. They have no BSP, VMF or nav file.

`split` puts each map in the training set or the hold-out set by a hash of its name, so a map stays on
its side whatever other maps are in the set. Hold-out maps are for exams only.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Final

import networkx as nx
import numpy as np

# Units between the centres of two neighbouring areas.
SPACING: Final = 128.0
# The largest seeded shift of an area centre on each horizontal axis, in units.
JITTER: Final = 16.0
# One map in this many is held out (by the hash of its name).
HOLDOUT_EVERY: Final = 5

SHAPES: Final = ("corridor", "corner", "rooms")


class MicroMapError(ValueError):
    """An unknown shape or a size the shape cannot have."""


@dataclass(frozen=True)
class MicroMap:
    """One micro-map: area centres (N x 3, Hammer units) and the areas next to each area."""

    shape: str
    size: int
    seed: int
    centers: np.ndarray
    neighbors: tuple[tuple[int, ...], ...]

    @property
    def name(self) -> str:
        return f"{self.shape}-{self.size}-{self.seed}"


def _graph(shape: str, size: int) -> nx.Graph[tuple[int, int]]:
    """The shape's areas as a graph whose nodes are (column, row) grid cells."""
    if shape == "corridor":
        if size < 2:
            raise MicroMapError(f"a corridor needs at least 2 areas, not {size}")
        corridor: nx.Graph[tuple[int, int]] = nx.path_graph([(i, 0) for i in range(size)])
        return corridor
    if shape == "corner":
        if size < 2:
            raise MicroMapError(f"a corner needs at least 2 areas on each leg, not {size}")
        cells = [(i, 0) for i in range(size)] + [(size - 1, j) for j in range(1, size)]
        corner: nx.Graph[tuple[int, int]] = nx.path_graph(cells)
        return corner
    if shape == "rooms":
        if size < 2:
            raise MicroMapError(f"a room needs at least 2 x 2 areas, not {size}")
        # Three square rooms in a row, each joined to the next by a one-area doorway.
        graph: nx.Graph[tuple[int, int]] = nx.Graph()
        door_row = size // 2
        for room in range(3):
            left = room * (size + 1)
            grid = nx.grid_2d_graph(size, size)
            graph.update(nx.relabel_nodes(grid, {(c, r): (left + c, r) for c, r in grid.nodes}))
            if room > 0:
                door = (left - 1, door_row)
                graph.add_edge((left - 2, door_row), door)
                graph.add_edge(door, (left, door_row))
        return graph
    raise MicroMapError(f"shape must be one of {list(SHAPES)}, not {shape!r}")


def micro_map(shape: str, size: int, seed: int) -> MicroMap:
    """The micro-map of `shape` at `size` (areas on a corridor or corner leg, or the side of a room)
    with area centres jittered by `seed`."""
    graph = _graph(shape, size)
    cells = sorted(graph.nodes)
    index = {cell: i for i, cell in enumerate(cells)}
    rng = np.random.default_rng(seed)
    jitter = rng.uniform(-JITTER, JITTER, (len(cells), 2))
    grid = np.array(cells, np.float64) * SPACING
    centers = np.zeros((len(cells), 3), np.float32)
    centers[:, :2] = grid + jitter
    neighbors = tuple(tuple(sorted(index[n] for n in graph.neighbors(cell))) for cell in cells)
    return MicroMap(shape=shape, size=size, seed=seed, centers=centers, neighbors=neighbors)


def is_holdout(name: str) -> bool:
    """Whether the map named `name` belongs to the hold-out set."""
    digest = hashlib.sha256(name.encode()).digest()
    return int.from_bytes(digest[:8], "big") % HOLDOUT_EVERY == 0


def micro_maps(sizes: dict[str, tuple[int, ...]], seeds: int) -> tuple[MicroMap, ...]:
    """Every map of each shape in `sizes` at each of its sizes, for seeds 0 to `seeds - 1`, by name."""
    maps = [micro_map(shape, size, seed) for shape in sorted(sizes) for size in sizes[shape] for seed in range(seeds)]
    return tuple(sorted(maps, key=lambda m: m.name))


def split(maps: tuple[MicroMap, ...]) -> tuple[tuple[MicroMap, ...], tuple[MicroMap, ...]]:
    """The training maps and the hold-out maps of `maps`."""
    return tuple(m for m in maps if not is_holdout(m.name)), tuple(m for m in maps if is_holdout(m.name))


__all__ = [
    "HOLDOUT_EVERY",
    "JITTER",
    "SHAPES",
    "SPACING",
    "MicroMap",
    "MicroMapError",
    "is_holdout",
    "micro_map",
    "micro_maps",
    "split",
]
