"""Regions of the stock maps for the level-0 curriculum: a seeded sampler over simulator maps.

A region is the nav areas within a walking distance of one anchor area, taken from a simulator map
(`mapgen.sim.map.SimMap`) as played: the heights of the area centres, the stairs, drops, jumps and
ladders as edges, and the sight between the areas. Sight comes from rays cast through the collision
mesh the caller gives, which holds the collision models of static props; without a mesh it comes from
the map's ray matrix, then its nav matrix.

The sampler is a function of its seed and its inputs. The held-out maps are the stock maps the
calibration keeps out of its fit (`mapgen.sim.calibrate.split` with its seed and count), so the
exams of the curriculum play maps the policy never trained on. A training sample never names a
held-out map; a hold-out sample names nothing else. A region has the attributes of a micro-map
(`centers`, `neighbors`, `name`) plus `visible`, a matrix of which areas see each other, so the
level-0 environment plays either.

Level 1 uses the same sampler.
"""

from __future__ import annotations

import itertools
from collections.abc import Collection, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final

import networkx as nx
import numpy as np
import numpy.typing as npt

from mapgen.geometry.collision import CollisionMesh
from mapgen.sim.climbs import ClimbFeatures, apply_climbs
from mapgen.sim.map import SimMap, build_sim_map, cached_sim_map, sim_cache_dir

# The thirteen stock checkpoint maps.
STOCK_MAPS: Final = (
    "buhriz_coop",
    "contact_coop",
    "district_coop",
    "drycanal_coop",
    "embassy_coop",
    "heights_coop",
    "market_coop",
    "ministry_coop",
    "revolt_coop",
    "siege_coop",
    "sinjar_coop",
    "tell_coop",
    "verticality_coop",
)
# Walking distance, in units, from the anchor area to the farthest area of a region.
RADIUS: Final = 600.0
# The most areas of a region, nearest to the anchor first, and the fewest a region may have.
MAX_AREAS: Final = 24
MIN_AREAS: Final = 4
# Anchors tried for each region before the sampler gives up.
TRIES: Final = 64


class RegionError(ValueError):
    """The sampler cannot give the regions asked for."""


@dataclass(frozen=True, eq=False)
class Region:
    """A region of a stock map. Like a micro-map: area centres (N x 3, Hammer units) and the neighbours of
    each area, plus `visible` (N x N, symmetric, the diagonal true)."""

    map_name: str
    anchor: int
    area_ids: tuple[int, ...]
    centers: npt.NDArray[np.float32]
    neighbors: tuple[tuple[int, ...], ...]
    visible: npt.NDArray[np.bool_]
    # The movement kind (walk, jump, drop or ladder) of each edge, by pair of local area indices, both orders.
    edge_kinds: Mapping[tuple[int, int], str] = field(default_factory=dict)

    @property
    def name(self) -> str:
        return f"{self.map_name}@{self.anchor}"

    @property
    def height_span(self) -> float:
        """The height of the highest area centre above the lowest, in units."""
        return float(self.centers[:, 2].max() - self.centers[:, 2].min())


class RegionSource:
    """One simulator map as the sampler reads it, with the collision mesh that decides sight.

    Sight between two areas is cast once and kept, so sampling again costs no more rays."""

    def __init__(self, sim: SimMap, mesh: CollisionMesh | None = None) -> None:
        self.sim = sim
        self.mesh = mesh
        self._sight: dict[tuple[int, int], bool] = {}
        self._graph = sim.graph("human")

    def sees(self, pairs: list[tuple[int, int]]) -> list[bool]:
        """Whether each pair of area ids sees each other, in either direction."""
        missing = sorted({(min(a, b), max(a, b)) for a, b in pairs} - self._sight.keys())
        if missing:
            self._sight.update(zip(missing, self._cast(missing), strict=True))
        return [self._sight[(min(a, b), max(a, b))] for a, b in pairs]

    def _cast(self, pairs: list[tuple[int, int]]) -> list[bool]:
        sim = self.sim
        if self.mesh is not None:
            forward = sim.ray_sees_pairs(self.mesh, pairs)
            backward = sim.ray_sees_pairs(self.mesh, [(b, a) for a, b in pairs])
            return [bool(x) for x in forward | backward]
        matrix = sim.ray_visibility if sim.ray_visibility is not None else sim.visibility
        bits = np.unpackbits(matrix, axis=1)
        index = {a.id: i for i, a in enumerate(sim.areas)}
        return [bool(bits[index[a], index[b]] or bits[index[b], index[a]]) for a, b in pairs]


def held_out_maps(names: Collection[str] = STOCK_MAPS) -> frozenset[str]:
    """The maps of `names` the calibration holds out of its fit."""
    from mapgen.sim.calibrate import HELD_OUT, SPLIT_SEED, split  # noqa: PLC0415 - heavy import, needed only here

    return frozenset(split(sorted(names), SPLIT_SEED, HELD_OUT)[1])


def _region(source: RegionSource, name: str, anchor: int, radius: float, max_areas: int) -> Region | None:
    graph = source._graph
    reached = nx.single_source_dijkstra_path_length(graph, anchor, cutoff=radius, weight="distance")
    near = sorted(reached, key=lambda a: (reached[a], a))[:max_areas]
    chosen = set(near)
    # Keep the part of the ball that is joined to the anchor by edges between chosen areas.
    undirected = graph.subgraph(chosen).to_undirected()
    joined = nx.node_connected_component(undirected, anchor)
    ids = tuple(a for a in near if a in joined)
    if len(ids) < MIN_AREAS:
        return None
    by_id = {a.id: a for a in source.sim.areas}
    local = {a: i for i, a in enumerate(ids)}
    centers = np.array([by_id[a].center for a in ids], np.float32)
    neighbors = tuple(
        tuple(sorted({local[b] for b in set(undirected[a]) | set(graph.predecessors(a)) if b in local} - {local[a]}))
        for a in ids
    )
    pairs = [(ids[i], ids[j]) for i, j in itertools.combinations(range(len(ids)), 2)]
    visible = np.eye(len(ids), dtype=np.bool_)
    for (i, j), seen in zip(itertools.combinations(range(len(ids)), 2), source.sees(pairs), strict=True):
        visible[i, j] = visible[j, i] = seen
    kinds: dict[tuple[int, int], str] = {}
    for a, b, data in graph.subgraph(chosen).edges(data=True):
        if a in local and b in local:
            for pair in ((local[a], local[b]), (local[b], local[a])):
                if kinds.get(pair, "walk") == "walk":
                    kinds[pair] = data.get("kind", "walk")
    return Region(name, anchor, ids, centers, neighbors, visible, kinds)


def sample_regions(
    sources: Mapping[str, RegionSource],
    count: int,
    seed: int,
    *,
    holdout: bool,
    held_out: Collection[str] | None = None,
    radius: float = RADIUS,
    max_areas: int = MAX_AREAS,
    min_height_span: float = 0.0,
) -> tuple[Region, ...]:
    """`count` regions, drawn with `seed`: from the maps outside the held-out set for training, from the
    held-out maps alone when `holdout` is true. `held_out` defaults to the calibration's held-out maps.

    Each region has at least `min_height_span` units between its lowest and highest area centre.
    Raises `RegionError` when no region of the side of the split can be found."""
    if count < 1:
        raise RegionError("count must be at least 1")
    held = held_out_maps() if held_out is None else frozenset(held_out)
    names = sorted(n for n in sources if (n in held) == holdout)
    if not names:
        raise RegionError(f"no {'held-out' if holdout else 'training'} map among {sorted(sources)}")
    rng = np.random.default_rng(seed)
    regions: list[Region] = []
    for _ in range(count):
        for _try in range(TRIES):
            name = names[int(rng.integers(len(names)))]
            source = sources[name]
            anchor = source.sim.areas[int(rng.integers(len(source.sim.areas)))].id
            region = _region(source, name, anchor, radius, max_areas)
            if region is not None and region.height_span >= min_height_span:
                regions.append(region)
                break
        else:
            raise RegionError(f"no region of at least {min_height_span} units of height found in {TRIES} tries")
    return tuple(regions)


def load_sources(corpus: Path, names: Collection[str] = STOCK_MAPS) -> dict[str, RegionSource]:
    """The region sources of the corpus maps in `names`: the simulator map and the collision mesh with the
    collision models of the static props from the corpus's `models/` folder."""
    sources: dict[str, RegionSource] = {}
    for name in sorted(names):
        bsp = corpus / name / f"{name}.bsp"
        sim, _ = cached_sim_map(bsp, sim_cache_dir(), build_sim_map)
        mesh = sim.collision_mesh(corpus / "models")
        sources[name] = RegionSource(apply_climbs(sim, ClimbFeatures(ladders=True, surfaces=True)), mesh)
    return sources


__all__ = [
    "MAX_AREAS",
    "MIN_AREAS",
    "RADIUS",
    "STOCK_MAPS",
    "Region",
    "RegionError",
    "RegionSource",
    "held_out_maps",
    "load_sources",
    "sample_regions",
]
