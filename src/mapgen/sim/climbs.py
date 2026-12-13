"""Ladders and jump-reachable surfaces the nav leaves out, in the played simulator map.

The simulator map keeps them apart from the played areas and edges
(`SimMap.climb_areas` and `SimMap.climb_edges`). `apply_climbs` adds them by
two curriculum feature flags, both off by default, so that with both off the
played map is the map as built. Like `mapgen.sim.doors`, it gives a map both
backends play unchanged.

It gives the map for one movement class. A human-like player uses every edge
it adds. A stock bot follows the nav only, so its map leaves out every edge
marked as not usable by stock bots. The surface areas are added for both
classes, so area indices agree between them; a stock bot just never reaches
them. A surface area's sight is its `from` area's: the same row and column of
the nav and ray matrices, since a player on a ledge beside the area sees about
what a player in it sees.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass, replace

import numpy as np
import numpy.typing as npt

from mapgen.sim.map import MOVEMENT_CLASSES, Movement, SimMap

__all__ = ["MOVEMENT_CLASSES", "ClimbFeatures", "Movement", "apply_climbs", "movement_of", "stock_bot_policy"]

# The policies that model the game's stock bots: their functions and factory classes.
_STOCK_BOT_POLICIES: list[object] = []


def stock_bot_policy[P](policy: P) -> P:
    """Mark a policy function or factory class as a model of the stock bots, which follow the nav only."""
    _STOCK_BOT_POLICIES.append(policy)
    return policy


def movement_of(policy: object) -> Movement:
    """The movement class of the team a policy plays: a stock bot for the stock-defender policy, else human-like.

    The policy decides it: a function bound with `functools.partial` is its function's, and a factory is its
    class's."""
    while isinstance(policy, functools.partial):
        policy = policy.func
    marked = any(policy is p or (isinstance(p, type) and isinstance(policy, p)) for p in _STOCK_BOT_POLICIES)
    return "stock_bot" if marked else "human"


@dataclass(frozen=True)
class ClimbFeatures:
    """The curriculum switches for the ladders and the jump-reachable surfaces the nav leaves out."""

    ladders: bool = False
    surfaces: bool = False


def apply_climbs(sim: SimMap, features: ClimbFeatures, movement: Movement = "human") -> SimMap:
    """The played map with the switched-on ladders and surfaces, for one movement class.

    With both switches off it is `sim` itself. The result holds no climbs of its own, so it is not applied twice."""
    if movement not in MOVEMENT_CLASSES:
        raise ValueError(f"movement class {movement!r} is not one of {list(MOVEMENT_CLASSES)}")
    if not features.ladders and not features.surfaces:
        return sim
    new_areas = sim.climb_areas if features.surfaces else ()
    added = tuple(e for e in sim.climb_edges if (features.ladders if e.kind == "ladder" else features.surfaces))
    edges = tuple(e for e in sim.edges + added if movement == "human" or e.stock_bots)
    index = {a.id: i for i, a in enumerate(sim.areas)}
    # Each surface area copies the sight of its first entry, the area its place and light come from.
    starts: dict[int, int] = {}
    for e in sim.climb_edges:
        if e.kind == "jump":
            starts.setdefault(e.target, e.source)
    sources = np.array([*range(len(sim.areas)), *(index[starts[a.id]] for a in new_areas)], dtype=np.int64)
    return replace(
        sim,
        areas=sim.areas + new_areas,
        edges=edges,
        visibility=_spread(sim.visibility, len(sim.areas), sources),
        ray_visibility=None if sim.ray_visibility is None else _spread(sim.ray_visibility, len(sim.areas), sources),
        climb_areas=(),
        climb_edges=(),
    )


def _spread(matrix: npt.NDArray[np.uint8], count: int, sources: npt.NDArray[np.int64]) -> npt.NDArray[np.uint8]:
    """The packed matrix over the areas `sources` names: row and column k are those of area `sources[k]`."""
    rows = np.unpackbits(matrix, axis=1, count=count).astype(bool)
    return np.packbits(rows[np.ix_(sources, sources)], axis=1)
