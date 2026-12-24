"""The area a bot counts as standing in at the centre of each area, and the links between areas as bots are counted.

The areas of a map overlap: a surface outside the nav lies over nav areas, and some nav areas lie over others. A bot is
in the highest floor within a step (`areagrid.area_at`). So at the centre of an area T it may count as standing in
another one, Y. A walk table that says "from X to T, from T on to U" then reads the row of Y next, whose walk may lead
back to T or X, and the bot walks in a circle for ever. `counted_links` gives the links as they are walked: a link to T
leads to Y, and the links that leave T leave Y too. On those links the way left falls with every one a bot follows.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import TYPE_CHECKING, Any, Final, NamedTuple

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    from mapgen.sim.map import Movement, SimMap

Indexes = npt.NDArray[np.int64]
_CHUNK: Final = 256
_MAPS_KEPT: Final = 64
# By the ids of the map's areas and edges; the map is kept with them, so the ids stay its own.
_COUNTED: OrderedDict[tuple[int, int, str], tuple[SimMap, Indexes]] = OrderedDict()


def _at_centers(sim: SimMap) -> Indexes:
    import jax  # noqa: PLC0415 - reading a map needs no device
    import jax.numpy as jnp  # noqa: PLC0415

    from mapgen.sim import areagrid  # noqa: PLC0415

    corners = np.array([a.corners for a in sim.areas], np.float32).reshape(-1, 4, 3)
    centers = np.array([a.center for a in sim.areas], np.float32).reshape(-1, 3)
    rects = np.concatenate([corners[:, 0, :2], corners[:, 2, :2]], axis=1)
    out = np.arange(len(centers), dtype=np.int64)
    # Only a centre inside another area's rectangle can count as that area.
    shared = [
        ((centers[k : k + _CHUNK, None, :2] >= rects[:, :2]) & (centers[k : k + _CHUNK, None, :2] <= rects[:, 2:]))
        .all(axis=-1)
        .sum(axis=1)
        != 1
        for k in range(0, len(centers), _CHUNK)
    ]
    several = np.flatnonzero(np.concatenate(shared)) if shared else out
    size = min(_CHUNK, len(centers))
    area_at = jax.jit(areagrid.area_at)
    for k in range(0, len(several), _CHUNK):
        some = several[k : k + _CHUNK]
        # One size, so one compiled program serves the whole map.
        points = np.concatenate([centers[some], np.zeros((size - len(some), 3), np.float32)])
        found = area_at(None, jnp.asarray(rects), jnp.asarray(corners[:, :, 2]), len(centers), jnp.asarray(points))
        out[some] = np.asarray(found)[: len(some)]
    return out


def counted_in(sim: SimMap, movement: Movement = "human") -> Indexes:
    """For each area (by index) the one that a player of the movement class counts as standing in at its centre. A stock
    bot on a surface outside the nav counts as in the nav area under it (`botpath.nav_areas_under`)."""
    key = id(sim.areas), id(sim.edges), movement
    if (found := _COUNTED.get(key)) is not None:
        _COUNTED.move_to_end(key)
        return found[1]
    if movement == "stock_bot":
        from mapgen.sim.botpath import nav_areas_under  # noqa: PLC0415

        counted = nav_areas_under(sim)[counted_in(sim)]
    else:
        counted = _at_centers(sim)
    counted.flags.writeable = False
    _COUNTED[key] = sim, counted
    while len(_COUNTED) > _MAPS_KEPT:
        _COUNTED.popitem(last=False)
    return counted


def counted_links(
    source: Indexes, target: Indexes, cost: npt.NDArray[np.float64], counted: Indexes, gap: npt.NDArray[np.float64]
) -> tuple[Indexes, Indexes, Indexes, npt.NDArray[np.float64]]:
    """The links as bots are counted (module docstring): for each its number among the given ones, the area it leaves,
    the area it leads to and its cost. A link that leaves an area T on from the area Y that a bot at its centre counts
    as in costs `gap` of T more, the way from the centre of Y to that of T. A link after which a bot still counts as in
    the area it left is none."""
    number = np.arange(len(source), dtype=np.int64)
    also = counted[source] != source
    number = np.concatenate([number, number[also]])
    leaves = np.concatenate([source, counted[source[also]]])
    leads = counted[target[number]]
    whole = np.concatenate([cost, cost[also] + gap[source[also]]])
    moves = leaves != leads
    return number[moves], leaves[moves], leads[moves], whole[moves]


def center_gaps(centers: Any, counted: Indexes) -> npt.NDArray[np.float64]:
    """How far the centre of each area is from that of the area a bot counts as standing in there."""
    centers = np.asarray(centers, np.float64).reshape(-1, 3)
    return np.linalg.norm(centers[counted] - centers, axis=1)


class LostStarts(NamedTuple):
    """The spawn areas of a stage's attackers from which the walk table never gets to the objective."""

    stage: int
    starts: int  # how many spawn areas the stage has on the map
    circles: tuple[int, ...]  # the ids of those whose walk comes back to an area it left
    cut: tuple[int, ...]  # the ids of those with no walk at all


def lost_starts(sim: SimMap, movement: Movement = "human") -> tuple[LostStarts, ...]:
    """The stages where a bot that follows the walk table from a spawn area never gets to the objective. Each link is
    followed to the area that the bot then counts as standing in (`mapgen.sim.countedareas`), as in play."""
    index = {a.id: i for i, a in enumerate(sim.areas)}
    counted = counted_in(sim, movement)
    leads = counted[np.array([index[e.target] for e in sim.edges] or [0], np.int64)]
    out = []
    for stage in sim.stages:
        goals = [a for a in stage.objective_areas if a in index]
        starts = (
            [] if stage.attacker_spawn is None else [index[a] for a in stage.attacker_spawn.nav_areas if a in index]
        )
        if not goals or not starts:
            continue
        first, _ = sim.stage_next_hops(goals, stage.index, movement)
        arrives = np.zeros(len(starts), bool)
        rings = np.zeros(len(starts), bool)
        for k, goal in enumerate(goals):
            row = first[k, :]
            step = np.where(row >= 0, leads[np.maximum(row, 0)], np.arange(len(sim.areas)))
            # Every pass doubles the links followed: more than the map has areas.
            for _ in range(len(sim.areas).bit_length()):
                step = step[step]
            end = step[counted[starts]]
            there = (end == index[goal]) | (end == counted[index[goal]])
            arrives |= there
            rings |= row[end] >= 0
        ids = [sim.areas[i].id for i in starts]
        circles = tuple(a for a, ring in zip(ids, rings, strict=True) if ring)
        cut = tuple(a for a, lost in zip(ids, ~arrives & ~rings, strict=True) if lost)
        if circles or cut:
            out.append(LostStarts(stage.index, len(ids), circles, cut))
    return tuple(out)


__all__ = ["LostStarts", "center_gaps", "counted_in", "counted_links", "lost_starts"]
