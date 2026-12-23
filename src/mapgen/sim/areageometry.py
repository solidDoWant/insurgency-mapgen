"""The per-area and per-edge arrays of a simulator map, and the distance an agent covers along an edge."""

from __future__ import annotations

from typing import Any, Final

import numpy as np
import numpy.typing as npt

from mapgen.model.navgraph import LADDER_SPEED
from mapgen.sim import ladders
from mapgen.sim.map import SimArea, SimMap
from mapgen.sim.movement import RUN_SPEED

# Edge kinds on which an agent passes into the target area halfway; on the
# others (ladder, drop) it stays in the area it leaves until it arrives.
_CROSSING_KINDS: Final = frozenset({"walk", "jump"})

Floats = npt.NDArray[np.float64]
Ints = npt.NDArray[np.int64]
Bools = npt.NDArray[np.bool_]


def _rect(area: SimArea) -> tuple[float, float, float, float]:
    xs = [c[0] for c in area.corners]
    ys = [c[1] for c in area.corners]
    return min(xs), min(ys), max(xs), max(ys)


def distance_travelled(xp: Any, fraction: Any, fraction_knots: Any, distance_knots: Any) -> Any:
    """The distance an agent has covered along its edge `fraction` of the way through the edge's time, between
    the knots of `_Geometry.fraction_knots` and `_Geometry.distance_knots`. `xp` is numpy or jax.numpy."""
    index = (fraction[..., None] >= fraction_knots[..., 1:5]).sum(axis=-1)[..., None]
    f0 = xp.take_along_axis(fraction_knots, index, axis=-1)[..., 0]
    f1 = xp.take_along_axis(fraction_knots, index + 1, axis=-1)[..., 0]
    d0 = xp.take_along_axis(distance_knots, index, axis=-1)[..., 0]
    d1 = xp.take_along_axis(distance_knots, index + 1, axis=-1)[..., 0]
    span = f1 - f0
    t = xp.clip(xp.where(span > 0, (fraction - f0) / xp.where(span > 0, span, 1.0), 0.0), 0.0, 1.0)
    return d0 + (d1 - d0) * t


def jump_edges(sim_map: SimMap) -> np.ndarray[Any, Any]:
    """Which edges of the map a player passes only with a jump."""
    return np.array([e.kind == "jump" for e in sim_map.edges], dtype=bool)


class _Geometry:
    """Per-area and per-edge arrays of a simulator map."""

    def __init__(self, sim_map: SimMap) -> None:
        self.index = {area.id: i for i, area in enumerate(sim_map.areas)}
        self.ids = np.array([a.id for a in sim_map.areas], dtype=np.int64)
        self.centers = np.array([a.center for a in sim_map.areas], dtype=np.float64).reshape(-1, 3)
        self.rects = np.array([_rect(a) for a in sim_map.areas], dtype=np.float64).reshape(-1, 4)
        # Corner heights: north-west, north-east, south-east, south-west.
        self.heights = np.array([[c[2] for c in a.corners] for a in sim_map.areas], dtype=np.float64).reshape(-1, 4)
        self.edge_index = {(e.source, e.target): i for i, e in enumerate(sim_map.edges)}
        count = len(sim_map.edges)
        self.distance = np.array([e.distance for e in sim_map.edges], dtype=np.float64)
        self.ladder = np.array([e.kind == "ladder" for e in sim_map.edges], dtype=bool)
        seconds = np.array([e.seconds for e in sim_map.edges], dtype=np.float64)
        self.source = np.array([self.index[e.source] for e in sim_map.edges], dtype=np.int64)
        self.target = np.array([self.index[e.target] for e in sim_map.edges], dtype=np.int64)
        self.crossing = np.array([e.kind in _CROSSING_KINDS for e in sim_map.edges], dtype=bool)
        # The path an agent follows on each edge: four points, three legs. On a ladder edge the agent
        # walks to the foot of the ladder (the border point of the area it leaves) and climbs straight up
        # or down there to the height of the area it reaches; only its eye follows the climb (`eye_z`).
        points = np.zeros((count, 4, 3), dtype=np.float64)
        if count:
            src, dst = self.rects[self.source], self.rects[self.target]
            low = np.maximum(src[:, :2], dst[:, :2])
            high = np.minimum(src[:, 2:], dst[:, 2:])
            middle = (low + high) / 2
            exit_xy = np.clip(middle, src[:, :2], src[:, 2:])
            entry_xy = np.clip(middle, dst[:, :2], dst[:, 2:])
            exit_z = self.height_at(self.source, exit_xy)
            entry_z = self.height_at(self.target, entry_xy)
            points[:, 0] = self.centers[self.source]
            points[:, 1, :2], points[:, 1, 2] = exit_xy, exit_z
            stay = ~self.crossing
            points[:, 2, :2] = np.where(stay[:, None], exit_xy, entry_xy)
            points[:, 2, 2] = np.where(stay, np.where(self.ladder, entry_z, exit_z), entry_z)
            # A ladder's last leg is the walk from the top of the climb to the middle of the area it reaches.
            points[:, 3] = np.where(stay[:, None] & ~self.ladder[:, None], points[:, 2], self.centers[self.target])
        self.points, self.fall = points, self._drop_heights(sim_map)
        legs = np.sqrt(((points[:, 1:] - points[:, :-1]) ** 2).sum(axis=2)) if count else np.zeros((0, 3))
        self.legs = legs
        # Each ladder edge is timed leg by leg: walk to the foot, mount, climb at the ladder speed, dismount,
        # walk to the middle of the area. `fraction_knots` are the fractions of the edge's time at which
        # each of those phases ends, `distance_knots` the distance travelled then.
        total = legs.sum(axis=1) if count else np.zeros(0)
        self.fraction_knots = np.zeros((count, 6), dtype=np.float64)
        self.fraction_knots[:, 1:] = 1.0
        self.distance_knots = np.repeat(total[:, None], 6, axis=1)
        self.distance_knots[:, 0] = 0.0
        if count:
            up = points[:, 2, 2] > points[:, 1, 2]
            mount = np.where(up, ladders.MOUNT_UP_SECONDS, ladders.MOUNT_DOWN_SECONDS)
            dismount = np.where(up, ladders.DISMOUNT_UP_SECONDS, ladders.DISMOUNT_DOWN_SECONDS)
            phases = np.stack(
                [legs[:, 0] / RUN_SPEED, mount, legs[:, 1] / LADDER_SPEED, dismount, legs[:, 2] / RUN_SPEED], axis=1
            )
            times = np.cumsum(phases, axis=1)
            moved = np.cumsum(np.stack([legs[:, 0], 0 * mount, legs[:, 1], 0 * mount, legs[:, 2]], axis=1), axis=1)
            safe = np.where(times[:, -1] > 0, times[:, -1], 1.0)
            ladder = self.ladder
            self.fraction_knots[ladder, 1:] = (times / safe[:, None])[ladder]
            self.distance_knots[ladder, 1:] = moved[ladder]
            seconds = np.where(ladder, times[:, -1], seconds)
        self.seconds = seconds

    def _drop_heights(self, sim_map: SimMap) -> Floats:
        """How far each drop edge falls: the height of the area it leaves above the one it reaches (0 for any
        other edge)."""
        fall = [
            max(self.centers[self.index[e.source], 2] - self.centers[self.index[e.target], 2], 0.0)
            if e.kind == "drop"
            else 0.0
            for e in sim_map.edges
        ]
        return np.array(fall, dtype=np.float64)

    def height_at(self, areas: Ints, xy: Floats) -> Floats:
        """Surface height of each area at its (x, y), bilinear between the corners."""
        rect = self.rects[areas]
        width = rect[..., 2] - rect[..., 0]
        depth = rect[..., 3] - rect[..., 1]
        u = np.divide(xy[..., 0] - rect[..., 0], width, out=np.zeros_like(width), where=width > 0)
        v = np.divide(xy[..., 1] - rect[..., 1], depth, out=np.zeros_like(depth), where=depth > 0)
        u, v = np.clip(u, 0.0, 1.0), np.clip(v, 0.0, 1.0)
        h = self.heights[areas]
        result: Floats = (
            h[..., 0] * (1 - u) * (1 - v) + h[..., 1] * u * (1 - v) + h[..., 2] * u * v + h[..., 3] * (1 - u) * v
        )
        return result
