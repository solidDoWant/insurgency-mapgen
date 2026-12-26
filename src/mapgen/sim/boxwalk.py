"""Whether a standing player walks from one place to another near it, with the player's exact box on the mesh.

`mapgen.sim.hullfield` reads the mesh at grid points 8 units apart, so it can miss a narrow gap or a low edge that a
player passes. Here no height is sampled: for each place of the box on a grid of `MOVE` units, the triangles are cut to
the box's outline, which gives the exact heights at which the box would touch them. That is far too slow for play. The
map build uses it for the few links that the field blocks.
"""

from __future__ import annotations

import collections
import math
from typing import Final

import numpy as np
import numpy.typing as npt

from mapgen.sim.hullfield import FATAL_DROP, HULL_HALF_WIDTH, STANCE_HEIGHTS, STEP_HEIGHT

# The length of one move of the search, units: a wall thinner than this still stops the box, which is far wider.
MOVE: Final = 4.0
# The box is this much smaller on each side, so a face it only touches does not stop it.
_SKIN: Final = 0.03
# How far (units) from a start or an end the box may stand.
_NEAR: Final = 8.0
# How far (units) outside the two areas a way may lead.
_DETOUR: Final = 48.0


def _heights_under(tri: npt.NDArray[np.float64], x: float, y: float) -> npt.NDArray[np.float64]:
    """The lowest and highest point of each of `tri` (N x 3 x 3) inside the box's outline about (x, y), as rows; a
    triangle outside the outline has none."""
    half = HULL_HALF_WIDTH - _SKIN
    local = tri - np.array([x, y, 0.0])
    near = ((local[:, :, :2].min(axis=1) < half) & (local[:, :, :2].max(axis=1) > -half)).all(axis=1)
    local = local[near]
    if len(local) == 0:
        return np.zeros((0, 2))
    # The part of a triangle inside a square has its corners at the triangle's corners inside the square, where the
    # triangle's sides cross the square's, and at the square's corners inside the triangle.
    inside = (np.abs(local[:, :, :2]) <= half).all(axis=2)
    heights, valid = [local[:, :, 2]], [inside]
    side = np.roll(local, -1, axis=1) - local
    for axis in (0, 1):
        for limit in (-half, half):
            run = side[:, :, axis]
            level = np.abs(run) < 1e-9
            share = (limit - local[:, :, axis]) / np.where(level, 1.0, run)
            other = local[:, :, 1 - axis] + share * side[:, :, 1 - axis]
            heights.append(local[:, :, 2] + share * side[:, :, 2])
            valid.append(~level & (share >= 0.0) & (share <= 1.0) & (np.abs(other) <= half))
    normal = np.cross(side[:, 0], side[:, 1])
    upright = np.abs(normal[:, 2]) < 1e-9
    corners = half * np.array([[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]])
    to_corner = corners[None, :, None] - local[:, None, :, :2]  # triangle, corner of the square, side
    turn = side[:, None, :, 0] * to_corner[..., 1] - side[:, None, :, 1] * to_corner[..., 0]
    within = (turn >= 0.0).all(axis=2) | (turn <= 0.0).all(axis=2)
    rise = ((corners[None] - local[:, None, 0, :2]) * normal[:, None, :2]).sum(axis=2)
    heights.append(local[:, None, 0, 2] - rise / np.where(upright, 1.0, normal[:, 2])[:, None])
    valid.append(within & ~upright[:, None])
    z, ok = np.concatenate(heights, axis=1), np.concatenate(valid, axis=1)
    touched = ok.any(axis=1)
    return np.stack([np.where(ok, z, np.inf).min(axis=1), np.where(ok, z, -np.inf).max(axis=1)], axis=1)[touched]


def _stand(spans: npt.NDArray[np.float64], feet: float) -> float | None:
    """The feet height of the box moved to a place whose triangles are at `spans` (`_heights_under`), from the feet
    height `feet`: up by at most a step, then down onto what is under it. None when it does not fit, or when nothing
    is under it."""
    # With its feet at z the box touches a triangle when z is between these.
    low, high = spans[:, 0] - (STANCE_HEIGHTS[0] - _SKIN), spans[:, 1] - _SKIN
    at = feet
    while True:
        touching = (low < at) & (at < high)
        if not touching.any():
            break
        at = float(high[touching].max())
        if at > feet + STEP_HEIGHT:
            return None
    under = high[high <= at]
    return float(under.max()) if len(under) else None


def box_walks(
    tri: npt.NDArray[np.float64],
    source: npt.NDArray[np.float64],
    target: npt.NDArray[np.float64],
    *,
    most_fall: float = FATAL_DROP,
    most_rise: float = math.inf,
) -> bool:
    """Whether a standing player walks from the area with the corners `source` (4 x 3) to the one with the corners
    `target` on the triangles `tri` of the whole map: from the centre of the one to the centre of the other, in moves
    of `MOVE` along x or y, each up by at most a step and down by less than `most_fall`, by any way that stays within
    `_DETOUR` of the two areas and nowhere rises more than `most_rise` over the lowest place before it. An area whose
    centre has no room for the box is entered or left at any place in it."""
    both = np.concatenate([source, target])
    low, high = both.min(axis=0) - _DETOUR, both.max(axis=0) + _DETOUR
    pad = np.array([HULL_HALF_WIDTH, HULL_HALF_WIDTH, STANCE_HEIGHTS[0]])
    tri = tri[((tri.min(axis=1) <= high + pad) & (tri.max(axis=1) >= low - pad)).all(axis=1)]
    origin = source.mean(axis=0)
    seen: dict[tuple[int, int], npt.NDArray[np.float64]] = {}

    def stand(place: tuple[int, int], feet: float) -> float | None:
        if place not in seen:
            seen[place] = _heights_under(tri, origin[0] + place[0] * MOVE, origin[1] + place[1] * MOVE)
        return _stand(seen[place], feet)

    def places(corners: npt.NDArray[np.float64]) -> dict[tuple[int, int], float]:
        """Where the box stands about the centre of an area, else anywhere in it, with its feet heights."""
        centre = corners.mean(axis=0)
        half = np.ptp(corners[:, :2], axis=0) / 2
        for reach in (np.full(2, _NEAR), half):
            first = np.ceil((centre[:2] - reach - origin[:2]) / MOVE).astype(int)
            last = np.floor((centre[:2] + reach - origin[:2]) / MOVE).astype(int)
            found = {}
            for i in range(first[0], last[0] + 1):
                for j in range(first[1], last[1] + 1):
                    feet = stand((i, j), float(centre[2]))
                    if feet is not None and abs(feet - centre[2]) <= STEP_HEIGHT:
                        found[i, j] = feet
            if found:
                return found
        return {}

    ends = places(target)
    reached = places(source)
    # The lowest feet height on the way to each place; of two ways there, the one that stayed higher may rise more.
    lowest = dict(reached)
    waiting = collections.deque(reached)
    while waiting and ends:
        place = waiting.popleft()
        feet = reached[place]
        if place in ends and abs(ends[place] - feet) <= STEP_HEIGHT:
            return True
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            step = (place[0] + di, place[1] + dj)
            x, y = origin[0] + step[0] * MOVE, origin[1] + step[1] * MOVE
            better = step not in reached or (math.isfinite(most_rise) and lowest[place] > lowest[step])
            if not better or not (low[0] <= x <= high[0] and low[1] <= y <= high[1]):
                continue
            there = stand(step, feet)
            if there is None or feet - there >= most_fall or there - lowest[place] > most_rise:
                continue
            bottom = min(lowest[place], there)
            if step not in reached or bottom > lowest[step]:
                reached[step], lowest[step] = there, bottom
                waiting.append(step)
    return False


__all__ = ["MOVE", "box_walks"]
