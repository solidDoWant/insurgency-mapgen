"""Our floor against the game's: where a player of a recording stood, how high does a player's box rest on our mesh?

A recorded foot position of a player on the ground is a measurement of the game's floor. Our height for it is that of
the highest floor surface inside the box's outline, not the one under its middle point: on a slope or at an edge the
box stands on its uphill side. `scripts/sim/floor-check.py` reads the recordings and prints the tables.

The box is dropped from `LIFT` units above the feet. A surface inside the outline that reaches from below that height
to above it cannot be rested on: our solid stands where the player stood (`Rest.inside`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from mapgen.geometry.collision import CollisionMesh

# Half the width of a player's box (32 by 32), less a little: recorded positions are rounded to 0.1, and a box that
# only touches a wall must not count as inside it.
HALF: Final = 15.9
LIFT: Final = 40.0
# A floor farther below the feet than this is none.
DEEP: Final = 256.0
# The game's highest step: a flat surface this far below the resting one inside the outline makes a place a stair.
STEP: Final = 18.0
KINDS: Final = ("displacement", "brush", "prop", "stairs/clip")
DISPLACEMENT, BRUSH, PROP, STAIRS = range(4)
# A sample counts as on the ground when the recorded vertical speed is zero this many seconds before and after it
# (the game sets it to zero while a player stands on something, on a slope too).
GROUND_SECONDS: Final = 0.25
STILL_SPEED: Final = 0.05
# Samples of the first seconds of a life are left out: a player is put on a spawn point, not yet on the floor.
SPAWN_SECONDS: Final = 1.0
_CELL: Final = 64.0
_PAIRS: Final = 200_000


def grounded(vz: NDArray[np.float64], stance: NDArray[np.int64], rate: float) -> NDArray[np.bool_]:
    """Which samples of one life, at `rate` a second, show a player standing or walking (not prone, sliding or on a
    ladder) with no vertical speed over the whole window around them."""
    window = max(1, round(rate * GROUND_SECONDS))
    still = (np.abs(vz) < STILL_SPEED) & (stance <= 1)
    count = len(still)
    mask = np.zeros(count, dtype=np.bool_)
    if count < 2 * window + 1:
        return mask
    total = np.concatenate([[0], np.cumsum(still)])
    mask[window : count - window] = total[2 * window + 1 :] - total[: count - 2 * window] == 2 * window + 1
    mask[: int(np.ceil(rate * SPAWN_SECONDS))] = False
    return mask


def clipped_heights(tri: NDArray[np.float64], half: float = HALF) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """The lowest and highest point of each of `tri` (N x 3 x 3) inside the square of half width `half` about the z
    axis; (inf, -inf) for a triangle with none."""
    # The part of a triangle inside a square has its corners at the triangle's corners inside the square, where the
    # triangle's sides cross the square's, and at the square's corners inside the triangle.
    heights, valid = [tri[:, :, 2]], [(np.abs(tri[:, :, :2]) <= half).all(axis=2)]
    side = np.roll(tri, -1, axis=1) - tri
    for axis in (0, 1):
        for limit in (-half, half):
            run = side[:, :, axis]
            level = np.abs(run) < 1e-9
            share = (limit - tri[:, :, axis]) / np.where(level, 1.0, run)
            other = tri[:, :, 1 - axis] + share * side[:, :, 1 - axis]
            heights.append(tri[:, :, 2] + share * side[:, :, 2])
            valid.append(~level & (share >= 0.0) & (share <= 1.0) & (np.abs(other) <= half))
    normal = np.cross(side[:, 0], side[:, 1])
    upright = np.abs(normal[:, 2]) < 1e-9
    corners = half * np.array([[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]])
    to_corner = corners[None, :, None] - tri[:, None, :, :2]  # triangle, corner of the square, side
    turn = side[:, None, :, 0] * to_corner[..., 1] - side[:, None, :, 1] * to_corner[..., 0]
    within = (turn >= 0.0).all(axis=2) | (turn <= 0.0).all(axis=2)
    rise = ((corners[None] - tri[:, None, 0, :2]) * normal[:, None, :2]).sum(axis=2)
    heights.append(tri[:, None, 0, 2] - rise / np.where(upright, 1.0, normal[:, 2])[:, None])
    valid.append(within & ~upright[:, None])
    z, ok = np.concatenate(heights, axis=1), np.concatenate(valid, axis=1)
    return np.where(ok, z, np.inf).min(axis=1), np.where(ok, z, -np.inf).max(axis=1)


@dataclass(frozen=True)
class Rest:
    """Where the box rests below each of N foot positions."""

    height: NDArray[np.float64]  # NaN where there is no floor within `DEEP`
    kind: NDArray[np.int8]  # an index into `KINDS`, of the surface it rests on (of the one it is inside, if `inside`)
    inside: NDArray[np.bool_]  # our solid reaches through the box
    flat: NDArray[np.bool_]  # on world or entity brushes that are flat under the whole box


class Floors:
    """The floor surfaces of a collision mesh, sorted into squares of `_CELL` units."""

    def __init__(self, mesh: CollisionMesh) -> None:
        keep = ~mesh.no_floor_faces
        self.mesh = mesh
        self.tri = mesh.vertices[mesh.faces[keep]]
        kind = np.full(len(mesh.faces), BRUSH, dtype=np.int8)
        kind[mesh.clip_faces] = STAIRS
        kind[mesh.prop_faces] = PROP
        kind[mesh.sheet_faces] = DISPLACEMENT
        self.kind = kind[keep]
        normal = np.cross(self.tri[:, 1] - self.tri[:, 0], self.tri[:, 2] - self.tri[:, 0])
        length = np.linalg.norm(normal, axis=1)
        self.level = np.abs(normal[:, 2]) > 0.999 * np.where(length > 0, length, np.inf)
        self.low, self.high = self.tri.min(axis=1), self.tri.max(axis=1)
        first = np.floor((self.low[:, :2] - HALF) / _CELL).astype(np.int64)
        last = np.floor((self.high[:, :2] + HALF) / _CELL).astype(np.int64)
        cells: dict[tuple[int, int], list[int]] = {}
        for face, ((x0, y0), (x1, y1)) in enumerate(zip(first.tolist(), last.tolist(), strict=True)):
            for x in range(x0, x1 + 1):
                for y in range(y0, y1 + 1):
                    cells.setdefault((x, y), []).append(face)
        self.cells = {key: np.array(faces) for key, faces in cells.items()}

    def rest(self, feet: NDArray[np.float64]) -> Rest:
        """Where the box rests below each of `feet` (N x 3)."""
        count = len(feet)
        height = np.full(count, -np.inf)
        kind = np.full(count, BRUSH, dtype=np.int8)
        inside = np.zeros(count, dtype=np.bool_)
        inside_kind = np.full(count, BRUSH, dtype=np.int8)
        level = np.zeros(count, dtype=np.bool_)  # the surface it rests on is flat
        keys, group = np.unique(np.floor(feet[:, :2] / _CELL).astype(np.int64), axis=0, return_inverse=True)
        order = np.argsort(group.ravel(), kind="stable")
        ends = np.cumsum(np.bincount(group.ravel(), minlength=len(keys)))
        for key, start, end in zip(keys.tolist(), np.concatenate([[0], ends[:-1]]), ends, strict=True):
            faces = self.cells.get((key[0], key[1]))
            if faces is None:
                continue
            size = max(1, _PAIRS // len(faces))
            for at in range(start, end, size):
                self._rest_of(
                    feet,
                    order[at : min(at + size, end)],
                    faces,
                    height=height,
                    kind=kind,
                    inside=inside,
                    inside_kind=inside_kind,
                    level=level,
                )
        found = np.isfinite(height)
        step = np.zeros(count, dtype=np.bool_)
        flat = found & ~inside & (kind == BRUSH) & level
        rows = np.flatnonzero(flat)
        if len(rows):
            corner = HALF - 0.9
            for dx, dy in ((0, 0), (-1, -1), (-1, 1), (1, -1), (1, 1)):
                start = np.stack([feet[rows, 0] + dx * corner, feet[rows, 1] + dy * corner, height[rows] + 0.1], axis=1)
                below = height[rows] - self.mesh.floor_below(start)
                flat[rows] &= np.abs(below) < 0.1
                step[rows] |= (below > 2.0) & (below <= STEP)
        kind = np.where(step, STAIRS, kind).astype(np.int8)
        return Rest(np.where(found, height, np.nan), np.where(inside, inside_kind, kind).astype(np.int8), inside, flat)

    def _rest_of(
        self,
        feet: NDArray[np.float64],
        rows: NDArray[np.int64],
        faces: NDArray[np.int64],
        *,
        height: NDArray[np.float64],
        kind: NDArray[np.int8],
        inside: NDArray[np.bool_],
        inside_kind: NDArray[np.int8],
        level: NDArray[np.bool_],
    ) -> None:
        at = feet[rows]
        low, high = self.low[faces], self.high[faces]
        near = (
            (low[None, :, 0] < at[:, None, 0] + HALF)
            & (high[None, :, 0] > at[:, None, 0] - HALF)
            & (low[None, :, 1] < at[:, None, 1] + HALF)
            & (high[None, :, 1] > at[:, None, 1] - HALF)
            & (low[None, :, 2] < at[:, None, 2] + LIFT)
            & (high[None, :, 2] > at[:, None, 2] - DEEP)
        )
        sample, picked = np.nonzero(near)
        if not len(sample):
            return
        face = faces[picked]
        local = self.tri[face].copy()
        local[:, :, :2] -= at[sample, None, :2]
        bottom, top = clipped_heights(local)
        limit = at[sample, 2] + LIFT
        through = (bottom < limit) & (top > limit)
        inside[rows[sample[through]]] = True
        inside_kind[rows[sample[through]]] = self.kind[face[through]]
        under = np.flatnonzero((top <= limit) & (top >= at[sample, 2] - DEEP))
        if not len(under):
            return
        # The highest of each sample: sorted by height, the last one written stays.
        # Of surfaces at one height a flat one counts: a box also has the upper edge of its sides there.
        under = under[np.lexsort((self.level[face[under]], np.round(top[under], 3)))]
        best = np.full(len(rows), -1)
        best[sample[under]] = under
        has = best >= 0
        height[rows[has]] = top[best[has]]
        kind[rows[has]] = self.kind[face[best[has]]]
        level[rows[has]] = self.level[face[best[has]]]


def differences(feet: NDArray[np.float64], rest: Rest) -> NDArray[np.float64]:
    """Ours less the game's, for each sample: positive where our floor is too high. `inf` where our solid reaches
    through the box, `-inf` where we have no floor."""
    diff: NDArray[np.float64] = np.where(np.isnan(rest.height), -np.inf, rest.height - feet[:, 2])
    return np.where(rest.inside, np.inf, diff)
