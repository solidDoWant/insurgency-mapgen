"""Exposure and cover of an approach against a set of defender eye positions.

An approach polyline is walked in steps of `STEP` units (the last step ends on
the polyline's end). A step is *exposed* when a standing eye (`EYE_HEIGHT`
above it) is seen from at least one defender position. Sight uses the
collision mesh (`mapgen.geometry.collision`), which holds the world and solid
brush entities. Doors, breakables and glass are not in it, so they count as
neither cover nor blockers. There is no material penetration model: anything
in the mesh stops sight and bullets alike.

Cover is looked for in the spots within `COVER_DISTANCE` of the step: the step
itself and `RING_DIRECTIONS` directions at each of `COVER_RADII`. A spot counts
only when the straight walk from the step to it (at knee height) is clear and
its eye is not inside solid geometry. A spot gives

- *full cover* when a standing eye there is hidden from every defender, and
- *crouch cover* when a standing eye is seen by some defender but a crouching
  eye (`CROUCH_EYE_HEIGHT`) is hidden from all of them.

A step has full cover if any spot does, else crouch cover if any spot does.
Spots take the step's height, so cover on a slope is approximate.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np
from numpy.typing import NDArray

from mapgen.geometry.collision import CollisionMesh
from mapgen.model.spawnsafety import EYE_HEIGHT

STEP: Final = 64.0
COVER_DISTANCE: Final = 128.0
COVER_RADII: Final = (64.0, COVER_DISTANCE)
RING_DIRECTIONS: Final = 8
# Measured in the game (`crouch_eye` in the engine golden values).
CROUCH_EYE_HEIGHT: Final = 44.0
KNEE_HEIGHT: Final = 18.0
# A pair of defenders needs this many segments per ray batch to stay in memory.
_BATCH: Final = 200_000


@dataclass(frozen=True)
class Exposure:
    steps: int
    exposed: int
    full_cover: int
    crouch_cover: int

    @property
    def exposed_share(self) -> float:
        return self.exposed / self.steps if self.steps else 0.0

    @property
    def covered_share(self) -> float:
        return (self.full_cover + self.crouch_cover) / self.steps if self.steps else 0.0


def walk_steps(polyline: Sequence[Sequence[float]], step: float = STEP) -> NDArray[np.float64]:
    """Points every `step` units along the polyline, from its start to its end (both included)."""
    points = np.asarray(polyline, dtype=np.float64).reshape(-1, 3)
    if len(points) < 2:
        return points
    seg = np.linalg.norm(np.diff(points, axis=0), axis=1)
    along = np.concatenate([[0.0], np.cumsum(seg)])
    total = along[-1]
    if total == 0:
        return points[:1]
    marks = np.unique(np.append(np.arange(0.0, total, step), total))
    return np.stack([np.interp(marks, along, points[:, axis]) for axis in range(3)], axis=1)


def _up(height: float) -> NDArray[np.float64]:
    return np.array((0.0, 0.0, height))


def _hidden(mesh: CollisionMesh, eyes: NDArray[np.float64], defenders: NDArray[np.float64]) -> NDArray[np.bool_]:
    """For each eye, whether no defender sees it."""
    seen = np.zeros(len(eyes), dtype=np.bool_)
    per_batch = max(1, _BATCH // max(1, len(defenders)))
    for lo in range(0, len(eyes), per_batch):
        chunk = eyes[lo : lo + per_batch]
        pairs = np.stack(
            [
                np.repeat(chunk[:, None, :], len(defenders), axis=1),
                np.broadcast_to(defenders[None], (len(chunk), len(defenders), 3)),
            ],
            axis=2,
        ).reshape(-1, 2, 3)
        visible = mesh.visible_many(pairs).reshape(len(chunk), len(defenders))
        seen[lo : lo + per_batch] = visible.any(axis=1)
    return ~seen


def _offsets() -> NDArray[np.float64]:
    angles = np.arange(RING_DIRECTIONS) * 2 * np.pi / RING_DIRECTIONS
    ring = [(r * np.cos(a), r * np.sin(a), 0.0) for r in COVER_RADII for a in angles]
    return np.array([(0.0, 0.0, 0.0), *ring], dtype=np.float64)


def measure_exposure(
    mesh: CollisionMesh, polyline: Sequence[Sequence[float]], defenders: NDArray[np.float64]
) -> Exposure:
    """Exposure and cover of one approach against defender eye positions (shape (N, 3))."""
    steps = walk_steps(polyline)
    if len(steps) == 0 or len(defenders) == 0:
        return Exposure(len(steps), 0, 0, 0)
    offsets = _offsets()
    spots = steps[:, None, :] + offsets[None]  # (steps, spots, 3)
    count, per = spots.shape[:2]
    flat = spots.reshape(-1, 3)
    standing = flat + _up(EYE_HEIGHT)
    crouching = flat + _up(CROUCH_EYE_HEIGHT)
    walk = np.stack([np.repeat(steps, per, axis=0) + _up(KNEE_HEIGHT), flat + _up(KNEE_HEIGHT)], axis=1)
    usable = mesh.walkable_many(walk) & ~mesh.inside_solid(standing)
    usable[::per] = True  # the step itself
    hidden_standing = _hidden(mesh, standing, defenders) & usable
    hidden_crouching = _hidden(mesh, crouching, defenders) & usable
    full = hidden_standing.reshape(count, per).any(axis=1)
    crouch = hidden_crouching.reshape(count, per).any(axis=1) & ~full
    exposed = ~_hidden(mesh, steps + _up(EYE_HEIGHT), defenders)
    return Exposure(count, int(exposed.sum()), int(full.sum()), int(crouch.sum()))
