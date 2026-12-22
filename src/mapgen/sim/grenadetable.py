"""A per-map table of where a scripted grenade throw lands, built with the flight of `mapgen.sim.grenadeenv`.

For every thrower area, target area and grenade kind the table holds what the scripted thrower
(`grenadeenv.scripted_policy`: the aimed arc, cooked so the grenade goes off as it lands) does and what comes of it:
the geometry between the two areas, the point where the grenade ends its flight, the seconds from the release to the
blast, the cook and the fuse. The flight is `grenadeenv.fly`, the one `grenadeenv.throw` uses, so a table entry and a
throw with the same inputs end at the same point.

A second table, `build(..., prone=True)`, holds the throws of a prone thrower: a lower eye and a slower throw.

Approximation: the thrower stands still at its area's eye point (the area centre plus the eye height), not at its exact
position inside the area, and the target point is the area centre just above the floor. A pair with no clear arc, or
outside the throwing range, has no entry (`valid` is false).

The table is a function of the region, its mesh and the constants of `grenadeenv` only, and `to_bytes` gives the same
bytes for the same inputs. Its size is `areas x areas x kinds` entries; the rows that are in range are flown in chunks.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Final, NamedTuple

import numpy as np
import numpy.typing as npt

from mapgen.geometry.collision import CollisionMesh
from mapgen.model.spawnsafety import EYE_HEIGHT
from mapgen.sim.explosives import LAND_HEIGHT, PRONE_EYE_HEIGHT
from mapgen.sim.grenadeenv import (
    FUSES,
    GRAVITIES,
    GRENADES,
    Episode,
    find_geometry,
    flight_seconds,
    fly,
    scripted_policy,
)

TABLE_VERSION: Final = 2
# Throws flown at once: bounds the memory of the flight (one row is about 6 KB of points).
CHUNK: Final = 2048

Floats = npt.NDArray[np.float64]


class LandingTable(NamedTuple):
    """Arrays indexed `[thrower area, target area, kind]` (kinds as `grenadeenv.GRENADES`). Entries with `valid`
    false hold zeros and `geometry` -1."""

    valid: npt.NDArray[np.bool_]
    geometry: npt.NDArray[np.int8]
    landing: Floats  # (..., 3) where the flight ends
    flight: Floats  # seconds from the release to the blast
    cook: Floats  # seconds the armed grenade is held after the press
    fuse: Floats  # the grenade's fuse (seconds)
    air: Floats  # seconds from the release to the first touch, or to the blast when that comes first

    def to_bytes(self) -> bytes:
        """A canonical encoding: a JSON header, then each array's bytes in field order."""
        header = {
            "version": TABLE_VERSION,
            "arrays": [
                [n, str(np.asarray(a).dtype), list(np.asarray(a).shape)]
                for n, a in zip(self._fields, self, strict=True)
            ],
        }
        parts = [json.dumps(header, sort_keys=True).encode(), b"\n"]
        parts.extend(np.ascontiguousarray(a).tobytes() for a in self)
        return b"".join(parts)

    def digest(self) -> str:
        return hashlib.sha256(self.to_bytes()).hexdigest()


def build(centers: npt.ArrayLike, mesh: CollisionMesh, prone: bool = False) -> LandingTable:
    """The landing table of the areas with these centres (N x 3) on `mesh`, for a standing or a prone thrower."""
    floors = np.asarray(centers, np.float64).reshape(-1, 3)
    count = len(floors)
    kinds = len(GRENADES)
    eyes = floors + np.array([0.0, 0.0, PRONE_EYE_HEIGHT if prone else EYE_HEIGHT])
    goals = floors + np.array([0.0, 0.0, LAND_HEIGHT])
    here, there = (a.ravel() for a in np.meshgrid(np.arange(count), np.arange(count), indexing="ij"))
    meshes = {0: mesh}

    valid = np.zeros((count, count, kinds), np.bool_)
    geometry = np.full((count, count, kinds), -1, np.int8)
    landing = np.zeros((count, count, kinds, 3))
    flight = np.zeros((count, count, kinds))
    cook = np.zeros((count, count, kinds))
    air = np.zeros((count, count, kinds))
    fuse = np.broadcast_to(np.asarray(FUSES, np.float64), (count, count, kinds)).copy()

    # The geometry depends on the kind only through its gravity: find it once per pair and gravity.
    by_gravity: dict[float, npt.NDArray[np.int64]] = {}
    for kind in range(kinds):
        if GRAVITIES[kind] not in by_gravity:
            found = np.empty(len(here), np.int64)
            for start in range(0, len(here), CHUNK):
                part = slice(start, start + CHUNK)
                same_map = np.zeros(len(found[part]), np.int64)
                found[part] = find_geometry(meshes, same_map, eyes[here[part]], goals[there[part]], kind, prone)
            by_gravity[GRAVITIES[kind]] = found
        found = by_gravity[GRAVITIES[kind]]
        pairs = np.flatnonzero(found >= 0)
        for start in range(0, len(pairs), CHUNK):
            rows = pairs[start : start + CHUNK]
            ep = _episode(kind, found[rows], eyes[here[rows]], goals[there[rows]], prone)
            action = scripted_policy(ep, 0)
            flown = fly(ep, action, meshes)
            h, t = here[rows], there[rows]
            valid[h, t, kind] = True
            geometry[h, t, kind] = found[rows]
            landing[h, t, kind] = flown.blast
            flight[h, t, kind] = flight_seconds(ep.grenade, action.underhand, action.cook)
            cook[h, t, kind] = action.cook
            air[h, t, kind] = flown.air
    return LandingTable(valid, geometry, landing, flight, cook, fuse, air)


def _episode(kind: int, geometry: Any, origin: Floats, target: Floats, prone: bool) -> Episode:
    flat = target[:, :2] - origin[:, :2]
    return Episode(
        grenade=np.full(len(origin), kind, np.int64),
        geometry=geometry.astype(np.int64),
        map_id=np.zeros(len(origin), np.int64),
        origin=origin,
        target=target,
        bearing=np.arctan2(flat[:, 1], flat[:, 0]),
        distance=np.linalg.norm(flat, axis=1),
        rise=target[:, 2] - origin[:, 2],
        prone=np.full(len(origin), prone),
        velocity=np.zeros((len(origin), 3)),
    )


__all__ = ["CHUNK", "TABLE_VERSION", "LandingTable", "build"]
