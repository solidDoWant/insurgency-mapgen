"""A per-map table of where a scripted grenade throw lands, built with the flight of `mapgen.sim.grenadeenv`.

For every thrower area, target area and grenade kind the table holds what the scripted thrower
(`grenadeenv.scripted_policy`: the aimed arc, cooked so the grenade goes off as it lands) does and what comes of it:
the geometry between the two areas, the point where the grenade ends its flight, the seconds from the release to the
blast, the cook and the fuse. The flight is `grenadeenv.fly`, the one `grenadeenv.throw` uses, so a table entry and a
throw with the same inputs end at the same point.

A second table, `build(..., prone=True)`, holds the throws of a prone thrower: a lower eye and a slower throw.

The table is also the one answer to which throws exist: `mapgen.sim.explosives.build_tables` makes the throw matrix of
the masks from `valid`. A near target has an entry too, with the arc that lands there, down to a throw at the thrower's
own feet. A pair with no clear arc, or farther than a throw carries, has none.

Approximation: the thrower stands still at its area's eye point (the area centre plus the eye height), not at its exact
position inside the area, and the target point is the area centre just above the floor.

**Panes.** A grenade breaks a pane that it meets and flies on slower (a molotov goes off there), and where the pane is
gone already it flies on at full speed. The table holds the throw at a whole pane, and `Through` where the same throw
ends once its panes are gone. Through a window a throw exists too, for a pair with no arc that is clear of glass: with
the window whole only when it still ends near its target (`WHOLE_ERROR`), and with the window gone always (`Through`).
Most maps have few of these, and a map without panes has none and pays nothing.

The table is a function of the region, its mesh and the constants of `grenadeenv` only, and `to_bytes` gives the same
bytes for the same inputs. Its size is `areas x areas x kinds` entries; the rows that are in range are flown in chunks.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import Any, Final, NamedTuple

import numpy as np
import numpy.typing as npt

from mapgen.geometry.collision import CollisionMesh
from mapgen.model.spawnsafety import EYE_HEIGHT
from mapgen.sim.explosives import LAND_HEIGHT, PRONE_EYE_HEIGHT
from mapgen.sim.grenadeenv import (
    ALL_FUSES,
    BUNDLE,
    ENTITIES,
    GRAVITIES,
    SUCCESS_RADIUS,
    Action,
    Episode,
    find_geometry,
    fly,
    scripted_policy,
    throw_speeds,
)

TABLE_VERSION: Final = 12
# A throw at a whole window is one to its target when it ends this near to it (units): the error that the throw exam
# takes for a hit.
WHOLE_ERROR: Final = SUCCESS_RADIUS
# The most panes of one throw. One that flies into more is played as if they were always whole.
PANES: Final = 3
# Throws flown at once: bounds the memory of the flight (one row is about 6 KB of points).
CHUNK: Final = 2048

MOLOTOV: Final = list(ENTITIES).index("molotov")

Floats = npt.NDArray[np.float64]
# The numbers of a table: a whole map has millions of them, and the simulator plays them in single precision.
Numbers = npt.NDArray[np.float32]


class Through(NamedTuple):
    """The K throws that fly into panes: where each ends when those panes are gone, and the panes."""

    here: npt.NDArray[np.int32]  # the thrower's area
    there: npt.NDArray[np.int32]  # the target column
    kind: npt.NDArray[np.int32]
    landing: Numbers  # K x 3
    flight: Numbers
    cook: Numbers
    air: Numbers
    panes: Numbers  # K x PANES x 3: where it meets each whole pane (NaN: none)
    after: Numbers  # K x PANES: the seconds from the release until then
    # A frag that goes off at its first contact has the throw of the molotov, and flies on behind whole panes. For the
    # rows of the molotov (0 elsewhere): where it goes off, when, and whether that is near the target.
    past: Numbers  # K x 3
    past_seconds: Numbers
    past_valid: npt.NDArray[np.bool_]


def no_panes() -> Through:
    def none(*shape: int) -> Numbers:
        return np.zeros((0, *shape), np.float32)

    of = np.zeros(0, np.int32)
    return Through(
        of, of, of, none(3), none(), none(), none(), none(PANES, 3), none(PANES),
        none(3), none(), np.zeros(0, np.bool_),
    )  # fmt: skip


class LandingTable(NamedTuple):
    """Arrays indexed `[thrower area, target area, kind]` (kinds as `grenadeenv.ENTITIES`). Entries with `valid`
    false hold zeros and `geometry` -1."""

    valid: npt.NDArray[np.bool_]
    geometry: npt.NDArray[np.int8]
    landing: Numbers  # (..., 3) where the flight ends
    flight: Numbers  # seconds from the release to the blast
    cook: Numbers  # seconds the armed grenade is held after the press
    fuse: Numbers  # the grenade's fuse (seconds)
    air: Numbers  # seconds from the release to the first touch, or to the blast when that comes first
    through: Through = no_panes()

    def flat(self) -> dict[str, npt.NDArray[Any]]:
        """Every array by its name, those of `through` too."""
        own = {k: np.asarray(v) for k, v in zip(self._fields, self, strict=True) if k != "through"}
        return own | {f"through.{k}": np.asarray(v) for k, v in self.through._asdict().items()}

    @classmethod
    def of_flat(cls, held: Mapping[str, Any]) -> LandingTable:
        through = Through(*(held[f"through.{k}"] for k in Through._fields))
        return cls(**{k: held[k] for k in cls._fields if k != "through"}, through=through)

    def grenades(self) -> npt.NDArray[np.bool_]:
        """`valid` of the grenades that all leave the hand at one speed: the throw matrix holds what each of them
        reaches. The two last kinds are slower, a bundle and a charge (`c4`), and only their own columns say how far
        they get."""
        return self.valid[..., :BUNDLE]

    def to_bytes(self) -> bytes:
        """A canonical encoding: a JSON header, then each array's bytes in field order."""
        header = {
            "version": TABLE_VERSION,
            "arrays": [[n, str(a.dtype), list(a.shape)] for n, a in self.flat().items()],
        }
        parts = [json.dumps(header, sort_keys=True).encode(), b"\n"]
        parts.extend(np.ascontiguousarray(a).tobytes() for a in self.flat().values())
        return b"".join(parts)

    def digest(self) -> str:
        return hashlib.sha256(self.to_bytes()).hexdigest()


def no_landings() -> LandingTable:
    """A table of one area, to itself, in which no throw is valid."""
    shape = (1, 1, len(ENTITIES))
    none = np.zeros(shape, np.float32)
    return LandingTable(
        np.zeros(shape, bool), np.full(shape, -1, np.int8), np.zeros((*shape, 3), np.float32), none, none, none, none
    )


def build(  # noqa: PLR0915
    centers: npt.ArrayLike,
    mesh: CollisionMesh,
    prone: bool = False,
    eye_heights: npt.ArrayLike | None = None,
    targets: npt.ArrayLike | None = None,
) -> LandingTable:
    """The landing table of the areas with these centres (N x 3) on `mesh`, for a standing or a prone thrower.
    `eye_heights` (N) is how high a standing thrower's eye is in each area (`EYE_HEIGHT` by default). With `targets`
    (T area indexes) the table has only these target columns, in this order: a whole map has too many areas for a
    table of every pair."""
    floors = np.asarray(centers, np.float64).reshape(-1, 3)
    count = len(floors)
    kinds = len(ENTITIES)
    eyes = floors.copy()
    eyes[:, 2] += PRONE_EYE_HEIGHT if prone else EYE_HEIGHT if eye_heights is None else np.asarray(eye_heights)
    aimed = floors if targets is None else floors[np.asarray(targets, np.int64).reshape(-1)]
    goals = aimed + np.array([0.0, 0.0, LAND_HEIGHT])
    shape = (count, len(goals), kinds)
    here, there = (a.ravel() for a in np.meshgrid(np.arange(count), np.arange(len(goals)), indexing="ij"))
    meshes = {0: mesh}
    # The same map with every pane broken.
    opened = {0: without_panes(mesh)} if mesh.pane_faces.any() else None
    through: list[Through] = []

    valid = np.zeros(shape, np.bool_)
    geometry = np.full(shape, -1, np.int8)
    landing = np.zeros((*shape, 3), np.float32)
    flight, cook, air = (np.zeros(shape, np.float32) for _ in range(3))
    fuse = np.broadcast_to(np.asarray(ALL_FUSES, np.float32), shape).copy()

    # The geometry depends on the kind only through its gravity and its speed: find it once per pair and arc.
    def geometries(rows: npt.NDArray[np.int64], kind: int, on: Mapping[int, CollisionMesh]) -> npt.NDArray[np.int64]:
        found = np.empty(len(rows), np.int64)
        for start in range(0, len(rows), CHUNK):
            part = rows[start : start + CHUNK]
            same_map = np.zeros(len(part), np.int64)
            found[start : start + CHUNK] = find_geometry(
                on, same_map, eyes[here[part]], goals[there[part]], kind, prone
            )
        return found

    by_arc: dict[tuple[float, float], tuple[npt.NDArray[np.int64], npt.NDArray[np.bool_]]] = {}
    for kind in range(kinds):
        arc = (GRAVITIES[kind], float(throw_speeds(kind, prone)))
        if arc not in by_arc:
            found = geometries(np.arange(len(here)), kind, meshes)
            blocked = found < 0
            if opened is not None:
                rows = np.flatnonzero(blocked)
                found[rows] = geometries(rows, kind, opened)
            by_arc[arc] = found, blocked
        found, blocked = by_arc[arc]
        pairs = np.flatnonzero(found >= 0)
        for start in range(0, len(pairs), CHUNK):
            rows = pairs[start : start + CHUNK]
            ep = _episode(kind, found[rows], eyes[here[rows]], goals[there[rows]], prone)
            action = scripted_policy(ep, 0)
            met: list[Any] = []
            flown = fly(ep, action, meshes, met)
            h, t = here[rows], there[rows]
            # A throw through a window that is still whole, and that ends elsewhere, is none.
            astray = np.linalg.norm(flown.blast - ep.target, axis=1) > WHOLE_ERROR
            kept = ~(blocked[rows] & astray)
            if opened is not None:
                through.append(_through(kind, ep, action, (meshes, opened), met, h, t))
            rows, h, t = rows[kept], h[kept], t[kept]
            valid[h, t, kind] = True
            geometry[h, t, kind] = found[rows]
            landing[h, t, kind] = flown.blast[kept]
            flight[h, t, kind] = flown.flight[kept]
            cook[h, t, kind] = action.cook[kept]
            air[h, t, kind] = flown.air[kept]
    panes = Through(*(np.concatenate(leaf) for leaf in zip(no_panes(), *through, strict=True)))
    return LandingTable(valid, geometry, landing, flight, cook, fuse, air, panes)


def without_panes(mesh: CollisionMesh) -> CollisionMesh:
    """`mesh` with every pane that breaks gone."""
    keep = ~mesh.pane_faces
    marks = ("prop_faces", "clip_faces", "sheet_faces", "no_floor_faces", "glass_faces", "grate_faces")
    out = CollisionMesh(
        mesh.vertices,
        mesh.faces[keep],
        **{name: getattr(mesh, name)[keep] for name in marks},
        face_materials=mesh.face_materials[keep],
    )
    out.openings, out.walked = mesh.openings, mesh.walked
    return out


def _through(  # noqa: PLR0917
    kind: int,
    ep: Episode,
    action: Action,
    meshes: tuple[Mapping[int, CollisionMesh], Mapping[int, CollisionMesh]],
    met: list[Any],
    here: Any,
    there: Any,
) -> Through:
    """The throws of `ep` that flew into the panes `met` (`grenadeenv.fly`), flown again with those gone. `meshes` are
    the map as it is and with every pane broken."""
    row, place, seconds = (
        np.concatenate(leaf) for leaf in zip((np.zeros(0, np.int64), np.zeros((0, 3)), np.zeros(0)), *met, strict=True)
    )
    order = np.lexsort((seconds, row))
    row, place, seconds = row[order], place[order], seconds[order]
    throws, first, count = np.unique(row, return_index=True, return_counts=True)
    number = np.arange(len(row)) - np.repeat(first, count)
    few = count <= PANES
    if not few.any():
        return no_panes()
    of = np.repeat(np.arange(len(throws)), count)
    panes = np.full((len(throws), PANES, 3), np.nan, np.float32)
    after = np.full((len(throws), PANES), np.nan, np.float32)
    held = number < PANES
    panes[of[held], number[held]], after[of[held], number[held]] = place[held], seconds[held]
    throws, panes, after = throws[few], panes[few], after[few]
    again = Episode(*(np.asarray(leaf)[throws] for leaf in ep))
    let_go = Action(*(np.asarray(leaf)[throws] for leaf in action))
    whole, opened = meshes
    flown = fly(again, let_go, opened)
    past, seconds_past = np.zeros((len(throws), 3), np.float32), np.zeros(len(throws), np.float32)
    near = np.zeros(len(throws), np.bool_)
    if kind == MOLOTOV:
        beyond = fly(again, let_go, whole, past_glass=True)
        past, seconds_past = beyond.blast.astype(np.float32), beyond.flight.astype(np.float32)
        near = np.linalg.norm(beyond.blast - again.target, axis=1) <= WHOLE_ERROR
    return Through(
        here[throws].astype(np.int32),
        there[throws].astype(np.int32),
        np.full(len(throws), kind, np.int32),
        flown.blast.astype(np.float32),
        flown.flight.astype(np.float32),
        np.asarray(let_go.cook, np.float32),
        flown.air.astype(np.float32),
        panes,
        after,
        past,
        seconds_past,
        near,
    )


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


__all__ = [
    "CHUNK",
    "PANES",
    "TABLE_VERSION",
    "WHOLE_ERROR",
    "LandingTable",
    "Through",
    "build",
    "no_panes",
    "without_panes",
]
