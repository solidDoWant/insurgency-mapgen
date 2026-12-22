"""Closed doors and intact glass in the simulator: what they do to sight and movement.

The simulator map holds every door and every glass or thin breakable of the map
(`SimMap.doors`), each with its box, its state and the nav connections whose
centre-to-centre line crosses the box. `apply_doors` turns them into a map the
simulator plays unchanged: the core reads edges and sight matrices, so the
per-tick code does not know about doors.

- A closed door blocks sight: the nav and ray matrices lose every area pair
  whose eye line (area centre plus the area's eye height, crouched in a
  crouch-only area) crosses the door's box.
- Passing a closed door costs its opening time, by its opening mode: each
  crossing edge gets the mode's seconds added. A locked door, or one no player
  opens (a trigger or a script does), removes its crossing edges.
- Glass and thin breakables let sight and movement through, unless `glass_blocks`
  is on: then their crossing edges are removed, and a breakable that is not glass
  blocks sight. People see through glass. Breaking them is not simulated, so they
  stay intact for the whole round.

Both switches are curriculum feature flags and are off by default. A door closes
again by itself 3.6 to 3.9 seconds after it opens, so every crossing finds it
closed and pays the full cost again: the cost on an edge is the same for each
crossing, and the door never stays open for the rest of the round.

The times are the medians measured in the game (`DOOR_TIMES`). A caller can
pass its own `opening_seconds`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, NamedTuple

import jax.numpy as jnp
import numpy as np
import numpy.typing as npt

from mapgen.sim.map import SimDoor, SimMap

# A player opens a door by one of these modes; `none` means a trigger or a script opens it.
PLAYER_MODES = ("touch", "use")


@dataclass(frozen=True)
class DoorTimes:
    """Measured seconds of one door kind: from the input to fully open, from fully open until the player
    is through, and from fully open until the door closes again by itself."""

    open: float
    pass_through: float
    close_after: float

    @property
    def crossing(self) -> float:
        """The wait a crossing adds to an edge: the door opens, then the player passes."""
        return self.open + self.pass_through


# Medians of the engine check, by opening mode. `touch` is the sliding door that opens on touch (the only kind
# in the official maps); `use` is the rotating door that opens on use, the only one measured for that mode.
DOOR_TIMES: Mapping[str, DoorTimes] = {
    "touch": DoorTimes(open=1.20, pass_through=1.46, close_after=3.63),
    "use": DoorTimes(open=0.92, pass_through=1.31, close_after=3.91),
}


def measured_opening_seconds() -> dict[str, float]:
    return {mode: times.crossing for mode, times in DOOR_TIMES.items()}


# A door that swings and opens on touch: slower than the sliding one. Only `rotating` tells it from that one.
ROTATING_TOUCH: DoorTimes = DoorTimes(open=1.48, pass_through=1.21, close_after=3.91)


def times_of(door: SimDoor) -> DoorTimes:
    """The measured times of a door that a player opens."""
    return ROTATING_TOUCH if door.rotating and door.opening_mode == "touch" else DOOR_TIMES[door.opening_mode]


class DoorRulesError(ValueError):
    """The door features miss a value the map needs."""


@dataclass(frozen=True)
class DoorFeatures:
    """The curriculum switches for doors and glass, and the opening time of each mode in seconds."""

    doors: bool = False
    glass_blocks: bool = False
    opening_seconds: Mapping[str, float] = field(default_factory=measured_opening_seconds)


def _blocks(door: SimDoor, features: DoorFeatures) -> bool:
    if door.kind == "door":
        return features.doors and door.closed
    return features.glass_blocks


def player_can_open(door: SimDoor) -> bool:
    return door.kind == "door" and not door.locked and door.opening_mode in PLAYER_MODES


class DoorGates(NamedTuple):
    """The D closed doors that a player opens, for the bots that walk through them: each one's box, the seconds from the
    first touch until it is open, and the seconds that it then stays open."""

    low: Any  # D x 3
    high: Any  # D x 3
    opens: Any  # D
    stays: Any  # D


# A standing player's box: half its width, and its height.
_HALF_WIDTH: float = 16.0
_HEIGHT: float = 72.0
# A player that a door stops stands this far from it, so that rounding never puts them into the doorway.
_DOOR_GAP: float = 0.1


def gates_of(sim: SimMap, low: npt.ArrayLike, high: npt.ArrayLike) -> DoorGates | None:
    """The gates of the map's doors that reach into the box from `low` to `high`; None when there is none."""
    a, b = np.asarray(low, np.float64), np.asarray(high, np.float64)
    ours = [d for d in sim.doors if d.closed and player_can_open(d)]
    doors = [d for d in ours if (np.asarray(d.mins) <= b).all() and (np.asarray(d.maxs) >= a).all()]
    return _gates(doors) if doors else None


def all_gates(sims: Sequence[SimMap]) -> DoorGates | None:
    """The gates of each of several maps (map first), padded to the most of one map with doors that nobody touches; None
    when no map has one."""
    doors = [[d for d in sim.doors if d.closed and player_can_open(d)] for sim in sims]
    width = max(map(len, doors), default=0)
    if width == 0:
        return None
    nowhere = SimDoor(-1, "door", (np.inf,) * 3, (-np.inf,) * 3, "touch", False, True, ())  # ty: ignore[invalid-argument-type]
    rows = [_gates([*row, *[nowhere] * (width - len(row))]) for row in doors]
    return DoorGates(*(np.stack(leaves) for leaves in zip(*rows, strict=True)))


def _gates(doors: Sequence[SimDoor]) -> DoorGates:
    times = [times_of(d) for d in doors]
    return DoorGates(
        np.array([d.mins for d in doors], np.float32),
        np.array([d.maxs for d in doors], np.float32),
        np.array([t.open for t in times], np.float32),
        np.array([t.close_after for t in times], np.float32),
    )


def _doorways(gates: DoorGates) -> tuple[Any, Any]:
    """The corners (D x 3) of the space in which the feet of a player that overlaps the box of each door are."""
    reach = jnp.array([_HALF_WIDTH, _HALF_WIDTH, 0.0], jnp.float32)
    top = jnp.array([_HALF_WIDTH, _HALF_WIDTH, _HEIGHT], jnp.float32)
    return gates.low - top, gates.high + reach


def _in_doorway(gates: DoorGates, feet: Any) -> Any:
    """P x D: whether a player that stands at `feet` (P x 3) overlaps the box of each door."""
    low, high = _doorways(gates)
    return ((feet[:, None] > low) & (feet[:, None] < high)).all(axis=-1)


def _up_to_door(gates: DoorGates, start: Any, target: Any, stops: Any) -> Any:
    """Where a player that walks from `start` to `target` (P x 3) touches the first door that `stops` it (P x D)."""
    low, high = _doorways(gates)
    way = (target - start)[:, None]
    face = jnp.where(way > 0.0, low, high) - start[:, None]
    # On an axis without a move the player is already beside the door.
    share = jnp.where(way == 0.0, 0.0, face / jnp.where(way == 0.0, 1.0, way)).max(axis=-1)
    share = jnp.where(stops, share, 1.0).min(axis=-1)
    gap = _DOOR_GAP / jnp.maximum(jnp.linalg.norm(target - start, axis=-1), _DOOR_GAP)
    return start + (target - start) * jnp.clip(share - gap, 0.0, 1.0)[:, None]


def walk_through(  # noqa: PLR0917 - one tick of the doors
    gates: DoorGates, open_from: Any, start: Any, target: Any, live: Any, now: Any
) -> tuple[Any, Any]:
    """Where bots that walk from `start` to `target` (P x 3) may go at `now`, and the new `open_from` (D: the time from
    which each door stands open, -inf for one that nobody touched). A bot that walks into a closed door opens it and
    waits against it until it is open. An open door closes by itself, but not on a bot that stands in it."""
    there = _in_doorway(gates, target) & live[:, None]
    used = there.any(axis=0)
    shut = now >= open_from + gates.stays
    is_open = (now >= open_from) & ~shut
    open_from = jnp.where(used & shut, now + gates.opens, open_from)
    open_from = jnp.where(used & is_open, jnp.maximum(open_from, now - gates.stays / 2), open_from)
    stops = there & ~_in_doorway(gates, start) & ~is_open
    return jnp.where(stops.any(axis=-1)[:, None], _up_to_door(gates, start, target, stops), target), open_from


def apply_doors(sim: SimMap, features: DoorFeatures) -> SimMap:
    """The map with the effects of its closed doors and, with `glass_blocks`, its intact glass."""
    blocking = [d for d in sim.doors if _blocks(d, features)]
    if not blocking:
        return sim
    extra: dict[tuple[int, int], float] = {}
    removed: set[tuple[int, int]] = set()
    for door in blocking:
        pairs = [pair for a, b in door.crossings for pair in ((a, b), (b, a))]
        if not player_can_open(door):
            removed.update(pairs)
            continue
        seconds = features.opening_seconds.get(door.opening_mode)
        if features.opening_seconds == measured_opening_seconds():
            seconds = times_of(door).crossing
        if seconds is None:
            raise DoorRulesError(f"no opening time for door mode {door.opening_mode!r}")
        for pair in pairs:
            extra[pair] = extra.get(pair, 0.0) + float(seconds)
    edges = tuple(
        replace(e, seconds=e.seconds + extra[(e.source, e.target)]) if (e.source, e.target) in extra else e
        for e in sim.edges
        if (e.source, e.target) not in removed
    )
    boxes = np.array([(d.mins, d.maxs) for d in blocking if not d.glass], dtype=np.float64).reshape(-1, 2, 3)
    return replace(
        sim,
        edges=edges,
        visibility=_clear_blocked(sim, sim.visibility, boxes),
        ray_visibility=None if sim.ray_visibility is None else _clear_blocked(sim, sim.ray_visibility, boxes),
    )


def _clear_blocked(sim: SimMap, matrix: npt.NDArray[np.uint8], boxes: npt.NDArray[np.float64]) -> npt.NDArray[np.uint8]:
    """A copy of the packed matrix without the area pairs whose eye line crosses one of the boxes."""
    count = len(sim.areas)
    rows = np.unpackbits(matrix, axis=1, count=count).astype(bool)
    sources, targets = np.nonzero(rows)
    if len(sources) == 0:
        return matrix.copy()
    eyes = np.array([a.center for a in sim.areas], dtype=np.float64)
    eyes[:, 2] += sim.eye_heights
    starts, ends = eyes[sources], eyes[targets]
    blocked = np.zeros(len(sources), dtype=bool)
    for box in boxes:
        blocked |= _segments_cross_box(starts, ends, box.min(axis=0), box.max(axis=0))
    rows[sources[blocked], targets[blocked]] = False
    return np.packbits(rows, axis=1)


def _segments_cross_box(
    starts: npt.NDArray[np.float64],
    ends: npt.NDArray[np.float64],
    low: npt.NDArray[np.float64],
    high: npt.NDArray[np.float64],
) -> npt.NDArray[np.bool_]:
    """Whether each segment passes through the axis-aligned box (slab test; touching counts)."""
    delta = ends - starts
    enter = np.zeros(len(starts))
    leave = np.ones(len(starts))
    inside = np.ones(len(starts), dtype=bool)
    with np.errstate(divide="ignore", invalid="ignore"):
        for axis in range(3):
            d = delta[:, axis]
            flat = d == 0.0
            s = starts[:, axis]
            inside &= ~flat | ((s >= low[axis]) & (s <= high[axis]))
            t0 = np.where(flat, -np.inf, (low[axis] - s) / np.where(flat, 1.0, d))
            t1 = np.where(flat, np.inf, (high[axis] - s) / np.where(flat, 1.0, d))
            enter = np.maximum(enter, np.minimum(t0, t1))
            leave = np.minimum(leave, np.maximum(t0, t1))
    return np.asarray(inside & (enter <= leave), dtype=np.bool_)
