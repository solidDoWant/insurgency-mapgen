"""The links of a map that a player passes only with a jump: a ledge, a gap or a low obstacle.

`mapgen.sim.hullroutes` keeps the links a player walks and blocks the rest. This module takes the blocked ones and tries
each with one jump: a standing player walks along the link, takes off at each place on the way, flies the arc of the
game (`mapgen.sim.jumping`) against the hull field and walks on from where it lands. A link that works gets the
kind `jump`, the place of the take-off (its foot), the place of the landing (its top) and the time of the
measured jump (`JumpEdge`). A link that a walk passes is a walk, also where the nav calls it a jump.

The arc is flown at run speed, which a player has without a sprint, and by the player's own box: 48 units up works and
52 does not. A bot moves 17 units in a tick, so one take-off place is not enough: the places that work must lie next to
each other over at least `TAKE_OFF_ROOM` units.

Each link is tried from its last places with a slow jump too (`SLOW_JUMP`). One that lands, as at a ledge, needs no
speed. One that does not, as over a hole, needs a run-up (`JumpEdge.run_up`): it opens only where the walk to the
take-off is `RUN_BACK` units or longer, and a scripted bot takes it only at run speed.

A map without a collision mesh has no arc to test: every jump link of its nav stays one.

The game's own bots follow the nav only. They jump up each nav link that rises by 18 to 48 units, unless one of its two
areas is a stair. Links outside the nav stay closed to them (`SimEdge.stock_bots`).
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Final, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt

from mapgen.analyze.output import dumps
from mapgen.atomic import write_bytes_atomic
from mapgen.geometry.collision import CollisionMesh
from mapgen.model.nav import AreaAttribute
from mapgen.model.navgraph import GRAVITY, JUMP_HEIGHT, JUMP_PENALTY, STEP_HEIGHT
from mapgen.sim import hullfield, hullroutes, jumping
from mapgen.sim.constants import TICK
from mapgen.sim.map import SimArea, SimEdge, SimMap
from mapgen.sim.movement import RUN_SPEED
from mapgen.sim.weightmotion import AIR_GAIN_SPEED

logger = logging.getLogger(__name__)

# The take-off places of a link are tried this far apart (units), at most this many of them.
PLACE_STEP: Final = 6.0
PLACES: Final = 64
# The run of take-off places next to each other that must all work (units): more than a bot moves in a tick at run
# speed (17), so a bot that runs at the edge has one of them in every tick.
TAKE_OFF_ROOM: Final = 24.0
# The straight run (units) before the take-off of a link that needs the speed. From a standstill a bot is at run speed
# after 26 units (the ground motion of `mapgen.sim.weightmotion`); the rest is room to turn and to line up.
RUN_BACK: Final = 48.0
# The speed (units a second) of the jump that tells whether a link needs a run-up: what a bot has after a step or two
# of 0.1 s from a standstill is more.
SLOW_JUMP: Final = 60.0
# A jump is over after this many ticks: it has landed 100 units lower by then, or it fell into a hole.
_FLIGHT_TICKS: Final = 10
# How far before the border a walk to a take-off starts, and how far past it the walk after the landing ends.
_RUN_UP: Final = 72.0
# The rise (units) from which on the game's bots do not jump (`CINSBotLocomotion::GetMaxJumpHeight`).
STOCK_JUMP: Final = 48.0
# How far (units) past the border of its area a player may still take off: its body stands half on the ground there.
_PAST_BORDER: Final = 14.0
# How near (units) to the far point the walk after the landing must come.
_ARRIVE: Final = 24.0
_WALK_STRIDES: Final = 48
SCHEMA_NAME: Final = "mapgen-jump-links"
SCHEMA_VERSION: Final = 3


@dataclass(frozen=True)
class JumpEdge(SimEdge):
    """A link that only a jump passes: the last place on the ground before the jump (`foot`) and the first after it
    (`top`), feet positions. `run_up`: only a jump at run speed works."""

    foot: tuple[float, float, float] = (math.nan, math.nan, math.nan)
    top: tuple[float, float, float] = (math.nan, math.nan, math.nan)
    run_up: bool = False


class _Tried(NamedTuple):
    works: Any
    foot: Any
    top: Any
    run_up: Any
    no_room: Any  # a jump at run speed works, but the floor before it is too short for the run-up


def _flight(grid: tuple[Any, ...], foot: Any, way: Any, pace: float = RUN_SPEED) -> tuple[Any, Any]:
    """Whether a jump from `foot` (feet) along `way` (a unit vector, x and y) at the speed `pace` lands, and where, with
    the mover that plays a jump at every level (`mapgen.sim.jumping.fly`). A wall takes the speed; over its top the
    player gets `weightmotion.AIR_GAIN_SPEED` again."""
    height = hullfield.STANCE_HEIGHTS[0]

    def one(state: tuple[Any, ...], first: Any) -> tuple[tuple[Any, ...], None]:
        place, speed, pace, landed = state
        end = place + jnp.concatenate([way, jnp.zeros(1)]) * pace * TICK
        flight = jumping.fly(grid, place, end, speed, first, height, TICK)
        made = jnp.dot((flight.position - place)[:2], way) / TICK
        new = (flight.position, flight.speed, jnp.clip(made, AIR_GAIN_SPEED, pace), flight.landed > 0.0)
        return jax.tree.map(lambda a, b: jnp.where(landed, a, b), state, new), None

    start = (foot, jnp.float32(0.0), jnp.float32(pace), jnp.bool_(False))
    (place, _, _, landed), _ = jax.lax.scan(one, start, jnp.arange(_FLIGHT_TICKS) == 0)
    return landed, place


def _try_line(grid: tuple[Any, ...], start: Any, end: Any, edge: Any) -> _Tried:
    """The jump on the straight line from `start` to `end` (feet), if one place to take off from works. No place lies
    further than `edge` units along the line: past the end of its area a bot takes itself for a bot of the next."""
    height = hullfield.STANCE_HEIGHTS[0]
    offset = (end - start)[:2]
    length = jnp.linalg.norm(offset)
    way = offset / jnp.maximum(length, 1e-6)

    def walk(here: Any, k: Any) -> tuple[Any, tuple[Any, Any]]:
        target = start[:2] + way * jnp.minimum(k * PLACE_STEP, length)
        moved = hullfield.hull_move(grid, here, jnp.concatenate([target, here[2:]]), height)
        # A drop deeper than a step is the end of the ground before the jump.
        stands = hullfield.stands_at(grid, moved, height) & (here[2] - moved[2] <= STEP_HEIGHT)
        return jnp.where(stands, moved, here), (
            jnp.where(stands, moved, here),
            stands & (k * PLACE_STEP <= jnp.minimum(edge, length)),
        )

    begins = hullfield.stands_at(grid, start, height)
    _, (places, stands) = jax.lax.scan(walk, start, jnp.arange(PLACES, dtype=jnp.float32))
    # Nothing after the first place the walk does not reach is on the way.
    stands = jnp.cumprod(stands.astype(jnp.int32)).astype(jnp.bool_) & begins
    lands, tops = jax.vmap(lambda p: _flight(grid, p, way))(places)
    walks_on = jax.vmap(lambda top: hullfield.link_passable(grid, top, end, height, _WALK_STRIDES * 4, reach=_ARRIVE))
    onward = walks_on(tops)
    # A jump that comes down before the obstacle is no way over it: the walk from there would have worked.
    good = stands & lands & onward
    room = round(TAKE_OFF_ROOM / PLACE_STEP) + 1
    runs = jnp.stack([jnp.roll(good, -k).at[PLACES - k :].set(False) if k else good for k in range(room)]).all(axis=0)
    # The last place of the last run: the nearest to the edge.
    last = PLACES - 1 - jnp.argmax(runs[::-1])
    at = jnp.minimum(last + room - 1, PLACES - 1)
    # A bot takes off from any place of the run.
    slow_lands, slow_tops = jax.vmap(lambda p: _flight(grid, p, way, SLOW_JUMP))(
        places[jnp.maximum(at - jnp.arange(room), 0)]
    )
    run_up = ~(slow_lands & walks_on(slow_tops)).all()
    room_to_run = ~run_up | (at * PLACE_STEP >= RUN_BACK)
    return _Tried(runs.any() & room_to_run, places[at], tops[at], run_up, runs.any() & ~room_to_run)


@jax.jit
def _try_lines(floors: Any, free: Any, origin: Any, starts: Any, ends: Any, edges: Any) -> _Tried:  # noqa: PLR0917
    tried: _Tried = jax.vmap(lambda a, b, e: _try_line((floors, free, origin), a, b, e))(starts, ends, edges)
    return tried


def _lines(source: SimArea, target: SimArea) -> list[tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]]:
    """The straight ways tried for one link: over the border at three places, square to it, then from centre to
    centre."""
    a, b = np.asarray(source.corners, np.float64), np.asarray(target.corners, np.float64)
    out = []
    for here, _there in hullroutes._portals(source, target):
        centre_a, centre_b = np.asarray(source.center)[:2], np.asarray(target.center)[:2]
        gap = np.maximum(b[:, :2].min(0) - a[:, :2].max(0), a[:, :2].min(0) - b[:, :2].max(0))
        axis = int(np.argmax(gap))
        way = np.zeros(2)
        way[axis] = 1.0 if centre_b[axis] >= centre_a[axis] else -1.0
        first = np.clip(here[:2] - way * _RUN_UP, a[:, :2].min(0), a[:, :2].max(0))
        # The far end lies inside the area, clear of its edge by half a body where the area has the room.
        last = np.clip(here[:2] + way * _RUN_UP, b[:, :2].min(0), b[:, :2].max(0))
        out.append(
            (
                np.array([*first, hullroutes._plane_height(a, *first)], np.float32),
                np.array([*last, hullroutes._plane_height(b, *last)], np.float32),
            )
        )
    out.append((np.asarray(source.center, np.float32), np.asarray(target.center, np.float32)))
    return out


def _to_border(area: SimArea, start: npt.NDArray[np.float32], end: npt.NDArray[np.float32]) -> float:
    """How far (units, x and y) the straight line from `start` to `end` runs inside the rectangle of `area`."""
    corners = np.asarray(area.corners, np.float64)
    offset = (end - start)[:2].astype(np.float64)
    length = float(np.linalg.norm(offset))
    if length == 0.0:
        return 0.0
    way = offset / length
    side = np.where(way > 0, corners[:, :2].max(axis=0), corners[:, :2].min(axis=0)) - start[:2]
    reach = np.divide(side, way, out=np.full(2, np.inf), where=np.abs(way) > 1e-6)
    return float(max(min(reach.min(), length), 0.0))


def jump_seconds(seconds: float, distance: float, rise: float) -> float:
    """The time of a link of `distance` units with one jump that lands `rise` units higher. On the ground the player
    takes `seconds` for it; in the air it goes no faster than it ran, so the stretch of the flight takes at least the
    time of the flight (`jumping.air_seconds`)."""
    air = float(jumping.air_seconds(min(rise, JUMP_HEIGHT)))
    flown = min(air * RUN_SPEED, distance)
    return max(seconds - seconds * flown / max(distance, 1e-6), 0.0) + air


def _ground_seconds(edge: SimEdge) -> float:
    """The time of the link without the guessed cost of a jump that the nav graph gives a jump link."""
    return max(edge.seconds - JUMP_PENALTY, 0.0) if edge.kind == "jump" else edge.seconds


def _border_ends(source: SimArea, target: SimArea) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]:
    """The foot and the top of a jump link on a map without a mesh: the middle of the border, on each area's floor."""
    portals = hullroutes._portals(source, target)
    if portals:
        return portals[0]
    a, b = np.asarray(source.corners, np.float64), np.asarray(target.corners, np.float64)
    middle = (np.maximum(a[:, :2].min(0), b[:, :2].min(0)) + np.minimum(a[:, :2].max(0), b[:, :2].max(0))) / 2
    here = np.clip(middle, a[:, :2].min(0), a[:, :2].max(0))
    there = np.clip(middle, b[:, :2].min(0), b[:, :2].max(0))
    return (
        np.array([*here, hullroutes._plane_height(a, *here)], np.float32),
        np.array([*there, hullroutes._plane_height(b, *there)], np.float32),
    )


def _stock_jumps(edge: SimEdge, areas: Mapping[int, SimArea]) -> bool:
    """Whether the game's bots jump up `edge` (`CINSNextBotPathCost`, `CINSPathFollower::Climbing`): a link of the nav
    that rises by more than a step and less than `STOCK_JUMP`, with no stair at either end."""
    source, target = areas[edge.source], areas[edge.target]
    (_, _, low), (_, _, high) = _border_ends(source, target)
    stairs = (source.attributes | target.attributes) & AreaAttribute.STAIRS
    return edge.stock_bots and STEP_HEIGHT <= high - low < STOCK_JUMP and not stairs


def _as_jump(edge: SimEdge, foot: Sequence[float], top: Sequence[float], run_up: bool, *, stock_bots: bool) -> JumpEdge:
    seconds = jump_seconds(_ground_seconds(edge), edge.distance, float(top[2]) - float(foot[2]))
    values = {f: getattr(edge, f) for f in SimEdge.__dataclass_fields__}
    values.update(kind="jump", seconds=seconds, stock_bots=stock_bots)
    x, y, z = (float(v) for v in foot)
    u, v, w = (float(v) for v in top)
    return JumpEdge(**values, foot=(x, y, z), top=(u, v, w), run_up=run_up)


def find_jumps(
    sim: SimMap, mesh: CollisionMesh, links: Sequence[tuple[int, int]]
) -> tuple[dict[tuple[int, int], tuple[tuple[float, ...], tuple[float, ...], bool]], list[tuple[int, int]]]:
    """The links of `links` (source, target area ids) that one jump passes, each with its foot, its top and whether it
    needs a run-up; and the links that stay closed only because the floor is too short for the run-up."""
    areas = {a.id: a for a in (*sim.areas, *sim.climb_areas)}
    triangles = hullfield.mesh_triangles(mesh)
    # As deep as the field that the bots play on: no bot jumps over a hole without a known floor.
    lowest = min(corner[2] for area in sim.areas for corner in area.corners) - hullfield.PAD * 4
    found: dict[tuple[int, int], tuple[tuple[float, ...], tuple[float, ...], bool]] = {}
    closed = []
    for first in range(0, len(links), _FIELDS):
        part = links[first : first + _FIELDS]
        lines = [_lines(areas[a], areas[b]) for a, b in part]
        requests = []
        for ways in lines:
            ends = np.array(ways, np.float64).reshape(-1, 3)
            low, high = ends.min(axis=0), ends.max(axis=0)
            box = np.concatenate([low[:2] - hullfield.PAD, high[:2] + hullfield.PAD])
            requests.append((box, (float(lowest), float(high[2] + hullfield.PAD * 2))))
        fields = hullroutes._fields(hullfield.field_hits_many(triangles, requests))
        for link, ways, field in zip(part, lines, fields, strict=True):
            grid = hullroutes._bucketed((field.floors, field.free, field.origin))
            # Every link has the same number of lines, so the calls share one program for each size of field.
            padded = (ways + [ways[-1]] * _WAYS)[:_WAYS]
            starts, ends = (jnp.asarray(np.stack(side)) for side in zip(*padded, strict=True))
            borders = jnp.asarray([_to_border(areas[link[0]], *way) for way in padded], jnp.float32)
            tried = jax.device_get(_try_lines(*grid, starts, ends, borders + _PAST_BORDER))
            if tried.works.any():
                k = int(np.argmax(tried.works))
                foot, top = tuple(map(float, tried.foot[k])), tuple(map(float, tried.top[k]))
                found[link] = (foot, top, bool(tried.run_up[k]))
            elif tried.no_room.any():
                closed.append(link)
    return found, closed


# Links whose fields are filled in one batch, and the lines of a link.
_FIELDS: Final = 64
_WAYS: Final = 4


def jump_links_path(folder: Path, map_name: str) -> Path:
    """Where the jump links of a map are kept, beside its hull links."""
    return folder / f"{map_name}.jumplinks.json"


def _whole(sim: SimMap) -> SimMap:
    """`sim` with the surfaces and ladders outside the nav in it. Level 1 loads a map with them, level 2 has them still
    aside: both ask for the same links, and so read the same file."""
    return replace(
        sim, areas=sim.areas + sim.climb_areas, edges=sim.edges + sim.climb_edges, climb_areas=(), climb_edges=()
    )


def _stamp(sim: SimMap, mesh: CollisionMesh) -> dict[str, object]:
    blocked = hashlib.sha256(repr(sorted(sim.blocked_links)).encode()).hexdigest()
    return {
        **hullroutes._stamp(_whole(sim), mesh),
        "schema": SCHEMA_NAME,
        "version": SCHEMA_VERSION,
        "blocked_sha256": blocked,
        "rule": repr(
            (PLACE_STEP, PLACES, TAKE_OFF_ROOM, RUN_BACK, SLOW_JUMP, float(jumping.TAKE_OFF_SPEED), RUN_SPEED, GRAVITY)
        ),
    }


def _stored(path: Path | None, stamp: Mapping[str, object]) -> dict[tuple[int, int], Any] | None:
    if path is None:
        return None
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
        if any(document.get(k) != v for k, v in stamp.items()):
            logger.warning("jump links: %s is stale; building them", path)
            return None
        return {(int(a), int(b)): (tuple(foot), tuple(top), bool(run)) for a, b, foot, top, run in document["jumps"]}
    except FileNotFoundError:
        return None
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        logger.warning("jump links: cannot read %s (%s); building them", path, error)
        return None


def with_jump_links(
    sim: SimMap, mesh: CollisionMesh | None, cache: Path | None = None, *, ahead: bool = False
) -> SimMap:
    """`sim` with its jump links open: every link that one jump passes leaves `blocked_links` and is a `JumpEdge`. Call
    it on a map that has its hull links (`hullroutes.with_hull_links`). Without a mesh the nav's own jump links are the
    jumps. A link the hull walks is no jump link: it becomes a walk and loses the guessed cost of a jump.
    The surfaces outside the nav count too, whether they are in the map already or still aside (`apply_climbs`).
    `cache` keeps the links. Without `ahead` a run that has to build them says how to do that before it."""
    areas = {a.id: a for a in (*sim.areas, *sim.climb_areas)}
    if mesh is None:
        ends: dict[tuple[int, int], Any] = {
            (e.source, e.target): (*_border_ends(areas[e.source], areas[e.target]), False)
            for e in (*sim.edges, *sim.climb_edges)
            if e.kind == "jump"
        }
    else:
        path = None if cache is None else jump_links_path(cache, sim.map_name)
        stamp = _stamp(sim, mesh)
        stored = _stored(path, stamp)
        if stored is None:
            if not ahead and path is not None and (path.parent / f"{sim.map_name}.simmesh.npz").is_file():
                logger.warning(
                    "jump links: building %s takes minutes; build it ahead with: mapgen sim jump-links %s --maps %s",
                    path,
                    path.parent,
                    sim.map_name,
                )
            stored, closed = find_jumps(_whole(sim), mesh, sorted(sim.blocked_links))
            if path is not None:
                rows = [[a, b, list(foot), list(top), run] for (a, b), (foot, top, run) in sorted(stored.items())]
                try:
                    # Whole or not at all: a run that is stopped leaves no half file.
                    write_bytes_atomic(path, dumps({**stamp, "jumps": rows, "no_room": sorted(closed)}))
                except OSError as error:
                    logger.warning("cannot keep the jump links of %s in %s: %s", sim.map_name, path, error)
        ends = stored

    def opened(e: SimEdge, *, aside: bool) -> SimEdge:
        link = (e.source, e.target)
        if e.kind != "ladder" and link in ends:
            return _as_jump(e, *ends[link], stock_bots=_stock_jumps(e, areas))
        if e.kind == "jump" and link not in sim.blocked_links and not aside:
            return replace(e, kind="walk", seconds=_ground_seconds(e))
        return e

    logger.info("jump links of %s: %d", sim.map_name, len(ends))
    return replace(
        sim,
        edges=tuple(opened(e, aside=False) for e in sim.edges),
        # A surface outside the nav keeps its kind: `apply_climbs` finds the area it borrows its sight from by it.
        climb_edges=tuple(opened(e, aside=True) for e in sim.climb_edges),
        blocked_links=sim.blocked_links - frozenset(ends),
    )


def build_jump_links(folder: Path, name: str) -> str:
    """Build the jump links of the map `name` of an export and keep them beside it, where a training run with the jump
    on reads them. A file that is there and fits is kept; a stale one is built again. Gives one line about them."""
    from mapgen.sim.regions import RegionError, load_exported_sources  # noqa: PLC0415 - it loads this module for a run that jumps

    source = load_exported_sources(folder, [name])[name]
    if source.mesh is None:
        raise RegionError(f"{name} in {folder} has no collision mesh, so its jump links need no file")
    path, stamp = jump_links_path(folder, name), _stamp(source.sim, source.mesh)
    there = _stored(path, stamp) is not None
    if not there:
        with_jump_links(source.sim, source.mesh, folder, ahead=True)
    if _stored(path, stamp) is None:
        raise OSError(f"{path} was not written")
    document = json.loads(path.read_text(encoding="utf-8"))
    jumps, no_room = document["jumps"], document["no_room"]
    return (
        f"{name}: {len(jumps)} jump links, {sum(row[4] for row in jumps)} of them with a run-up; {len(no_room)} more "
        f"stay closed for lack of a run-up; {'already' if there else 'now'} in {path}"
    )


def without_jumps(sim: SimMap) -> SimMap:
    """`sim` with every `JumpEdge` closed: the map of bots that do not jump. A map that never had `with_jump_links` is
    returned as it is."""
    jumps = frozenset((e.source, e.target) for e in (*sim.edges, *sim.climb_edges) if isinstance(e, JumpEdge))
    return replace(sim, blocked_links=sim.blocked_links | jumps) if jumps - sim.blocked_links else sim


__all__ = [
    "RUN_BACK",
    "TAKE_OFF_ROOM",
    "JumpEdge",
    "build_jump_links",
    "find_jumps",
    "jump_links_path",
    "jump_seconds",
    "with_jump_links",
    "without_jumps",
]
