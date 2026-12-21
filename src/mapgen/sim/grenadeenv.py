"""The throw environment of the grenade sub-stage of level 0: one grenade thrown to a point of a stock-map region.

An episode puts a thrower and a target point on two areas of a region of a stock map. The thrower presses the throw
input, holds the armed grenade for the cook time, lets it go and watches it fly through the map's own collision mesh
(the mesh that `mapgen.sim.explosives.throw_reach` casts its arcs against). The episode ends when the grenade goes off.
A thrown kind is `frag` (the theater's `grenade_m67`) or `smoke` (`grenade_m18`); their fuses differ. A geometry is a
fact of the map between the two areas, found by casting the aimed arcs against the mesh:

- `open`: the low arc to the target is clear;
- `over`: the low arc is blocked and the high arc is clear (the grenade must go over the cover).

Only measured or read numbers are used. The throw speed (overhand), the roll speeds (underhand, as launch speeds), the
fuse and the navigation gravity are the theater's and the map's; the release times (1.81 s overhand, 1.48 s underhand)
and the start of the fuse (1.39 s after the press overhand, at the release underhand) come from the measured throw
table. A cook longer than the release time holds the grenade and shortens its flight. The grenade never goes off
before its release.

What a grenade does after it touches something (its bounce and roll) is not measured. So the model stops a grenade at
its first contact with the mesh: the blast is placed where the flight ended, and the seconds from there to the blast
count as seconds on the ground. A bank shot off a wall needs the bounce and is left out until it is measured.

The reward counts outcomes only: the share of the blast's damage at the target (the frag's linear falloff over its
blast radius, used as the scoring scale of both kinds). The target runs off a grenade that lies on the ground
after the measured reaction time (`mapgen.sim.grenade_reaction`), so a grenade that lies too long misses: that is
an outcome, not a charge for the seconds. Every result depends on its inputs and the seed only.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Final, NamedTuple

import numpy as np
import numpy.typing as npt

from mapgen.atomic import write_bytes_atomic
from mapgen.geometry.collision import CollisionMesh
from mapgen.model.navgraph import GRAVITY
from mapgen.model.spawnsafety import EYE_HEIGHT
from mapgen.sim.bullet_damage import FULL_HEALTH
from mapgen.sim.curriculum import THROW_GEOMETRIES, THROW_GRENADES
from mapgen.sim.explosives import LAND_HEIGHT, explosive_facts, throw_speed
from mapgen.sim.grenade_reaction import REACTION_SECONDS
from mapgen.sim.level0env import Level0Config
from mapgen.sim.movement import RUN_SPEED
from mapgen.sim.regions import Region

GEOMETRIES: Final = THROW_GEOMETRIES
GRENADES: Final = THROW_GRENADES
OPEN, OVER = range(2)
# The thrown kinds the model can fly. The stage samples only `GRENADES`; the molotov is flown by index 2.
ENTITIES: Final = {"frag": "grenade_m67", "smoke": "grenade_m18", "molotov": "grenade_molotov"}
# Seconds from the press to the release, and from the press to the start of the fuse (overhand, underhand).
RELEASE: Final = (1.81, 1.48)
FUSE_START: Final = (1.39, 1.48)
# Underhand: the launch speed along the aim and the extra upward speed (the theater's roll speeds).
ROLL_SPEED: Final = 425.0
ROLL_UP_SPEED: Final = 250.0
DT: Final = 1.0 / 64.0
MAX_FLIGHT: Final = 4.0
MIN_DISTANCE: Final = 250.0
MAX_DISTANCE: Final = 1100.0
# How many pairs of areas an episode looks at to find the geometry it was asked for.
CANDIDATES: Final = 24
MAX_COOK: Final = 5.2
ARC_SEGMENTS: Final = 24

Floats = npt.NDArray[np.float64]


class GrenadeEnvError(ValueError):
    """A configuration the throw environment cannot run."""


def _facts() -> tuple[tuple[float, ...], float, float, float]:
    facts = explosive_facts()
    fuses = tuple(facts[entity]["fuse"].value for entity in ENTITIES.values())
    frag = facts[ENTITIES["frag"]]
    return fuses, frag["radius"].value, frag["damage"].value, throw_speed().value


ALL_FUSES, SCORE_RADIUS, FRAG_DAMAGE, THROW_SPEED = _facts()
# The fuses of the kinds the stage throws (`GRENADES`).
FUSES: Final = ALL_FUSES[: len(GRENADES)]
# An explosive whose theater fuse is 0 has no timer: it goes off at its first contact (the molotov). Read from the
# fuses, so a theater that gives another explosive no fuse makes it an impact explosive too.
IMPACT: Final = tuple(fuse <= 0.0 for fuse in ALL_FUSES)

# A throw succeeds when the grenade goes off this near the target point (units): the farthest a frag still deals
# `FULL_HEALTH`. The blast falls off linearly from its theater damage at the blast to 0 at its theater radius
# (`grenade_m67` `detonatedamage` 160, `detonatedamageradius` 750; the same falloff as `SCORE_RADIUS`), so a target
# at `radius * (1 - FULL_HEALTH / damage)` = 281.25 units takes exactly 100 damage. The falloff shape is the
# simulator's model, not an engine measurement.
SUCCESS_RADIUS: Final = SCORE_RADIUS * (1.0 - FULL_HEALTH / FRAG_DAMAGE)


class Episode(NamedTuple):
    """A batch of throws (leading axis). Positions are in map units; the yaw of an action is off `bearing`."""

    grenade: Any  # index into GRENADES
    geometry: Any  # index into GEOMETRIES
    map_id: Any
    origin: Any  # the hand: the thrower's eye above its floor
    target: Any  # the aim point, just above the target area's floor
    bearing: Any  # yaw (radians) of the line from the thrower to the target
    distance: Any  # horizontal distance to the target
    rise: Any  # target height minus the hand's height


class Action(NamedTuple):
    """What the thrower does: yaw off the line to the target (radians), pitch (radians), the underhand throw
    (else overhand) and the time the armed grenade is held after the press (seconds)."""

    yaw: Any
    pitch: Any
    underhand: Any
    cook: Any


class Outcome(NamedTuple):
    error: Any  # distance of the blast to the target point
    success: Any
    dwell: Any  # seconds on the ground before the blast
    blast_time: Any  # seconds from the release to the blast
    reward: Any


Policy = Callable[[Episode, int], Action]


def arc_pitch(distance: Any, rise: Any, speed: float, high: bool) -> Any:
    """The launch pitch that reaches `distance` and `rise` at `speed`: the low or high arc (NaN out of range)."""
    root = speed**4 - GRAVITY * (GRAVITY * distance**2 + 2 * rise * speed**2)
    with np.errstate(invalid="ignore", divide="ignore"):
        root = np.where(root >= 0, np.sqrt(np.maximum(root, 0.0)), np.nan)
        tangent = (speed**2 + (root if high else -root)) / (GRAVITY * np.maximum(distance, 1.0))
    return np.arctan(tangent)


def _arc_points(origin: Floats, bearing: Floats, distance: Floats, pitch: Floats) -> Floats:
    """Points along the overhand arcs from `origin` at `pitch` over the horizontal `distance` (shape N x (S+1) x 3)."""
    x = distance[:, None] * np.linspace(0.0, 1.0, ARC_SEGMENTS + 1)[None, :]
    z = x * np.tan(pitch)[:, None] - GRAVITY * x**2 / (2 * THROW_SPEED**2 * np.cos(pitch)[:, None] ** 2)
    points = np.empty((len(origin), ARC_SEGMENTS + 1, 3))
    points[:, :, 0] = origin[:, None, 0] + np.cos(bearing)[:, None] * x
    points[:, :, 1] = origin[:, None, 1] + np.sin(bearing)[:, None] * x
    points[:, :, 2] = origin[:, None, 2] + z
    return points


def _clear(meshes: Mapping[Any, CollisionMesh], keys: Any, points: Floats) -> npt.NDArray[np.bool_]:
    """Whether each polyline of `points` crosses no part of the mesh of its key."""
    result = np.zeros(len(points), np.bool_)
    for key in sorted(set(keys.tolist())):
        rows = np.flatnonzero(keys == key)
        segments = np.stack([points[rows, :-1], points[rows, 1:]], axis=2).reshape(-1, 2, 3)
        result[rows] = meshes[key].visible_many(segments).reshape(len(rows), -1).all(axis=1)
    return result


def _meshes(config: Level0Config) -> dict[int, CollisionMesh]:
    maps = config.maps()
    sources = config.region_sources
    if sources is None or not all(isinstance(m, Region) for m in maps):
        raise GrenadeEnvError("the grenade stage throws on regions of the stock maps: the config needs region sources")
    meshes: dict[int, CollisionMesh] = {}
    for index, region in enumerate(maps):
        assert isinstance(region, Region)
        mesh = sources[region.map_name].mesh
        if mesh is None:
            raise GrenadeEnvError(f"the region source of {region.map_name} has no collision mesh")
        meshes[index] = mesh
    return meshes


_MEMO: dict[str, Episode] = {}
# How many batches `_reset` built in this process; tests read it to see that a second start did not build again.
builds = 0
EPISODE_CACHE_VERSION: Final = 1


def _episode_key(seed: int, config: Level0Config, geometries: Any, grenades: Any) -> str:
    """A hash of everything a batch of throws depends on: the regions played, their sources, the seed and the asks."""
    maps = config.maps()
    sources = config.region_sources or {}
    h = hashlib.sha256()
    for region in maps:
        assert isinstance(region, Region)
        h.update(repr((region.map_name, region.anchor, region.area_ids)).encode())
        h.update(np.ascontiguousarray(region.centers).tobytes())
        source = sources.get(region.map_name)
        h.update(b"-" if source is None else source.digest.encode())
    h.update(np.ascontiguousarray(geometries, np.int64).tobytes())
    h.update(b"-" if grenades is None else np.ascontiguousarray(grenades, np.int64).tobytes())
    constants = [seed, CANDIDATES, ARC_SEGMENTS, MIN_DISTANCE, MAX_DISTANCE, THROW_SPEED, EPISODE_CACHE_VERSION]
    h.update(json.dumps(constants).encode())
    return h.hexdigest()


def clear_memory() -> None:
    """Forget the batches built in this process (the saved files stay)."""
    _MEMO.clear()


def reset(seed: int, config: Level0Config, geometries: npt.NDArray[np.integer[Any]], grenades: Any = None) -> Episode:
    """`_reset` with a memory of what it built: the same inputs return the batch built in this process, or the
    one saved in `config.region_cache`; a changed region, source, seed or ask builds again. The ray casts of the
    arcs are most of the cost of a stage start, and a start with the same inputs repeats them."""
    global builds  # noqa: PLW0603 - a counter the tests read
    key = _episode_key(seed, config, geometries, grenades)
    if key in _MEMO:
        return _MEMO[key]
    folder: Path | None = config.region_cache
    path = None if folder is None else folder / f"throws-{key[:32]}.npz"
    episode = None
    if path is not None and path.is_file():
        try:
            with np.load(path, allow_pickle=False) as saved:
                if str(saved["key"]) == key:
                    episode = Episode(*(saved[name] for name in Episode._fields))
        except (OSError, ValueError, KeyError):
            episode = None
    if episode is None:
        builds += 1
        episode = _reset(seed, config, geometries, grenades)
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            arrays: dict[str, Any] = {n: np.asarray(v) for n, v in episode._asdict().items()}
            buffer = io.BytesIO()
            np.savez(buffer, key=np.array(key), **arrays)
            write_bytes_atomic(path, buffer.getvalue())
    _MEMO[key] = episode
    return episode


def find_geometry(
    meshes: Mapping[Any, CollisionMesh], map_id: Any, origin: Floats, target: Floats
) -> npt.NDArray[np.int64]:
    """The geometry of each throw from `origin` to `target` on the mesh of its `map_id`: `OPEN` when the low arc is
    clear, `OVER` when only the high arc is, -1 when neither is or the pair is out of throwing range."""
    flat = target[:, :2] - origin[:, :2]
    distance = np.linalg.norm(flat, axis=1)
    bearing = np.arctan2(flat[:, 1], flat[:, 0])
    rise = target[:, 2] - origin[:, 2]
    in_range = (distance >= MIN_DISTANCE) & (distance <= MAX_DISTANCE)
    low = arc_pitch(distance, rise, THROW_SPEED, False)
    high = arc_pitch(distance, rise, THROW_SPEED, True)
    map_id = np.asarray(map_id)

    def clear_arc(pitch: Floats, wanted: npt.NDArray[np.bool_]) -> npt.NDArray[np.bool_]:
        """Whether each wanted throw's arc is clear. Only the wanted rows are cast: a pair out of range or with no
        pitch that reaches it costs nothing."""
        out = np.zeros(len(pitch), np.bool_)
        rows = np.flatnonzero(wanted & np.isfinite(pitch))
        if len(rows):
            points = _arc_points(origin[rows], bearing[rows], distance[rows], pitch[rows])
            out[rows] = _clear(meshes, map_id[rows], points)
        return out

    low_clear = clear_arc(low, in_range)
    # The high arc matters only where the low arc is blocked.
    high_clear = clear_arc(high, in_range & ~low_clear)
    return np.where(low_clear, OPEN, np.where(high_clear, OVER, -1)).astype(np.int64)


def _reset(seed: int, config: Level0Config, geometries: npt.NDArray[np.integer[Any]], grenades: Any = None) -> Episode:
    """`len(geometries)` throws, each on a pair of areas whose geometry is the one asked for (an index into
    GEOMETRIES), on the maps of the config. `grenades` (indices into GRENADES) default to alternating kinds.

    A geometry that no sampled pair has raises `GrenadeEnvError`; a batch that finds only some pairs repeats them."""
    maps = config.maps()
    meshes = _meshes(config)
    rng = np.random.default_rng(seed)
    count = len(geometries)
    rows = np.arange(count * CANDIDATES) // CANDIDATES
    map_id = rng.integers(0, len(maps), count * CANDIDATES)
    here = np.zeros(count * CANDIDATES, np.int64)
    there = np.zeros(count * CANDIDATES, np.int64)
    for index in sorted(set(map_id.tolist())):
        picked = np.flatnonzero(map_id == index)
        areas = len(maps[index].centers)
        here[picked] = rng.integers(0, areas, len(picked))
        there[picked] = rng.integers(0, areas, len(picked))
    floors = np.stack([maps[m].centers[h] for m, h in zip(map_id, here, strict=True)]).astype(np.float64)
    goals = np.stack([maps[m].centers[t] for m, t in zip(map_id, there, strict=True)]).astype(np.float64)
    origin = floors + np.array([0.0, 0.0, EYE_HEIGHT])
    target = goals + np.array([0.0, 0.0, LAND_HEIGHT])
    flat = target[:, :2] - origin[:, :2]
    distance = np.linalg.norm(flat, axis=1)
    bearing = np.arctan2(flat[:, 1], flat[:, 0])
    rise = target[:, 2] - origin[:, 2]
    found = find_geometry(meshes, map_id, origin, target)
    chosen = np.zeros(count, np.int64)
    for geometry in sorted(set(geometries.tolist())):
        wanted = np.flatnonzero(geometries == geometry)
        matches = np.flatnonzero(found == geometry)
        if len(matches) == 0:
            raise GrenadeEnvError(f"no pair of areas on the maps has the geometry {GEOMETRIES[geometry]}")
        # Each episode takes its own candidates first; one with none takes the matches of the batch in turn.
        for slot, row in enumerate(wanted):
            own = matches[rows[matches] == row]
            chosen[row] = own[0] if len(own) else matches[slot % len(matches)]
    kinds = np.arange(count) % len(GRENADES) if grenades is None else np.asarray(grenades)
    return Episode(
        grenade=kinds.astype(np.int64),
        geometry=geometries.astype(np.int64),
        map_id=map_id[chosen],
        origin=origin[chosen],
        target=target[chosen],
        bearing=bearing[chosen],
        distance=distance[chosen],
        rise=rise[chosen],
    )


def flight_seconds(grenade: Any, underhand: Any, cook: Any) -> Any:
    """Seconds from the release to the blast: the fuse's end, or for an impact explosive the longest flight (it goes
    off at its first contact, which `throw` finds)."""
    under = np.asarray(underhand).astype(np.int64)
    release = np.maximum(np.asarray(RELEASE)[under], cook)
    blast = np.asarray(FUSE_START)[under] + np.asarray(ALL_FUSES)[np.asarray(grenade)]
    fused = np.clip(blast - release, 0.0, MAX_FLIGHT)
    return np.where(np.asarray(IMPACT)[np.asarray(grenade)], MAX_FLIGHT, fused)


class Flight(NamedTuple):
    """Where each throw of a batch ends: the point of the blast, the step of the first contact (`steps` when the
    grenade met nothing before it went off) and the seconds from the release to the blast."""

    blast: Any
    hit: Any
    flight: Any
    steps: int


def fly(ep: Episode, action: Action, meshes: Mapping[Any, CollisionMesh]) -> Flight:
    """Fly every throw of a batch through the mesh of its map and stop it at its first contact."""
    count = len(ep.grenade)
    under = np.asarray(action.underhand, np.bool_)
    cook = np.asarray(action.cook, np.float64)
    pitch = np.asarray(action.pitch, np.float64)
    flight = flight_seconds(ep.grenade, under, cook)
    speed = np.where(under, ROLL_SPEED, THROW_SPEED)
    yaw = ep.bearing + np.asarray(action.yaw, np.float64)
    horizontal = speed * np.cos(pitch)
    up = speed * np.sin(pitch) + np.where(under, ROLL_UP_SPEED, 0.0)
    steps = math.ceil(MAX_FLIGHT / DT)
    times = np.minimum(np.arange(steps + 1)[None, :] * DT, flight[:, None])
    points = np.empty((count, steps + 1, 3))
    points[:, :, 0] = ep.origin[:, None, 0] + (horizontal * np.cos(yaw))[:, None] * times
    points[:, :, 1] = ep.origin[:, None, 1] + (horizontal * np.sin(yaw))[:, None] * times
    points[:, :, 2] = ep.origin[:, None, 2] + up[:, None] * times - 0.5 * GRAVITY * times**2
    hit = np.full(count, steps, np.int64)
    for key in sorted(set(ep.map_id.tolist())):
        rows = np.flatnonzero(ep.map_id == key)
        segments = np.stack([points[rows, :-1], points[rows, 1:]], axis=2).reshape(-1, 2, 3)
        free = meshes[key].visible_many(segments).reshape(len(rows), steps)
        blocked = ~free
        hit[rows] = np.where(blocked.any(axis=1), blocked.argmax(axis=1), steps)
    # An impact explosive goes off at its first contact, so it never lies on the ground.
    flight = np.where(np.asarray(IMPACT)[np.asarray(ep.grenade)], np.minimum(hit * DT, flight), flight)
    return Flight(points[np.arange(count), hit], hit, flight, steps)


def throw(ep: Episode, action: Action, config: Level0Config) -> Outcome:
    """The outcome of every throw of a batch, flown through the collision meshes of the maps of `config`."""
    flown = fly(ep, action, _meshes(config))
    blast, hit, flight = flown.blast, flown.hit, flown.flight
    touched = hit < flown.steps
    dwell = np.where(touched, np.maximum(flight - hit * DT, 0.0), 0.0)
    blast_time = flight
    # The target moves off a grenade on the ground once it has lain for the reaction time: it runs straight away
    # from it, so the blast reaches the point the target left.
    error = np.linalg.norm(blast - ep.target, axis=1) + RUN_SPEED * np.maximum(dwell - REACTION_SECONDS, 0.0)
    damage = np.maximum(1.0 - error / SCORE_RADIUS, 0.0)
    return Outcome(error, error <= SUCCESS_RADIUS, dwell, blast_time, damage)


def landing_time(ep: Episode, action: Action) -> Any:
    """Seconds from the release to the first touch of the target's height, for a throw that meets nothing."""
    up = THROW_SPEED * np.sin(action.pitch)
    return (up + np.sqrt(np.maximum(up**2 - 2 * GRAVITY * ep.rise, 0.0))) / GRAVITY


def aimed(ep: Episode, seed: int) -> Action:
    """The low arc to the target in the open, the high arc over cover, thrown overhand and let go at once."""
    del seed
    high = ep.geometry == OVER
    pitch = np.where(
        high, arc_pitch(ep.distance, ep.rise, THROW_SPEED, True), arc_pitch(ep.distance, ep.rise, THROW_SPEED, False)
    )
    return Action(
        yaw=np.zeros(len(ep.geometry)),
        pitch=np.nan_to_num(pitch, nan=0.7),
        underhand=np.zeros(len(ep.geometry), np.bool_),
        cook=np.zeros(len(ep.geometry)),
    )


def cooking(policy: Policy) -> Policy:
    """`policy` with its overhand throws timed to go off as they land: held for as long as the fuse leaves."""

    def timed(ep: Episode, seed: int) -> Action:
        action = policy(ep, seed)
        cook = FUSE_START[0] + np.asarray(ALL_FUSES)[ep.grenade] - landing_time(ep, action)
        return action._replace(cook=np.where(action.underhand, 0.0, np.clip(cook, 0.0, MAX_COOK)))

    return timed


scripted_policy: Policy = cooking(aimed)
"""The scripted throwers (this project's own design): the aimed arc, cooked so the grenade goes off as it lands. A
target runs off a grenade that lies on the ground, so a thrower that lets go at once misses."""


def cover_blind(ep: Episode, seed: int) -> Action:
    """A thrower that throws the low arc at the target as if nothing stood in the way (and lets go at once)."""
    return aimed(ep._replace(geometry=np.full_like(ep.geometry, OPEN)), seed)


__all__ = [
    "GEOMETRIES",
    "GRENADES",
    "OPEN",
    "OVER",
    "Action",
    "Episode",
    "Flight",
    "GrenadeEnvError",
    "Outcome",
    "Policy",
    "aimed",
    "arc_pitch",
    "cooking",
    "cover_blind",
    "find_geometry",
    "fly",
    "reset",
    "scripted_policy",
    "throw",
]
