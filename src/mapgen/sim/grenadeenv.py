"""The throw environment of the grenade sub-stage of level 0: one grenade thrown to a point of a stock-map region.

An episode puts a thrower and a target point on two areas of a region of a stock map. The thrower presses the throw
input, holds the armed grenade for the cook time, lets it go and watches it fly through the map's own collision mesh
(the mesh that `mapgen.sim.grenadetable` flies its throws through). The episode ends when the grenade goes off.
A thrown kind is one of `ENTITIES`: every explosive that a kit can hold and a hand throws. Their speeds, throw times and
fuses differ. A molotov breaks at its first contact. A charge (C4 or IED) has no fuse: its episode ends when it lies
still. A geometry is a
fact of the map between the two areas, found by casting the aimed arcs against the mesh:

- `open`: the low arc to the target is clear;
- `over`: the low arc is blocked and the high arc is clear (the grenade must go over the cover).

Only measured or read numbers are used. The throw speed (overhand), the roll speeds (underhand, as launch speeds),
their prone values and the fuse are the theater's. The gravity is the map's times the explosive's factor. The grenade
starts a short way from the eye along the aim, stopped by a wall, and the thrower's own velocity adds to the throw
(`mapgen.sim.explosives` says where these rules are read). The throwers of the stage stand still. The release times
(1.81 s overhand, 1.48 s underhand, 2.14 s for the molotov's one throw) and the start of the fuse (1.39 s after the
press overhand, at the release underhand) come from the measured throw table. A cook longer than the release time
holds the grenade and shortens its flight. The grenade never goes off before its release.

After its first contact a grenade slides along the floor until it stops or goes off (`mapgen.sim.grenadebounce`), and a
wall drops it at its foot. The seconds from the first contact to the blast count as seconds on the ground.

The reward counts outcomes only: the share of a frag's damage at the target (the linear falloff over its blast radius),
a smoke's nearness on the same scale, and the share of its longest blindness that a flash gives a player who looks at it
from the target. The target runs off a grenade that lies on the ground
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
from mapgen.model.spawnsafety import EYE_HEIGHT
from mapgen.sim import throwtimes
from mapgen.sim.bullet_damage import FULL_HEALTH
from mapgen.sim.curriculum import THROW_GEOMETRIES, THROW_GRENADES
from mapgen.sim.explosives import (
    ARC_SEGMENTS,
    BUNDLE_THROW_SPEED,
    CHARGE_THROW_SPEED,
    LAND_HEIGHT,
    PRONE_CHARGE_THROW_SPEED,
    PRONE_ROLL_SPEED,
    PRONE_ROLL_UP_SPEED,
    PRONE_THROW_SPEED,
    ROLL_SPEED,
    ROLL_UP_SPEED,
    START_FORWARD,
    UNDERHAND_RIGHT,
    arc_points,
    explosive_facts,
    fall_gravity,
    launch_pitch,
    throw_speed,
)
from mapgen.sim.fire import area_damage_facts, fire_values
from mapgen.sim.flash import FLASH_FADE_DISTANCE, FLASH_RADIUS
from mapgen.sim.flashlines import CORNER_SHARE, CORNERS
from mapgen.sim.grenade_reaction import REACTION_SECONDS
from mapgen.sim.grenadebounce import LONG, ROUND, settle
from mapgen.sim.level0env import Level0Config
from mapgen.sim.movement import RUN_SPEED
from mapgen.sim.regions import Region
from mapgen.sim.thrown import default_definitions

GEOMETRIES: Final = THROW_GEOMETRIES
GRENADES: Final = THROW_GRENADES
OPEN, OVER = range(2)
# The thrown kinds the model can fly. The stage throws all of them (`GRENADES`, in the same order).
# Each kind's explosive definition: that of its usual item in the theater (`thrown.default_definitions`). The molotov
# is the kind "fire" of `explosive_use`.
_DEFAULTS: Final = default_definitions()
ENTITIES: Final = {name: _DEFAULTS["fire" if name == "molotov" else name] for name in GRENADES}
# The place of the charge in `ENTITIES`: the last, after all grenades.
CHARGE: Final = len(ENTITIES) - 1
BUNDLE: Final = CHARGE - 1
# How long a stock bot holds the button after the press (static read of `CINSBotThrowGrenade`). Only the bot team's
# pin pull is short enough for this to hold the grenade back (`mapgen.sim.guns.BOT_PRIME_RATE`).
STOCK_PRESS_SECONDS: Final = 0.85
# The kinds with one throw: a molotov's two buttons throw it alike (measured), and a charge has one.
_ONE_HANDED: Final = frozenset({"molotov", "c4"})
# A charge, measured in the game: seconds from the press to the release, from the release until its owner can press the
# trigger (the IED needs 1.36), and from the order to set it off with a gun in hand until the press. The last is 1.14
# after a pistol; a rifle takes 0.10 longer to put away.
CHARGE_RELEASE: Final = 0.94
TRIGGER_READY: Final = 1.24
TRIGGER_DRAW: Final = 1.24
# Planting a C4 (static read of `CINSRemoteBase`, and the lengths of the animations of its view model): how far from the
# eye the surface can be, the seconds from the press until the charge is out, and from then until the trigger is ready.
PLANT_REACH: Final = 48.0
PLANT_SECONDS: Final = 0.57
PLANT_READY: Final = 1.03
# Taking a lying charge back with the trigger in hand: the trigger is put away and the charge drawn before the next use.
TAKE_BACK_SECONDS: Final = 1.28
# Seconds from a blast that reaches a lying charge until the charge goes off (measured: 0.72 to 0.75).
HIT_FUSE: Final = 0.73
# How each of `ENTITIES` slides after it lands (`mapgen.sim.grenadebounce`).
SHAPES: Final = tuple(LONG if kind == "smoke" else ROUND for kind in ENTITIES)
DT: Final = 1.0 / 64.0
# The times of each of `ENTITIES`, from its kind's usual item (`mapgen.sim.throwtimes`); None for the charge.
_TIMES: Final = tuple(throwtimes.of(None, "fire" if kind == "molotov" else kind) for kind in ENTITIES)
# A player's seconds from the press to the release, overhand and underhand.
RELEASES: Final = tuple(
    (CHARGE_RELEASE,) * 2 if times is None else (times.release(0), times.release(1)) for times in _TIMES
)
# The seconds from the end of a longer hold to the release: the delay of the throw's animation.
DELAYS: Final = tuple((0.0, 0.0) if times is None else (times.delay[0] * DT, times.delay[1] * DT) for times in _TIMES)
# Seconds from the press to the start of the fuse, overhand and underhand (where it starts at the release).
FUSE_STARTS: Final = tuple(
    (RELEASES[i][0] if times is None else times.fuse_start(), RELEASES[i][1]) for i, times in enumerate(_TIMES)
)
# A frag's.
RELEASE: Final = RELEASES[list(ENTITIES).index("frag")]
FUSE_START: Final = FUSE_STARTS[list(ENTITIES).index("frag")]
MOLOTOV_RELEASE: Final = RELEASES[list(ENTITIES).index("molotov")][0]
# The halvings of the step in which a grenade meets the mesh: the contact is then known to a hundredth of a unit.
CONTACT_HALVINGS: Final = 11
MAX_FLIGHT: Final = 4.0
# A throw at the thrower's own feet aims this far ahead, so that it has a direction (units).
MIN_AIM: Final = 1.0
# The aim of a moving thrower and the flight time depend on each other: this many passes settle both.
LEAD_PASSES: Final = 8
# How many pairs of areas an episode looks at to find the geometry it was asked for.
CANDIDATES: Final = 24
# The longest hold, from the press (seconds). The bundle has the longest fuse: held so long, it goes off as it leaves
# the hand.
MAX_COOK: Final = 6.3
# The slide after a contact is worked out from this long before the step of the contact (seconds).
SETTLE_BEFORE: Final = 1e-4
# A start point that a wall stops ends this far in front of it: half the box the game sweeps from the eye.
START_CLEARANCE: Final = 2.0
# How high over the floor the origin of a grenade that lies on it is, units (measured: the logs of the m67, and the
# damage of a molotov at two eye heights).
REST_HEIGHT: Final = 2.0
# The game measures a blast from this far over the origin (static read of `CINSRules::RadiusDamage`).
BLAST_RISE: Final = 1.0
# The share of a blast that something on the line to the eye takes off, when it does not stop all of it: another player,
# or a wall with the eye within the penetration radius (static read of `CINSRules::RadiusDamage`; measured for a wall).
BODY_SHARE: Final = 0.25

Floats = npt.NDArray[np.float64]


class GrenadeEnvError(ValueError):
    """A configuration the throw environment cannot run."""


def _facts() -> tuple[tuple[float, ...], float, float, float, float]:
    facts = explosive_facts()
    fuses = tuple(facts[entity]["fuse"].value for entity in ENTITIES.values())
    frag = facts[ENTITIES["frag"]]
    return fuses, frag["radius"].value, frag["damage"].value, frag["penetration_radius"].value, throw_speed().value


ALL_FUSES, SCORE_RADIUS, FRAG_DAMAGE, FRAG_PENETRATION, THROW_SPEED = _facts()
# The gravity each of `ENTITIES` falls at.
GRAVITIES: Final = tuple(fall_gravity(explosive_facts()[entity]) for entity in ENTITIES.values())
# The fuses of the kinds the stage throws (`GRENADES`).
FUSES: Final = ALL_FUSES[: len(GRENADES)]
# An explosive whose theater fuse is 0 has no timer: it goes off at its first contact (the molotov). Read from the
# fuses, so a theater that gives another explosive no fuse makes it an impact explosive too.
IMPACT: Final = tuple(fuse <= 0.0 for fuse in ALL_FUSES)

# The farthest a frag still deals `FULL_HEALTH` in the open. The blast falls off linearly from its theater damage to 0
# at its theater radius (`grenade_m67` `detonatedamage` 160, `detonatedamageradius` 750), the engine's own rule
# (`CINSRules::RadiusDamage`), so an eye at `radius * (1 - FULL_HEALTH / damage)` = 281.25 units takes exactly 100. A
# frag throw succeeds when it kills a player who stands at the target (`blast_share`), a smoke throw when it goes off
# this near the target point, a flash throw when it goes off as near and that player's eye sees it (`flash_share`): a
# flash blinds over so wide a radius that nearly every throw in sight would succeed. A flash that only reaches the
# player round an edge scores its part and is no success.
SUCCESS_RADIUS: Final = SCORE_RADIUS * (1.0 - FULL_HEALTH / FRAG_DAMAGE)
# A fire succeeds when the target stands in it: it bursts no farther away than the fire grows.
FIRE_RADII: Final = {
    kind: fire_values(area_damage_facts()[ENTITIES[kind]]).radius for kind in ("molotov", "incendiary")
}
# A charge succeeds when it comes to lie this near the target. This project's own choice: a charge aimed well slides
# about 65 units on from the target, and one thrown as a grenade is thrown misses by more.
CHARGE_RADIUS: Final = 100.0
# The success radius of each of `ENTITIES`. The bundle keeps the frag's, though it kills farther away: a throw is
# judged by where it lands. This project's own choice.
SUCCESS_RADII: Final = tuple(
    CHARGE_RADIUS if kind == "c4" else FIRE_RADII.get(kind, SUCCESS_RADIUS) for kind in ENTITIES
)


def _reach(speed: float, gravity: float) -> float:
    """How far a throw flies at most to a floor at the height of the thrower's (units)."""
    return speed / gravity * math.sqrt(speed**2 + 2.0 * gravity * (EYE_HEIGHT - LAND_HEIGHT))


CHARGE_REACH: Final = _reach(CHARGE_THROW_SPEED, GRAVITIES[CHARGE])
BUNDLE_REACH: Final = _reach(BUNDLE_THROW_SPEED, GRAVITIES[BUNDLE])
# The distance at which the reward of a throw is 0. A charge flies so short a way that the scale of a frag would pay
# nearly the same for every throw.
SCORE_RADII: Final = tuple(CHARGE_REACH if kind == "c4" else SCORE_RADIUS for kind in ENTITIES)


class Episode(NamedTuple):
    """A batch of throws (leading axis). Positions are in map units; the yaw of an action is off `bearing`."""

    grenade: Any  # index into GRENADES
    geometry: Any  # index into GEOMETRIES
    map_id: Any
    origin: Any  # the thrower's eye
    target: Any  # the aim point, just above the target area's floor
    bearing: Any  # yaw (radians) of the line from the thrower to the target
    distance: Any  # horizontal distance to the target
    rise: Any  # target height minus the eye's height
    prone: Any = False  # whether the thrower lies prone; one value or one per throw
    velocity: Any = 0.0  # the thrower's velocity at the release: one value or one (x, y, z) per throw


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
    reward: Any  # the share of a frag's damage or of a flash's blindness at the target; the nearness of the others


Policy = Callable[[Episode, int], Action]


def throw_speeds(grenade: Any, prone: Any) -> Any:
    """The overhand throw speed of each of `grenade` (an index into `ENTITIES`) by a standing or a prone thrower."""
    charge = np.asarray(grenade) == CHARGE
    standing = np.where(charge, CHARGE_THROW_SPEED, THROW_SPEED)
    speeds = np.where(
        np.asarray(prone, np.bool_), np.where(charge, PRONE_CHARGE_THROW_SPEED, PRONE_THROW_SPEED), standing
    )
    return np.where(np.asarray(grenade) == BUNDLE, BUNDLE_THROW_SPEED, speeds)


def _gravity(grenade: Any) -> Any:
    return np.asarray(GRAVITIES)[np.asarray(grenade)]


def _by_mesh(meshes: Mapping[Any, CollisionMesh], keys: Any) -> Any:
    """`keys` with one key for all that share a mesh: the regions of one map do. Rays go to the mesh in one call for
    each key, and a call costs far more than its rays."""
    asked, rows = np.unique(np.asarray(keys), return_inverse=True)
    first: dict[int, Any] = {}
    return np.array([first.setdefault(id(meshes[k]), k) for k in asked.tolist()])[rows].reshape(np.shape(keys))


def _clear(meshes: Mapping[Any, CollisionMesh], keys: Any, points: Floats) -> npt.NDArray[np.bool_]:
    """Whether each polyline of `points` crosses no part of the mesh of its key that stops a grenade."""
    result = np.zeros(len(points), np.bool_)
    for key in sorted(set(keys.tolist())):
        rows = np.flatnonzero(keys == key)
        segments = np.stack([points[rows, :-1], points[rows, 1:]], axis=2).reshape(-1, 2, 3)
        result[rows] = meshes[key].open_many(segments, "grenade").reshape(len(rows), -1).all(axis=1)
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
# How many batches the process keeps: those of the exams, which come again and again, and the newest of the training.
KEPT_BATCHES: Final = 128
# How many batches `_reset` built in this process; tests read it to see that a second start did not build again.
builds = 0
EPISODE_CACHE_VERSION: Final = 7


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
    constants = [
        *(seed, CANDIDATES, ARC_SEGMENTS, MIN_AIM, THROW_SPEED, EPISODE_CACHE_VERSION),
        *(START_FORWARD, *GRAVITIES, CHARGE_THROW_SPEED, CHARGE_REACH, BUNDLE_THROW_SPEED),
    ]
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
        _MEMO[key] = _MEMO.pop(key)  # the last used at the end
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
    while len(_MEMO) > KEPT_BATCHES:
        del _MEMO[next(iter(_MEMO))]
    return episode


def find_geometry(  # noqa: PLR0917
    meshes: Mapping[Any, CollisionMesh],
    map_id: Any,
    origin: Floats,
    target: Floats,
    grenade: Any = 0,
    prone: Any = False,
) -> npt.NDArray[np.int64]:
    """The geometry of each throw of `grenade` (an index into `ENTITIES`) from the eye `origin` to `target` on the mesh
    of its `map_id`: `OPEN` when the low arc is clear, `OVER` when only the high arc is, -1 when neither is or no throw
    carries that far. The game has no smallest distance."""
    flat = target[:, :2] - origin[:, :2]
    distance = np.maximum(np.linalg.norm(flat, axis=1), MIN_AIM)
    bearing = np.arctan2(flat[:, 1], flat[:, 0])
    rise = target[:, 2] - origin[:, 2]
    map_id = _by_mesh(meshes, map_id)
    speed = np.broadcast_to(throw_speeds(grenade, prone), distance.shape)
    gravity = np.broadcast_to(_gravity(grenade), distance.shape)

    def clear_arc(high: bool, wanted: npt.NDArray[np.bool_]) -> npt.NDArray[np.bool_]:
        """Whether each wanted throw's low or high arc is clear. Only the wanted rows are solved and cast: a pair out
        of range or with no pitch that reaches it costs nothing."""
        out = np.zeros(len(distance), np.bool_)
        rows = np.flatnonzero(wanted)
        pitch = launch_pitch(distance[rows], rise[rows], speed[rows], gravity[rows], high)
        able = np.isfinite(pitch)
        rows, pitch = rows[able], pitch[able]
        if len(rows):
            ahead = np.stack([np.cos(bearing[rows]), np.sin(bearing[rows])], axis=1)
            points = arc_points(origin[rows], ahead, distance[rows], pitch, speed[rows], gravity[rows])
            out[rows] = _clear(meshes, map_id[rows], points)
        return out

    low_clear = clear_arc(False, np.ones(len(distance), np.bool_))
    # The high arc matters only where the low arc is blocked.
    high_clear = clear_arc(True, ~low_clear)
    return np.where(low_clear, OPEN, np.where(high_clear, OVER, -1)).astype(np.int64)


def _near(centers: Floats, here: npt.NDArray[np.int64], draw: Floats, reach: float) -> npt.NDArray[np.int64]:
    """An area within `reach` of each of `here` (its own too), by `draw` in [0, 1): a charge and a bundle are thrown a
    short way, and most areas of a map are out of their reach."""
    asked, rows = np.unique(here, return_inverse=True)
    apart = np.linalg.norm(centers[asked, None, :2] - centers[None, :, :2], axis=2)
    owner, areas = np.nonzero(apart <= reach)
    count = np.bincount(owner, minlength=len(asked))
    first = np.concatenate([[0], np.cumsum(count)[:-1]])
    return np.asarray(areas[first[rows] + (draw * count[rows]).astype(np.int64)], np.int64)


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
    kinds = np.arange(count) % len(GRENADES) if grenades is None else np.asarray(grenades)
    for kind, reach in ((CHARGE, CHARGE_REACH), (BUNDLE, BUNDLE_REACH)):
        short = np.flatnonzero(kinds[rows] == kind)
        nearer = rng.random(len(short))
        for index in sorted(set(map_id[short].tolist())):
            own_map = map_id[short] == index
            picked = short[own_map]
            there[picked] = _near(np.asarray(maps[index].centers, np.float64), here[picked], nearer[own_map], reach)
    floors = np.stack([maps[m].centers[h] for m, h in zip(map_id, here, strict=True)]).astype(np.float64)
    goals = np.stack([maps[m].centers[t] for m, t in zip(map_id, there, strict=True)]).astype(np.float64)
    origin = floors + np.array([0.0, 0.0, EYE_HEIGHT])
    target = goals + np.array([0.0, 0.0, LAND_HEIGHT])
    flat = target[:, :2] - origin[:, :2]
    distance = np.linalg.norm(flat, axis=1)
    bearing = np.arctan2(flat[:, 1], flat[:, 0])
    rise = target[:, 2] - origin[:, 2]
    gravity, speed = _gravity(kinds), throw_speeds(kinds, False)
    found = find_geometry(meshes, map_id, origin, target, kinds[rows])
    chosen = np.zeros(count, np.int64)
    for geometry in sorted(set(geometries.tolist())):
        wanted = np.flatnonzero(geometries == geometry)
        matches = np.flatnonzero(found == geometry)
        if len(matches) == 0:
            raise GrenadeEnvError(f"no pair of areas on the maps has the geometry {GEOMETRIES[geometry]}")
        # Each episode takes its own candidates first; one with none takes the matches of the batch in turn.
        asked = rows[matches]
        owners, first = np.unique(asked, return_index=True)
        own = np.full(count, -1, np.int64)
        own[owners] = matches[first]
        chosen[wanted] = own[wanted]
        left = np.flatnonzero(own[wanted] < 0)
        # A pair found for a grenade that flies differently says nothing about this one.
        flies = np.stack([gravity, speed], axis=1)
        for way in np.unique(flies[wanted[left]], axis=0):
            shared = matches[(flies[asked] == way).all(axis=1)]
            if len(shared) == 0:
                raise GrenadeEnvError(f"no pair of areas on the maps has the geometry {GEOMETRIES[geometry]}")
            slots = left[(flies[wanted[left]] == way).all(axis=1)]
            chosen[wanted[slots]] = shared[slots % len(shared)]
    return Episode(
        grenade=kinds.astype(np.int64),
        geometry=geometries.astype(np.int64),
        map_id=map_id[chosen],
        origin=origin[chosen],
        target=target[chosen],
        bearing=bearing[chosen],
        distance=distance[chosen],
        rise=rise[chosen],
        prone=np.zeros(count, np.bool_),
        velocity=np.zeros((count, 3)),
    )


def press_seconds(grenade: Any, underhand: Any, cook: Any) -> Any:
    """Seconds from the press to the release: a longer cook holds the grenade, which leaves its delay (`DELAYS`) after
    it."""
    at = np.asarray(grenade), np.asarray(underhand).astype(np.int64)
    return np.maximum(np.asarray(RELEASES)[at], np.asarray(cook) + np.asarray(DELAYS)[at])


def flight_seconds(grenade: Any, underhand: Any, cook: Any) -> Any:
    """Seconds from the release to the blast: the fuse's end, or for an impact explosive the longest flight (it goes
    off at its first contact, which `throw` finds). A charge has no timer, so it flies until it lands."""
    under = np.asarray(underhand).astype(np.int64)
    release = press_seconds(grenade, underhand, cook)
    blast = np.asarray(FUSE_STARTS)[np.asarray(grenade), under] + np.asarray(ALL_FUSES)[np.asarray(grenade)]
    fused = np.clip(blast - release, 0.0, MAX_FLIGHT)
    timed = ~np.asarray(IMPACT)[np.asarray(grenade)] & (np.asarray(grenade) != CHARGE)
    return np.where(timed, fused, MAX_FLIGHT)


class Flight(NamedTuple):
    """Where each throw of a batch goes off, where it first touches something (where it goes off when it met nothing),
    the step of its first contact (`steps` when the
    grenade met nothing before it went off), the seconds from the release to the blast, and the seconds from the
    release to the first contact, or to the blast when the grenade met nothing."""

    blast: Any
    touch: Any
    hit: Any
    flight: Any
    air: Any
    steps: int


def start_points(ep: Episode, action: Action, meshes: Mapping[Any, CollisionMesh]) -> Floats:
    """Where each grenade of a batch leaves the hand: ahead of the eye along the aim, and to the right underhand. A wall
    in between stops it, `START_CLEARANCE` in front of the wall."""
    pitch = np.asarray(action.pitch, np.float64)
    yaw = np.asarray(ep.bearing + np.asarray(action.yaw, np.float64))
    aim = np.stack([np.cos(pitch) * np.cos(yaw), np.cos(pitch) * np.sin(yaw), np.sin(pitch)], axis=1)
    right = np.stack([np.sin(yaw), -np.cos(yaw), np.zeros(len(yaw))], axis=1)
    offset = START_FORWARD * aim + np.where(action.underhand, UNDERHAND_RIGHT, 0.0)[:, None] * right
    eye = np.asarray(ep.origin, np.float64)
    length = np.linalg.norm(offset, axis=1)
    share = np.ones(len(eye))
    stopped = np.flatnonzero(~_clear(meshes, ep.map_id, np.stack([eye, eye + offset], axis=1)))
    # The way to a stopped start in steps of a unit or less: it goes to the last step before the first blocked one.
    steps = np.linspace(0.0, 1.0, math.ceil(math.hypot(START_FORWARD, UNDERHAND_RIGHT)) + 1)
    for key in sorted(set(ep.map_id[stopped].tolist())):
        rows = stopped[ep.map_id[stopped] == key]
        points = eye[rows, None] + offset[rows, None] * steps[:, None]
        segments = np.stack([points[:, :-1], points[:, 1:]], axis=2).reshape(-1, 2, 3)
        free = meshes[key].open_many(segments, "grenade").reshape(len(rows), -1)
        walked = np.where(free.all(axis=1), steps[-1], steps[free.argmin(axis=1)])
        share[rows] = np.maximum(walked - START_CLEARANCE / length[rows], 0.0)
    return np.asarray(eye + offset * share[:, None])


def one_hand(grenade: Any, underhand: Any) -> npt.NDArray[np.bool_]:
    """The underhand throws of a batch: a molotov has none (measured: both buttons throw it alike), and a charge has one
    throw too."""
    one = np.asarray([kind in _ONE_HANDED for kind in ENTITIES])[np.asarray(grenade)]
    return np.asarray(np.asarray(underhand, np.bool_) & ~one)


def fly(  # noqa: PLR0915
    ep: Episode,
    action: Action,
    meshes: Mapping[Any, CollisionMesh],
    met: list[tuple[Any, Floats, Floats]] | None = None,
    past_glass: bool = False,
) -> Flight:
    """Fly every throw of a batch through the mesh of its map: to its first contact, and from there along the floor
    (`mapgen.sim.grenadebounce`) until it goes off. An impact explosive goes off at the contact. The panes that the
    throws fly into go to `met`: the throws, the points on the glass and the seconds from the release. With `past_glass`
    an impact explosive does not go off at a pane that it breaks, but at its next contact, as a frag with a contact fuse
    does."""
    count = len(ep.grenade)
    ep = ep._replace(map_id=_by_mesh(meshes, ep.map_id))
    under = one_hand(ep.grenade, action.underhand)
    action = action._replace(underhand=under)
    prone = np.asarray(ep.prone, np.bool_)
    cook = np.asarray(action.cook, np.float64)
    pitch = np.asarray(action.pitch, np.float64)
    flight = flight_seconds(ep.grenade, under, cook)
    speed = np.where(under, np.where(prone, PRONE_ROLL_SPEED, ROLL_SPEED), throw_speeds(ep.grenade, prone))
    lift = np.where(under, np.where(prone, PRONE_ROLL_UP_SPEED, ROLL_UP_SPEED), 0.0)
    yaw = ep.bearing + np.asarray(action.yaw, np.float64)
    horizontal = speed * np.cos(pitch)
    leaves = np.stack([horizontal * np.cos(yaw), horizontal * np.sin(yaw), speed * np.sin(pitch) + lift], axis=1)
    leaves = leaves + np.asarray(ep.velocity, np.float64)
    steps = math.ceil(MAX_FLIGHT / DT)
    times = np.minimum(np.arange(steps + 1)[None, :] * DT, flight[:, None])
    points = start_points(ep, action, meshes)[:, None] + leaves[:, None] * times[:, :, None]
    points[:, :, 2] -= 0.5 * _gravity(ep.grenade)[:, None] * times**2
    hit = np.full(count, steps, np.int64)
    for key in sorted(set(ep.map_id.tolist())):
        rows = np.flatnonzero(ep.map_id == key)
        segments = np.stack([points[rows, :-1], points[rows, 1:]], axis=2).reshape(-1, 2, 3)
        free = meshes[key].open_many(segments, "grenade").reshape(len(rows), steps)
        blocked = ~free
        hit[rows] = np.where(blocked.any(axis=1), blocked.argmax(axis=1), steps)
    # The contact is inside the blocked step: halve it, and keep the last part that meets nothing.
    each = np.arange(count)
    first, last = points[each, hit], points[each, np.minimum(hit + 1, steps)]
    air = np.minimum(hit * DT, flight)
    part = np.minimum((hit + 1) * DT, flight) - air
    clear = np.zeros(count)
    for halving in range(1, CONTACT_HALVINGS + 1):
        further = clear + 0.5**halving
        reached = first + (last - first) * further[:, None]
        clear = np.where(_clear(meshes, ep.map_id, np.stack([first, reached], axis=1)), further, clear)
    touched = hit < steps
    blast = np.where(touched[:, None], first + (last - first) * clear[:, None], first)
    touch = blast.copy()
    air = np.where(touched, air + part * clear, flight)
    # An impact explosive goes off at its first contact, so it never lies on the ground.
    impact = np.asarray(IMPACT)[np.asarray(ep.grenade)]
    flight = np.where(impact, air, flight)
    if met is not None:
        # What goes off at its first contact may do so at a pane, which it breaks.
        for key in sorted(set(ep.map_id[touched & impact].tolist())):
            rows = np.flatnonzero(touched & impact & (ep.map_id == key))
            found = meshes[key].first_hits(np.stack([first[rows], last[rows]], axis=1))
            glass = np.flatnonzero(found.hit & found.pane)
            met.append((rows[glass], found.points[glass], air[rows[glass]]))
    rolls = np.flatnonzero(touched & impact) if past_glass else np.flatnonzero(touched & ~impact & (flight > air))
    if len(rolls):
        fall = _gravity(ep.grenade)[rolls]
        # From just before the step that meets something, so that the ray to the contact starts in the open.
        since = np.maximum(hit[rolls] * DT - SETTLE_BEFORE, 0.0)
        moving = leaves[rolls].copy()
        moving[:, 2] -= fall * since
        begin = points[rolls, 0] + leaves[rolls] * since[:, None]
        begin[:, 2] -= 0.5 * fall * since**2
        later: list[tuple[Any, Floats, Floats]] = []
        longest = np.full(len(rolls), MAX_FLIGHT) if past_glass else flight[rolls]
        ends = longest - since if past_glass else None
        blast[rolls] = settle(
            meshes,
            np.asarray(ep.map_id)[rolls],
            begin,
            moving,
            longest - since,
            np.asarray(SHAPES)[np.asarray(ep.grenade)[rolls]],
            fall,
            later,
            ends,
        )
        if ends is not None:
            flight[rolls] = since + ends
        if met is not None:
            met += [(rolls[rows], place, since[rows] + seconds) for rows, place, seconds in later]
    # A charge has no timer: it comes to lie, and its flight ends, when it lands.
    flight = np.where(np.asarray(ep.grenade) == CHARGE, air, flight)
    return Flight(blast, touch, hit, flight, air, steps)


def throw(ep: Episode, action: Action, config: Level0Config) -> Outcome:
    """The outcome of every throw of a batch, flown through the collision meshes of the maps of `config`."""
    ep = ep._replace(map_id=_by_mesh(_meshes(config), ep.map_id))
    flown = fly(ep, action, _meshes(config))
    blast, blast_time = flown.blast, flown.flight
    dwell = np.maximum(blast_time - flown.air, 0.0)
    # The target moves off a grenade on the ground once it has lain for the reaction time: it runs straight away
    # from it, so the blast reaches the point the target left.
    ran = RUN_SPEED * np.maximum(dwell - REACTION_SECONDS, 0.0)
    error = np.linalg.norm(blast - ep.target, axis=1) + ran
    # A smoke, a fire, a bundle and a charge score by where they are: the cloud, the burst and where the charge lies.
    share = np.maximum(1.0 - error / np.asarray(SCORE_RADII)[np.asarray(ep.grenade)], 0.0)
    near = error <= np.asarray(SUCCESS_RADII)[np.asarray(ep.grenade)]
    frag = np.asarray(ep.grenade) == GRENADES.index("frag")
    if frag.any():
        hurt = blast_share(ep, blast, ran, _meshes(config))
        share, near = np.where(frag, hurt, share), np.where(frag, hurt * FRAG_DAMAGE >= FULL_HEALTH, near)
    flash = np.asarray(ep.grenade) == GRENADES.index("flash")
    if flash.any():
        blinds = flash_share(ep, blast, ran, _meshes(config))
        # So near, a flash in sight gives over 0.9, more than all the points round an edge together.
        seen = blinds > CORNER_SHARE * len(CORNERS)
        share, near = np.where(flash, blinds, share), near & (~flash | seen)
    return Outcome(error, near, dwell, blast_time, share)


def _to_eye(ep: Episode, blast: Floats) -> tuple[Floats, Floats]:
    """The two ends of the line from each blast to the eye of a player who stands at the target."""
    return (
        blast + np.array([0.0, 0.0, REST_HEIGHT + BLAST_RISE]),
        np.asarray(ep.target, np.float64) + np.array([0.0, 0.0, EYE_HEIGHT - LAND_HEIGHT]),
    )


def _flash_reaches(mesh: CollisionMesh, start: Floats, eye: Floats) -> Floats:
    """The rule of `mapgen.sim.flashlines.flash_shares` on a mesh: the share of a flash at each of `start` that reaches
    each of `eye`, over the line or past an edge."""
    ahead = eye - start
    ahead = ahead / np.maximum(np.linalg.norm(ahead, axis=1, keepdims=True), 1e-6)
    right = np.stack([ahead[:, 1], -ahead[:, 0], np.zeros(len(ahead))], axis=1)
    right = right / np.maximum(np.linalg.norm(right, axis=1, keepdims=True), 1e-6)
    around = np.zeros(len(start))
    for aside, up in CORNERS:
        end = start + aside * right + up * np.cross(right, ahead)
        way = mesh.first_hits(np.stack([start, end], axis=1), "view").points - start
        # The point is 1 unit before the wall that the way meets.
        far = np.linalg.norm(way, axis=1, keepdims=True)
        point = start + way * np.maximum(1.0 - 1.0 / np.maximum(far, 1e-6), 0.0)
        around += CORNER_SHARE * mesh.visible_many(np.stack([point, eye], axis=1))
    return np.where(mesh.visible_many(np.stack([start, eye], axis=1)), 1.0, around)


def flash_share(ep: Episode, blast: Floats, ran: Any, meshes: Mapping[Any, CollisionMesh]) -> Floats:
    """The seconds that a flash at `blast` blinds a player at the target who looks at it, as a share of the longest
    blindness: the distance rule of `mapgen.sim.flash`, after the player ran `ran` units away from it, and the lines of
    `mapgen.sim.flashlines` on the map's own mesh."""
    start, eye = _to_eye(ep, blast)
    line = eye - start
    distance = np.hypot(np.linalg.norm(line[:, :2], axis=1) + ran, line[:, 2])
    share = np.where(distance <= FLASH_RADIUS, 1.0 - distance / FLASH_FADE_DISTANCE, 0.0)
    keys = np.asarray(ep.map_id)
    for key in sorted(set(keys.tolist())):
        rows = np.flatnonzero((keys == key) & (share > 0.0))
        if len(rows):
            share[rows] *= _flash_reaches(meshes[key], start[rows], eye[rows])
    return np.asarray(share)


def blast_share(ep: Episode, blast: Floats, ran: Any, meshes: Mapping[Any, CollisionMesh]) -> Floats:
    """The share of a frag's damage that a player standing at the target takes from a blast at `blast`, after it ran
    `ran` units away from it: the rule of `mapgen.sim.jaxexplosives` on the map's own mesh. The distance goes from 1
    unit above the origin of the lying grenade to the eye, and a wall on the line stops it all, or takes `BODY_SHARE`
    off when the eye is within the penetration radius. The cover is that of the place the target left."""
    start, eye = _to_eye(ep, blast)
    line = eye - start
    length = np.linalg.norm(line, axis=1)
    flat = np.linalg.norm(line[:, :2], axis=1) + ran
    share = np.maximum(1.0 - np.hypot(flat, line[:, 2]) / SCORE_RADIUS, 0.0)
    keys = np.asarray(ep.map_id)
    for key in sorted(set(keys.tolist())):
        rows = np.flatnonzero((keys == key) & (share > 0.0))
        if len(rows):
            clear = meshes[key].open_many(np.stack([start[rows], eye[rows]], axis=1), "blast")
            share[rows] *= np.where(clear, 1.0, np.where(length[rows] <= FRAG_PENETRATION, 1.0 - BODY_SHARE, 0.0))
    return np.asarray(share)


def landing_time(ep: Episode, action: Action) -> Any:
    """Seconds from the release to the first touch of the target's height, for an overhand throw that meets nothing."""
    gravity = _gravity(ep.grenade)
    up = (
        throw_speeds(ep.grenade, ep.prone) * np.sin(action.pitch)
        + np.broadcast_to(ep.velocity, (len(ep.rise), 3))[:, 2]
    )
    rise = ep.rise - START_FORWARD * np.sin(action.pitch)
    return (up + np.sqrt(np.maximum(up**2 - 2 * gravity * rise, 0.0))) / gravity


def aimed(ep: Episode, seed: int) -> Action:
    """The low arc to the target in the open, the high arc over cover, thrown overhand and let go at once. The game adds
    the thrower's whole velocity to the grenade, so the aim is at the point from which that velocity carries the
    grenade back to the target."""
    del seed
    high = np.asarray(ep.geometry == OVER)
    speed, gravity = throw_speeds(ep.grenade, ep.prone), _gravity(ep.grenade)
    own = np.broadcast_to(np.asarray(ep.velocity, np.float64), (len(ep.geometry), 3))
    ahead = np.asarray(ep.distance, np.float64)
    along = own[:, 0] * np.cos(ep.bearing) + own[:, 1] * np.sin(ep.bearing)
    across = own[:, 1] * np.cos(ep.bearing) - own[:, 0] * np.sin(ep.bearing)

    def arc(seconds: Any) -> tuple[Any, Any]:
        x, y = ahead - along * seconds, -across * seconds
        distance, rise = np.maximum(np.hypot(x, y), MIN_AIM), ep.rise - own[:, 2] * seconds
        pitch = np.where(
            high,
            launch_pitch(distance, rise, speed, gravity, True),
            launch_pitch(distance, rise, speed, gravity, False),
        )
        return np.where(np.hypot(x, y) > 0.0, np.arctan2(y, x), 0.0), np.nan_to_num(pitch, nan=0.7)

    yaw, pitch = arc(np.zeros(len(ahead)))
    if own.any():
        for _ in range(LEAD_PASSES):
            yaw, pitch = arc(landing_time(ep, Action(yaw, pitch, np.zeros(len(ahead), np.bool_), np.zeros(len(ahead)))))
    return Action(
        yaw=yaw,
        pitch=pitch,
        underhand=np.zeros(len(ep.geometry), np.bool_),
        cook=np.zeros(len(ep.geometry)),
    )


def cooking(policy: Policy) -> Policy:
    """`policy` with its overhand throws timed to go off as they land: held for as long as the fuse leaves. A charge is
    thrown at once."""

    def timed(ep: Episode, seed: int) -> Action:
        action = policy(ep, seed)
        off = np.asarray(FUSE_STARTS)[ep.grenade, 0] + np.asarray(ALL_FUSES)[ep.grenade]
        cook = off - landing_time(ep, action) - np.asarray(DELAYS)[ep.grenade, 0]
        at_once = np.asarray(action.underhand) | (np.asarray(ep.grenade) == CHARGE)
        return action._replace(cook=np.where(at_once, 0.0, np.clip(cook, 0.0, MAX_COOK)))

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
    "MIN_AIM",
    "OPEN",
    "OVER",
    "Action",
    "Episode",
    "Flight",
    "GrenadeEnvError",
    "Outcome",
    "Policy",
    "aimed",
    "cooking",
    "cover_blind",
    "find_geometry",
    "fly",
    "press_seconds",
    "reset",
    "scripted_policy",
    "start_points",
    "throw",
    "throw_speeds",
]
