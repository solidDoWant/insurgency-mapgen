"""Explosive facts from the theater and the per-map blast and throw tables.

`explosive_facts` reads the committed stock values (`mapgen.sim.theater_values`) and gives each explosive's
radius, damage, penetration radius, fuse and launch speed as numbers that name their theater file and key. No
theater text is held. The theater has no smoke duration and no launcher range, so they are not facts here.

`build_tables` precomputes, for one simulator map, two tables of packed bit rows (the layout of
`SimMap.visibility`: row i, bit j in `np.packbits` order, areas in map order):

- blast exposure, one matrix for each blast radius: a blast in area i reaches area j when their centres are at
  most the radius apart and the areas see each other (the map's ray visibility when it holds one, else the nav's
  visibility). An area always reaches itself. Only a world without
  a hull field reads it: with one, a line goes to each player (`mapgen.sim.jaxexplosives`).
- throw reachability: a player in area i can throw a grenade that lands at the centre of area j. It is `valid` of the
  landing table (`mapgen.sim.grenadetable`), so the masks and the throws never disagree: the low or the high arc is
  clear of the collision mesh and carries that far. There is no smallest distance, and an area reaches itself. The
  grenade starts `START_FORWARD` units from the eye along the aim. Each arc is cast as `ARC_SEGMENTS` rays, after one
  ray from the eye to the start. A second matrix holds the throws of a prone player.

How a throw starts and falls is read from the server library (`server_srv.so`, sha256 `THROW_SOURCE_SHA256`):

- `CINSGrenadeBase::GetGrenadeOrigin` (`0x2e5710`) starts the grenade 18 units from the eye along the aim, and an
  underhand throw also 8 units to the thrower's right. A wall between the eye and that point stops it there.
- `CINSGrenadeBase::ThrowGrenade` (`0x2e5b20`) adds the player's velocity to the velocity of the throw.
- `explosiveDefinition_t` holds a gravity factor for each explosive (key `Gravity`), 0.85 when the theater sets none.
  The recorded throws of the engine check fall at 680, which is that factor times the map's gravity.

The tables are written beside the map files as `<map>.simexp.npy`. The explosives hooks of the cores read them
(`mapgen.sim.explosive_use`). The same inputs give the same bytes.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import numpy as np
import numpy.typing as npt

from mapgen.geometry.collision import CollisionMesh
from mapgen.model.navgraph import GRAVITY
from mapgen.sim import theater_values
from mapgen.sim.map import SimMap, SimMapError, eye_height, eye_points

if TYPE_CHECKING:
    from mapgen.sim.grenadetable import LandingTable

Floats = npt.NDArray[np.float64]

SCHEMA_VERSION: Final = 4
EXPLOSIVE_DEFINITIONS: Final = (
    "grenade_anm14",
    "grenade_c4",
    "grenade_f1",
    "grenade_geballteladung",
    "grenade_gp25_he",
    "grenade_m18",
    "grenade_m203_he",
    "grenade_m67",
    "grenade_m84",
    "grenade_molotov",
    "rocket_rpg7",
)
# The stock theater has none of these.
TUG_ONLY: Final = frozenset({"grenade_geballteladung"})
FACT_KEYS: Final = {
    "radius": "detonatedamageradius",
    "damage": "detonatedamage",
    "penetration_radius": "detonatepenetrationradius",
    "fuse": "fusetime",
    "cookable": "cookable",
    "launch_speed": "rocketstartspeed",
    "gravity": "gravity",
}
# The overhand throw speed of the grenades (units per second), read from the theater like the facts.
THROW_SPEED_KEY: Final = ("weapons", "weapon_m67", "explosives/grenadethrowspeed")
ARC_SEGMENTS: Final = 24
THROW_SOURCE_SHA256: Final = "5d7fa54153211d0e850092d2d430b94f24fad6a2df38d77d7d851fde1f67b483"
# The gravity factor of an explosive whose theater sets none.
DEFAULT_GRAVITY_FACTOR: Final = 0.85
# Where a thrown grenade starts: this far from the eye along the aim, and an underhand throw this far to the right.
START_FORWARD: Final = 18.0
UNDERHAND_RIGHT: Final = 8.0
# The throw speeds of a prone player and the underhand (roll) speeds, along the aim and upward, standing and prone:
# `GrenadeThrowSpeedProne`, `GrenadeRollSpeed`, `GrenadeRollUpSpeed` and their prone keys in the server's theater
# (the `grenade_physics.weapon_grenade_base` rows of `tests/fixtures/engine_golden.json`).
PRONE_THROW_SPEED: Final = 620.0
ROLL_SPEED: Final = 425.0
ROLL_UP_SPEED: Final = 250.0
PRONE_ROLL_SPEED: Final = 350.0
PRONE_ROLL_UP_SPEED: Final = 200.0
# The eye of a prone player above its feet: the engine's prone view height (`mapgen.sim.jaxmotor.PRONE_EYE_HEIGHT`).
PRONE_EYE_HEIGHT: Final = 16.0
# The halvings of a flight time in `launch_pitch`: a few seconds halved this often is far below a millionth of one.
_HALVINGS: Final = 44
# The throw speeds of a charge, standing and prone: `GrenadeThrowSpeed` and `GrenadeThrowSpeedProne` of
# `weapon_c4_clicker` and `weapon_c4_ied` in the server's theater.
CHARGE_THROW_SPEED: Final = 400.0
# The bundle (`weapon_geballteladung`) imports a base that no theater file defines, so its throw speeds stay at what the
# engine sets before it reads a weapon: 750 standing and prone (static read of `weaponDefinition_t::InitFromKV`,
# 0x2d519a). Its own files do not set the key. Not measured.
BUNDLE_THROW_SPEED: Final = 750.0
PRONE_CHARGE_THROW_SPEED: Final = 350.0
# `weapon_m26a2` throws `grenade_m26a2`: the damage and the radius of the M67, this `DetonatePenetrationRadius`, no
# `FuseTime` and `ImpactDetonation` (the checkpoint theater of the server, `theater_tug_39_default_weapon.theater`).
# Static read of the server library: with no fuse no timer starts (`CBaseGrenade::UsesGrenadeTimer`), and the first
# touch of anything but a trigger sets it off (`ImpactGrenadeTouch`, `HandleGrenadeImpact`; it has no `ArmDelay`, so it
# is never too early). A player who is touched takes the impact damage and the grenade is a dud
# (`CGrenadeThrownBase::ResolveFlyCollisionCustom`: `MakeDud` replaces the think that would set it off).
IMPACT_FRAG_PENETRATION: Final = 50.0
# The grenades thrown by hand. The throw matrix is one for all of them; a charge has its own reach.
THROWN: Final = ("grenade_anm14", "grenade_f1", "grenade_m18", "grenade_m67", "grenade_m84", "grenade_molotov")
# A grenade lands on the floor; the aim point is this high above the centre of the target area.
LAND_HEIGHT: Final = 8.0
_SUFFIX: Final = ".simexp.npy"


@dataclass(frozen=True)
class Fact:
    """One number of the stock theater with the theater file and the key path it was read at."""

    value: float
    file: str
    key: str


def read_fact(
    values: Mapping[str, object], section: str, definition: str, key: str, theater: str = "stock"
) -> Fact | None:
    rows = values["rows"]
    assert isinstance(rows, list)
    for row in rows:
        if (row["section"], row["definition"], row["key"]) == (section, definition, key):
            cell = row[theater]
            if cell.get("state") != "set":
                return None
            return Fact(float(cell["value"]), str(cell["file"]), str(cell["key"]))
    return None


def explosive_facts(values: Mapping[str, object] | None = None) -> dict[str, dict[str, Fact]]:
    """For each explosive of the kits, its facts by name (`FACT_KEYS`); a value the theater leaves unset is absent."""
    document = theater_values.load() if values is None else values
    result: dict[str, dict[str, Fact]] = {}
    for definition in EXPLOSIVE_DEFINITIONS:
        theater = "tug" if definition in TUG_ONLY else "stock"
        found = {
            name: fact
            for name, key in FACT_KEYS.items()
            if (fact := read_fact(document, "explosives", definition, key, theater)) is not None
        }
        result[definition] = found
    return result


def throw_speed(values: Mapping[str, object] | None = None) -> Fact:
    """The overhand throw speed of a grenade."""
    document = theater_values.load() if values is None else values
    fact = read_fact(document, *THROW_SPEED_KEY)
    if fact is None:
        raise SimMapError("the theater values hold no grenade throw speed")
    return fact


def blast_radii(facts: Mapping[str, Mapping[str, Fact]]) -> tuple[float, ...]:
    """The sorted distinct blast radii of the facts."""
    return tuple(sorted({f["radius"].value for f in facts.values() if "radius" in f}))


def fire_radii(values: Mapping[str, object]) -> tuple[float, ...]:
    """The distinct full-size radii of the fires of the TUG theater (`areadamagemaxradius`), sorted."""
    found = {
        fact.value
        for definition in theater_values.AREA_DAMAGE_DEFINITIONS
        if (fact := read_fact(values, "explosives", definition, "areadamagemaxradius", "tug")) is not None
    }
    return tuple(sorted(found))


# The areas whose distances to all others are measured at once.
_BLOCK: Final = 256


def _unpack(matrix: npt.NDArray[np.uint8], count: int) -> npt.NDArray[np.bool_]:
    return np.unpackbits(matrix, axis=1, count=count).astype(np.bool_)


def _shut_by_glass(sim: SimMap, mesh: CollisionMesh, radius: float) -> npt.NDArray[np.bool_]:
    """Which pairs of areas within `radius` a blast does not join because of glass: no line between their eye points
    is open for a blast. A view passes the glass, so the ray matrix joins them."""
    count = len(sim.areas)
    shut = np.zeros((count, count), np.bool_)
    if count == 0 or not mesh.glass_faces.any():
        return shut
    centers = np.array([a.center for a in sim.areas], dtype=np.float64)
    eyes = np.stack([eye_points(a) for a in sim.areas])
    for i in range(count - 1):
        near = np.flatnonzero(np.linalg.norm(centers[i + 1 :] - centers[i], axis=1) <= radius) + i + 1
        middle = np.stack([np.broadcast_to(eyes[i, 0], (len(near), 3)), eyes[near, 0]], axis=1)
        near = near[~mesh.open_many(middle, "blast")]
        ends = np.broadcast_to(eyes[near][:, None], (len(near), eyes.shape[1], *eyes.shape[1:]))
        pairs = np.stack([np.broadcast_to(eyes[i][None, :, None], ends.shape), ends], axis=3)
        shut[i, near] = ~mesh.open_many(pairs.reshape(-1, 2, 3), "blast").reshape(*ends.shape[:3]).any(axis=(1, 2))
    return shut | shut.T


def blast_exposure(sim: SimMap, radius: float, shut: npt.NDArray[np.bool_] | None = None) -> npt.NDArray[np.uint8]:
    """The packed blast matrix of one radius: row i, bit j is set when a blast in area i reaches area j. `shut` marks
    the pairs that glass keeps apart. Only a world without a hull field reads it."""
    count = len(sim.areas)
    if count == 0:
        return np.zeros((0, 0), dtype=np.uint8)
    centers = np.array([a.center for a in sim.areas], dtype=np.float64)
    sight = _unpack(sim.visibility if sim.ray_visibility is None else sim.ray_visibility, count)
    reached = sight | sight.T
    if shut is not None:
        reached &= ~shut
    # In blocks of rows: the differences of every pair of a big map at once take gigabytes.
    for start in range(0, count, _BLOCK):
        rows = slice(start, start + _BLOCK)
        reached[rows] &= np.linalg.norm(centers[rows, None, :] - centers[None, :, :], axis=2) <= radius
    reached[np.arange(count), np.arange(count)] = True
    return np.packbits(reached, axis=1)


def fall_gravity(facts: Mapping[str, Fact]) -> float:
    """The gravity a thrown explosive with these facts falls at (units per second squared)."""
    factor = facts["gravity"].value if "gravity" in facts else DEFAULT_GRAVITY_FACTOR
    return GRAVITY * factor


def thrown_gravity(facts: Mapping[str, Mapping[str, Fact]]) -> float:
    """The one gravity all explosives thrown by hand fall at. The throw matrix does not know what is thrown, so a
    theater that gives them different factors raises."""
    found = {fall_gravity(facts[name]) for name in THROWN if name in facts}
    if len(found) != 1:
        raise SimMapError(f"the throw matrix needs one gravity for every thrown explosive, the theater gives {found}")
    return found.pop()


def launch_pitch(distance: Any, rise: Any, speed: float | Floats, gravity: float | Floats, high: bool) -> Floats:
    """The aim pitch (radians) whose throw passes through the point `distance` ahead of the eye and `rise` above it, on
    the low or the high arc; NaN where no throw does.

    A throw that starts `START_FORWARD` along the aim is at `START_FORWARD + speed * t` along it after `t` seconds, and
    has fallen `gravity * t**2 / 2`. So the time of the hit solves
    `(START_FORWARD + speed * t)**2 = distance**2 + (rise + gravity * t**2 / 2)**2`. The difference of the two sides
    has one lowest point for t > 0, with the low arc's time before it and the high arc's after it. A point nearer than
    `START_FORWARD` is behind the start of the grenade: the low throw at it looks straight at it."""
    distance, rise = np.asarray(distance, np.float64), np.asarray(rise, np.float64)
    g, v = np.asarray(gravity, np.float64), np.asarray(speed, np.float64)
    square = g * rise - v**2

    def miss(t: Floats) -> Floats:
        return np.asarray(distance**2 + (rise + 0.5 * g * t**2) ** 2 - (START_FORWARD + v * t) ** 2)

    def slope(t: Floats) -> Floats:
        return np.asarray(g**2 * t**3 + 2.0 * square * t - 2.0 * START_FORWARD * v)

    def root(low: Floats, high: Floats, value: Callable[[Floats], Floats], falling: bool) -> Floats:
        for _ in range(_HALVINGS):
            middle = 0.5 * (low + high)
            later = (value(middle) > 0) == falling
            low, high = np.where(later, middle, low), np.where(later, high, middle)
        return 0.5 * (low + high)

    # Past this time both `slope` and `miss` are above 0.
    end = 2.0 * np.sqrt(np.abs(square)) / g + np.cbrt(8.0 * START_FORWARD * v / g**2)
    end = np.broadcast_to(end, np.broadcast_shapes(distance.shape, end.shape))
    lowest = root(np.zeros(end.shape), end, slope, False)
    time = root(lowest, end, miss, False) if high else root(np.zeros(end.shape), lowest, miss, True)
    reached = (miss(lowest) <= 0) & (high | (miss(np.zeros(end.shape)) >= 0))
    pitch = np.where(reached, np.arctan2(rise + 0.5 * g * time**2, distance), np.nan)
    if high:
        return pitch
    return np.where(np.hypot(distance, rise) < START_FORWARD, np.arctan2(rise, distance), pitch)


def arc_points(  # noqa: PLR0917
    eye: Floats, direction: Floats, distance: Floats, pitch: Floats, speed: float | Floats, gravity: float | Floats
) -> Floats:
    """The points of N throws from the eye (N x 3) toward the horizontal unit `direction` (N x 2) at `pitch`: the eye,
    then `ARC_SEGMENTS` + 1 points from the start of the grenade to the horizontal `distance` (N x (S + 2) x 3)."""
    begin = np.minimum(START_FORWARD * np.cos(pitch), distance)[:, None]
    x = begin + (distance[:, None] - begin) * np.linspace(0.0, 1.0, ARC_SEGMENTS + 1)[None, :]
    flat_speed = (np.asarray(speed) * np.cos(pitch))[:, None]
    fall = 0.5 * np.reshape(gravity, (-1, 1)) * ((x - begin) / flat_speed) ** 2
    points = np.empty((len(eye), ARC_SEGMENTS + 2, 3), np.float64)
    points[:, 0] = eye
    points[:, 1:, :2] = eye[:, None, :2] + direction[:, None, :] * x[:, :, None]
    points[:, 1:, 2] = eye[:, None, 2] + x * np.tan(pitch)[:, None] - fall
    return points


@dataclass(frozen=True)
class ExplosiveTables:
    """The blast matrix of each radius and the throw matrix of one map."""

    nav_sha256: str | None
    radii: tuple[float, ...]
    throw_speed: float
    blast: tuple[npt.NDArray[np.uint8], ...]
    throw: npt.NDArray[np.uint8]
    # Where a player's scripted throw lands (`mapgen.sim.grenadetable`); None for tables read from a file.
    landing: LandingTable | None = None
    # The throw matrix and the landing table of a prone thrower; None (tables made by hand): nobody throws prone.
    throw_prone: npt.NDArray[np.uint8] | None = None
    landing_prone: LandingTable | None = None
    # The area index of each target column of the landing tables; None: every area has a column. Nobody throws at an
    # area without one.
    targets: npt.NDArray[np.int64] | None = None

    def blast_reaches(self, radius: float, source_index: int, target_index: int) -> bool:
        """Whether a blast of `radius` (one of `radii`) in the area at `source_index` reaches `target_index`."""
        matrix = self.blast[self.radii.index(radius)]
        return bool(matrix[source_index, target_index >> 3] & (0x80 >> (target_index & 7)))

    def throw_reaches(self, source_index: int, target_index: int) -> bool:
        """Whether a throw from the area at `source_index` can land in the area at `target_index`."""
        return bool(self.throw[source_index, target_index >> 3] & (0x80 >> (target_index & 7)))


def _throw_matrix(landing: LandingTable, targets: npt.NDArray[np.int64] | None) -> npt.NDArray[np.uint8]:
    """The packed throw matrix (area x area) of a landing table: a throw of every grenade lands."""
    reaches = landing.grenades().all(axis=-1)
    if targets is not None:
        whole = np.zeros((len(reaches), len(reaches)), np.bool_)
        whole[:, targets] = reaches
        reaches = whole
    return np.packbits(reaches, axis=1)


def build_tables(
    sim: SimMap,
    mesh: CollisionMesh,
    values: Mapping[str, object] | None = None,
    targets: npt.NDArray[np.int64] | None = None,
) -> ExplosiveTables:
    """The tables of `sim`: one blast matrix for each radius of the stock facts and each full fire radius, and the
    throw matrix, and the landing table of the players' throws, flown against `mesh`. With `targets` (area indexes)
    players throw only at these areas, so the landing tables of a whole map stay small."""
    from mapgen.sim import grenadetable  # noqa: PLC0415 - the throw environment imports this module

    document = theater_values.load() if values is None else values
    radii = tuple(sorted({*blast_radii(explosive_facts(document)), *fire_radii(document)}))
    # The landing table flies every kind at the stock gravity: one matrix serves all of them.
    thrown_gravity(explosive_facts(document))
    shut = _shut_by_glass(sim, mesh, max(radii))
    centers = [a.center for a in sim.areas]
    landing = grenadetable.build(centers, mesh, eye_heights=[eye_height(a) for a in sim.areas], targets=targets)
    prone = grenadetable.build(centers, mesh, prone=True, targets=targets)
    return ExplosiveTables(
        sim.nav_sha256,
        radii,
        throw_speed(document).value,
        tuple(blast_exposure(sim, r, shut) for r in radii),
        _throw_matrix(landing, targets),
        landing,
        _throw_matrix(prone, targets),
        prone,
        targets,
    )


def no_throws(sim: SimMap) -> ExplosiveTables:
    """The tables of `sim` for rounds in which nobody carries an explosive: no throw lands and no blast reaches. The
    landing table has one row, which an index past it reads too, so it stays small on a whole map."""
    from mapgen.sim import grenadetable  # noqa: PLC0415 - the throw environment imports this module

    document = theater_values.load()
    radii = tuple(sorted({*blast_radii(explosive_facts(document)), *fire_radii(document)}))
    nothing = np.zeros((len(sim.areas), (len(sim.areas) + 7) // 8), np.uint8)
    return ExplosiveTables(
        sim.nav_sha256,
        radii,
        throw_speed(document).value,
        tuple(nothing for _ in radii),
        nothing,
        grenadetable.no_landings(),
    )


def tables_path(map_path: Path) -> Path:
    """The `.npy` tables file that belongs to the simulator map JSON file at `map_path`."""
    name = map_path.name.removesuffix(".simmap.json") if map_path.name.endswith(".simmap.json") else map_path.stem
    return map_path.with_name(name + _SUFFIX)


def _dtype(radii: int, areas: int) -> np.dtype[np.void]:
    width = (areas + 7) // 8
    return np.dtype(
        [
            ("schema_version", np.int32),
            ("nav_sha256", "S64"),
            ("radii", np.float64, (radii,)),
            ("throw_speed", np.float64),
            ("blast", np.uint8, (radii, areas, width)),
            ("throw", np.uint8, (areas, width)),
            ("throw_prone", np.uint8, (areas, width)),
        ]
    )


def write_tables(tables: ExplosiveTables, path: Path) -> None:
    """Write the tables to `path` (see `tables_path`)."""
    areas = tables.throw.shape[0]
    record = np.zeros(1, dtype=_dtype(len(tables.radii), areas))
    record["schema_version"] = SCHEMA_VERSION
    record["nav_sha256"] = (tables.nav_sha256 or "").encode("ascii")
    record["radii"][0] = tables.radii
    record["throw_speed"] = tables.throw_speed
    for k, matrix in enumerate(tables.blast):
        record["blast"][0, k] = matrix
    record["throw"][0] = tables.throw
    if tables.throw_prone is not None:
        record["throw_prone"][0] = tables.throw_prone
    with path.open("wb") as handle:
        np.save(handle, record, allow_pickle=False)


def read_tables(path: Path, sim: SimMap) -> ExplosiveTables:
    """Read tables written by `write_tables`; they must come from the same `.nav` and area count as `sim`."""
    try:
        record = np.load(path, allow_pickle=False)
    except (OSError, ValueError) as error:
        raise SimMapError(f"{path}: cannot read the explosive tables ({error})") from error
    names = ("schema_version", "nav_sha256", "radii", "throw_speed", "blast", "throw", "throw_prone")
    if record.shape != (1,) or record.dtype.names != names or int(record["schema_version"][0]) != SCHEMA_VERSION:
        raise SimMapError(f"{path}: not a table file of schema {SCHEMA_VERSION}")
    stored = bytes(record["nav_sha256"][0]).decode("ascii", errors="replace") or None
    count = len(sim.areas)
    width = (count + 7) // 8
    if stored != sim.nav_sha256 or record["throw"].shape != (1, count, width):
        raise SimMapError(f"{path}: built for a different map than {sim.map_name!r}")
    radii = tuple(float(r) for r in record["radii"][0])
    return ExplosiveTables(
        stored,
        radii,
        float(record["throw_speed"][0]),
        tuple(np.ascontiguousarray(record["blast"][0, k], dtype=np.uint8) for k in range(len(radii))),
        np.ascontiguousarray(record["throw"][0], dtype=np.uint8),
        throw_prone=np.ascontiguousarray(record["throw_prone"][0], dtype=np.uint8),
    )


__all__ = [
    "ARC_SEGMENTS",
    "BUNDLE_THROW_SPEED",
    "CHARGE_THROW_SPEED",
    "DEFAULT_GRAVITY_FACTOR",
    "PRONE_CHARGE_THROW_SPEED",
    "PRONE_EYE_HEIGHT",
    "PRONE_ROLL_SPEED",
    "PRONE_ROLL_UP_SPEED",
    "PRONE_THROW_SPEED",
    "ROLL_SPEED",
    "ROLL_UP_SPEED",
    "START_FORWARD",
    "UNDERHAND_RIGHT",
    "ExplosiveTables",
    "Fact",
    "arc_points",
    "blast_exposure",
    "blast_radii",
    "build_tables",
    "explosive_facts",
    "fall_gravity",
    "fire_radii",
    "launch_pitch",
    "read_tables",
    "tables_path",
    "throw_speed",
    "thrown_gravity",
    "write_tables",
]
