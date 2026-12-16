"""Explosive facts from the theater and the per-map blast and throw tables.

`explosive_facts` reads the committed stock values (`mapgen.sim.theater_values`) and gives each explosive's
radius, damage, penetration radius, fuse and launch speed as numbers that name their theater file and key. No
theater text is held. The theater has no smoke duration and no launcher range, so they are not facts here.

`build_tables` precomputes, for one simulator map, two tables of packed bit rows (the layout of
`SimMap.visibility`: row i, bit j in `np.packbits` order, areas in map order):

- blast exposure, one matrix for each blast radius: a blast in area i reaches area j when their centres are at
  most the radius apart and the areas see each other (the map's ray visibility when it holds one, else the nav's
  visibility). An area always reaches itself. The wall-penetration radius is not used.
- throw reachability: a grenade thrown from the eye of a player in area i, at the throw speed, lands in area j
  when a lob that reaches the centre of j (the low or the high arc) is within range and clear of the collision
  mesh. Each arc is cast as `ARC_SEGMENTS` rays. An area never reaches itself.

The tables are written beside the map files as `<map>.simexp.npy`. The explosives hooks of the cores read them
(`mapgen.sim.explosive_use`). The same inputs give the same bytes.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
import numpy.typing as npt

from mapgen.geometry.collision import CollisionMesh
from mapgen.model.navgraph import GRAVITY
from mapgen.sim import theater_values
from mapgen.sim.map import SimMap, SimMapError, eye_height

SCHEMA_VERSION: Final = 2
EXPLOSIVE_DEFINITIONS: Final = (
    "grenade_anm14",
    "grenade_c4",
    "grenade_f1",
    "grenade_gp25_he",
    "grenade_m18",
    "grenade_m203_he",
    "grenade_m67",
    "grenade_m84",
    "grenade_molotov",
    "rocket_rpg7",
)
FACT_KEYS: Final = {
    "radius": "detonatedamageradius",
    "damage": "detonatedamage",
    "penetration_radius": "detonatepenetrationradius",
    "fuse": "fusetime",
    "cookable": "cookable",
    "launch_speed": "rocketstartspeed",
}
# The overhand throw speed of the grenades (units per second), read from the theater like the facts.
THROW_SPEED_KEY: Final = ("weapons", "weapon_m67", "explosives/grenadethrowspeed")
ARC_SEGMENTS: Final = 24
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
    """For each stock-kit explosive, its facts by name (`FACT_KEYS`); a value the theater leaves unset is absent."""
    document = theater_values.load() if values is None else values
    result: dict[str, dict[str, Fact]] = {}
    for definition in EXPLOSIVE_DEFINITIONS:
        found = {
            name: fact
            for name, key in FACT_KEYS.items()
            if (fact := read_fact(document, "explosives", definition, key)) is not None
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


def _unpack(matrix: npt.NDArray[np.uint8], count: int) -> npt.NDArray[np.bool_]:
    return np.unpackbits(matrix, axis=1, count=count).astype(np.bool_)


def blast_exposure(sim: SimMap, radius: float) -> npt.NDArray[np.uint8]:
    """The packed blast matrix of one radius: row i, bit j is set when a blast in area i reaches area j."""
    count = len(sim.areas)
    if count == 0:
        return np.zeros((0, 0), dtype=np.uint8)
    centers = np.array([a.center for a in sim.areas], dtype=np.float64)
    close = np.linalg.norm(centers[:, None, :] - centers[None, :, :], axis=2) <= radius
    sight = _unpack(sim.visibility if sim.ray_visibility is None else sim.ray_visibility, count)
    reached = close & (sight | sight.T)
    reached[np.arange(count), np.arange(count)] = True
    return np.packbits(reached, axis=1)


def _arc_angles(distance: np.ndarray, rise: np.ndarray, speed: float) -> list[np.ndarray]:
    """The tangents of the low and the high launch angle that reach (distance, rise); NaN where out of range."""
    g = GRAVITY
    root = speed**4 - g * (g * distance**2 + 2 * rise * speed**2)
    with np.errstate(invalid="ignore", divide="ignore"):
        root = np.where(root >= 0, np.sqrt(np.maximum(root, 0.0)), np.nan)
        return [(speed**2 - root) / (g * distance), (speed**2 + root) / (g * distance)]


def throw_reach(sim: SimMap, mesh: CollisionMesh, speed: float) -> npt.NDArray[np.uint8]:
    """The packed throw matrix: row i, bit j is set when a throw from area i can land in area j."""
    count = len(sim.areas)
    reach = np.zeros((count, count), dtype=np.bool_)
    if count == 0:
        return np.zeros((0, 0), dtype=np.uint8)
    floors = np.array([a.center for a in sim.areas], dtype=np.float64)
    eyes = floors + np.array([[0.0, 0.0, eye_height(a)] for a in sim.areas])
    goals = floors + np.array([0.0, 0.0, LAND_HEIGHT])
    fractions = np.linspace(0.0, 1.0, ARC_SEGMENTS + 1)
    for i in range(count):
        flat = goals[:, :2] - eyes[i, :2]
        distance = np.linalg.norm(flat, axis=1)
        rise = goals[:, 2] - eyes[i, 2]
        targets = np.flatnonzero(distance > 0)
        targets = targets[targets != i]
        if len(targets) == 0:
            continue
        direction = flat[targets] / distance[targets, None]
        clear_any = np.zeros(len(targets), dtype=np.bool_)
        for tangent in _arc_angles(distance[targets], rise[targets], speed):
            ok = np.isfinite(tangent)
            if not ok.any():
                continue
            d = distance[targets][ok]
            t = tangent[ok]
            # Height along the arc at horizontal distance x: x*tan - g x^2 / (2 v^2 cos^2) with 1/cos^2 = 1 + tan^2.
            x = d[:, None] * fractions[None, :]
            z = eyes[i, 2] + x * t[:, None] - GRAVITY * x**2 * (1 + t[:, None] ** 2) / (2 * speed**2)
            points = np.empty((len(d), ARC_SEGMENTS + 1, 3), dtype=np.float64)
            points[:, :, :2] = eyes[i, :2] + direction[ok][:, None, :] * x[:, :, None]
            points[:, :, 2] = z
            segments = np.stack([points[:, :-1], points[:, 1:]], axis=2).reshape(-1, 2, 3)
            clear = mesh.visible_many(segments).reshape(len(d), ARC_SEGMENTS).all(axis=1)
            hit = np.flatnonzero(ok)[clear]
            clear_any[hit] = True
        reach[i, targets[clear_any]] = True
    return np.packbits(reach, axis=1)


@dataclass(frozen=True)
class ExplosiveTables:
    """The blast matrix of each radius and the throw matrix of one map."""

    nav_sha256: str | None
    radii: tuple[float, ...]
    throw_speed: float
    blast: tuple[npt.NDArray[np.uint8], ...]
    throw: npt.NDArray[np.uint8]

    def blast_reaches(self, radius: float, source_index: int, target_index: int) -> bool:
        """Whether a blast of `radius` (one of `radii`) in the area at `source_index` reaches `target_index`."""
        matrix = self.blast[self.radii.index(radius)]
        return bool(matrix[source_index, target_index >> 3] & (0x80 >> (target_index & 7)))

    def throw_reaches(self, source_index: int, target_index: int) -> bool:
        """Whether a throw from the area at `source_index` can land in the area at `target_index`."""
        return bool(self.throw[source_index, target_index >> 3] & (0x80 >> (target_index & 7)))


def build_tables(sim: SimMap, mesh: CollisionMesh, values: Mapping[str, object] | None = None) -> ExplosiveTables:
    """The tables of `sim`: one blast matrix for each radius of the stock facts and each full fire radius, and the
    throw matrix."""
    document = theater_values.load() if values is None else values
    radii = tuple(sorted({*blast_radii(explosive_facts(document)), *fire_radii(document)}))
    speed = throw_speed(document).value
    return ExplosiveTables(
        sim.nav_sha256,
        radii,
        speed,
        tuple(blast_exposure(sim, r) for r in radii),
        throw_reach(sim, mesh, speed),
    )


def tables_key(sim: SimMap, mesh: CollisionMesh, values: Mapping[str, object] | None = None) -> str:
    """A hash of everything `build_tables` reads: the areas (ids, centres, eye heights), both visibility matrices,
    every array of the collision mesh, the theater values and the source of this module (so a changed rule makes
    a new key)."""
    document = theater_values.load() if values is None else values
    h = hashlib.sha256()
    h.update(json.dumps(document, sort_keys=True, default=str).encode())
    h.update(Path(__file__).read_bytes())
    h.update(repr(sim.nav_sha256).encode())
    for area in sim.areas:
        h.update(repr((area.id, [float(x) for x in area.center], float(eye_height(area)))).encode())
    for matrix in (sim.visibility, sim.ray_visibility):
        h.update(b"-" if matrix is None else np.ascontiguousarray(matrix).tobytes())
    for array in (mesh.vertices, mesh.faces, mesh.prop_faces, mesh.clip_faces, mesh.sheet_faces, mesh.no_floor_faces):
        h.update(
            b"-" if array is None else f"{array.dtype}{array.shape}".encode() + np.ascontiguousarray(array).tobytes()
        )
    return h.hexdigest()


def cached_tables(sim: SimMap, mesh: CollisionMesh, cache: Path | None) -> ExplosiveTables:
    """`build_tables`, kept as `<cache>/<key>.simexp.npy` (see `tables_key`) and read from there when it exists. A
    file that cannot be read is built again; a cache folder that cannot be written is skipped."""
    if cache is None:
        return build_tables(sim, mesh)
    path = cache / f"{tables_key(sim, mesh)}{_SUFFIX}"
    if path.is_file():
        try:
            return read_tables(path, sim)
        except SimMapError:
            pass
    tables = build_tables(sim, mesh)
    try:
        cache.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        write_tables(tables, temporary)
        temporary.replace(path)
    except OSError:
        pass
    return tables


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
    with path.open("wb") as handle:
        np.save(handle, record, allow_pickle=False)


def read_tables(path: Path, sim: SimMap) -> ExplosiveTables:
    """Read tables written by `write_tables`; they must come from the same `.nav` and area count as `sim`."""
    try:
        record = np.load(path, allow_pickle=False)
    except (OSError, ValueError) as error:
        raise SimMapError(f"{path}: cannot read the explosive tables ({error})") from error
    names = ("schema_version", "nav_sha256", "radii", "throw_speed", "blast", "throw")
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
    )


__all__ = [
    "ARC_SEGMENTS",
    "ExplosiveTables",
    "Fact",
    "blast_exposure",
    "blast_radii",
    "build_tables",
    "cached_tables",
    "explosive_facts",
    "fire_radii",
    "read_tables",
    "tables_key",
    "tables_path",
    "throw_reach",
    "throw_speed",
    "write_tables",
]
