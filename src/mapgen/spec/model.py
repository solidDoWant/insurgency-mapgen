"""The map spec model and the reader that turns parsed YAML into it.

The reader never raises on a bad spec: it records a `Finding` for each problem, keeps
what it can read, and drops elements it cannot. Every element keeps its spec ID.
"""

import re
from dataclasses import dataclass
from typing import Any

GRID = 16
ID_PATTERN = re.compile(r"[a-z0-9_]+")
Vec = tuple[int, int, int]


@dataclass(frozen=True, order=True)
class Finding:
    """One problem in a spec, with the spec IDs it involves."""

    code: str
    ids: tuple[str, ...]
    message: str

    def __str__(self) -> str:
        return f"{self.code} [{', '.join(self.ids) or '-'}]: {self.message}"


@dataclass(frozen=True)
class Box:
    min: Vec
    size: Vec

    @property
    def max(self) -> Vec:
        return (self.min[0] + self.size[0], self.min[1] + self.size[1], self.min[2] + self.size[2])


@dataclass(frozen=True)
class Area:
    id: str
    kind: str
    box: Box


@dataclass(frozen=True)
class Opening:
    id: str
    between: tuple[str, str]
    offset: int
    width: int
    height: int
    kind: str
    sill: int


@dataclass(frozen=True)
class Ramp:
    id: str
    opening: str
    run: int


@dataclass(frozen=True)
class Cover:
    id: str
    area: str
    box: Box


@dataclass(frozen=True)
class Spawn:
    area: str
    zone: Box
    points: int


@dataclass(frozen=True)
class Objective:
    kind: str
    zone: Box | None
    position: Vec | None


@dataclass(frozen=True)
class Stage:
    id: str
    objective: Objective | None
    attackers: Spawn | None
    defenders: Spawn | None
    block_zones: tuple[Box, ...]


@dataclass(frozen=True)
class Spec:
    name: str
    sky_height: int
    light: dict[str, Any]
    areas: tuple[Area, ...]
    openings: tuple[Opening, ...]
    ramps: tuple[Ramp, ...]
    cover: tuple[Cover, ...]
    stages: tuple[Stage, ...]
    targets: dict[str, Any]

    def elements(self) -> dict[str, object]:
        """Every element by spec ID."""
        found: dict[str, object] = {}
        for group in (self.areas, self.openings, self.ramps, self.cover, self.stages):
            for item in group:
                found.setdefault(item.id, item)
        return found


KEYS = {
    "top": {"mapspec", "map", "areas", "openings", "ramps", "cover", "stages", "targets"},
    "map": {"name", "sky_height", "light"},
    "area": {"id", "kind", "min", "size"},
    "opening": {"id", "between", "offset", "width", "height", "kind", "sill"},
    "ramp": {"id", "opening", "run"},
    "cover": {"id", "area", "min", "size"},
    "stage": {"id", "objective", "attackers", "defenders", "block_zones"},
    "objective": {"kind", "zone", "position"},
    "spawn": {"area", "zone", "points"},
    "box": {"min", "size"},
}
AREA_KINDS = {"room", "yard"}
OPENING_KINDS = {"door", "window", "gap"}
OBJECTIVE_KINDS = {"capture", "cache"}


class _Reader:
    def __init__(self) -> None:
        self.findings: list[Finding] = []
        self.seen: dict[str, str] = {}

    def add(self, code: str, ids: tuple[str, ...], message: str) -> None:
        self.findings.append(Finding(code, ids, message))

    def mapping(self, value: object, where: str, ids: tuple[str, ...], keys: str) -> dict[str, Any] | None:
        if not isinstance(value, dict):
            self.add("not-a-mapping", ids, f"{where} must be a mapping")
            return None
        for key in sorted(value, key=str):
            if key not in KEYS[keys]:
                self.add("unknown-key", ids, f"{where} has unknown key {key!r}")
        return value

    def integer(
        self, data: dict[str, Any], key: str, where: str, ids: tuple[str, ...], grid: bool = True
    ) -> int | None:
        value = data.get(key)
        if isinstance(value, bool) or not isinstance(value, int):
            self.add("missing-value", ids, f"{where}: {key} must be an integer")
            return None
        if grid and value % GRID:
            self.add("off-grid", ids, f"{where}: {key} {value} is not a multiple of {GRID}")
        return value

    def vector(self, value: object, label: str, where: str, ids: tuple[str, ...]) -> Vec | None:
        if not (isinstance(value, list) and len(value) == 3) or any(
            isinstance(n, bool) or not isinstance(n, int) for n in value
        ):
            self.add("missing-value", ids, f"{where}: {label} must be three integers")
            return None
        for n in value:
            if n % GRID:
                self.add("off-grid", ids, f"{where}: {label} value {n} is not a multiple of {GRID}")
        return (value[0], value[1], value[2])

    def box(self, value: object, where: str, ids: tuple[str, ...], keys: str | None = "box") -> Box | None:
        """Read a min/size box; `keys` None skips the unknown-key check (the caller did it)."""
        data = self.mapping(value, where, ids, keys) if keys else value
        if not isinstance(data, dict):
            return None
        low = self.vector(data.get("min"), "min", where, ids)
        size = self.vector(data.get("size"), "size", where, ids)
        if low is None or size is None:
            return None
        if any(n <= 0 for n in size):
            self.add("bad-size", ids, f"{where}: size must be positive in every axis")
            return None
        return Box(low, size)

    def ident(self, data: dict[str, Any], where: str) -> str | None:
        value = data.get("id")
        if not isinstance(value, str) or not ID_PATTERN.fullmatch(value):
            self.add("bad-id", (str(value),) if value is not None else (), f"{where} needs an id matching [a-z0-9_]+")
            return None
        if value in self.seen:
            self.add("duplicate-id", (value,), f"{where} reuses id {value!r}, already used by a {self.seen[value]}")
            return None
        self.seen[value] = where
        return value

    def items(self, root: dict[str, Any], key: str) -> list[tuple[str, dict[str, Any]]]:
        raw = root.get(key, [])
        if not isinstance(raw, list):
            self.add("not-a-list", (), f"{key} must be a list")
            return []
        out = []
        for index, entry in enumerate(raw):
            where = f"{key}[{index}]"
            if not isinstance(entry, dict):
                self.add("not-a-mapping", (), f"{where} must be a mapping")
                continue
            ident = self.ident(entry, where)
            if ident is None:
                continue
            label = "cover" if key == "cover" else key[:-1]
            self.mapping(entry, f"{label} {ident}", (ident,), label)
            out.append((ident, entry))
        return out


def _spawn(reader: _Reader, value: object, stage: str, label: str) -> Spawn | None:
    ids = (stage,)
    where = f"stage {stage} {label}"
    if value is None:
        return None
    data = reader.mapping(value, where, ids, "spawn")
    if data is None:
        return None
    area = data.get("area")
    zone = reader.box(data.get("zone"), f"{where} zone", ids)
    points = reader.integer(data, "points", where, ids, grid=False)
    if not isinstance(area, str) or zone is None or points is None:
        if not isinstance(area, str):
            reader.add("missing-value", ids, f"{where}: area must be an area id")
        return None
    return Spawn(area, zone, points)


def _objective(reader: _Reader, value: object, stage: str) -> Objective | None:
    ids = (stage,)
    where = f"stage {stage} objective"
    if value is None:
        return None
    data = reader.mapping(value, where, ids, "objective")
    if data is None:
        return None
    kind = data.get("kind")
    if kind not in OBJECTIVE_KINDS:
        reader.add("bad-kind", ids, f"{where}: kind must be one of {sorted(OBJECTIVE_KINDS)}")
        return None
    if kind == "capture":
        zone = reader.box(data.get("zone"), f"{where} zone", ids)
        return Objective(kind, zone, None) if zone else None
    position = reader.vector(data.get("position"), "position", where, ids)
    return Objective(kind, None, position) if position else None


def _read_areas(reader: _Reader, top: dict[str, Any]) -> list[Area]:
    areas = []
    for ident, data in reader.items(top, "areas"):
        where = f"area {ident}"
        box = reader.box(data, where, (ident,), None)
        if data.get("kind") not in AREA_KINDS:
            reader.add("bad-kind", (ident,), f"{where}: kind must be one of {sorted(AREA_KINDS)}")
        elif box:
            areas.append(Area(ident, data["kind"], box))
    return areas


def _read_openings(reader: _Reader, top: dict[str, Any]) -> list[Opening]:
    openings = []
    for ident, data in reader.items(top, "openings"):
        where = f"opening {ident}"
        ids = (ident,)
        between = data.get("between")
        kind = data.get("kind")
        if not (isinstance(between, list) and len(between) == 2 and all(isinstance(b, str) for b in between)):
            reader.add("missing-value", ids, f"{where}: between must list two area ids")
            continue
        if kind not in OPENING_KINDS:
            reader.add("bad-kind", ids, f"{where}: kind must be one of {sorted(OPENING_KINDS)}")
            continue
        offset = reader.integer(data, "offset", where, ids)
        width = reader.integer(data, "width", where, ids)
        height = reader.integer(data, "height", where, ids)
        sill = reader.integer(data, "sill", where, ids) if kind == "window" else 0
        if offset is None or width is None or height is None or sill is None:
            continue
        openings.append(Opening(ident, (between[0], between[1]), offset, width, height, kind, sill))
    return openings


def _read_ramps(reader: _Reader, top: dict[str, Any]) -> list[Ramp]:
    ramps = []
    for ident, data in reader.items(top, "ramps"):
        opening = data.get("opening")
        run = reader.integer(data, "run", f"ramp {ident}", (ident,))
        if not isinstance(opening, str) or run is None:
            reader.add("missing-value", (ident,), f"ramp {ident}: needs opening id and run")
            continue
        ramps.append(Ramp(ident, opening, run))
    return ramps


def _read_cover(reader: _Reader, top: dict[str, Any]) -> list[Cover]:
    cover = []
    for ident, data in reader.items(top, "cover"):
        box = reader.box(data, f"cover {ident}", (ident,), None)
        area = data.get("area")
        if not isinstance(area, str) or box is None:
            reader.add("missing-value", (ident,), f"cover {ident}: needs area, min and size")
            continue
        cover.append(Cover(ident, area, box))
    return cover


def _read_stages(reader: _Reader, top: dict[str, Any]) -> list[Stage]:
    stages = []
    for ident, data in reader.items(top, "stages"):
        blocks = []
        raw_blocks = data.get("block_zones", [])
        for entry in raw_blocks if isinstance(raw_blocks, list) else []:
            block = reader.box(entry, f"stage {ident} block zone", (ident,))
            if block:
                blocks.append(block)
        objective = _objective(reader, data.get("objective"), ident)
        attackers = _spawn(reader, data.get("attackers"), ident, "attackers")
        defenders = _spawn(reader, data.get("defenders"), ident, "defenders")
        stages.append(Stage(ident, objective, attackers, defenders, tuple(blocks)))
    return stages


def parse_spec(root: object) -> tuple[Spec | None, list[Finding]]:
    """Read parsed YAML into a spec. Returns the spec (None when unreadable) and the findings."""
    reader = _Reader()
    top = reader.mapping(root, "the spec", (), "top")
    if top is None:
        return None, reader.findings
    if top.get("mapspec") != 1:
        reader.add("bad-version", (), "mapspec must be 1")

    meta = reader.mapping(top.get("map"), "map", ("map",), "map") or {}
    name = meta.get("name")
    if not isinstance(name, str) or not ID_PATTERN.fullmatch(name):
        reader.add("bad-id", ("map",), "map.name must match [a-z0-9_]+")
        name = ""
    sky = reader.integer(meta, "sky_height", "map", ("map",)) or 0
    light = meta.get("light")
    if not isinstance(light, dict) or not light:
        reader.add("missing-value", ("map",), "map.light must be a mapping")
        light = {}

    targets = top.get("targets", {})
    if not isinstance(targets, dict):
        reader.add("not-a-mapping", (), "targets must be a mapping")
        targets = {}
    spec = Spec(
        name,
        sky,
        light,
        tuple(_read_areas(reader, top)),
        tuple(_read_openings(reader, top)),
        tuple(_read_ramps(reader, top)),
        tuple(_read_cover(reader, top)),
        tuple(_read_stages(reader, top)),
        targets,
    )
    return spec, reader.findings
