"""The map spec model, read with ruamel.yaml (safe mode) and validated with pydantic.

Every element keeps its spec ID. Unknown keys, wrong types and missing values are pydantic
errors; `parse_spec` turns them into findings that name the spec IDs involved.
"""

from dataclasses import dataclass
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt, ValidationError

GRID = 16
SpecId = Annotated[str, Field(pattern=r"^[a-z0-9_]+$")]
Vec = tuple[StrictInt, StrictInt, StrictInt]


@dataclass(frozen=True, order=True)
class Finding:
    """One problem in a spec, with the spec IDs it involves."""

    code: str
    ids: tuple[str, ...]
    message: str

    def __str__(self) -> str:
        return f"{self.code} [{', '.join(self.ids) or '-'}]: {self.message}"


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Box(_Model):
    min: Vec
    size: Vec

    @property
    def max(self) -> Vec:
        return (self.min[0] + self.size[0], self.min[1] + self.size[1], self.min[2] + self.size[2])


class Light(_Model):
    pitch: StrictInt
    yaw: StrictInt
    brightness: StrictInt


class MapInfo(_Model):
    name: SpecId
    sky_height: StrictInt
    light: Light
    # The fewest spawn points each team's zone holds in every stage.
    min_spawn_points: StrictInt = 32


class Area(_Model):
    id: SpecId
    kind: Literal["room", "yard"]
    min: Vec
    size: Vec

    @property
    def box(self) -> Box:
        return Box(min=self.min, size=self.size)


class Opening(_Model):
    id: SpecId
    between: tuple[SpecId, SpecId]
    kind: Literal["door", "window", "gap"]
    offset: StrictInt
    width: StrictInt
    height: StrictInt
    sill: StrictInt | None = None


class Ramp(_Model):
    id: SpecId
    opening: SpecId
    run: StrictInt


class Cover(_Model):
    id: SpecId
    area: SpecId
    min: Vec
    size: Vec

    @property
    def box(self) -> Box:
        return Box(min=self.min, size=self.size)


class Objective(_Model):
    kind: Literal["capture", "cache"]
    zone: Box | None = None
    position: Vec | None = None


class Spawn(_Model):
    area: SpecId
    zone: Box
    points: StrictInt


class Stage(_Model):
    id: SpecId
    objective: Objective | None = None
    attackers: Spawn | None = None
    defenders: Spawn | None = None
    block_zones: tuple[Box, ...] = ()


class Target(_Model):
    metric: Annotated[str, Field(pattern=r"^[a-z0-9_]+\.[A-Za-z0-9_.]+$")]
    stage: StrictInt | None
    min: float
    max: float


class Spec(_Model):
    mapspec: Literal[1]
    map: MapInfo
    areas: tuple[Area, ...] = ()
    openings: tuple[Opening, ...] = ()
    ramps: tuple[Ramp, ...] = ()
    cover: tuple[Cover, ...] = ()
    stages: tuple[Stage, ...] = ()
    targets: tuple[Target, ...] = ()

    def elements(self) -> dict[str, object]:
        """Every element by spec ID."""
        found: dict[str, object] = {}
        for group in (self.areas, self.openings, self.ramps, self.cover, self.stages):
            for item in group:
                found.setdefault(item.id, item)
        return found


ELEMENT_LISTS = ("areas", "openings", "ramps", "cover", "stages")
ERROR_CODES = {"extra_forbidden": "unknown-key", "missing": "missing-value"}


def _duplicates(root: dict[str, Any]) -> list[Finding]:
    seen: set[str] = set()
    findings = []
    for key in ELEMENT_LISTS:
        entries = root.get(key)
        for entry in entries if isinstance(entries, list) else []:
            ident = entry.get("id") if isinstance(entry, dict) else None
            if isinstance(ident, str):
                if ident in seen:
                    findings.append(Finding("duplicate-id", (ident,), f"id {ident!r} is used more than once"))
                seen.add(ident)
    return findings


def _element_id(root: dict[str, Any], loc: tuple[int | str, ...]) -> tuple[str, ...]:
    """The spec ID of the element an error location points into, if it has one."""
    if len(loc) >= 2 and loc[0] in ELEMENT_LISTS and isinstance(loc[1], int):
        entries = root.get(str(loc[0]))
        entry = entries[loc[1]] if isinstance(entries, list) and loc[1] < len(entries) else None
        ident = entry.get("id") if isinstance(entry, dict) else None
        if isinstance(ident, str):
            return (ident,)
    if loc and loc[0] == "map":
        return ("map",)
    return ()


def _code(error_type: str, loc: tuple[int | str, ...]) -> str:
    if loc and loc[-1] == "id":
        return "bad-id"
    return ERROR_CODES.get(error_type, "bad-value")


def parse_spec(root: object) -> tuple[Spec | None, list[Finding]]:
    """Validate parsed YAML into a spec. Returns the spec (None when invalid) and the findings."""
    if not isinstance(root, dict):
        return None, [Finding("bad-value", (), "the spec must be a mapping")]
    findings = _duplicates(root)
    try:
        spec = Spec.model_validate(root)
    except ValidationError as error:
        for item in error.errors():
            loc = tuple(item["loc"])
            where = ".".join(str(part) for part in loc) or "the spec"
            findings.append(Finding(_code(item["type"], loc), _element_id(root, loc), f"{where}: {item['msg']}"))
        return None, findings
    return spec, findings
