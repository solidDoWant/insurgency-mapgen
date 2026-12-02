"""The brief: the small YAML file that starts a generated map.

It is read with ruamel.yaml in safe mode and validated with pydantic (`extra="forbid"`), like a map spec.
`new_brief` makes a brief from a seed with no random generator: the stage count, the size class and whether
the map has a cache come from a fixed cycle of 12 combinations indexed by `(seed - 1) mod 12`, so any 12
consecutive seeds cover every value. Only the cache positions and the theme are drawn, from SHA-256 of
`"<seed>:<field>"`.
"""

import hashlib
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, StrictInt, ValidationError, model_validator
from ruamel.yaml import YAML
from ruamel.yaml.error import YAMLError

BRIEF_VERSION = 1
MIN_SEED = 1
MAX_SEED = 2**31 - 1
MIN_STAGES = 3
MAX_STAGES = 5
SIZES = ("small", "medium")
OBJECTIVE_KINDS = ("capture", "cache")
# Side length limits (x and y, in units) of the bounding box of all areas, per size class.
SIZE_LIMITS: dict[str, int] = {"small": 3072, "medium": 6144}
SMALL_SIZE_LIMIT = SIZE_LIMITS["small"]
MEDIUM_SIZE_LIMIT = SIZE_LIMITS["medium"]
THEMES = (
    "airfield",
    "bazaar",
    "bunker",
    "cannery",
    "customs",
    "depot",
    "factory",
    "foundry",
    "harbor",
    "hotel",
    "mill",
    "monastery",
    "outpost",
    "refinery",
    "schoolhouse",
    "villa",
    "warehouse",
)
_NAME = r"^[a-z0-9_]+$"

Size = Literal["small", "medium"]
ObjectiveKind = Literal["capture", "cache"]


class BriefError(ValueError):
    """The brief file is not valid; the message says why."""


class _Header(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    version: Literal[1]


class Brief(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    brief: _Header
    name: Annotated[str, Field(pattern=_NAME)] | None = None
    seed: Annotated[StrictInt, Field(ge=MIN_SEED, le=MAX_SEED)]
    stages: Annotated[StrictInt, Field(ge=MIN_STAGES, le=MAX_STAGES)]
    objectives: list[ObjectiveKind]
    size: Size
    theme: str | None = None

    @model_validator(mode="after")
    def _check(self) -> Self:
        if len(self.objectives) != self.stages:
            raise ValueError(f"objectives needs one entry per stage ({self.stages}), got {len(self.objectives)}")
        if self.objectives[-1] != "capture":
            raise ValueError("the last objective must be capture")
        if self.theme is not None and self.theme not in THEMES:
            raise ValueError(f"theme must be one of: {', '.join(THEMES)}")
        return self

    @property
    def map_name(self) -> str:
        """The map name, with the default for a brief that gives none."""
        return self.name if self.name is not None else f"gen{self.seed:04d}"

    @property
    def bsp_name(self) -> str:
        return f"mg_{self.map_name}_coop"


def _digest(seed: int, field: str) -> int:
    return int.from_bytes(hashlib.sha256(f"{seed}:{field}".encode()).digest()[:8], "big")


def new_brief(seed: int) -> Brief:
    """The brief for a seed. The same seed always gives the same brief."""
    if not MIN_SEED <= seed <= MAX_SEED:
        raise BriefError(f"seed must be from {MIN_SEED} to {MAX_SEED}, got {seed}")
    index = (seed - 1) % 12
    stages = MIN_STAGES + index % 3
    size: Size = SIZES[(index // 3) % 2]  # type: ignore[assignment]
    has_cache = (index // 6) % 2 == 1
    objectives: list[ObjectiveKind] = ["capture"] * stages
    if has_cache:
        # The last stage stays a capture; each earlier stage is a cache on its own draw, and at least one is.
        chosen = [i for i in range(stages - 1) if _digest(seed, f"cache:{i}") % 2 == 1]
        if not chosen:
            chosen = [_digest(seed, "cache") % (stages - 1)]
        for i in chosen:
            objectives[i] = "cache"
    theme = THEMES[_digest(seed, "theme") % len(THEMES)]
    return Brief(brief=_Header(version=1), seed=seed, stages=stages, objectives=objectives, size=size, theme=theme)


def dump_brief(brief: Brief) -> str:
    """The brief as YAML text. Every value is validated, so plain formatting is safe."""
    lines = [f"brief: {{version: {BRIEF_VERSION}}}"]
    if brief.name is not None:
        lines.append(f"name: {brief.name}")
    lines.append(f"seed: {brief.seed}")
    lines.append(f"stages: {brief.stages}")
    lines.append(f"objectives: [{', '.join(brief.objectives)}]")
    lines.append(f"size: {brief.size}")
    if brief.theme is not None:
        lines.append(f"theme: {brief.theme}")
    return "\n".join(lines) + "\n"


def parse_brief(text: str) -> Brief:
    """Read a brief from YAML text; raise `BriefError` with a clear message when it is not valid."""
    try:
        data = YAML(typ="safe", pure=True).load(text)
    except (YAMLError, RecursionError) as error:
        raise BriefError(f"not valid YAML: {' '.join(str(error).split())}") from error
    if not isinstance(data, dict):
        raise BriefError("a brief must be a YAML mapping")
    try:
        return Brief.model_validate(data)
    except ValidationError as error:
        problems = []
        for item in error.errors():
            where = ".".join(str(part) for part in item["loc"]) or "brief"
            problems.append(f"{where}: {item['msg']}")
        raise BriefError("; ".join(problems)) from error


def load_brief(path: Path) -> Brief:
    try:
        return parse_brief(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError) as error:
        raise BriefError(str(error)) from error
