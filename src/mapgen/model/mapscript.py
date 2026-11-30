"""Reader for Insurgency map scripts (`maps/<map>.txt`, KeyValues).

KeyValues parsing is srctools'. This module only turns the checkpoint block
into a typed model. Other game modes' blocks are ignored. Key names are
matched without regard to case, as the game does.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

from srctools import Keyvalues
from srctools.keyvalues import KeyValError

# Spellings of the team key seen across scripts; all are compared lower-case.
_TEAM_KEYS = ("teamnumber", "teamnum")


class MapScriptError(ValueError):
    """The map script is missing its checkpoint block or is malformed."""

    def __init__(self, map_name: str, problem: str) -> None:
        super().__init__(f"map script {map_name!r}: {problem}")
        self.map_name = map_name
        self.problem = problem

    def __reduce__(self) -> tuple[type[MapScriptError], tuple[str, str]]:
        # The two-argument constructor must survive the trip from a worker process.
        return (type(self), (self.map_name, self.problem))


@dataclass(frozen=True)
class ScriptEntity:
    """An entity the script places: classname and every key/value, in file order."""

    classname: str
    keys: tuple[tuple[str, str], ...]
    origin: tuple[float, float, float] | None = None
    angles: tuple[float, float, float] | None = None

    def get(self, key: str) -> str | None:
        """The first value of `key`, matched without regard to case."""
        lowered = key.lower()
        for name, value in self.keys:
            if name.lower() == lowered:
                return value
        return None

    @property
    def team(self) -> int | None:
        """The team number, whichever spelling the script uses."""
        for key in _TEAM_KEYS:
            value = self.get(key)
            if value is not None:
                try:
                    return int(value)
                except ValueError:
                    return None
        return None


@dataclass(frozen=True)
class MapScript:
    """The checkpoint mode of a map script."""

    map_name: str
    attacking_team: str
    control_points: tuple[str, ...]
    # Stage index -> spawn zone name, as written.
    spawn_zones: dict[int, str] = field(default_factory=dict)
    disable_spawns: bool = False
    entities: tuple[ScriptEntity, ...] = ()


def read_map_script(path: Path, map_name: str | None = None) -> MapScript:
    """Read the script at `path`; raises MapScriptError naming the map."""
    name = map_name or path.stem
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError as err:
        raise MapScriptError(name, f"cannot read file: {err}") from err
    return parse_map_script(text, name)


def parse_map_script(text: str, map_name: str) -> MapScript:
    """Parse script text; raises MapScriptError naming the map."""
    try:
        root = Keyvalues.parse(text, filename=f"{map_name}.txt")
    except KeyValError as err:
        raise MapScriptError(map_name, f"malformed KeyValues: {err}") from err
    block = _find_checkpoint(root)
    if block is None:
        raise MapScriptError(map_name, "no checkpoint block")

    attacking = None
    points: list[str] = []
    zones: dict[int, str] = {}
    disable = False
    entities: list[ScriptEntity] = []
    for child in block:
        key = child.name
        if key == "attackingteam" and not child.has_children():
            attacking = child.value
        elif key == "controlpoint" and not child.has_children():
            points.append(child.value)
        elif key == "spawnzones" and child.has_children():
            disable, zones = _read_spawn_zones(child, map_name)
        elif key == "entities" and child.has_children():
            entities.extend(_read_entities(child, map_name))
    if attacking is None:
        raise MapScriptError(map_name, "checkpoint block has no AttackingTeam")
    if not points:
        raise MapScriptError(map_name, "checkpoint block has no controlpoint")
    return MapScript(map_name, attacking, tuple(points), zones, disable, tuple(entities))


def _find_checkpoint(root: Keyvalues) -> Keyvalues | None:
    """The checkpoint block: at the top level or inside the single wrapper block."""
    for child in root:
        if child.name == "checkpoint" and child.has_children():
            return child
    for child in root:
        if child.has_children():
            for inner in child:
                if inner.name == "checkpoint" and inner.has_children():
                    return inner
    return None


def _read_spawn_zones(block: Keyvalues, map_name: str) -> tuple[bool, dict[int, str]]:
    disable = False
    zones: dict[int, str] = {}
    for child in block:
        if child.has_children():
            continue
        if child.name == "disablespawns":
            disable = child.value.strip() not in ("0", "")
            continue
        try:
            stage = int(child.name)
        except ValueError as err:
            raise MapScriptError(map_name, f"spawnzones key {child.real_name!r} is not a stage number") from err
        if stage in zones:
            raise MapScriptError(map_name, f"spawnzones lists stage {stage} twice")
        zones[stage] = child.value
    return disable, zones


def _read_entities(block: Keyvalues, map_name: str) -> list[ScriptEntity]:
    found: list[ScriptEntity] = []
    for child in block:
        if not child.has_children():
            continue
        keys = tuple((kv.real_name, kv.value) for kv in child if not kv.has_children())
        entity = ScriptEntity(child.real_name, keys)
        origin = _vector(entity, "origin", map_name)
        angles = _vector(entity, "angles", map_name)
        found.append(ScriptEntity(child.real_name, keys, origin, angles))
    return found


def _vector(entity: ScriptEntity, key: str, map_name: str) -> tuple[float, float, float] | None:
    value = entity.get(key)
    if value is None:
        return None
    parts = value.split()
    try:
        numbers = tuple(float(part) for part in parts)
    except ValueError:
        numbers = ()
    if len(numbers) != 3 or not all(math.isfinite(n) for n in numbers):
        raise MapScriptError(map_name, f"{entity.classname} has a bad {key} {value!r}")
    return (numbers[0], numbers[1], numbers[2])
