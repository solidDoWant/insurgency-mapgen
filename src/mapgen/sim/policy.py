"""The contract the simulator and the engine puppets share.

A policy takes an observation and returns a command. The simulator builds
observations from its own state; the puppet brain builds them from what the
game server reports. Both feed the same policy code, so this module depends on
no simulator code. Both types have a JSON form with a schema version, written
through the shared deterministic writer, so an observation stream can be
recorded in one world and replayed in another.
"""

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

from mapgen.analyze.output import dumps

SCHEMA_VERSION = 1

Vec3 = tuple[float, float, float]

STANCES = ("stand", "crouch", "prone")
# Eight compass directions on the map plane (+x is east, +y is north), or stop.
DIRECTIONS = ("none", "n", "ne", "e", "se", "s", "sw", "w", "nw")


class PolicyFormatError(ValueError):
    """A recorded observation or command is malformed."""


def _vec(value: object, where: str) -> Vec3:
    if not isinstance(value, list | tuple) or len(value) != 3:
        raise PolicyFormatError(f"{where}: expected three numbers")
    x, y, z = (_number(item, where) for item in value)
    return (x, y, z)


def _number(value: object, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise PolicyFormatError(f"{where}: expected a number")
    return float(value)


def _int(value: object, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise PolicyFormatError(f"{where}: expected an integer")
    return value


def _str(value: object, where: str) -> str:
    if not isinstance(value, str):
        raise PolicyFormatError(f"{where}: expected a string")
    return value


def _mapping(value: object, where: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise PolicyFormatError(f"{where}: expected an object")
    return value


def _list(value: object, where: str) -> list[object]:
    if not isinstance(value, list):
        raise PolicyFormatError(f"{where}: expected a list")
    return value


def _check_version(document: Mapping[str, object], where: str) -> None:
    if document.get("schema_version") != SCHEMA_VERSION:
        raise PolicyFormatError(f"{where}: schema_version must be {SCHEMA_VERSION}")


@dataclass(frozen=True)
class Contact:
    """A player the observer can see."""

    id: int
    position: Vec3

    def to_dict(self) -> dict[str, object]:
        return {"id": self.id, "position": list(self.position)}

    @classmethod
    def from_dict(cls, data: object, where: str = "contact") -> "Contact":
        d = _mapping(data, where)
        return cls(id=_int(d.get("id"), f"{where}.id"), position=_vec(d.get("position"), f"{where}.position"))


@dataclass(frozen=True)
class Event:
    """Something that happened to or near the observer recently."""

    kind: str  # for example "damaged", "kill", "heard_shot", "captured"
    tick: int
    position: Vec3 | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "kind": self.kind,
            "position": None if self.position is None else list(self.position),
            "tick": self.tick,
        }

    @classmethod
    def from_dict(cls, data: object, where: str = "event") -> "Event":
        d = _mapping(data, where)
        position = d.get("position")
        return cls(
            kind=_str(d.get("kind"), f"{where}.kind"),
            tick=_int(d.get("tick"), f"{where}.tick"),
            position=None if position is None else _vec(position, f"{where}.position"),
        )


@dataclass(frozen=True)
class ObjectiveState:
    """The active objective as the observer sees it."""

    index: int  # stage index
    position: Vec3
    captured_fraction: float  # 0 to 1
    contested: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "captured_fraction": self.captured_fraction,
            "contested": self.contested,
            "index": self.index,
            "position": list(self.position),
        }

    @classmethod
    def from_dict(cls, data: object, where: str = "objective") -> "ObjectiveState":
        d = _mapping(data, where)
        contested = d.get("contested")
        if not isinstance(contested, bool):
            raise PolicyFormatError(f"{where}.contested: expected a boolean")
        return cls(
            index=_int(d.get("index"), f"{where}.index"),
            position=_vec(d.get("position"), f"{where}.position"),
            captured_fraction=_number(d.get("captured_fraction"), f"{where}.captured_fraction"),
            contested=contested,
        )


@dataclass(frozen=True)
class Observation:
    """What one player knows at one tick."""

    tick: int
    player: int
    position: Vec3
    nav_area: int
    view: tuple[float, float]  # yaw and pitch in degrees
    health: int
    enemies: tuple[Contact, ...] = ()
    allies: tuple[Contact, ...] = ()
    objective: ObjectiveState | None = None
    events: tuple[Event, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            "allies": [c.to_dict() for c in self.allies],
            "enemies": [c.to_dict() for c in self.enemies],
            "events": [e.to_dict() for e in self.events],
            "health": self.health,
            "nav_area": self.nav_area,
            "objective": None if self.objective is None else self.objective.to_dict(),
            "player": self.player,
            "position": list(self.position),
            "schema_version": SCHEMA_VERSION,
            "tick": self.tick,
            "view": list(self.view),
        }

    @classmethod
    def from_dict(cls, data: object, where: str = "observation") -> "Observation":
        d = _mapping(data, where)
        _check_version(d, where)
        view = d.get("view")
        if not isinstance(view, list | tuple) or len(view) != 2:
            raise PolicyFormatError(f"{where}.view: expected two numbers")
        objective = d.get("objective")
        return cls(
            tick=_int(d.get("tick"), f"{where}.tick"),
            player=_int(d.get("player"), f"{where}.player"),
            position=_vec(d.get("position"), f"{where}.position"),
            nav_area=_int(d.get("nav_area"), f"{where}.nav_area"),
            view=(_number(view[0], f"{where}.view"), _number(view[1], f"{where}.view")),
            health=_int(d.get("health"), f"{where}.health"),
            enemies=tuple(
                Contact.from_dict(c, f"{where}.enemies") for c in _list(d.get("enemies"), f"{where}.enemies")
            ),
            allies=tuple(Contact.from_dict(c, f"{where}.allies") for c in _list(d.get("allies"), f"{where}.allies")),
            objective=None if objective is None else ObjectiveState.from_dict(objective, f"{where}.objective"),
            events=tuple(Event.from_dict(e, f"{where}.events") for e in _list(d.get("events"), f"{where}.events")),
        )


@dataclass(frozen=True)
class Command:
    """What one player does next.

    Movement is either a target position or one of `DIRECTIONS`, not both.
    """

    move_target: Vec3 | None = None
    move_direction: str = "none"
    stance: str = "stand"
    aim_target: Vec3 | None = None
    fire: bool = False

    def __post_init__(self) -> None:
        if self.move_direction not in DIRECTIONS:
            raise PolicyFormatError(f"move_direction: {self.move_direction!r} is not one of {DIRECTIONS}")
        if self.stance not in STANCES:
            raise PolicyFormatError(f"stance: {self.stance!r} is not one of {STANCES}")
        if self.move_target is not None and self.move_direction != "none":
            raise PolicyFormatError("a command has a move target or a move direction, not both")

    def to_dict(self) -> dict[str, object]:
        return {
            "aim_target": None if self.aim_target is None else list(self.aim_target),
            "fire": self.fire,
            "move_direction": self.move_direction,
            "move_target": None if self.move_target is None else list(self.move_target),
            "schema_version": SCHEMA_VERSION,
            "stance": self.stance,
        }

    @classmethod
    def from_dict(cls, data: object, where: str = "command") -> "Command":
        d = _mapping(data, where)
        _check_version(d, where)
        fire = d.get("fire")
        if not isinstance(fire, bool):
            raise PolicyFormatError(f"{where}.fire: expected a boolean")
        target = d.get("move_target")
        aim = d.get("aim_target")
        return cls(
            move_target=None if target is None else _vec(target, f"{where}.move_target"),
            move_direction=_str(d.get("move_direction"), f"{where}.move_direction"),
            stance=_str(d.get("stance"), f"{where}.stance"),
            aim_target=None if aim is None else _vec(aim, f"{where}.aim_target"),
            fire=fire,
        )


class Policy(Protocol):
    """Observation in, command out. A policy may keep state between calls."""

    def act(self, observation: Observation) -> Command: ...


def write_observations(observations: Iterable[Observation]) -> bytes:
    """A recorded observation stream as deterministic JSON bytes."""
    return dumps({"observations": [o.to_dict() for o in observations], "schema_version": SCHEMA_VERSION})


def read_observations(data: bytes) -> list[Observation]:
    document = _read_document(data, "observations")
    return [Observation.from_dict(o, f"observations[{i}]") for i, o in enumerate(document)]


def write_commands(commands: Iterable[Command]) -> bytes:
    """A command stream as deterministic JSON bytes."""
    return dumps({"commands": [c.to_dict() for c in commands], "schema_version": SCHEMA_VERSION})


def read_commands(data: bytes) -> list[Command]:
    document = _read_document(data, "commands")
    return [Command.from_dict(c, f"commands[{i}]") for i, c in enumerate(document)]


def _read_document(data: bytes, key: str) -> list[object]:
    try:
        document = json.loads(data)
    except ValueError as error:
        raise PolicyFormatError(f"not valid JSON: {error}") from error
    d = _mapping(document, "document")
    _check_version(d, "document")
    return _list(d.get(key), key)


def replay(policy: Policy, observations: Sequence[Observation]) -> list[Command]:
    """The commands a policy gives for a recorded observation stream, in order."""
    return [policy.act(observation) for observation in observations]
