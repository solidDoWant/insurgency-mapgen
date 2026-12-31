"""The contract the simulator and the engine puppets share.

A policy is built once per round from the simulator map, the stage state and
a seed derived from (round seed, team). It is then called once per decision
step (`DECISION_STEP` game seconds) for one team, with the observations of that
team's agents, and returns one command per agent. It may keep state. The
simulator builds observations from its own state; the puppet brain builds them
from what the game server reports. Both feed the same policy code, so this
module depends on no simulator core code. Observations and commands have a JSON
form with a schema version, written through the shared deterministic writer, so
a stream recorded from round start in one world can be replayed in another.
All times are game seconds since round start.
"""

import dataclasses
import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final, NamedTuple, Protocol

import numpy as np
import numpy.typing as npt

from mapgen.analyze.output import dumps
from mapgen.sim.map import SimMap

SCHEMA_VERSION = 4

# Game seconds between two calls of a policy.
DECISION_STEP = 0.1

Vec3 = tuple[float, float, float]

STANCES = ("stand", "crouch", "prone")
# Eight compass directions on the map plane (+x is east, +y is north), or stop.
DIRECTIONS = ("stop", "n", "ne", "e", "se", "s", "sw", "w", "nw")
# The counts of `BodyState.ordnance`.
ORDNANCE_KINDS = 8
# The engagement classes of primary weapons, a category each; the batch form holds an index into this.
ENGAGEMENT_CLASSES: Final = ("rifle", "smg", "marksman", "sniper", "shotgun", "machine_gun")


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


# `Observation.melee`: no weapon in the melee slot, one that is not in the hands, or one in the hands.
MELEE: Final = ("none", "carried", "held")


def _melee(value: object, where: str) -> str:
    if value not in MELEE:
        raise PolicyFormatError(f"{where}: expected one of {', '.join(MELEE)}")
    return str(value)


def _bool(value: object, where: str) -> bool:
    if not isinstance(value, bool):
        raise PolicyFormatError(f"{where}: expected a boolean")
    return value


def _stance(value: object, where: str) -> int | None:
    if value is None:
        return None
    if _int(value, where) not in {0, 1, 2}:
        raise PolicyFormatError(f"{where}: expected 0, 1 or 2")
    return _int(value, where)


@dataclass(frozen=True)
class Contact:
    """A player the observer can see."""

    id: int
    position: Vec3
    stance: int | None = None  # 0 standing, 1 crouched, 2 prone; None where the world does not tell it
    yaw: float | None = None  # view yaw in degrees, as `Observation.view`; None where the world does not tell it
    weapon: str | None = None  # classname of the weapon in the hands; None without one or where the world does not tell
    melee: bool | None = None  # the weapon in the hands is that of its melee slot; None where the world does not tell

    def to_dict(self) -> dict[str, object]:
        optional = {"stance": self.stance, "yaw": self.yaw, "weapon": self.weapon, "melee": self.melee}
        known = {key: value for key, value in optional.items() if value is not None}
        return {"id": self.id, "position": list(self.position), **known}

    @classmethod
    def from_dict(cls, data: object, where: str = "contact") -> "Contact":
        d = _mapping(data, where)
        return cls(
            id=_int(d.get("id"), f"{where}.id"),
            position=_vec(d.get("position"), f"{where}.position"),
            stance=_stance(d.get("stance"), f"{where}.stance"),
            yaw=None if d.get("yaw") is None else _number(d.get("yaw"), f"{where}.yaw"),
            weapon=None if d.get("weapon") is None else _str(d.get("weapon"), f"{where}.weapon"),
            melee=_optional(d.get("melee"), f"{where}.melee", _bool),
        )


@dataclass(frozen=True)
class Event:
    """Something that happened to or near the observer recently."""

    kind: str  # for example "damaged", "kill", "heard_shot", "captured"
    time: float  # game seconds
    position: Vec3 | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "kind": self.kind,
            "position": None if self.position is None else list(self.position),
            "time": self.time,
        }

    @classmethod
    def from_dict(cls, data: object, where: str = "event") -> "Event":
        d = _mapping(data, where)
        position = d.get("position")
        return cls(
            kind=_str(d.get("kind"), f"{where}.kind"),
            time=_number(d.get("time"), f"{where}.time"),
            position=None if position is None else _vec(position, f"{where}.position"),
        )


# The clocks of `ObjectiveState`, in seconds.
OBJECTIVE_CLOCKS = ("round_left", "counterattack_left")


@dataclass(frozen=True)
class ObjectiveState:
    """The active objective as the observer sees it."""

    index: int  # stage index
    position: Vec3
    captured_fraction: float  # 0 to 1
    contested: bool
    counterattack: bool | None = None  # the defenders try to take it back; None where the world does not tell
    cache_health: float | None = None  # the share that its cache has left, 1 without a cache; None as above
    is_cache: bool | None = None  # a weapon cache that stands is the objective; None as above
    round_left: float | None = None  # seconds of the round clock, 0 in a counterattack; None as above
    counterattack_left: float | None = None  # seconds of the counterattack's clock, 0 without one; None as above

    def to_dict(self) -> dict[str, object]:
        return {
            **({} if self.is_cache is None else {"is_cache": self.is_cache}),
            **({} if self.round_left is None else {"round_left": self.round_left}),
            **({} if self.counterattack_left is None else {"counterattack_left": self.counterattack_left}),
            **({} if self.cache_health is None else {"cache_health": self.cache_health}),
            **({} if self.counterattack is None else {"counterattack": self.counterattack}),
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
        counterattack = d.get("counterattack")
        if counterattack is not None and not isinstance(counterattack, bool):
            raise PolicyFormatError(f"{where}.counterattack: expected a boolean")
        cache = None if d.get("cache_health") is None else _number(d["cache_health"], f"{where}.cache_health")
        if cache is not None and not 0.0 <= cache <= 1.0:
            raise PolicyFormatError(f"{where}.cache_health: expected a number from 0 to 1")
        is_cache = d.get("is_cache")
        if is_cache is not None and not isinstance(is_cache, bool):
            raise PolicyFormatError(f"{where}.is_cache: expected a boolean")
        clocks = {name: _optional(d.get(name), f"{where}.{name}", _number) for name in OBJECTIVE_CLOCKS}
        for name, left in clocks.items():
            if left is not None and left < 0.0:
                raise PolicyFormatError(f"{where}.{name}: expected a number of seconds")
        return cls(
            index=_int(d.get("index"), f"{where}.index"),
            position=_vec(d.get("position"), f"{where}.position"),
            captured_fraction=_number(d.get("captured_fraction"), f"{where}.captured_fraction"),
            contested=contested,
            counterattack=counterattack,
            cache_health=cache,
            is_cache=is_cache,
            **clocks,
        )


def _numbers(value: object, where: str) -> tuple[float, ...]:
    return tuple(_number(item, where) for item in _list(value, where))


def _count(value: object, where: str) -> int:
    count = _int(value, where)
    if count < 0:
        raise PolicyFormatError(f"{where}: expected a count")
    return count


def _optional(value: object, where: str, read: Any) -> Any:
    return None if value is None else read(value, where)


@dataclass(frozen=True)
class LoadoutView:
    """What the observer carries, as plain numbers and item names; `None` is a value the game leaves unset.

    A theater value that is a list (spread per stance, a recoil range) keeps every number in order."""

    primary: str
    engagement_class: str  # one of `ENGAGEMENT_CLASSES`
    rate_of_fire: float | None  # rounds per second
    recoil: tuple[tuple[str, tuple[float, ...]], ...]  # theater key and its numbers, sorted by key
    spread: tuple[float, ...]
    effective_range: float | None  # Hammer units
    magazine: int | None  # rounds
    optic: str  # "none" for iron sights
    secondary: str  # "none" when there is none
    explosives: tuple[str, ...]
    explosive_count: int
    armour: str  # "none" when there is none

    def to_dict(self) -> dict[str, object]:
        return {
            "armour": self.armour,
            "effective_range": self.effective_range,
            "engagement_class": self.engagement_class,
            "explosive_count": self.explosive_count,
            "explosives": list(self.explosives),
            "magazine": self.magazine,
            "optic": self.optic,
            "primary": self.primary,
            "rate_of_fire": self.rate_of_fire,
            "recoil": [{"key": key, "values": list(values)} for key, values in self.recoil],
            "secondary": self.secondary,
            "spread": list(self.spread),
        }

    @classmethod
    def from_dict(cls, data: object, where: str = "loadout") -> "LoadoutView":
        d = _mapping(data, where)
        engagement_class = _str(d.get("engagement_class"), f"{where}.engagement_class")
        if engagement_class not in ENGAGEMENT_CLASSES:
            raise PolicyFormatError(
                f"{where}.engagement_class: {engagement_class!r} is not one of {ENGAGEMENT_CLASSES}"
            )
        recoil = []
        for i, entry in enumerate(_list(d.get("recoil"), f"{where}.recoil")):
            e = _mapping(entry, f"{where}.recoil[{i}]")
            recoil.append(
                (
                    _str(e.get("key"), f"{where}.recoil[{i}].key"),
                    _numbers(e.get("values"), f"{where}.recoil[{i}].values"),
                )
            )
        return cls(
            primary=_str(d.get("primary"), f"{where}.primary"),
            engagement_class=engagement_class,
            rate_of_fire=_optional(d.get("rate_of_fire"), f"{where}.rate_of_fire", _number),
            recoil=tuple(recoil),
            spread=_numbers(d.get("spread"), f"{where}.spread"),
            effective_range=_optional(d.get("effective_range"), f"{where}.effective_range", _number),
            magazine=_optional(d.get("magazine"), f"{where}.magazine", _int),
            optic=_str(d.get("optic"), f"{where}.optic"),
            secondary=_str(d.get("secondary"), f"{where}.secondary"),
            explosives=tuple(_str(e, f"{where}.explosives") for e in _list(d.get("explosives"), f"{where}.explosives")),
            explosive_count=_int(d.get("explosive_count"), f"{where}.explosive_count"),
            armour=_str(d.get("armour"), f"{where}.armour"),
        )


@dataclass(frozen=True)
class GunCount:
    """What a player knows of the gun in its hands."""

    rounds: int  # in the magazine, without the chamber
    magazines: int  # spares that hold rounds, or loose rounds for a gun that loads round by round
    magazine_size: int
    reloading: bool
    chambered: bool = False

    def to_dict(self) -> dict[str, object]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, data: object, where: str = "gun") -> "GunCount":
        d = _mapping(data, where)
        flags = {name: d.get(name, False) for name in ("reloading", "chambered")}
        for name, value in flags.items():
            if not isinstance(value, bool):
                raise PolicyFormatError(f"{where}.{name}: expected a boolean")
        counts = {name: _int(d.get(name), f"{where}.{name}") for name in ("rounds", "magazines", "magazine_size")}
        return cls(**counts, reloading=bool(flags["reloading"]), chambered=bool(flags["chambered"]))


@dataclass(frozen=True)
class BodyState:
    """What the world says of the player's own body, in the simulator's units. None: the world does not tell it."""

    velocity: Vec3 | None = None  # units a second along the map's axes
    stance: int | None = None  # 0 standing, 1 crouched, 2 prone
    on_ground: bool | None = None
    stamina: float | None = None  # the share of the full bar
    lean: float | None = None  # from -1, all the way to the left, to 1
    crouch_share: float | None = None  # 0 standing to 1 down in the crouch, on the way too
    sights: float | None = None  # 0 at the hip to 1 with the sights up, on the way too
    frags: int | None = None  # that it carries, without the one of a running throw
    # The stock of each ordnance choice of a model (`mapgen.build.puppet_throw.ORDNANCE`), a launcher its loaded and
    # spare rounds, without the one of a running throw.
    ordnance: tuple[int, ...] | None = None
    charge_out: bool | None = None  # a charge of its own is out and not set off
    throw_left: float | None = None  # seconds until the hands are free of a throw
    blind: float | None = None  # the seconds that a flash still blinds it
    deaf: float | None = None  # the seconds that a flash or a blast still deafens it
    deaf_share: float | None = None  # the share of its hearing range that it has left meanwhile
    suppression: float | None = None  # the share of the highest level
    on_ladder: bool | None = None
    stance_changing: bool | None = None  # a change of the stance is under way
    gun_lowered: bool | None = None  # the game refuses a shot: a wall, a sprint, a crawl, a stance change, a jump
    fire_left: float | None = None  # seconds until the gun can fire, where the end is known; during a reload its end
    reload_time: float | None = None  # seconds since the reload of the held gun started, 0 without one
    drawing: bool | None = None  # the held weapon is being drawn
    draw_next: str | None = None  # the held weapon's classname while the old one is still put away: its draw is to come
    draw_first: bool | None = None  # that draw is the weapon's first, with the longer animation
    crawl_blocks_reload: bool | None = None  # it crawls, and its gun cannot start a reload meanwhile
    in_zone: bool | None = None  # it touches the capture zone of the active point
    has_light: bool | None = None  # the gun in its hands has a flashlight
    light_on: bool | None = None  # that flashlight is switched on, False without one
    has_laser: bool | None = None  # the gun in its hands has a laser sight
    laser_on: bool | None = None  # that laser sight is switched on, False without one

    def to_dict(self) -> dict[str, object]:
        """The JSON form, with the known values only."""
        known = {key: value for key, value in vars(self).items() if value is not None}
        return known if self.velocity is None else {**known, "velocity": list(self.velocity)}

    @classmethod
    def from_dict(cls, data: object, where: str = "body") -> "BodyState":
        d = _mapping(data, where)
        flags: dict[str, bool] = {}
        names = ("on_ground", "on_ladder", "stance_changing", "gun_lowered", "crawl_blocks_reload", "in_zone")
        for name in (*names, "has_light", "light_on", "has_laser", "laser_on", "charge_out", "drawing", "draw_first"):
            flag = d.get(name)
            if flag is None:
                continue
            if not isinstance(flag, bool):
                raise PolicyFormatError(f"{where}.{name}: expected a boolean")
            flags[name] = flag
        shares: dict[str, float] = {}
        shares_from = dict.fromkeys(("stamina", "crouch_share", "sights", "deaf_share", "suppression"), 0.0)
        shares_from["lean"] = -1.0
        for name, low in shares_from.items():
            if d.get(name) is not None:
                shares[name] = _number(d[name], f"{where}.{name}")
                if not low <= shares[name] <= 1.0:
                    raise PolicyFormatError(f"{where}.{name}: expected a number from {low:g} to 1")
        for name in ("blind", "deaf", "fire_left", "reload_time"):
            if d.get(name) is not None:
                shares[name] = _number(d[name], f"{where}.{name}")
                if shares[name] < 0.0:
                    raise PolicyFormatError(f"{where}.{name}: expected a number of seconds")
        frags, left, stock = d.get("frags"), d.get("throw_left"), d.get("ordnance")
        if stock is not None and (not isinstance(stock, list | tuple) or len(stock) != ORDNANCE_KINDS):
            raise PolicyFormatError(f"{where}.ordnance: expected {ORDNANCE_KINDS} counts")
        draw_next = d.get("draw_next")
        if draw_next is not None and not isinstance(draw_next, str):
            raise PolicyFormatError(f"{where}.draw_next: expected a classname")
        return cls(
            draw_next=draw_next,
            ordnance=None if stock is None else tuple(_count(n, f"{where}.ordnance") for n in stock),
            frags=None if frags is None else _int(frags, f"{where}.frags"),
            throw_left=None if left is None else _number(left, f"{where}.throw_left"),
            velocity=None if d.get("velocity") is None else _vec(d["velocity"], f"{where}.velocity"),
            stance=_stance(d.get("stance"), f"{where}.stance"),
            **flags,
            **shares,
        )


@dataclass(frozen=True)
class CarriedGun:
    """A firearm that a player holds, in its hands or not. The world tells it, so a gun picked up is there at once."""

    weapon: str  # the class name in the game
    count: GunCount
    place: int = -1  # the place in the gun list that `Intent.weapon_place` names; -1: no such order takes it out
    under_barrel: bool = False  # a launcher under the barrel of another gun, a weapon of its own
    held: bool = False  # in the hands
    pellets: int = 1  # that one round of its ammunition fires: more than one for a shotgun

    @property
    def loaded(self) -> bool:
        """It has a round, in the gun or in a spare that loads into it."""
        return self.count.rounds + self.count.chambered + self.count.magazines > 0

    def to_dict(self) -> dict[str, object]:
        own = {name: getattr(self, name) for name in ("weapon", "place", "under_barrel", "held", "pellets")}
        return {**self.count.to_dict(), **own}

    @classmethod
    def from_dict(cls, data: object, where: str = "guns") -> "CarriedGun":
        d = _mapping(data, where)
        flags = {name: d.get(name, False) for name in ("under_barrel", "held")}
        for name, value in flags.items():
            if not isinstance(value, bool):
                raise PolicyFormatError(f"{where}.{name}: expected a boolean")
        return cls(
            weapon=_str(d.get("weapon"), f"{where}.weapon"),
            count=GunCount.from_dict(d, where),
            place=_int(d.get("place"), f"{where}.place"),
            under_barrel=bool(flags["under_barrel"]),
            held=bool(flags["held"]),
            pellets=_int(d.get("pellets", 1), f"{where}.pellets"),
        )


def gun_to_take(guns: Sequence[CarriedGun]) -> int:
    """The place of the gun that a bot of the server takes in a fight (`mapgen.sim.jaxguns.best_gun`): the first of its
    list with a round. -1 when it has that one in its hands, when no gun has a round, and while its hands hold a
    launcher or no gun: the order that took a launcher or a grenade out ends by itself."""
    if not any(g.held and g.place >= 0 for g in guns):
        return -1
    first = min((g for g in guns if g.place >= 0 and g.loaded), key=lambda g: g.place, default=None)
    return -1 if first is None or first.held else first.place


@dataclass(frozen=True)
class Shot:
    """The last shot of a player."""

    weapon: str
    age: float  # game seconds since it
    new: bool = True  # no earlier step told it
    silenced: bool = False


@dataclass(frozen=True)
class Sound:
    """What another player does that can be heard, and where. A policy may use it only for what its player hears."""

    team: int  # 2 or 3
    position: Vec3
    speed: float = 0.0  # over the ground, units a second; 0 in the air
    shot: Shot | None = None


@dataclass(frozen=True)
class Observation:
    """What one player knows at one decision step."""

    time: float  # game seconds since round start
    player: int
    position: Vec3
    nav_area: int
    view: tuple[float, float]  # yaw and pitch in degrees
    health: int
    enemies: tuple[Contact, ...] = ()
    allies: tuple[Contact, ...] = ()
    objective: ObjectiveState | None = None
    events: tuple[Event, ...] = ()
    loadout: LoadoutView | None = None  # None where the world gives the player no known kit
    # True when the map has fog. A player sees it drawn on screen, so this is public knowledge; the fog's start,
    # end and density are not given.
    fog_present: bool = False
    gun: GunCount | None = None  # None where the world does not count the rounds, or with no gun in the hands
    guns: tuple[CarriedGun, ...] | None = None  # None where the world does not list them
    body: BodyState | None = None  # None where the world tells nothing of it
    # The weapon of the melee slot, one of `MELEE`. None where the world does not tell.
    melee: str | None = None
    # What the enemies do that can be heard, None where the world tells no sounds. Not in the JSON form: a request holds
    # one list for all its players.
    sounds: tuple[Sound, ...] | None = None
    team_alive: int | None = None  # the living players of its team, itself too; None where the world does not tell
    team_size: int | None = None  # the players of its team, living and dead, itself too; None as above

    def to_dict(self) -> dict[str, object]:
        """The JSON form. `gun`, `guns`, `melee`, `body` and the team counts appear only when they are known."""
        return {
            **({} if self.body is None else {"body": self.body.to_dict()}),
            **({} if self.gun is None else {"gun": self.gun.to_dict()}),
            **({} if self.guns is None else {"guns": [g.to_dict() for g in self.guns]}),
            **({} if self.melee is None else {"melee": self.melee}),
            **({} if self.team_alive is None else {"team_alive": self.team_alive}),
            **({} if self.team_size is None else {"team_size": self.team_size}),
            "allies": [c.to_dict() for c in self.allies],
            "enemies": [c.to_dict() for c in self.enemies],
            "events": [e.to_dict() for e in self.events],
            "fog_present": self.fog_present,
            "health": self.health,
            "loadout": None if self.loadout is None else self.loadout.to_dict(),
            "nav_area": self.nav_area,
            "objective": None if self.objective is None else self.objective.to_dict(),
            "player": self.player,
            "position": list(self.position),
            "schema_version": SCHEMA_VERSION,
            "time": self.time,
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
        loadout = d.get("loadout")
        return cls(
            time=_number(d.get("time"), f"{where}.time"),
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
            loadout=None if loadout is None else LoadoutView.from_dict(loadout, f"{where}.loadout"),
            fog_present=bool(d.get("fog_present", False)),
            gun=None if d.get("gun") is None else GunCount.from_dict(d["gun"], f"{where}.gun"),
            guns=None
            if d.get("guns") is None
            else tuple(CarriedGun.from_dict(g, f"{where}.guns") for g in _list(d["guns"], f"{where}.guns")),
            melee=_optional(d.get("melee"), f"{where}.melee", _melee),
            body=None if d.get("body") is None else BodyState.from_dict(d["body"], f"{where}.body"),
            team_alive=_optional(d.get("team_alive"), f"{where}.team_alive", _count),
            team_size=_optional(d.get("team_size"), f"{where}.team_size", _count),
        )


@dataclass(frozen=True)
class StageState:
    """The stage the round is in when the policy is built."""

    stage_index: int


@dataclass(frozen=True)
class AimAgent:
    """Aim at another agent, by id."""

    agent: int


@dataclass(frozen=True)
class AimPoint:
    """Aim at a world point in Hammer units."""

    point: Vec3


@dataclass(frozen=True)
class PathToArea:
    """Walk to a nav area along the walkable graph."""

    area: int


@dataclass(frozen=True)
class Command:
    """What one agent does next.

    `move` is one of `DIRECTIONS` (including "stop") or a `PathToArea`.
    """

    move: str | PathToArea = "stop"
    stance: str = "stand"
    aim: AimAgent | AimPoint | None = None
    fire: bool = False
    reload: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.move, str):
            if self.move not in DIRECTIONS:
                raise PolicyFormatError(f"move: {self.move!r} is not one of {DIRECTIONS} or a path to an area")
        elif not isinstance(self.move, PathToArea):
            raise PolicyFormatError(f"move: {self.move!r} is not a direction or a path to an area")
        if self.stance not in STANCES:
            raise PolicyFormatError(f"stance: {self.stance!r} is not one of {STANCES}")
        if self.aim is not None and not isinstance(self.aim, AimAgent | AimPoint):
            raise PolicyFormatError(f"aim: {self.aim!r} is not an agent or a point")
        if not isinstance(self.fire, bool):
            raise PolicyFormatError("fire: expected a boolean")

    def to_dict(self) -> dict[str, object]:
        """The JSON form. `reload` appears only when set."""
        move: object = self.move if isinstance(self.move, str) else {"area": self.move.area}
        aim: object = None
        if isinstance(self.aim, AimAgent):
            aim = {"agent": self.aim.agent}
        elif isinstance(self.aim, AimPoint):
            aim = {"point": list(self.aim.point)}
        return {
            "aim": aim,
            "fire": self.fire,
            "move": move,
            "schema_version": SCHEMA_VERSION,
            "stance": self.stance,
            **({"reload": True} if self.reload else {}),
        }

    @classmethod
    def from_dict(cls, data: object, where: str = "command") -> "Command":
        d = _mapping(data, where)
        _check_version(d, where)
        fire = d.get("fire")
        if not isinstance(fire, bool):
            raise PolicyFormatError(f"{where}.fire: expected a boolean")
        reload = d.get("reload", False)
        if not isinstance(reload, bool):
            raise PolicyFormatError(f"{where}.reload: expected a boolean")
        raw_move = d.get("move")
        move: str | PathToArea
        if isinstance(raw_move, str):
            move = raw_move
        else:
            m = _mapping(raw_move, f"{where}.move")
            if set(m) != {"area"}:
                raise PolicyFormatError(f"{where}.move: expected a direction or an object with only `area`")
            move = PathToArea(_int(m["area"], f"{where}.move.area"))
        raw_aim = d.get("aim")
        aim: AimAgent | AimPoint | None = None
        if raw_aim is not None:
            a = _mapping(raw_aim, f"{where}.aim")
            if set(a) == {"agent"}:
                aim = AimAgent(_int(a["agent"], f"{where}.aim.agent"))
            elif set(a) == {"point"}:
                aim = AimPoint(_vec(a["point"], f"{where}.aim.point"))
            else:
                raise PolicyFormatError(f"{where}.aim: expected an object with only `agent` or only `point`")
        return cls(move=move, stance=_str(d.get("stance"), f"{where}.stance"), aim=aim, fire=fire, reload=reload)


class Policy(Protocol):
    """One team's decisions. It may keep state between calls."""

    def act(self, observations: Sequence[Observation]) -> Sequence[Command]:
        """Called once per decision step; one command per observation, in order."""
        ...


class PolicyFactory(Protocol):
    """Builds a policy once per round for one team."""

    def __call__(self, sim_map: SimMap, stage: StageState, seed: int, team: int) -> Policy: ...


def derive_seed(round_seed: int, team: int) -> int:
    """The policy seed for a round and a team; stable across runs and platforms."""
    return int(np.random.SeedSequence([round_seed, team]).generate_state(1, dtype=np.uint64)[0])


Step = Sequence[Observation]


def write_observations(steps: Iterable[Step]) -> bytes:
    """A recorded observation stream as deterministic JSON bytes: one list per decision step."""
    return dumps(
        {"schema_version": SCHEMA_VERSION, "steps": [[o.to_dict() for o in step] for step in steps]},
    )


def read_observations(data: bytes) -> list[list[Observation]]:
    document = _read_document(data, "steps")
    return [
        [Observation.from_dict(o, f"steps[{i}][{j}]") for j, o in enumerate(_list(step, f"steps[{i}]"))]
        for i, step in enumerate(document)
    ]


def write_commands(steps: Iterable[Sequence[Command]]) -> bytes:
    """A command stream as deterministic JSON bytes: one list per decision step."""
    return dumps({"schema_version": SCHEMA_VERSION, "steps": [[c.to_dict() for c in step] for step in steps]})


def read_commands(data: bytes) -> list[list[Command]]:
    document = _read_document(data, "steps")
    return [
        [Command.from_dict(c, f"steps[{i}][{j}]") for j, c in enumerate(_list(step, f"steps[{i}]"))]
        for i, step in enumerate(document)
    ]


def _read_document(data: bytes, key: str) -> list[object]:
    try:
        document = json.loads(data)
    except ValueError as error:
        raise PolicyFormatError(f"not valid JSON: {error}") from error
    d = _mapping(document, "document")
    _check_version(d, "document")
    return _list(d.get(key), key)


def replay(
    factory: PolicyFactory,
    sim_map: SimMap,
    stage: StageState,
    *,
    round_seed: int,
    team: int,
    steps: Sequence[Step],
) -> list[list[Command]]:
    """Build a policy and feed it a recorded stream from round start; the commands per step.

    A command count that differs from the observation count is an error.
    """
    policy = factory(sim_map, stage, derive_seed(round_seed, team), team)
    out: list[list[Command]] = []
    for index, step in enumerate(steps):
        commands = list(policy.act(step))
        if len(commands) != len(step):
            raise PolicyFormatError(f"steps[{index}]: {len(commands)} commands for {len(step)} agents")
        out.append(commands)
    return out


# The batch form: one call per team per decision step over every round of a simulator batch.

Ints = npt.NDArray[np.int64]
Floats = npt.NDArray[np.float64]
Bools = npt.NDArray[np.bool_]


class LoadoutArrays(NamedTuple):
    """The numbers of `LoadoutView`s, one per player along the trailing axis: an `ENGAGEMENT_CLASSES` index,
    rate of fire, effective range, magazine size and explosive count. An unset value is NaN, or -1 for the
    integers; a player with no known kit has every value unset."""

    engagement_class: Any
    rate_of_fire: Any
    effective_range: Any
    magazine: Any
    explosive_count: Any


def loadout_arrays(views: Sequence[LoadoutView | None]) -> LoadoutArrays:
    """The `LoadoutArrays` of one kit per player, as NumPy arrays of the players' length."""

    def number(value: float | None) -> float:
        return np.nan if value is None else value

    return LoadoutArrays(
        engagement_class=np.array(
            [-1 if v is None else ENGAGEMENT_CLASSES.index(v.engagement_class) for v in views], dtype=np.int64
        ),
        rate_of_fire=np.array([number(None if v is None else v.rate_of_fire) for v in views], dtype=np.float64),
        effective_range=np.array([number(None if v is None else v.effective_range) for v in views], dtype=np.float64),
        magazine=np.array([-1 if v is None or v.magazine is None else v.magazine for v in views], dtype=np.int64),
        explosive_count=np.array([-1 if v is None else v.explosive_count for v in views], dtype=np.int64),
    )


class GunCounts(NamedTuple):
    """The `TeamObservations` fields of the same names. A player without a count has an empty gun under reload, so that
    it orders nothing."""

    ammo_estimate: Any
    magazines: Any
    magazine_size: Any
    reloading: Any


def gun_counts(guns: Sequence[Sequence[GunCount | None]]) -> GunCounts:
    """The counts of R x P players. The simulator's count of the rounds includes the one in the chamber."""
    rows = [
        [
            (0, 0, 0, True) if g is None else (g.rounds + g.chambered, g.magazines, g.magazine_size, g.reloading)
            for g in r
        ]
        for r in guns
    ]
    table = np.asarray(rows, dtype=np.int32).reshape(len(rows), -1, 4)
    return GunCounts(table[..., 0].astype(np.float32), table[..., 1], table[..., 2], table[..., 3].astype(np.bool_))


@dataclass(frozen=True)
class TeamStep:
    """One team's observations in every round of a batch at one decision step (R rounds, P players, A agents).

    Row `r`, column `p` is what an `Observation` of player `players[p]` in round `r` holds. A player is
    observed when its round is `active` and it is `alive`; other cells hold no meaning.
    """

    time: float
    players: tuple[int, ...]  # the team's agent ids, ascending
    active: Bools  # R: the round is being played
    alive: Bools  # R x P
    positions: Floats  # R x A x 3, every agent; only the seen enemies' rows are read
    nav_area: Ints  # R x P
    enemies: Bools  # R x P x A: the player sees that agent
    objective_index: Ints  # R: the stage index, or -1 when the stage has no objective
    objective_position: Floats  # R x 3
    captured_fraction: Floats  # R
    contested: Bools  # R
    counterattack: Bools  # R: the observations carry a `counterattack` event
    health: Floats | None = None  # R x P: 0 to 100; None where the batch gives none
    loadout: LoadoutArrays | None = None  # R x P each; None when no player has a known kit
    gun: GunCounts | None = None  # R x P each; None when no player knows the count of its gun
    best_gun: Ints | None = None  # R x P: `gun_to_take`; None when no player's guns are known


@dataclass(frozen=True)
class TeamCommands:
    """The commands of a `TeamStep`, R x P each. Moves are a `PathToArea` area id, or -1 for "stop"."""

    move_area: Ints
    stance: Ints  # index into `STANCES`
    aim_agent: Ints  # -1 for no aim
    fire: Bools
    reload: Bools | None = None  # None: nobody orders a reload

    def command(self, r: int, p: int) -> Command:
        area = int(self.move_area[r, p])
        aim = int(self.aim_agent[r, p])
        return Command(
            move="stop" if area < 0 else PathToArea(area),
            stance=STANCES[int(self.stance[r, p])],
            aim=None if aim < 0 else AimAgent(aim),
            fire=bool(self.fire[r, p]),
            reload=self.reload is not None and bool(self.reload[r, p]),
        )


class TeamPolicy(Protocol):
    """One team's decisions in every round of a batch. It may keep state between calls."""

    def act_batch(self, step: TeamStep) -> TeamCommands:
        """Called once per decision step with the rounds of the batch."""
        ...


def team_step(steps: Sequence[Sequence[Observation]], players: Sequence[int], agents: int) -> TeamStep:
    """The batch form of one decision step: `steps[r]` holds round `r`'s observations, empty when not played.

    Every observation of a step must have the same time. Unseen agents' positions are zero.
    """
    rounds, count = len(steps), len(players)
    column = {player: p for p, player in enumerate(players)}
    alive = np.zeros((rounds, count), dtype=np.bool_)
    positions = np.zeros((rounds, agents, 3), dtype=np.float64)
    nav_area = np.zeros((rounds, count), dtype=np.int64)
    enemies = np.zeros((rounds, count, agents), dtype=np.bool_)
    objective_index = np.full(rounds, -1, dtype=np.int64)
    objective_position = np.zeros((rounds, 3), dtype=np.float64)
    captured = np.zeros(rounds, dtype=np.float64)
    contested = np.zeros(rounds, dtype=np.bool_)
    counter = np.zeros(rounds, dtype=np.bool_)
    views: list[list[LoadoutView | None]] = [[None] * count for _ in steps]
    guns: list[list[GunCount | None]] = [[None] * count for _ in steps]
    takes = np.full((rounds, count), -1, dtype=np.int64)
    listed = any(o.guns is not None for step in steps for o in step)
    times = {o.time for step in steps for o in step}
    if len(times) > 1:
        raise PolicyFormatError("the observations of one step have different times")
    for r, step in enumerate(steps):
        for o in step:
            p = column[o.player]
            alive[r, p] = True
            positions[r, o.player] = o.position
            nav_area[r, p] = o.nav_area
            for c in (*o.enemies, *o.allies):
                positions[r, c.id] = c.position
            for c in o.enemies:
                enemies[r, p, c.id] = True
            if o.objective is not None:
                objective_index[r] = o.objective.index
                objective_position[r] = o.objective.position
                captured[r] = o.objective.captured_fraction
                contested[r] = o.objective.contested
            counter[r] |= any(e.kind == "counterattack" for e in o.events)
            views[r][p] = o.loadout
            guns[r][p] = o.gun
            takes[r, p] = gun_to_take(o.guns or ())
    known = any(v is not None for row in views for v in row)
    rows = [loadout_arrays(row) for row in views]
    return TeamStep(
        time=times.pop() if times else 0.0,
        players=tuple(players),
        active=alive.any(axis=1),
        alive=alive,
        positions=positions,
        nav_area=nav_area,
        enemies=enemies,
        objective_index=objective_index,
        objective_position=objective_position,
        captured_fraction=captured,
        contested=contested,
        counterattack=counter,
        loadout=LoadoutArrays(*(np.stack(field).reshape(rounds, count) for field in zip(*rows, strict=True)))
        if known
        else None,
        gun=gun_counts(guns) if any(g is not None for row in guns for g in row) else None,
        best_gun=takes if listed else None,
    )


def player_squared_distances(step: TeamStep, dtype: npt.DTypeLike | None = None) -> npt.NDArray[Any]:
    """R x P x A: the squared distance from each player to every agent, from the positions as `dtype` (theirs
    by default)."""
    positions = np.asarray(step.positions, dtype=dtype)
    count = len(step.players)
    own = positions[:, list(step.players)] if count else np.zeros((len(step.active), 0, 3), dtype=dtype)
    delta = positions[:, None, :, :] - own[:, :, None, :]
    result: npt.NDArray[Any] = (delta**2).sum(axis=3)
    return result


def nearest_enemy(step: TeamStep) -> Ints:
    """R x P: the id of each player's nearest seen enemy (ties to the lower id), or -1 when it sees none."""
    squared = player_squared_distances(step)
    nearest = np.argmin(np.where(step.enemies, squared, np.inf), axis=2)
    result: Ints = np.where(step.enemies.any(axis=2), nearest, -1).astype(np.int64)
    return result


# The array form of the contract, for policies written as pure JAX functions. Each is a pytree (a
# NamedTuple of arrays) for one team in one round; `jax.vmap` adds a leading rounds axis. A policy is a
# function `(TeamObservations, state, params, key) -> (TeamOrders, state)`, where the state and the params
# are pytrees the policy defines and the key is a JAX PRNG key, its only source of randomness. Params from a
# checkpoint replace the scripted ones with no code change, as long as they have the same pytree structure.


# The kinds of event the array form carries, by index, and how many of an agent's latest it keeps: the
# one place both are set. They match the `Event.kind` strings of the one-round `Observation`.
EVENT_KINDS: Final = ("counterattack",)
EVENT_HISTORY: Final = 4


# Units ahead of its eye along its view within which a wall makes a stock bot look elsewhere
# (`CINSBotBody::CheckBadViewTarget`, `jaxstock.VIEW_STILL`).
VIEW_AHEAD: Final = 76.0


class StockFacts(NamedTuple):
    """What the engine tells its own bots and never a policy of ours: P players of the team, A agents. Only a team of
    stock bots (`mapgen.sim.climbs.movement_of`) gets it."""

    agent_alive: Any  # A
    agent_eyes: Any  # A x 3: where each agent's eyes are
    agent_area: Any  # A: the nav area id each agent is in
    health: Any  # P: the exact health
    shot_time: Any  # A: when the agent last fired, -inf before its first shot
    shot_target: Any  # A: the agent it fired at then, or -1
    gun_range: Any  # A: units within which a bot hears its gun without a silencer
    gun_silenced: Any  # A
    agent_ahead: Any  # P x A: whether the agent stands in the player's view cone
    # P x A: whether the player would see the agent if it looked there (`CINSBotVision::IsAbleToSee` without the test of
    # the field of view), so no wall, smoke or plant is between.
    agent_open: Any
    sees_teammate: Any  # P x P: the player (row) sees the teammate
    agent_light: Any  # A: the light of the nav area each agent is in, as the nav file gives it, 0 to 1
    agent_stance: Any  # A: the stance each agent is hit in, an index into `STANCES`
    agent_body: Any  # A: the yaw each agent's body faces, radians (`mapgen.sim.explosive_use.body_behind`);
    # NaN: it faces who aims at it
    lit_time: Any  # P: when the player last noticed an enemy's weapon light or laser, below 0 before the first
    lit_user: Any  # P: the agent whose light that was, or -1
    kit_class: Any  # P: the class of the player's kit (`mapgen.sim.live_classes.names`), -1 without drawn kits
    gun_suppresses: Any  # A: the hip-fire range of a gun a bot fires at a lost enemy's place, NaN for any other gun
    # P x (`DANGERS` * A): each agent's last grenade, then its charges, while they lie on the ground.
    danger_seen: Any  # whether the player has a line to it and it lies in the view cone
    danger_away: Any  # the units to it as a share of its damage radius
    flashed: Any = None  # P: a flash stops the player; None in a world without flashbangs
    # P: the move order that ends the player's walk where it stands: none (-1) for a player that a motor moves, which
    # else goes on to the centre of its area, and that area for any other player, which walks on with -1.
    halt: Any = None
    # The key of the round, which gives the time on the server's clock when it began
    # (`mapgen.sim.jaxstock.server_clock`); None: 0 s.
    round_key: Any = None
    # P x 2: the yaw and pitch in degrees each player looks along without the kick of its gun, NaN for a player that no
    # motor turns; and P: the kick of its gun that its bullets follow, degrees up.
    view: Any = None
    aim_punch: Any = None
    # P: how many degrees up the view kicks of the last step turn a bot that does not turn its view back.
    view_climb: Any = None
    # P: something lies close ahead of the player's eye along its view (`jaxstock.VIEW_AHEAD`); None: nothing does.
    view_walled: Any = None
    # A x 3: the hip-fire, the desired and the longest range of a bot with the agent's gun
    # (`mapgen.sim.fireperception.BOT_ATTACK_RANGES`); None: those of a rifle for controlled fire.
    gun_attacks: Any = None
    # A x 4: how a bot with the agent's gun moves in an attack (`mapgen.sim.fireperception.BOT_ATTACK_MOVES`); None: as
    # with a rifle for controlled fire.
    gun_moves: Any = None
    # P: the units of walk left to the goal the player had at the last decision, NaN without one; None: not known.
    path_left: Any = None
    # P: the player's walk goes from its area to the next with a jump; None: not known.
    leaps: Any = None
    # A: how often each agent has respawned in the round; None where nobody does.
    agent_spawns: Any = None
    # A: whether each agent sprints now, and whether it stands in the spawn zone of its team; None: nobody does.
    agent_sprints: Any = None
    agent_home: Any = None
    # P: the enemy whose shot or knife killed the player, -1 for a living one and one that died of something else;
    # None: not known.
    killed_by: Any = None
    # A: the nav's light at the very place where each agent is (`mapgen.sim.silhouettes.light_at`); None: `agent_light`.
    agent_shade: Any = None
    # What stops a thing that flies (`mapgen.sim.sightfield.solid_grid_of`); None on a map without walls.
    walls: Any = None


class TeamObservations(NamedTuple):
    """`TeamStep` for one round (P players, A agents), as arrays a JAX function takes."""

    time: Any  # scalar, game seconds
    players: Any  # P: the team's agent ids, ascending
    active: Any  # scalar bool: the round is being played
    alive: Any  # P
    positions: Any  # A x 3, every agent; only the seen enemies' rows and the team's own are read
    nav_area: Any  # P
    enemies: Any  # P x A: the player sees that agent
    squared_distance: Any  # P x A: the squared distance from the player to that agent, as `positions` give it
    objective_index: Any  # scalar: the stage index, or -1 when the stage has no objective
    counterattack: Any  # scalar bool
    # P: the rounds each player believes are in its gun (a noisy count, never the true one), and the
    # magazines it carries; None where the simulator has no guns.
    ammo_estimate: Any = None
    magazines: Any = None
    # P each: the rounds a full magazine of the gun in hand holds, and whether a reload is under way, for the rule by
    # which a scripted bot orders its reloads (`mapgen.sim.jaxmotor.scripted_reload`);
    # None where the simulator has no guns.
    magazine_size: Any = None
    reloading: Any = None
    # P: the player waits for its gun's rack after a spawn or a resupply; None: nobody does.
    racking: Any = None
    # P each, None where no bot carries a second weapon: the place in its gun list of the gun to take in a fight
    # (`mapgen.sim.jaxguns.best_gun`), the reach of the knife in its hand (0 with a gun), and A: every agent's nav area,
    # of which only the seen enemies' are read.
    best_gun: Any = None
    swing_reach: Any = None
    agent_area: Any = None
    # P: each player's own suppression level, 0 to 100; None where suppression is off.
    suppression: Any = None
    # P x `EVENT_HISTORY`, newest first: what each player recently observed, as the one-round `Observation`'s
    # `events` list it. A kind is an `EVENT_KINDS` index, or -1 in an empty slot; the time is game seconds;
    # the position is NaN where the event has none; the source is the agent it came from, or -1.
    event_kind: Any = None
    event_time: Any = None
    event_position: Any = None  # P x EVENT_HISTORY x 3
    event_source: Any = None
    # P: each player's health, 0 to 100 (a blast lowers it, a spawn fills it); None where it is not given.
    health: Any = None
    # P each: the players' kits; None where the simulator gives no kit.
    loadout: LoadoutArrays | None = None
    # P x len(`mapgen.sim.explosive_use.KINDS`): the explosives each player holds now, by kind; None where the
    # simulator has no explosives hook.
    explosives: Any = None
    # What each player perceives of gunfire (`mapgen.sim.fireperception`); None where the simulator gives none.
    # P x `SLOTS`, newest first: shots heard (game seconds, a noisy bearing in degrees and a noisy distance),
    # and fire seen (time, a `SEEN_KINDS` index or -1, the impact position, P x SLOTS x 3). NaN marks an empty slot.
    heard_time: Any = None
    heard_yaw: Any = None
    heard_distance: Any = None
    seen_fire_time: Any = None
    seen_fire_kind: Any = None
    seen_fire_position: Any = None
    # What each player sees of its teammates under fire, P x P (player, teammate); None where suppression is
    # off. The teammate's suppression level now, 0 to 100, NaN when the player does not see it (and for
    # itself); and P x P x `mapgen.sim.fireperception.SLOTS`, newest first, the times of the teammate's hits
    # the player saw in the last `RECENT_SECONDS`, NaN in an empty slot. "Sees" is the enemy sight test.
    teammate_suppression: Any = None
    teammate_hit_time: Any = None
    # P: the player began a new life since the last decision, also when no decision saw it dead (`new_lives`). None: the
    # caller does not say, and only `alive` shows a death.
    respawned: Any = None
    # What the engine tells its own bots; None for every other team.
    stock: StockFacts | None = None
    # P: the player's charge (C4, IED) lies and is not set off, and P x 3: where. None without charges.
    own_charge: Any = None
    own_charge_at: Any = None


def new_lives(observations: TeamObservations) -> Any:
    """P: the players whose memory a scripted policy clears: the dead, once a teammate lives, and those that began a
    new life since the last decision."""
    gone = ~observations.alive & (observations.alive & observations.active).any()
    return gone if observations.respawned is None else gone | observations.respawned


class TeamOrders(NamedTuple):
    """`TeamCommands` for one round, P each: a `PathToArea` area id or -1 for "stop", a `STANCES` index, the aimed
    agent or -1, and fire. `reload` (bool), `throw_kind` (an index into `mapgen.sim.explosive_use.KINDS` or -1)
    and `throw_area` (a nav area id or -1) are the optional requests of a learned policy. Where a policy leaves
    `reload` `None`, `JaxPolicies` orders the reloads of a scripted bot (`mapgen.sim.jaxmotor.scripted_reload`).
    With no throw its throws come from the explosive command table. `aim_group` (an index into
    `mapgen.sim.bullet_damage.HIT_GROUPS`) is the part of the target a learned policy aims at; with the
    bullet-damage switch on, `None` keeps the chest. `switch_to` is the place in its gun list of
    the gun it asks for (`mapgen.sim.jaxbatch.JaxEngagement`); -1 and `None` keep the gun in hand. `hurry_over` is
    the distance to its goal in units beyond which an agent sprints there; `None` asks for no sprint. Only a stock-bot
    policy sets it. `detonate` (bool) asks to set off the agent's lying charge, `plant` holds the plant button of
    its charge down and `take_back` presses use on its lying charge; `None` asks for none."""

    move_area: Any
    stance: Any
    aim_agent: Any
    fire: Any
    reload: Any = None
    throw_kind: Any = None
    throw_area: Any = None
    # P x 4: the point that a throw or a launcher round goes at, and the seconds a grenade flies there, NaN for the
    # middle of `throw_area` with the flight of the landing table. Only a stock-bot policy sets it.
    throw_at: Any = None
    aim_group: Any = None
    # P x 2: how many degrees (yaw, pitch) the aim is off, where the policy decides that (a stock bot's); `None` leaves
    # it to the motor's own draw.
    aim_error: Any = None
    # P x `jaxmotor.HEAD_TICKS` x 2: how that changes within the step (`jaxmotor.IntentArrays.aim_path`). Only a
    # stock-bot policy sets it.
    aim_path: Any = None
    # P: it keeps its sights down whatever it does (`jaxmotor.IntentArrays.hip`). Only a stock-bot policy sets it.
    hip: Any = None
    # P: how fast the head turns at most, degrees a second (`mapgen.sim.jaxmotor.bot_head_limit`). Only a stock-bot
    # policy sets it; `None`: as fast as a person's.
    turn_rate: Any = None
    switch_to: Any = None
    hurry_over: Any = None
    # P: the kind of path a bot asks for on its way (`mapgen.sim.botpath`); None: the shortest walk. Only a stock-bot
    # policy sets it.
    route_kind: Any = None
    # P: the part of the pitch of its view kick that each bot gets (`mapgen.sim.level0recoil.BOT_VIEW_KICK`). Only a
    # stock-bot policy sets it.
    view_kick: Any = None
    detonate: Any = None
    # P x 4: 1 and the place on the ground the head turns to while the bot aims at nobody, or 0. Only a stock-bot policy
    # sets it.
    look: Any = None
    # P x 3, NaN for none: a place the bot fires at with no enemy there. Only a stock-bot policy sets it.
    suppress_at: Any = None
    plant: Any = None
    take_back: Any = None
    # P: the game kills this bot of its own and brings it back at once (`mapgen.sim.jaxstock`, the idle time). Only a
    # stock-bot policy sets it.
    suicide: Any = None


def team_observations(step: TeamStep) -> TeamObservations:
    """The array form of a batch step, with a leading rounds axis (R)."""
    rounds = len(step.active)
    return TeamObservations(
        time=np.full(rounds, step.time, dtype=np.float32),
        players=np.broadcast_to(np.asarray(step.players, dtype=np.int32), (rounds, len(step.players))),
        active=np.asarray(step.active, dtype=np.bool_),
        alive=np.asarray(step.alive, dtype=np.bool_),
        positions=np.asarray(step.positions, dtype=np.float32),
        nav_area=np.asarray(step.nav_area, dtype=np.int32),
        enemies=np.asarray(step.enemies, dtype=np.bool_),
        squared_distance=player_squared_distances(step, np.float32),
        objective_index=np.asarray(step.objective_index, dtype=np.int32),
        counterattack=np.asarray(step.counterattack, dtype=np.bool_),
        health=None if step.health is None else np.asarray(step.health, dtype=np.float32),
        loadout=None if step.loadout is None else device_loadout(step.loadout),
        **({} if step.gun is None else step.gun._asdict()),
        **({} if step.best_gun is None else _arms(step.best_gun, step.positions.shape[1])),
    )


def _arms(best_gun: Ints, agents: int) -> dict[str, Any]:
    """What a scripted bot reads of its weapons (`mapgen.sim.jaxmotor.armed_orders`). No knife is listed among the guns,
    so none is in the hands, and nobody reads the areas of a run at an enemy with one."""
    return {
        "best_gun": np.asarray(best_gun, dtype=np.int32),
        "swing_reach": np.zeros(best_gun.shape, dtype=np.float32),
        "agent_area": np.zeros((len(best_gun), agents), dtype=np.int32),
    }


def device_loadout(arrays: LoadoutArrays) -> LoadoutArrays:
    """`arrays` in the dtypes of the array form: 32-bit floats and integers."""
    return LoadoutArrays(
        engagement_class=np.asarray(arrays.engagement_class, dtype=np.int32),
        rate_of_fire=np.asarray(arrays.rate_of_fire, dtype=np.float32),
        effective_range=np.asarray(arrays.effective_range, dtype=np.float32),
        magazine=np.asarray(arrays.magazine, dtype=np.int32),
        explosive_count=np.asarray(arrays.explosive_count, dtype=np.int32),
    )


def team_commands(orders: TeamOrders) -> TeamCommands:
    """The batch commands of array orders with a leading rounds axis."""
    return TeamCommands(
        move_area=np.asarray(orders.move_area, dtype=np.int64),
        stance=np.asarray(orders.stance, dtype=np.int64),
        aim_agent=np.asarray(orders.aim_agent, dtype=np.int64),
        fire=np.asarray(orders.fire, dtype=np.bool_),
        reload=None if orders.reload is None else np.asarray(orders.reload, dtype=np.bool_),
    )
