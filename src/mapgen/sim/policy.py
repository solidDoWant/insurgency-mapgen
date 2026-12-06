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

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final, NamedTuple, Protocol

import numpy as np
import numpy.typing as npt

from mapgen.analyze.output import dumps
from mapgen.sim.map import SimMap

SCHEMA_VERSION = 2

# Game seconds between two calls of a policy.
DECISION_STEP = 0.1

Vec3 = tuple[float, float, float]

STANCES = ("stand", "crouch", "prone")
# Eight compass directions on the map plane (+x is east, +y is north), or stop.
DIRECTIONS = ("stop", "n", "ne", "e", "se", "s", "sw", "w", "nw")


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
        }

    @classmethod
    def from_dict(cls, data: object, where: str = "command") -> "Command":
        d = _mapping(data, where)
        _check_version(d, where)
        fire = d.get("fire")
        if not isinstance(fire, bool):
            raise PolicyFormatError(f"{where}.fire: expected a boolean")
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
        return cls(move=move, stance=_str(d.get("stance"), f"{where}.stance"), aim=aim, fire=fire)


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


@dataclass(frozen=True)
class TeamCommands:
    """The commands of a `TeamStep`, R x P each. Moves are a `PathToArea` area id, or -1 for "stop"."""

    move_area: Ints
    stance: Ints  # index into `STANCES`
    aim_agent: Ints  # -1 for no aim
    fire: Bools

    def command(self, r: int, p: int) -> Command:
        area = int(self.move_area[r, p])
        aim = int(self.aim_agent[r, p])
        return Command(
            move="stop" if area < 0 else PathToArea(area),
            stance=STANCES[int(self.stance[r, p])],
            aim=None if aim < 0 else AimAgent(aim),
            fire=bool(self.fire[r, p]),
        )


class TeamPolicy(Protocol):
    """One team's decisions in every round of a batch. It may keep state between calls."""

    def act_batch(self, step: TeamStep) -> TeamCommands:
        """Called once per decision step with the rounds of the batch."""
        ...


class TeamPolicyFactory(Protocol):
    """A `PolicyFactory` that also builds the batch form, one per team, from the per-round seeds."""

    def __call__(self, sim_map: SimMap, stage: StageState, seed: int, team: int) -> Policy: ...

    def batch(self, sim_map: SimMap, stage: StageState, seeds: Sequence[int], team: int) -> TeamPolicy: ...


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
    # P x `EVENT_HISTORY`, newest first: what each player recently observed, as the one-round `Observation`'s
    # `events` list it. A kind is an `EVENT_KINDS` index, or -1 in an empty slot; the time is game seconds;
    # the position is NaN where the event has none; the source is the agent it came from, or -1.
    event_kind: Any = None
    event_time: Any = None
    event_position: Any = None  # P x EVENT_HISTORY x 3
    event_source: Any = None
    # P: each player's health, 0 to 100 (a blast lowers it, a spawn fills it); None where it is not given.
    health: Any = None


class TeamOrders(NamedTuple):
    """`TeamCommands` for one round, P each: a `PathToArea` area id or -1 for "stop", a `STANCES` index,
    the aimed agent or -1, and fire. `reload` (bool), `throw_kind` (an index into
    `mapgen.sim.explosive_use.KINDS` or -1) and `throw_area` (a nav area id or -1) are the optional requests
    of a learned policy. A policy that leaves them `None` is scripted: its guns reload on their own and
    its throws come from the explosive command table."""

    move_area: Any
    stance: Any
    aim_agent: Any
    fire: Any
    reload: Any = None
    throw_kind: Any = None
    throw_area: Any = None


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
    )


def team_commands(orders: TeamOrders) -> TeamCommands:
    """The batch commands of array orders with a leading rounds axis."""
    return TeamCommands(
        move_area=np.asarray(orders.move_area, dtype=np.int64),
        stance=np.asarray(orders.stance, dtype=np.int64),
        aim_agent=np.asarray(orders.aim_agent, dtype=np.int64),
        fire=np.asarray(orders.fire, dtype=np.bool_),
    )
