"""The wire protocol between the `mapgen_puppet` SourceMod plugin and the puppet brain.

The plugin is an HTTP client (the sm-ripext extension) and the brain an HTTP
server on 127.0.0.1 in the round server's pod. Every 0.1 game seconds the
plugin POSTs one request with the observations of all its puppets, and the
brain answers with one command per puppet. `docs/dev/puppet-protocol.md`
describes both documents.

The wire format differs from `mapgen.sim.policy` in two places, both because
SourceMod cannot read the nav mesh: a wire observation has no `nav_area` (the
brain finds it from the position), and a wire move is a direction, "stop" or a
world point (the brain turns a policy's "path to area" into the next waypoint
on the nav graph). Everything else is the policy's own JSON.

A command may also carry a level-0 intent (`mapgen.sim.intent`), which the plugin then
carries out every tick instead of the command. A wire intent has no nav area either:
the brain sends `move_point` (the next waypoint) and leaves `move_to` empty, and it
adds the aim error it drew for the intent's aim target (`aim_error`, yaw and pitch
in degrees). The command fields stay, so a plugin without intents still runs.

A request may carry the planted charge of a cache (`charge`): the cache's position and
the radius of its blast, from the director's fuse. The brain then sends the Security
puppets out of that radius until the charge is gone from the requests.

A request may also carry the state of the doors and windows (`doors`), each named by its
`hammerid` key or, when the entity has none, by its index in the BSP entity lump (`lump`). The
brain decides from these states when to press use and when to wait; a command with `use` set asks
the plugin to press the use key. The first answer of a round may list the entities that have no
`hammerid` (`door_map`: lump index and origin), so the plugin can find their edicts once.
"""

import json
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import asdict, dataclass, fields, replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Lock, Thread

import networkx as nx

from mapgen.analyze.output import dumps
from mapgen.build.puppet_throw import THROW_STATES, ThrowArc, WireThrow
from mapgen.sim.intent import Intent
from mapgen.sim.policy import (
    DIRECTIONS,
    STANCES,
    AimAgent,
    AimPoint,
    Command,
    Observation,
    PathToArea,
    PolicyFormatError,
    Shot,
    Sound,
    Vec3,
)
from mapgen.sim.policy import (
    SCHEMA_VERSION as POLICY_SCHEMA_VERSION,
)
from mapgen.sim.settings import DEFAULT_KNOBS

# 2: a request says which level-0 skill knobs the plugin plays (`skill`).
WIRE_SCHEMA_VERSION = 2
# The states a door or a window reports. A window is `closed` until it is `broken`.
DOOR_STATES = ("closed", "opening", "open", "closing", "broken")
# The path the plugin POSTs to.
STEP_PATH = "/step"
# The teams a puppet can be on: Security and Insurgents.
TEAMS = (2, 3)
# Larger request bodies are refused; 64 puppets with full contact lists fit well inside it.
MAX_REQUEST_BYTES = 1 << 20


@dataclass(frozen=True)
class PlantedCharge:
    """A charge planted at a cache that has not gone off yet."""

    position: Vec3  # the cache's origin
    radius: float  # units around it that the puppets clear before the blast


@dataclass(frozen=True)
class DoorReport:
    """The state of one door or window, named by its `hammerid` or by its lump index."""

    state: str  # one of `DOOR_STATES`
    hammerid: int | None = None
    lump: int | None = None


@dataclass(frozen=True)
class DoorMapEntry:
    """A door or window that has no `hammerid`: its lump index and origin, for the plugin to find its edict."""

    lump: int
    origin: Vec3


@dataclass(frozen=True)
class TeamMember:
    """One client of the puppets' team, puppet or human, living or dead."""

    id: int  # the user id, as in the observations and contact lists
    puppet: bool
    alive: bool
    health: int  # 0 when dead
    position: Vec3  # the feet; of a dead client, where it died or was last seen alive


@dataclass(frozen=True)
class PluginSkill:
    """The level-0 skill knobs that the plugin itself plays for every puppet, in the simulator's names and units
    (`mapgen.sim.level0io.SKILLS`). A level-0 network reads them as part of its input, so they come from the plugin that
    enforces them. The brain plays the others and knows them: the aim spread and the habits."""

    reaction_time: float = DEFAULT_KNOBS.reaction_time
    tracking_lag: float = DEFAULT_KNOBS.tracking_lag
    turn_rate: float = DEFAULT_KNOBS.turn_rate


@dataclass(frozen=True)
class PuppetStep:
    """One decision step as the plugin reports it."""

    team: int  # the request's team: the team of every observation that names none
    time: float  # game seconds since round start
    observations: tuple[Observation, ...]
    # The team of each observation, in order. Empty means every observation is of `team`.
    observation_teams: tuple[int, ...] = ()
    charge: PlantedCharge | None = None
    doors: tuple[DoorReport, ...] = ()
    # What each observation's puppet does with its throw (`THROW_STATES`), None for no throw. Empty: nobody throws.
    throw_states: tuple[str | None, ...] = ()
    # The seconds each observation's puppet has held its pulled pin (`held`), None for none. Empty: nobody holds.
    throw_held: tuple[float | None, ...] = ()
    skill: PluginSkill = PluginSkill()
    # Whether the round runs: false in the freeze before it and after its end. None from a plugin that does not say.
    running: bool | None = None
    # The puppets' team by client index. None from a plugin that does not report it.
    team_members: tuple[TeamMember, ...] | None = None

    def team_of(self, index: int) -> int:
        """The team (2 or 3) of the puppet that observation `index` belongs to."""
        return self.observation_teams[index] if self.observation_teams else self.team


@dataclass(frozen=True)
class WireCommand:
    """One puppet's command as the plugin reads it."""

    player: int  # the puppet's user id
    move: str | Vec3  # one of `DIRECTIONS`, or a world point to steer to
    stance: str
    aim: AimAgent | AimPoint | None
    fire: bool
    intent: Intent | None = None  # the level-0 intent the plugin runs every tick, when given
    # Degrees of yaw and pitch added to the aim: the intent's when there is one, else the command's.
    aim_error: tuple[float, float] = (0.0, 0.0)
    use: bool = False  # press the use key this tick
    reload: bool = False  # press reload once; with an intent the plugin reads the intent's own `reload`
    throw: WireThrow | None = None  # throw this grenade; the plugin takes the first arc with nothing in its way


def _load(data: bytes, where: str) -> Mapping[str, object]:
    try:
        document = json.loads(data)
    except ValueError as error:
        raise PolicyFormatError(f"{where}: not valid JSON: {error}") from error
    if not isinstance(document, Mapping):
        raise PolicyFormatError(f"{where}: expected an object")
    if document.get("schema_version") != WIRE_SCHEMA_VERSION:
        raise PolicyFormatError(
            f"{where}: schema_version must be {WIRE_SCHEMA_VERSION}, not {document.get('schema_version')!r}: the "
            "plugin mapgen_puppet and the brain are from different versions, build both from the same commit"
        )
    return document


def _list(value: object, where: str) -> list[object]:
    if not isinstance(value, list):
        raise PolicyFormatError(f"{where}: expected a list")
    return value


def _number(value: object, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise PolicyFormatError(f"{where}: expected a number")
    return float(value)


def _int(value: object, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise PolicyFormatError(f"{where}: expected an integer")
    return value


def _vec(value: object, where: str) -> Vec3:
    items = _list(value, where)
    if len(items) != 3:
        raise PolicyFormatError(f"{where}: expected three numbers")
    x, y, z = (_number(item, where) for item in items)
    return (x, y, z)


def read_request(data: bytes, locate_area: Callable[[Vec3], int]) -> PuppetStep:
    """Parse a plugin request into policy observations; `locate_area` gives the nav area of a position."""
    document = _load(data, "request")
    team = _int(document.get("team"), "request.team")
    sounds = _read_sounds(document.get("sounds"), "request.sounds")
    observations = []
    teams = []
    throws: list[str | None] = []
    held: list[float | None] = []
    for i, raw in enumerate(_list(document.get("observations"), "request.observations")):
        where = f"request.observations[{i}]"
        if not isinstance(raw, Mapping):
            raise PolicyFormatError(f"{where}: expected an object")
        if "nav_area" in raw:
            raise PolicyFormatError(f"{where}: the plugin sends no nav_area")
        position = _vec(raw.get("position"), f"{where}.position")
        own_team = _int(raw["team"], f"{where}.team") if "team" in raw else team
        if own_team not in TEAMS:
            raise PolicyFormatError(f"{where}.team: expected one of {TEAMS}")
        teams.append(own_team)
        throw = raw.get("throw")
        if throw is not None and throw not in THROW_STATES:
            raise PolicyFormatError(f"{where}.throw: expected one of {THROW_STATES}")
        throws.append(None if throw is None else str(throw))
        held.append(None if raw.get("held") is None else _number(raw.get("held"), f"{where}.held"))
        full = {**raw, "nav_area": locate_area(position), "schema_version": POLICY_SCHEMA_VERSION}
        heard = None if sounds is None else tuple(s for s in sounds if s.team != own_team)
        observations.append(replace(Observation.from_dict(full, where), sounds=heard))
    running = document.get("running")
    if running is not None and not isinstance(running, bool):
        raise PolicyFormatError("request.running: expected true or false")
    return PuppetStep(
        team=team,
        time=_number(document.get("time"), "request.time"),
        observations=tuple(observations),
        observation_teams=tuple(teams) if any(t != team for t in teams) else (),
        charge=_read_charge(document.get("charge"), "request.charge"),
        doors=_read_doors(document.get("doors", []), "request.doors"),
        throw_states=tuple(throws) if any(throws) else (),
        throw_held=tuple(held) if any(h is not None for h in held) else (),
        skill=_read_skill(document.get("skill"), "request.skill"),
        running=running,
        team_members=_read_team_members(document.get("team_members"), "request.team_members"),
    )


def _read_team_members(raw: object, where: str) -> tuple[TeamMember, ...] | None:
    if raw is None:
        return None
    members = []
    for i, item in enumerate(_list(raw, where)):
        at = f"{where}[{i}]"
        if not isinstance(item, Mapping):
            raise PolicyFormatError(f"{at}: expected an object")
        members.append(
            TeamMember(
                id=_int(item.get("id"), f"{at}.id"),
                puppet=_read_flag(item, "puppet", at, required=True),
                alive=_read_flag(item, "alive", at, required=True),
                health=_int(item.get("health"), f"{at}.health"),
                position=_vec(item.get("position"), f"{at}.position"),
            )
        )
    return tuple(members)


def _read_skill(raw: object, where: str) -> PluginSkill:
    names = [f.name for f in fields(PluginSkill)]
    if not isinstance(raw, Mapping) or set(raw) != set(names):
        raise PolicyFormatError(f"{where}: expected an object with {names}")
    values = {name: _number(raw[name], f"{where}.{name}") for name in names}
    if min(values.values()) < 0.0 or values["turn_rate"] <= 0.0:
        raise PolicyFormatError(f"{where}: expected times of at least 0 and a positive turn_rate")
    return PluginSkill(**values)


def _read_doors(raw: object, where: str) -> tuple[DoorReport, ...]:
    reports = []
    for i, item in enumerate(_list(raw, where)):
        here = f"{where}[{i}]"
        if not isinstance(item, Mapping):
            raise PolicyFormatError(f"{here}: expected an object")
        hammerid = _int(item["hammerid"], f"{here}.hammerid") if "hammerid" in item else None
        lump = _int(item["lump"], f"{here}.lump") if "lump" in item else None
        if hammerid is None and lump is None:
            raise PolicyFormatError(f"{here}: expected `hammerid` or `lump`")
        state = item.get("state")
        if state not in DOOR_STATES:
            raise PolicyFormatError(f"{here}.state: expected one of {DOOR_STATES}")
        reports.append(DoorReport(str(state), hammerid, lump))
    return tuple(reports)


def _read_sounds(raw: object, where: str) -> tuple[Sound, ...] | None:
    """What the players do that can be heard; None from a plugin that reports no sounds."""
    if raw is None:
        return None
    sounds = []
    for i, item in enumerate(_list(raw, where)):
        at = f"{where}[{i}]"
        if not isinstance(item, Mapping):
            raise PolicyFormatError(f"{at}: expected an object")
        team = _int(item.get("team"), f"{at}.team")
        if team not in TEAMS:
            raise PolicyFormatError(f"{at}.team: expected one of {TEAMS}")
        shot = item.get("shot")
        if shot is not None:
            if not isinstance(shot, Mapping) or not isinstance(shot.get("weapon"), str):
                raise PolicyFormatError(f"{at}.shot: expected an object with a weapon")
            shot = Shot(
                weapon=str(shot["weapon"]),
                age=_number(shot.get("age"), f"{at}.shot.age"),
                new=_read_flag(shot, "new", f"{at}.shot", required=True),
                silenced=_read_flag(shot, "silenced", f"{at}.shot", required=True),
            )
        sounds.append(
            Sound(team, _vec(item.get("position"), f"{at}.position"), _number(item.get("speed"), f"{at}.speed"), shot)
        )
    return tuple(sounds)


def _read_charge(raw: object, where: str) -> PlantedCharge | None:
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise PolicyFormatError(f"{where}: expected null or an object")
    radius = _number(raw.get("radius"), f"{where}.radius")
    if not radius > 0.0:
        raise PolicyFormatError(f"{where}.radius: expected a positive number")
    return PlantedCharge(position=_vec(raw.get("position"), f"{where}.position"), radius=radius)


def write_request(step: PuppetStep) -> bytes:
    """A request as the plugin sends it; the stand-in plugin of tests uses it."""
    observations = []
    for i, observation in enumerate(step.observations):
        d = observation.to_dict()
        del d["nav_area"]
        del d["schema_version"]
        if step.team_of(i) != step.team:
            d["team"] = step.team_of(i)
        if step.throw_states and step.throw_states[i] is not None:
            d["throw"] = step.throw_states[i]
        if step.throw_held and step.throw_held[i] is not None:
            d["held"] = step.throw_held[i]
        observations.append(d)
    document: dict[str, object] = {
        "observations": observations,
        "schema_version": WIRE_SCHEMA_VERSION,
        "skill": asdict(step.skill),
        "team": step.team,
        "time": step.time,
    }
    told = [o.sounds for o in step.observations if o.sounds is not None]
    if told:
        document["sounds"] = [
            {k: v for k, v in asdict(sound).items() if v is not None}
            for sound in dict.fromkeys(sound for sounds in told for sound in sounds)
        ]
    if step.running is not None:
        document["running"] = step.running
    if step.team_members is not None:
        document["team_members"] = [asdict(member) for member in step.team_members]
    if step.charge is not None:
        document["charge"] = {"position": list(step.charge.position), "radius": step.charge.radius}
    if step.doors:
        document["doors"] = [
            {
                **({} if d.hammerid is None else {"hammerid": d.hammerid}),
                **({} if d.lump is None else {"lump": d.lump}),
                "state": d.state,
            }
            for d in step.doors
        ]
    return dumps(document)


def to_wire(player: int, command: Command, waypoint: Callable[[int, PathToArea], Vec3]) -> WireCommand:
    """The wire form of a policy command; `waypoint(player, path)` gives the next point toward the area."""
    move: str | Vec3 = command.move if isinstance(command.move, str) else waypoint(player, command.move)
    return WireCommand(player, move, command.stance, command.aim, command.fire, reload=command.reload)


def write_response(
    commands: Sequence[WireCommand],
    door_map: Sequence[DoorMapEntry] = (),
    launchers: Sequence[str] = (),
    throwables: Mapping[str, Sequence[str]] | None = None,
    charges: Sequence[str] = (),
    *,
    rounds: Mapping[str, Sequence[str]] | None = None,
) -> bytes:
    """The brain's answer to one request, as deterministic JSON bytes. `launchers`: the classnames of the theater's
    launchers, and `throwables`: those of its throwables by kind. `charges`: those of its charges out of the
    hand. `rounds`: the launchers by what they fire (`puppet_throw.launcher_rounds`). The plugin has no list of its
    own."""
    out = []
    for c in commands:
        aim: object = None
        if isinstance(c.aim, AimAgent):
            aim = {"agent": c.aim.agent}
        elif isinstance(c.aim, AimPoint):
            aim = {"point": list(c.aim.point)}
        move: object = c.move if isinstance(c.move, str) else {"point": list(c.move)}
        command: dict[str, object] = {"aim": aim, "fire": c.fire, "move": move, "player": c.player, "stance": c.stance}
        if c.intent is not None:
            if c.intent.move_to is not None:
                raise PolicyFormatError(f"command for {c.player}: a wire intent has no move_to")
            command["intent"] = {**c.intent.to_dict(), "aim_error": list(c.aim_error)}
        elif c.aim is not None:
            command["aim_error"] = list(c.aim_error)
        if c.use:
            command["use"] = True
        if c.reload:
            command["reload"] = True
        if c.throw is not None:
            command["throw"] = c.throw.to_dict()
        out.append(command)
    document: dict[str, object] = {"commands": out, "schema_version": WIRE_SCHEMA_VERSION}
    if door_map:
        document["door_map"] = [{"lump": e.lump, "origin": list(e.origin)} for e in door_map]
    kinds = {kind: list(names) for kind, names in (throwables or {}).items()}
    named = {"launchers": list(launchers), "throwables": kinds, "charges": list(charges)}
    named.update({key: list(names) for key, names in (rounds or {}).items()})
    document.update({key: names for key, names in named.items() if names})
    return dumps(document)


def read_door_map(data: bytes) -> list[DoorMapEntry]:
    """The `door_map` of a brain answer; empty when the answer has none."""
    document = _load(data, "response")
    entries = []
    for i, raw in enumerate(_list(document.get("door_map", []), "response.door_map")):
        where = f"response.door_map[{i}]"
        if not isinstance(raw, Mapping):
            raise PolicyFormatError(f"{where}: expected an object")
        entries.append(DoorMapEntry(_int(raw.get("lump"), f"{where}.lump"), _vec(raw.get("origin"), f"{where}.origin")))
    return entries


def read_response(data: bytes) -> list[WireCommand]:
    """Parse a brain answer by the rules the plugin applies; anything the plugin would refuse raises."""
    document = _load(data, "response")
    commands = []
    for i, raw in enumerate(_list(document.get("commands"), "response.commands")):
        where = f"response.commands[{i}]"
        if not isinstance(raw, Mapping):
            raise PolicyFormatError(f"{where}: expected an object")
        raw_move = raw.get("move")
        move: str | Vec3
        if isinstance(raw_move, str):
            if raw_move not in DIRECTIONS:
                raise PolicyFormatError(f"{where}.move: {raw_move!r} is not one of {DIRECTIONS}")
            move = raw_move
        elif isinstance(raw_move, Mapping) and set(raw_move) == {"point"}:
            move = _vec(raw_move["point"], f"{where}.move.point")
        else:
            raise PolicyFormatError(f"{where}.move: expected a direction or an object with only `point`")
        stance = raw.get("stance")
        if stance not in STANCES:
            raise PolicyFormatError(f"{where}.stance: expected one of {STANCES}")
        raw_aim = raw.get("aim")
        aim: AimAgent | AimPoint | None = None
        if raw_aim is not None:
            if isinstance(raw_aim, Mapping) and set(raw_aim) == {"agent"}:
                aim = AimAgent(_int(raw_aim["agent"], f"{where}.aim.agent"))
            elif isinstance(raw_aim, Mapping) and set(raw_aim) == {"point"}:
                aim = AimPoint(_vec(raw_aim["point"], f"{where}.aim.point"))
            else:
                raise PolicyFormatError(f"{where}.aim: expected null or an object with only `agent` or `point`")
        fire = _read_flag(raw, "fire", where, required=True)
        intent, aim_error = _read_aim(raw, where)
        use = _read_flag(raw, "use", where)
        commands.append(
            WireCommand(
                player=_int(raw.get("player"), f"{where}.player"),
                move=move,
                stance=str(stance),
                aim=aim,
                fire=fire,
                intent=intent,
                aim_error=aim_error,
                use=use,
                reload=_read_flag(raw, "reload", where),
                throw=_read_throw(raw.get("throw"), f"{where}.throw"),
            )
        )
    return commands


def _read_throw(raw: object, where: str) -> WireThrow | None:
    if raw is None:
        return None
    if not isinstance(raw, Mapping) or not isinstance(raw.get("kind"), str):
        raise PolicyFormatError(f"{where}: expected null or an object with a `kind`")
    arcs = []
    for i, arc in enumerate(_list(raw.get("arcs"), f"{where}.arcs")):
        if not isinstance(arc, Mapping):
            raise PolicyFormatError(f"{where}.arcs[{i}]: expected an object")
        numbers = {
            name: _number(arc.get(name), f"{where}.arcs[{i}].{name}") for name in ("yaw", "pitch", "cook", "flight")
        }
        arcs.append(ThrowArc(**numbers))
    if not arcs:
        raise PolicyFormatError(f"{where}.arcs: expected an arc")
    weapon = raw.get("weapon")
    fired = raw.get("round")
    return WireThrow(
        str(raw["kind"]),
        tuple(arcs),
        _number(raw.get("speed"), f"{where}.speed"),
        _number(raw.get("gravity"), where),
        None if weapon is None else str(weapon),
        along_view=raw.get("along_view") is True,
        round=None if fired is None else str(fired),
        hold=_read_flag(raw, "hold", where) if "hold" in raw else None,
        underhand=_read_flag(raw, "underhand", where),
    )


def _read_flag(raw: Mapping[str, object], key: str, where: str, *, required: bool = False) -> bool:
    value = raw.get(key, None if required else False)
    if not isinstance(value, bool):
        raise PolicyFormatError(f"{where}.{key}: expected a boolean")
    return value


def _read_aim(raw: Mapping[str, object], where: str) -> tuple[Intent | None, tuple[float, float]]:
    """A command's intent and its aim error: the intent's when it has one, else the command's own."""
    intent, error = _read_intent(raw.get("intent"), f"{where}.intent")
    if intent is None:
        error = _read_aim_error(raw.get("aim_error", [0.0, 0.0]), f"{where}.aim_error")
    return intent, error


def _read_aim_error(raw: object, where: str) -> tuple[float, float]:
    """An aim error: a list of two numbers, yaw and pitch in degrees."""
    items = _list(raw, where)
    if len(items) != 2:
        raise PolicyFormatError(f"{where}: expected two numbers")
    return (_number(items[0], where), _number(items[1], where))


def _read_intent(raw: object, where: str) -> tuple[Intent | None, tuple[float, float]]:
    """A command's wire intent and its aim error, by the rules the plugin applies."""
    if raw is None:
        return None, (0.0, 0.0)
    if not isinstance(raw, Mapping):
        raise PolicyFormatError(f"{where}: expected an object")
    fields = dict(raw)
    error = _read_aim_error(fields.pop("aim_error", [0.0, 0.0]), f"{where}.aim_error")
    intent = Intent.from_dict(fields, where)
    if intent.move_to is not None:
        raise PolicyFormatError(f"{where}.move_to: the plugin reads no nav areas; send move_point")
    return intent, error


def next_area(graph: "nx.DiGraph[int]", source: int, target: int, blocked: Collection[tuple[int, int]] = ()) -> int:
    """The next area on the shortest walk from `source` to `target` (by edge `distance`); `source` itself
    when it is the target.

    `blocked` lists edges the walk avoids when another walk exists; without one the walk uses them.
    Raises `networkx.NetworkXNoPath` when the target cannot be reached.
    """
    path: list[int] = []
    if blocked:
        view = nx.restricted_view(graph, [], [e for e in blocked if graph.has_edge(*e)])
        try:
            path = nx.shortest_path(view, source, target, weight="distance")
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            path = []
    if not path:
        path = nx.shortest_path(graph, source, target, weight="distance")
    return path[1] if len(path) > 1 else path[0]


def next_waypoint(
    graph: "nx.DiGraph[int]", source: int, target: int, blocked: Collection[tuple[int, int]] = ()
) -> Vec3:
    """The centre of `next_area`: the target's own centre when the walker is already in it."""
    x, y, z = graph.nodes[next_area(graph, source, target, blocked)]["position"]
    return (float(x), float(y), float(z))


class StandInBrain:
    """A brain for tests: it serves the protocol on 127.0.0.1 and replays fixed answers in order.

    Each request is checked with `read_request` and kept in `requests`. After the last fixed
    answer it repeats that answer. A request that does not parse gets status 400.
    """

    def __init__(
        self, answers: Sequence[Sequence[WireCommand]], locate_area: Callable[[Vec3], int], port: int = 0
    ) -> None:
        if not answers:
            raise ValueError("a stand-in brain needs at least one answer")
        self._answers = [write_response(a) for a in answers]
        self._locate_area = locate_area
        self._lock = Lock()
        self.requests: list[PuppetStep] = []
        brain = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                if self.path != STEP_PATH or length > MAX_REQUEST_BYTES:
                    self.send_error(404 if self.path != STEP_PATH else 413)
                    return
                try:
                    step = read_request(self.rfile.read(length), brain._locate_area)
                except PolicyFormatError as error:
                    self.send_error(400, str(error))
                    return
                body = brain._answer(step)
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format: str, *args: object) -> None:
                return

        self._server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        self._thread = Thread(target=self._server.serve_forever, daemon=True)

    def _answer(self, step: PuppetStep) -> bytes:
        with self._lock:
            index = min(len(self.requests), len(self._answers) - 1)
            self.requests.append(step)
            return self._answers[index]

    @property
    def url(self) -> str:
        host, port = self._server.server_address[:2]
        return f"http://{host!s}:{port}{STEP_PATH}"

    def __enter__(self) -> "StandInBrain":
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join()
