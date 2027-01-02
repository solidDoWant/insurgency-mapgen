"""The puppet brain: the JAX policies for the `mapgen_puppet` plugin, served over local HTTP.

The brain runs in the build worker's process. For each request of the plugin
(`mapgen.build.puppet_protocol`) it gives the observations to a JAX policy
function (`mapgen.sim.jaxscripted` or `mapgen.sim.jaxlayered`), the same
function the simulator calls, as a batch of one round on the CPU backend, and
answers with the policy's commands in wire form. Enemies farther than the simulator's sight range
are dropped from the observations first (`within_sight_range`). A puppet's fire is dropped unless
it aims at an enemy it sees with no teammate in the line of fire (`mapgen.build.puppet_level0.fire_decision`).
A puppet that fires along its view (`fire_along_view`, the models of `mapgen.sim.core`) has no such rule: its model
alone decides about each shot, also with a teammate in the line.
With `movement_helpers`, for scripted puppets only, a puppet with a teammate in the line also steps sideways,
and a walk to a point keeps its sideways spacing from the teammates just ahead (`spaced_move_point`). While a
request carries a planted
charge, a Security puppet inside its blast radius, or one whose walk leads into it, walks
instead to the nearest nav area outside the radius (`escape_area`), as a player leaves a charge
they planted. A puppet with no walk to its goal on its stage's graph (a floor an objective broke) walks
along the graph to the area nearest to the objective that it can reach (`closest_reachable_area`). A puppet whose
next step crosses a closed door waits at it: it walks into a door that opens on touch, and at a door that opens
on use it holds still within use reach and presses use until the request reports the door open (`_pass_door`). A
route avoids the connections across an intact window, and across a door no player opens, while another route
exists, as it avoids an edge a puppet got stuck on. The function is compiled once,
when the brain starts; each round restarts it from a seed made of the brain's
seed, the round number and the team. A request whose time is lower than the
one before starts the next round.

The policy functions index players by agent number, so the game's user ids
are given fixed slots for the round: puppets first, in the order they appear,
then every other player. The array shapes therefore never change and the
function is never compiled again.

Every request and answer is kept, in a file and not in memory, so a round can be replayed offline
(`replay_recording`) and must give the same answers byte for byte.
"""

import hashlib
import io
import json
import math
import tempfile
import weakref
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock, Thread
from typing import IO, Protocol, cast, runtime_checkable

import jax
import networkx as nx
import numpy as np
import numpy.typing as npt

from mapgen.analyze.output import dump, dumps
from mapgen.build.puppet_level0 import (
    SECURITY_TEAM,
    SIDESTEP_DISTANCE,
    AimErrors,
    AimKey,
    AimKnobs,
    FireDecision,
    aim_key,
    fire_decision,
    spaced_move_point,
)
from mapgen.build.puppet_protocol import (
    MAX_REQUEST_BYTES,
    STEP_PATH,
    DoorMapEntry,
    PlantedCharge,
    PuppetStep,
    TeamMember,
    WireCommand,
    next_area,
    next_waypoint,
    read_request,
    to_wire,
    write_response,
)
from mapgen.build.puppet_throw import ThrowOrders, charges, launcher_rounds, throwables
from mapgen.sim._jaxmotor_kinematics import IntentArrays
from mapgen.sim.bullet_damage import HIT_GROUPS
from mapgen.sim.bullet_hits import STANCES, committed_map
from mapgen.sim.doors import PLAYER_MODES
from mapgen.sim.explosive_use import FIRE_KINDS, KINDS
from mapgen.sim.genome import ATTACK, decode, genome_vector
from mapgen.sim.intent import FIRE_MODES, OWN_MODE, PRIMITIVES, Intent, LightOrders, Primitive
from mapgen.sim.jaxlayered import JaxLayeredAttackerFactory
from mapgen.sim.jaxscripted import JaxScriptedAttackerFactory, JaxTeamPolicy
from mapgen.sim.launchers import launcher_weapons
from mapgen.sim.map import MAX_RANGE, SimDoor, SimMap
from mapgen.sim.policy import (
    AimAgent,
    AimPoint,
    Command,
    Contact,
    Observation,
    PathToArea,
    PolicyFormatError,
    StageState,
    Vec3,
    derive_seed,
    team_step,
)

RECORDING_SCHEMA_VERSION = 1
# The first port of a round's brain; round N listens on this port plus N minus 1.
BRAIN_PORT = 27080
# Name of a round's recording in the build folder.
RECORDING_FILE = "puppets-round-{number}.json"
# The slots of a round: puppets take the first `PUPPET_SLOTS`, every other player the rest. A Source server
# holds at most 64 players.
PUPPET_SLOTS = 32
# A puppet that is told to walk toward the same area for `BLOCKED_SECONDS` and is then less than `BLOCKED_UNITS`
# from where it stood `BLOCKED_SECONDS` before, on the floor plan, is held by something the nav mesh does not
# show (a prop in a doorway, say): the edge it tries is avoided for the rest of the round, so the walk takes
# another way when there is one. The plugin's stuck recovery makes a held puppet jump and step aside and
# come back, and can take it into the next nav area and back: neither the height, nor the way it went
# meanwhile, nor the area it stands in counts.
BLOCKED_SECONDS = 6.0
BLOCKED_UNITS = 24.0
AGENT_SLOTS = 64
# A puppet presses use at a door when it is this near the door's box on the floor plan, in units.
USE_REACH = 64.0
# The box of a standing player: half its width and its height.
BODY_HALF_WIDTH = 16.0
BODY_HEIGHT = 72.0
# The states in which pressing use opens a door; during `opening` a press would close it again.
PRESS_STATES = ("closed", "closing")


class JaxPolicyFactory(Protocol):
    """A JAX policy in batch form (`mapgen.sim.jaxscripted.JaxScriptedAttackerFactory` and its kind)."""

    def batch(self, sim_map: SimMap, stage: StageState, seeds: Sequence[int], team: int) -> JaxTeamPolicy: ...


class ModelTeam(Protocol):
    """One team's puppets that a trained model plays. It keeps their memories by user id."""

    def restart(self) -> None: ...

    def intents(self, observations: Sequence[Observation], running: bool | None = None) -> list[Intent] | None:
        """None: no orders for these puppets."""
        ...


@runtime_checkable
class CommandedTeam(Protocol):
    """A `ModelTeam` that may have a level-2 model."""

    def intents(
        self,
        observations: Sequence[Observation],
        running: bool | None = None,
        members: Sequence[TeamMember] | None = None,
    ) -> list[Intent] | None:
        """As `ModelTeam.intents`, with the plugin's list of the team."""
        ...

    def take_orders(self) -> list[dict[str, object]]:
        """The level-2 decisions since the last call."""
        ...


@runtime_checkable
class HandTeam(Protocol):
    def see_throws(self, throws: Mapping[int, tuple[str | None, float | None]]) -> None:
        """What the plugin says of the throws with the next request: its state and `held`, by user id."""


@runtime_checkable
class ModelPlayers(Protocol):
    """A trained model that plays puppets (`mapgen.build.core_players`)."""

    digest: str
    sim_map: SimMap

    def team(self, team: int) -> ModelTeam: ...


@dataclass(frozen=True)
class GameMap:
    """The map that the round servers play. `build` makes its simulator map, which can take many minutes."""

    name: str
    bsp_sha256: str
    nav_sha256: str
    build: Callable[[], SimMap]


def recording_name(number: int) -> str:
    return RECORDING_FILE.format(number=number)


def brain_port(number: int) -> int:
    return BRAIN_PORT + number - 1


def brain_seed(build_id: str, number: int) -> int:
    """The seed of a round's brain: the same for the same build and round, different between them."""
    digest = hashlib.sha256(f"{build_id}:{number}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


def area_locator(sim_map: SimMap) -> Callable[[Vec3], int]:
    """A function that gives the nav area of a position: the area whose floor plan holds it (or is nearest),
    then the nearest in height, then the lowest id. Raises `PolicyFormatError` for a map without areas."""
    if not sim_map.areas:
        raise PolicyFormatError("the simulator map has no nav areas")
    areas = sorted(sim_map.areas, key=lambda a: a.id)
    ids = np.array([a.id for a in areas], dtype=np.int64)
    corners = np.array([a.corners for a in areas], dtype=np.float64)
    low = corners[:, :, :2].min(axis=1)
    high = corners[:, :, :2].max(axis=1)
    floor = np.array([a.center[2] for a in areas], dtype=np.float64)

    def locate(position: Vec3) -> int:
        xy = np.array(position[:2], dtype=np.float64)
        gap = np.hypot(*(np.maximum(np.maximum(low - xy, xy - high), 0.0)).T)
        height = np.abs(floor - position[2])
        # lexsort: the last key is the primary one; ties fall back to the lowest id by order.
        return int(ids[np.lexsort((ids, height, np.round(gap, 3)))[0]])

    return locate


@dataclass
class _Walk:
    area: int
    samples: list[tuple[float, float, float]]


class _Tape:
    """Texts in a temporary file. The requests and answers of a game are hundreds of MB, too much to keep in memory."""

    def __init__(self) -> None:
        self._file = tempfile.TemporaryFile()  # noqa: SIM115
        weakref.finalize(self, self._file.close)

    def add(self, text: bytes) -> tuple[int, int]:
        """The place of the text, for `read`."""
        start = self._file.seek(0, io.SEEK_END)
        self._file.write(text)
        return start, len(text)

    def read(self, place: tuple[int, int]) -> bytes:
        self._file.seek(place[0])
        return self._file.read(place[1])


@dataclass
class _Round:
    # The places of each request and its answer on the tape.
    steps: list[tuple[tuple[int, int], tuple[int, int]]]
    # The decisions of a level-2 model.
    orders: list[dict[str, object]] = field(default_factory=list)


def within_sight_range(observation: Observation) -> Observation:
    """The observation without the enemies farther than the simulator's sight range from the observer.

    The plugin reports every enemy a trace reaches, at any distance, but the simulator's visibility matrix
    links no areas more than `MAX_RANGE` apart, so its policies never meet such an enemy. A puppet that
    kept one would stop to aim at it, as no simulated agent does. This keeps puppets and simulator consistent;
    it is not a limit on human players, and a longer range is raised in `MAX_RANGE` for both together."""
    near = tuple(c for c in observation.enemies if math.dist(observation.position, c.position) <= MAX_RANGE)
    return observation if near == observation.enemies else replace(observation, enemies=near)


def _aim_agent(command: Command) -> int | None:
    return command.aim.agent if isinstance(command.aim, AimAgent) else None


def _command_aim_key(command: WireCommand) -> AimKey:
    """What a command without an intent aims at, in the form of `aim_key`."""
    if isinstance(command.aim, AimAgent):
        return ("agent", command.aim.agent)
    if isinstance(command.aim, AimPoint):
        return ("point", command.aim.point)
    return None


def _aim_distance(observation: Observation, key: AimKey) -> float | None:
    """Units from the puppet to what `key` aims at, or None when the observation does not place it."""
    target: Vec3 | None = None
    if key is not None and key[0] == "agent":
        contact = next((c for c in (*observation.enemies, *observation.allies) if c.id == key[1]), None)
        target = None if contact is None else contact.position
    elif key is not None and key[0] == "point":
        target = cast("Vec3", key[1])
    return None if target is None else math.dist(observation.position, target)


def _shot_key(intent: Intent, observation: Observation) -> AimKey:
    """What the aim error of an intent belongs to: its aim target. For a puppet that fires along its view, it is the
    enemy in sight nearest to that view, and with nobody in sight it has no error."""
    if not intent.fire_along_view:
        return aim_key(intent)
    yaw, pitch = math.radians(observation.view[0]), math.radians(-observation.view[1])
    look = (math.cos(pitch) * math.cos(yaw), math.cos(pitch) * math.sin(yaw), math.sin(pitch))

    def turned(contact: Contact) -> float:
        way = np.subtract(contact.position, observation.position)
        return -float(np.dot(look, way)) / max(float(np.linalg.norm(way)), 1e-6)

    nearest = min(observation.enemies, key=lambda c: (turned(c), c.id), default=None)
    return None if nearest is None else ("agent", nearest.id)


def _wire_intent(player: int, intent: Intent, waypoint: Callable[[int, PathToArea], Vec3]) -> Intent:
    """The intent as the plugin reads it: a walk to a nav area becomes a walk to its next waypoint, and a throw goes
    and a press of use go into the command (`mapgen.build.puppet_throw`)."""
    intent = replace(intent, throw_kind=None, throw_area=None, throw_view=None, use=False)
    if intent.move_to is None:
        return intent
    point = intent.move_point if intent.move_point is not None else waypoint(player, PathToArea(intent.move_to))
    return replace(intent, move_to=None, move_point=point)


def _compass(step: tuple[float, float]) -> str:
    """The compass move (`DIRECTIONS`, north along +y) nearest to the map-plane move `step`."""
    names = ("e", "ne", "n", "nw", "w", "sw", "s", "se")
    return names[round(math.degrees(math.atan2(step[1], step[0])) / 45.0) % 8]


def _fire_command(command: Command, decision: FireDecision) -> Command:
    if decision.step is None:
        return command if command.fire == decision.fire else replace(command, fire=decision.fire)
    return replace(command, fire=False, move=_compass(decision.step))


def _fire_intent(intent: Intent, decision: FireDecision, position: Vec3) -> Intent:
    if decision.step is None:
        return intent if intent.fire == decision.fire else replace(intent, fire=decision.fire)
    dx, dy = decision.step
    point = (position[0] + dx * SIDESTEP_DISTANCE, position[1] + dy * SIDESTEP_DISTANCE, position[2])
    return replace(intent, fire=False, move_to=None, move_point=point, primitive=None)


def _spaced(intent: Intent, observation: Observation) -> Intent:
    """A walk to a point keeps its sideways spacing from the teammates just ahead; a primitive keeps its own path."""
    if intent.move_point is None or intent.primitive is not None:
        return intent
    point = spaced_move_point(observation.position, intent.move_point, observation.allies)
    return intent if point == intent.move_point else replace(intent, move_point=point)


def escape_area(graph: "nx.DiGraph[int]", source: int, charge: PlantedCharge) -> int | None:
    """The area nearest to `source` by walking distance whose centre lies outside the charge's blast radius.

    Ties go to the lower area id. None when no such area can be reached.
    """
    lengths: dict[int, float] = nx.single_source_dijkstra_path_length(graph, source, weight="distance")
    centre = np.asarray(charge.position, dtype=np.float64)
    outside = [
        (length, area)
        for area, length in lengths.items()
        if float(np.linalg.norm(np.asarray(graph.nodes[area]["position"], dtype=np.float64) - centre)) > charge.radius
    ]
    return min(outside)[1] if outside else None


def closest_reachable_area(graph: "nx.DiGraph[int]", source: int, point: Vec3) -> int:
    """The area a walk from `source` on `graph` reaches whose centre is nearest to `point`, the lower id on a
    tie; `source` itself when nothing nearer can be reached."""
    reached = sorted({source, *nx.descendants(graph, source)})
    target = np.asarray(point, dtype=np.float64)
    nearest = [
        (float(np.linalg.norm(np.asarray(graph.nodes[a]["position"], dtype=np.float64) - target)), a) for a in reached
    ]
    return min(nearest)[1]


def _plan_gap(position: Vec3, door: SimDoor) -> float:
    """Units from `position` to the door's box on the floor plan; 0 inside it."""
    dx = max(door.mins[0] - position[0], position[0] - door.maxs[0], 0.0)
    dy = max(door.mins[1] - position[1], position[1] - door.maxs[1], 0.0)
    return math.hypot(dx, dy)


def _walks_at(position: Vec3, point: Vec3, door: SimDoor) -> bool:
    """Whether a walk from `position` toward `point` meets the door within `USE_REACH`, with the player's own width and
    height."""
    if door.maxs[2] < position[2] or door.mins[2] > position[2] + BODY_HEIGHT:
        return False
    way = np.subtract(point[:2], position[:2])
    length = float(np.hypot(*way))
    low, high = np.asarray(door.mins[:2]) - BODY_HALF_WIDTH, np.asarray(door.maxs[:2]) + BODY_HALF_WIDTH
    nearest = np.clip(position[:2], door.mins[:2], door.maxs[:2])
    if length < 1e-6 or float(np.dot(way, nearest - np.asarray(position[:2]))) <= 0.0:
        return False
    # The part of the way inside the box, axis by axis.
    enter, leave = 0.0, USE_REACH
    for axis in range(2):
        step, start = float(way[axis]) / length, position[axis]
        if abs(step) < 1e-9:
            if not low[axis] <= start <= high[axis]:
                return False
            continue
        near, far = sorted(((low[axis] - start) / step, (high[axis] - start) / step))
        enter, leave = max(enter, near), min(leave, far)
    return enter <= leave


def _inside(point: Vec3, charge: PlantedCharge) -> bool:
    return float(np.linalg.norm(np.subtract(point, charge.position))) <= charge.radius


def _leave_blast(wire: WireCommand, observation: Observation, point: Vec3) -> WireCommand:
    """The command with its walk replaced by a walk to `point`; aim, stance and fire stay."""
    intent = wire.intent
    if intent is not None:
        intent = replace(intent, move_to=None, move_point=point, primitive=None)
    return replace(wire, move=point, intent=intent)


class _Slots:
    """The slot of every user id of a round: puppets in `0..PUPPET_SLOTS-1`, others after, in order of appearance."""

    def __init__(self) -> None:
        self.of: dict[int, int] = {}
        self.user: dict[int, int] = {}
        self._next = [0, PUPPET_SLOTS]
        self._limit = [PUPPET_SLOTS, AGENT_SLOTS]

    def take(self, user: int, puppet: bool) -> int:
        if user in self.of:
            if puppet and self.of[user] >= PUPPET_SLOTS:
                raise PolicyFormatError(f"player {user} is a puppet but was seen as another player first")
            return self.of[user]
        kind = 0 if puppet else 1
        if self._next[kind] >= self._limit[kind]:
            raise PolicyFormatError(f"more than {PUPPET_SLOTS} {'puppets' if puppet else 'other players'} in a round")
        slot = self._next[kind]
        self._next[kind] += 1
        self.of[user], self.user[slot] = slot, user
        return slot

    def observations(self, observations: Sequence[Observation]) -> list[Observation]:
        """The observations with every user id replaced by its slot."""
        for o in sorted(observations, key=lambda o: o.player):
            self.take(o.player, True)
        contacts = sorted({c.id for o in observations for c in (*o.enemies, *o.allies)})
        for user in contacts:
            self.take(user, False)

        def moved(cs: tuple[Contact, ...]) -> tuple[Contact, ...]:
            return tuple(replace(c, id=self.of[c.id]) for c in cs)

        return [
            replace(o, player=self.of[o.player], enemies=moved(o.enemies), allies=moved(o.allies)) for o in observations
        ]


def _intent(row: IntentArrays, p: int, lights: LightOrders | None = None) -> Intent:
    """Player `p`'s intent in a batch of one round of intent arrays, with the policy's `lights` beside them."""

    def vec(points: object) -> Vec3:
        x, y, z = (float(v) for v in np.asarray(points)[0, p])
        return (x, y, z)

    def flag(values: object) -> bool:
        return bool(np.asarray(values)[0, p])

    def integer(values: object) -> int:
        return int(np.asarray(values)[0, p])

    speed = float(np.asarray(row.speed)[0, p])
    kind = integer(row.primitive)
    throw = integer(row.throw_kind)
    return Intent(
        move_to=None if integer(row.move_to) < 0 else integer(row.move_to),
        crouch=flag(row.crouch),
        aim_at=None if integer(row.aim_at) < 0 else integer(row.aim_at),
        fire=flag(row.fire),
        move_point=vec(row.move_point) if flag(row.has_move_point) else None,
        aim_point=vec(row.aim_point) if flag(row.has_aim_point) else None,
        speed=None if np.isnan(speed) else speed,
        primitive=None
        if kind == 0
        else Primitive(PRIMITIVES[kind - 1], vec(row.primitive_point), integer(row.primitive_side)),
        reload=flag(row.reload),
        throw_kind=None if throw < 0 else (*KINDS, *FIRE_KINDS)[throw],
        throw_area=None if throw < 0 else integer(row.throw_area),
        prone=row.prone is not None and flag(row.prone),
        lean=0 if row.lean is None else integer(row.lean),
        fire_mode=None if row.fire_mode is None else (*FIRE_MODES, OWN_MODE)[integer(row.fire_mode)],
        weapon_place=None if row.switch_to is None or integer(row.switch_to) < 0 else integer(row.switch_to),
        switch=row.switch is not None and flag(row.switch),
        use=row.use is not None and flag(row.use),
        bipod=row.bipod is not None and flag(row.bipod),
        detonate=row.detonate is not None and flag(row.detonate),
        plant=row.plant is not None and flag(row.plant),
        take_back=row.take_back is not None and flag(row.take_back),
        siderail=lights is not None and flag(lights.siderail),
        night_vision=lights is not None and flag(lights.night_vision),
        sights=row.sights is not None and flag(row.sights),
        jump=None if row.jump is None else flag(row.jump),
        slide=flag(row.slide) and not (row.slide_off is not None and flag(row.slide_off)),
        view_change=None if row.view_change is None else _turn(np.asarray(row.view_change)[0, p]),
        aim_heights=None
        if row.aim_group is None or integer(row.aim_group) < 0
        else aim_heights(integer(row.aim_group)),
        primitive_hold=None
        if row.primitive_hold is None or kind == 0 or PRIMITIVES[kind - 1] != "peek"
        else float(np.asarray(row.primitive_hold).reshape(-1)[p]),
    )


def _turn(change: npt.NDArray[np.float32]) -> Vec3:
    """The view change of an intent on the wire: yaw, pitch and no roll."""
    return (float(change[0]), float(change[1]), 0.0)


@cache
def aim_heights(group: int) -> Vec3:
    """The heights above a target's feet of the middle of the hit group `group` (an index of `HIT_GROUPS`), standing,
    crouched and prone, from the hit-group map that the simulator's rounds meet."""
    hit_map = committed_map()
    stand, crouch, prone = (float(hit_map.middle(stance, HIT_GROUPS[group])) for stance in STANCES)
    return (stand, crouch, prone)


def brain_step(policy: JaxTeamPolicy, observations: Sequence[Observation]) -> tuple[list[Command], list[Intent] | None]:
    """One decision of a JAX team policy for one round's observations, whose players are slots of `_Slots`.

    The commands (and, for an intent policy, the intents) of each observation, in its order.
    """
    with jax.default_device(jax.devices("cpu")[0]):
        commands = policy.act_batch(team_step([observations], range(PUPPET_SLOTS), AGENT_SLOTS))
    rows = [o.player for o in observations]
    intents = None
    if policy.intents is not None:
        intents = [_intent(policy.intents, p, policy.lights) for p in rows]
    return [commands.command(0, p) for p in rows], intents


class PuppetBrain:
    """The decisions: `handle` turns the body of one plugin request into the body of the answer."""

    def __init__(
        self,
        sim_map: SimMap,
        factory: JaxPolicyFactory | ModelPlayers,
        seed: int,
        *,
        fire: bool = True,
        hold: bool = False,
        knobs: AimKnobs | None = None,
        movement_helpers: bool = False,
    ) -> None:
        # The movement helpers: a blocked puppet steps out of the line of fire, a walk keeps beside a teammate ahead,
        # and the plugin's stuck recovery (the plugin takes the same setting). Off unless the policy is a scripted one:
        # a bot that a model plays moves only as the model decides.
        self.movement_helpers = movement_helpers
        self.sim_map = sim_map
        self.knobs = knobs or AimKnobs()
        self.seed = seed
        self._fire = fire
        self._hold = hold
        self._factory = factory
        self._graph: nx.DiGraph[int] = sim_map.graph()
        self._stage_graphs: dict[int, nx.DiGraph[int]] = {}
        self._locate = area_locator(sim_map)
        self._policies: dict[int, JaxTeamPolicy] = {}
        self._model = factory if isinstance(factory, ModelPlayers) else None
        self._model_teams: dict[int, ModelTeam] = {}
        self._started = False
        self._round_base = seed
        self._restarted: set[int] = set()
        self._slots: dict[int, _Slots] = {}
        self._blocked: set[tuple[int, int]] = set()
        self._throws: dict[int, ThrowOrders] = {}
        self._by_hammerid = {d.hammerid: d for d in sim_map.doors if d.hammerid is not None}
        self._by_lump = {d.entity: d for d in sim_map.doors}
        # The last reported state of each door and window of the round, by entity index.
        self._door_states: dict[int, str] = {}
        self._send_door_map = False
        # Per (team, player): the area of the last walk order and the puppet's (time, x, y) since then.
        self._walks: dict[tuple[int, int], _Walk] = {}
        # Each team's aim errors of the round, from the team's own seed, so one team's draws never shift the other's.
        self._aim_errors: dict[int, AimErrors] = {}
        self._last_time = -1.0
        self._rounds: list[_Round] = []
        self._tape = _Tape()
        # Compile the attackers' policy now, so the first request of a round is not late. A model is compiled already.
        if self._model is None:
            brain_step(self._policy(ATTACK), [])

    def _policy(self, team: int) -> JaxTeamPolicy:
        if team not in self._policies:
            assert not isinstance(self._factory, ModelPlayers)
            self._policies[team] = self._factory.batch(self.sim_map, StageState(0), [self.seed], team)
        return self._policies[team]

    def handle(self, body: bytes) -> bytes:
        step = read_request(body, self._locate)
        step = replace(step, observations=tuple(within_sight_range(o) for o in step.observations))
        if not self._started or step.time < self._last_time:
            self._rounds.append(_Round([]))
            self._round_base = self.seed + len(self._rounds) - 1
            self._started = True
            self._restarted = set()
            self._slots = {}
            self._blocked = set()
            self._door_states = {}
            self._send_door_map = True
            self._walks = {}
            self._aim_errors = {}
            self._throws = {}
            for model_team in self._model_teams.values():
                model_team.restart()
            for team, policy in self._policies.items():
                policy.restart([derive_seed(self._round_base, team)])
                self._restarted.add(team)
        self._last_time = step.time
        self._read_door_states(step)
        wire: list[WireCommand | None] = [None] * len(step.observations)
        for team in sorted({step.team_of(i) for i in range(len(step.observations))}):
            rows = [i for i in range(len(step.observations)) if step.team_of(i) == team]
            decided = self._team_commands(step, team, rows)
            for i, command in zip(rows, decided, strict=True) if decided is not None else ():
                # A puppet that a model plays moves only as the model decides.
                if team == SECURITY_TEAM and step.charge is not None and not self._hold and self._model is None:
                    wire[i] = self._clear_blast(command, step.observations[i], step.charge)
                else:
                    wire[i] = command
        door_map = self._door_map() if self._send_door_map else ()
        self._send_door_map = False
        commands = [w for w in wire if w is not None]
        answer = write_response(
            commands, door_map, launcher_weapons(), throwables(), charges(), rounds=launcher_rounds()
        )
        self._rounds[-1].steps.append((self._tape.add(body), self._tape.add(answer)))
        return answer

    def _read_door_states(self, step: PuppetStep) -> None:
        """Keep the states the request reports; a report that names an unknown entity is ignored."""
        for report in step.doors:
            door = self._by_hammerid.get(report.hammerid) if report.hammerid is not None else None
            if door is None and report.lump is not None:
                door = self._by_lump.get(report.lump)
            if door is not None and self._door_states.get(door.entity) != "broken":
                self._door_states[door.entity] = report.state

    def _door_map(self) -> list[DoorMapEntry]:
        """The doors and windows that have no `hammerid`, for the plugin to find by lump index and origin."""
        return [
            DoorMapEntry(d.entity, tuple(float(c) for c in np.mean([d.mins, d.maxs], axis=0)))  # ty: ignore[invalid-argument-type]
            for d in self.sim_map.doors
            if d.hammerid is None
        ]

    def _state(self, door: SimDoor) -> str:
        """The door's reported state; a door that has not reported is as the map starts it."""
        reported = self._door_states.get(door.entity)
        if reported is not None:
            return reported
        return "closed" if door.closed else "open"

    def _avoided(self) -> set[tuple[int, int]]:
        """The edges the routes avoid: the stuck ones, those across an intact window, and those across a
        closed door that no player opens."""
        avoided = set(self._blocked)
        for door in self.sim_map.doors:
            state = self._state(door)
            if door.kind == "breakable":
                shut = state != "broken"
            else:
                shut = state != "open" and (door.locked or door.opening_mode not in PLAYER_MODES)
            if shut:
                for a, b in door.crossings:
                    avoided.update(((a, b), (b, a)))
        return avoided

    def _use_doors(self) -> list[SimDoor]:
        """The doors that open on a press of use."""
        return [d for d in self.sim_map.doors if d.kind == "door" and not d.locked and d.opening_mode == "use"]

    def _open_ahead(self, wire: WireCommand, o: Observation) -> WireCommand:
        """The command of a puppet that a model plays, with a press of use while it walks at a closed door. The
        simulator's core opens a door for a player who is near it, and the model has no order for that. Its walk and its
        view stay as the model decides."""
        point = None if wire.intent is None else wire.intent.move_point
        if point is None:
            return wire
        shut = (d for d in self._use_doors() if self._state(d) in PRESS_STATES)
        return replace(wire, use=True) if any(_walks_at(o.position, point, d) for d in shut) else wire

    def _pass_door(self, wire: WireCommand, o: Observation, edge: tuple[int, int]) -> WireCommand:
        """The command at a door on the puppet's next step: walk into a touch door, wait at a use door and
        press use while the door is closed; with the door open, or no door, the command stays."""
        crossed = (min(edge), max(edge))
        doors = [d for d in self._use_doors() if crossed in d.crossings and self._state(d) != "open"]
        if not doors:
            return wire
        door = min(doors, key=lambda d: (_plan_gap(o.position, d), d.entity))
        if _plan_gap(o.position, door) > USE_REACH:
            return wire
        centre = tuple(float(c) for c in np.mean([door.mins, door.maxs], axis=0))
        look = AimPoint((centre[0], centre[1], centre[2])) if wire.aim is None else wire.aim
        intent = wire.intent
        if intent is not None:
            idle = intent.aim_at is None and intent.aim_point is None
            intent = replace(
                intent,
                move_to=None,
                move_point=o.position,
                primitive=None,
                aim_point=look.point if idle and isinstance(look, AimPoint) else intent.aim_point,
            )
        return replace(wire, move="stop", aim=look, intent=intent, use=self._state(door) in PRESS_STATES)

    def _decide(self, aim_at: int | None, observation: Observation) -> FireDecision:
        """`fire_decision`, without its sideways move unless `movement_helpers`."""
        decision = fire_decision(aim_at, observation)
        return decision if self.movement_helpers else replace(decision, step=None)

    def _fires(self, intent: Intent, observation: Observation) -> FireDecision:
        """Whether the intent's order to fire goes to the plugin. For a shot along the view the plugin alone looks for a
        teammate in the line: it knows the view and the teammates of each tick, the brain those of the last request."""
        if not intent.fire or not self._fire:
            return FireDecision(fire=False)
        return FireDecision(fire=True) if intent.fire_along_view else self._decide(intent.aim_at, observation)

    def _kept_apart(self, intent: Intent, observation: Observation) -> Intent:
        """`_spaced`, with `movement_helpers` only."""
        return _spaced(intent, observation) if self.movement_helpers else intent

    def _decided(
        self,
        team: int,
        observations: Sequence[Observation],
        running: bool | None,
        members: Sequence[TeamMember] | None = None,
        throws: Mapping[int, tuple[str | None, float | None]] | None = None,
    ) -> tuple[list[Command], list[Intent] | None] | None:
        """What one team's policy or model decides, with the game's user ids; None when a model gives no orders."""
        if self._model is not None:
            if team not in self._model_teams:
                self._model_teams[team] = self._model.team(team)
            model_team = self._model_teams[team]
            if isinstance(model_team, HandTeam):
                model_team.see_throws(throws or {})
            if isinstance(model_team, CommandedTeam):
                # The plugin's list of the team: only a level-2 model reads it.
                orders = model_team.intents(observations, running, members)
                self._rounds[-1].orders.extend(model_team.take_orders())
            else:
                orders = model_team.intents(observations, running)
            return None if orders is None else ([Command() for _ in observations], orders)
        policy = self._policy(team)
        if team not in self._restarted:
            policy.restart([derive_seed(self._round_base, team)])
            self._restarted.add(team)
        slots = self._slots.setdefault(team, _Slots())
        commands, intents = brain_step(policy, slots.observations(observations))
        if intents is not None:
            intents = [replace(i, aim_at=None if i.aim_at is None else slots.user[i.aim_at]) for i in intents]
        return [self._user_ids(slots, c) for c in commands], intents

    def _team_commands(self, step: PuppetStep, team: int, rows: Sequence[int]) -> list[WireCommand] | None:
        """The wire commands of one team's puppets, the observations `rows`, from that team's own policy and slots;
        None for no commands."""
        observations = [step.observations[i] for i in rows]
        if team not in self._aim_errors:
            self._aim_errors[team] = AimErrors(derive_seed(self._round_base, team) + 2, self.knobs.aim_spread)
        aim_errors = self._aim_errors[team]
        throws = {
            step.observations[i].player: (
                step.throw_states[i] if step.throw_states else None,
                step.throw_held[i] if step.throw_held else None,
            )
            for i in rows
        }
        decided = self._decided(team, observations, step.running, step.team_members, throws)
        if decided is None:
            return None
        commands, intents = decided
        commands = [
            _fire_command(c, self._decide(_aim_agent(c), o) if c.fire and self._fire else FireDecision(False))
            for o, c in zip(observations, commands, strict=True)
        ]
        if intents is not None:
            intents = [
                _fire_intent(i, self._fires(i, o), o.position) for o, i in zip(observations, intents, strict=True)
            ]
        if self._hold:
            commands = [Command() for _ in commands]
            intents = None if intents is None else [Intent() for _ in intents]
        by_player = {o.player: o for o in observations}
        avoided = self._avoided()
        # The edge of each puppet's next step, for the door it may cross.
        steps: dict[int, tuple[int, int]] = {}

        def waypoint(player: int, path: PathToArea) -> Vec3:
            o = by_player[player]
            graph = self._route_graph(o)
            try:
                step = next_area(graph, o.nav_area, path.area, avoided)
                if step != o.nav_area and self._held((team, player), path.area, o):
                    self._blocked.add((o.nav_area, step))
                    avoided.add((o.nav_area, step))
                    step = next_area(graph, o.nav_area, path.area, avoided)
                    self._walks.pop((team, player), None)
                steps[player] = (o.nav_area, step)
                return next_waypoint(graph, step, step)
            except (nx.NetworkXNoPath, nx.NodeNotFound):
                if o.objective is None or o.nav_area not in graph:
                    return self._graph.nodes[o.nav_area]["position"]
                # No walk to the goal on this stage's graph: walk along it toward the objective instead.
                closest = closest_reachable_area(graph, o.nav_area, o.objective.position)
                step = next_area(graph, o.nav_area, closest, avoided)
                steps[player] = (o.nav_area, step)
                return next_waypoint(graph, step, step)

        wire: list[WireCommand] = [to_wire(o.player, c, waypoint) for o, c in zip(observations, commands, strict=True)]
        if intents is not None:
            wire = [
                replace(
                    w,
                    intent=self._kept_apart(_wire_intent(o.player, i, waypoint), o),
                    aim_error=aim_errors.error_for(o.player, key, _aim_distance(o, key), o.time),
                    stance="prone" if i.prone else "crouch" if i.crouch else w.stance,
                    use=i.use,
                )
                for o, i, w in zip(observations, intents, wire, strict=True)
                for key in (_shot_key(i, o),)
            ]
            throws = self._throws.setdefault(team, ThrowOrders())
            states = [step.throw_states[i] if step.throw_states else None for i in rows]
            wire = [
                replace(
                    w,
                    throw=throws.step(
                        o.player, i, state, time=o.time, position=o.position, center=self._area_center, guns=o.guns
                    ),
                )
                for o, i, w, state in zip(observations, intents, wire, states, strict=True)
            ]
        else:
            # A command without an intent gets the same aim error as an intent with its target.
            wire = [
                replace(w, aim_error=aim_errors.error_for(w.player, key, _aim_distance(o, key), o.time))
                for o, w in zip(observations, wire, strict=True)
                for key in (_command_aim_key(w),)
            ]
        if not self._hold:
            wire = [
                self._pass_door(w, o, steps[o.player]) if o.player in steps else w
                for o, w in zip(observations, wire, strict=True)
            ]
            if self._model is not None:
                wire = [self._open_ahead(w, o) for o, w in zip(observations, wire, strict=True)]
        return wire

    def _area_center(self, area: int) -> Vec3:
        return self._graph.nodes[area]["position"]

    def _route_graph(self, o: Observation) -> "nx.DiGraph[int]":
        """The graph the puppet's route runs on: without the areas its stage has lost to a broken floor.

        A puppet that stands on such an area keeps it, so it can walk off to a neighbour that is still there."""
        stages = self.sim_map.stages
        index = -1 if o.objective is None else o.objective.index
        if not 0 <= index < len(stages) or not stages[index].broken_areas:
            return self._graph
        broken = frozenset(stages[index].broken_areas)
        if index not in self._stage_graphs:
            graph = self._graph.copy()
            graph.remove_nodes_from(sorted(broken))
            self._stage_graphs[index] = graph
        if o.nav_area in broken and o.nav_area in self._graph:
            source = o.nav_area
            view: nx.DiGraph[int] = nx.subgraph_view(self._graph, filter_node=lambda n: n == source or n not in broken)
            return view
        return self._stage_graphs[index]

    def _held(self, key: tuple[int, int], area: int, o: Observation) -> bool:
        """Whether the puppet, told to walk toward `area` for `BLOCKED_SECONDS`, is still within `BLOCKED_UNITS`
        of where it stood then, on the floor plan."""
        walk = self._walks.get(key)
        # A gap in the orders means the puppet was told something else meanwhile: start counting again.
        if walk is None or walk.area != area or o.time - walk.samples[-1][0] > 1.0:
            self._walks[key] = _Walk(area, [(o.time, o.position[0], o.position[1])])
            return False
        samples = walk.samples
        samples.append((o.time, o.position[0], o.position[1]))
        since = o.time - BLOCKED_SECONDS + 1e-6
        while len(samples) > 1 and samples[1][0] <= since:
            samples.pop(0)
        then = samples[0]
        if then[0] > since:
            return False
        return math.hypot(o.position[0] - then[1], o.position[1] - then[2]) < BLOCKED_UNITS

    def _clear_blast(self, wire: WireCommand, observation: Observation, charge: PlantedCharge) -> WireCommand:
        """Sends a puppet inside the blast radius, or walking into it, toward the nearest area outside it."""
        target = wire.intent.move_point if wire.intent is not None else None
        if target is None and not isinstance(wire.move, str):
            target = wire.move
        if not _inside(observation.position, charge) and (target is None or not _inside(target, charge)):
            return wire
        source = observation.nav_area
        if source not in self._graph:
            return wire
        escape = escape_area(self._graph, source, charge)
        if escape is None:
            return wire
        return _leave_blast(wire, observation, next_waypoint(self._graph, source, escape))

    @staticmethod
    def _user_ids(slots: _Slots, command: Command) -> Command:
        if not isinstance(command.aim, AimAgent):
            return command
        return replace(command, aim=AimAgent(slots.user[command.aim.agent]))

    def recording(self) -> bytes:
        """Every request and answer of every round as deterministic JSON bytes."""
        file = io.BytesIO()
        self.write_recording(file)
        return file.getvalue()

    def write_recording(self, file: IO[bytes]) -> None:
        """Write the bytes of `recording` to `file`, one step in memory at a time.

        A request is kept as the text the plugin sent, so a replay sees the same bytes.
        """
        model = {} if self._model is None else {"aim_spread": self.knobs.aim_spread, "model": self._model.digest}
        read = self._tape.read
        if getattr(self._model, "exam_order", False):
            model["exam_order"] = True
        digests = getattr(self._model, "digests", None)
        if digests is not None:
            model["models"] = digests
        dump(
            {
                **model,
                "rounds": [
                    {
                        **({} if digests is None else {"orders": r.orders}),
                        "steps": (
                            {"request": read(request).decode("utf-8"), "response": json.loads(read(response))}
                            for request, response in r.steps
                        ),
                    }
                    for r in self._rounds
                ],
                "schema_version": RECORDING_SCHEMA_VERSION,
                "seed": self.seed,
            },
            file,
        )


def replay_recording(
    data: bytes, sim_map: SimMap, factory: JaxPolicyFactory | ModelPlayers, *, movement_helpers: bool = True
) -> list[list[bytes]]:
    """Feed the requests of a recording to a new brain; the answers per round, as the brain wrote them.

    `movement_helpers` is that of the brain that recorded: `attacker_brain`'s by default. A model has none, and its
    recording names the model and its aim error.
    """
    document = json.loads(data)
    if not isinstance(document, Mapping) or document.get("schema_version") != RECORDING_SCHEMA_VERSION:
        raise PolicyFormatError(f"recording: schema_version must be {RECORDING_SCHEMA_VERSION}")
    model = factory.digest if isinstance(factory, ModelPlayers) else None
    if document.get("model") != model:
        raise PolicyFormatError(f"recording: it is of the model {document.get('model')}, not of {model}")
    ordered = bool(getattr(factory, "exam_order", False))
    if document.get("exam_order", False) != ordered:
        raise PolicyFormatError(f"recording: it was made with exam_order {not ordered}, not {ordered}")
    knobs = None if model is None else AimKnobs(aim_spread=float(document["aim_spread"]))
    brain = PuppetBrain(
        sim_map, factory, int(document["seed"]), knobs=knobs, movement_helpers=movement_helpers and model is None
    )
    answers: list[list[bytes]] = []
    for round_ in document["rounds"]:
        steps: Sequence[Mapping[str, object]] = round_["steps"]
        answers.append([brain.handle(str(step["request"]).encode("utf-8")) for step in steps])
    return answers


def recorded_answers(data: bytes) -> list[list[bytes]]:
    """The answers a recording holds, in the form `replay_recording` gives."""
    document = json.loads(data)
    return [[dumps(step["response"]) for step in r["steps"]] for r in document["rounds"]]


class BrainServer:
    """Serves a `PuppetBrain` on 127.0.0.1 and writes its recording when it stops."""

    def __init__(self, brain: PuppetBrain, port: int, recording: Path | None = None) -> None:
        self.brain = brain
        self.recording = recording
        self._lock = Lock()
        server = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                if self.path != STEP_PATH or length > MAX_REQUEST_BYTES:
                    self.send_error(404 if self.path != STEP_PATH else 413)
                    return
                try:
                    with server._lock:
                        body = server.brain.handle(self.rfile.read(length))
                except PolicyFormatError as error:
                    self.send_error(400, str(error))
                    return
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format: str, *args: object) -> None:
                return

        self._server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        self._thread = Thread(target=self._server.serve_forever, daemon=True)

    @property
    def url(self) -> str:
        host, port = self._server.server_address[:2]
        return f"http://{host!s}:{port}{STEP_PATH}"

    def __enter__(self) -> "BrainServer":
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join()
        if self.recording is not None:
            with self._lock, self.recording.open("wb") as file:
                self.brain.write_recording(file)


def attacker_brain(
    sim_map: SimMap,
    seed: int,
    *,
    fire: bool = True,
    hold: bool = False,
    intents: bool = False,
    strategy: Mapping[str, float] | None = None,
    knobs: AimKnobs | None = None,
    model: ModelPlayers | None = None,
) -> PuppetBrain:
    """The brain the build worker runs: the JAX scripted attackers with the default parameters.

    With `intents`, the attackers play through the JAX layered skills (`mapgen.sim.jaxlayered`) and the brain
    sends their level-0 intents, which the plugin carries out every tick. A `strategy` (an attackers' genome
    of the co-evolution, by parameter name) sets the level-1 and level-2 parameters of those layered attackers
    and so implies `intents`; it replays a simulated strategy in the engine with the same code. A trained `model`
    plays in place of all these, without the movement helpers.
    """
    if model is not None:
        return PuppetBrain(sim_map, model, seed, fire=fire, hold=hold, knobs=knobs)
    factory: JaxPolicyFactory
    if strategy is not None:
        factory = JaxLayeredAttackerFactory(*decode(ATTACK, genome_vector(ATTACK, strategy)))
    else:
        factory = JaxLayeredAttackerFactory() if intents else JaxScriptedAttackerFactory()
    # Every factory from here on is scripted.
    return PuppetBrain(sim_map, factory, seed, fire=fire, hold=hold, knobs=knobs, movement_helpers=True)
