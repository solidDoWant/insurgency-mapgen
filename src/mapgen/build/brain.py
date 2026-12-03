"""The puppet brain: scripted policies for the `mapgen_puppet` plugin, served over local HTTP.

The brain runs in the build worker's process. For each request of the plugin
(`mapgen.build.puppet_protocol`) it gives the observations to the scripted
attacker policy of `mapgen.sim.scripted` (the team commander, the skills and
motor control), the same code the simulator runs, and answers with the
policy's commands in wire form. A policy is built once per round, from the
brain's seed, the round number and the team. A request whose time is lower
than the one before starts the next round.

Every request and answer is kept, so a round can be replayed offline
(`replay_recording`) and must give the same answers byte for byte.
"""

import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock, Thread

import networkx as nx
import numpy as np

from mapgen.analyze.output import dumps
from mapgen.build.puppet_level0 import AimErrors
from mapgen.build.puppet_protocol import (
    MAX_REQUEST_BYTES,
    STEP_PATH,
    WireCommand,
    next_waypoint,
    read_request,
    to_wire,
    write_response,
)
from mapgen.sim import motor
from mapgen.sim.evolve import ATTACK, decode, genome_vector
from mapgen.sim.intent import Intent, IntentPolicy
from mapgen.sim.layered import LayeredAttackerFactory
from mapgen.sim.map import SimMap
from mapgen.sim.policy import (
    Command,
    PathToArea,
    Policy,
    PolicyFactory,
    PolicyFormatError,
    StageState,
    Vec3,
    derive_seed,
)
from mapgen.sim.scripted import ScriptedAttackerFactory

RECORDING_SCHEMA_VERSION = 1
# The first port of a round's brain; round N listens on this port plus N minus 1.
BRAIN_PORT = 27080
# Name of a round's recording in the build folder.
RECORDING_FILE = "puppets-round-{number}.json"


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
class _Round:
    steps: list[tuple[str, bytes]]


def _wire_intent(player: int, intent: Intent, waypoint: Callable[[int, PathToArea], Vec3]) -> Intent:
    """The intent as the plugin reads it: a walk to a nav area becomes a walk to its next waypoint."""
    if intent.move_to is None:
        return intent
    point = intent.move_point if intent.move_point is not None else waypoint(player, PathToArea(intent.move_to))
    return replace(intent, move_to=None, move_point=point)


class PuppetBrain:
    """The decisions: `handle` turns the body of one plugin request into the body of the answer."""

    def __init__(
        self, sim_map: SimMap, factory: PolicyFactory, seed: int, *, fire: bool = True, hold: bool = False
    ) -> None:
        self.sim_map = sim_map
        self.seed = seed
        self._fire = fire
        self._hold = hold
        self._factory = factory
        self._graph: nx.DiGraph[int] = sim_map.graph()
        self._locate = area_locator(sim_map)
        self._policy: Policy | None = None
        self._aim_errors = AimErrors(seed)
        self._last_time = -1.0
        self._rounds: list[_Round] = []

    def handle(self, body: bytes) -> bytes:
        step = read_request(body, self._locate)
        if self._policy is None or step.time < self._last_time:
            self._rounds.append(_Round([]))
            round_seed = derive_seed(self.seed + len(self._rounds) - 1, step.team)
            self._policy = self._factory(self.sim_map, StageState(0), round_seed, step.team)
            self._aim_errors = AimErrors(round_seed + 2)
        self._last_time = step.time
        intents: list[Intent] | None = None
        if isinstance(self._policy, IntentPolicy):
            intents = [i if self._fire else replace(i, fire=False) for i in self._policy.act_intents(step.observations)]
            if self._hold:
                intents = [Intent() for _ in intents]
            commands = [motor.command(i) for i in intents]
        else:
            commands = [c if self._fire else replace(c, fire=False) for c in self._policy.act(step.observations)]
            if self._hold:
                commands = [Command() for _ in commands]
        if len(commands) != len(step.observations):
            raise PolicyFormatError(f"{len(commands)} commands for {len(step.observations)} puppets")
        areas = {o.player: o.nav_area for o in step.observations}

        def waypoint(player: int, path: PathToArea) -> Vec3:
            try:
                return next_waypoint(self._graph, areas[player], path.area)
            except (nx.NetworkXNoPath, nx.NodeNotFound):
                return self._graph.nodes[areas[player]]["position"]  # type: ignore[no-any-return]

        wire: list[WireCommand] = [
            to_wire(o.player, c, waypoint) for o, c in zip(step.observations, commands, strict=True)
        ]
        if intents is not None:
            wire = [
                replace(w, intent=_wire_intent(o.player, i, waypoint), aim_error=self._aim_errors.error(o.player, i))
                for o, i, w in zip(step.observations, intents, wire, strict=True)
            ]
        answer = write_response(wire)
        self._rounds[-1].steps.append((body.decode("utf-8"), answer))
        return answer

    def recording(self) -> bytes:
        """Every request and answer of every round as deterministic JSON bytes.

        A request is kept as the text the plugin sent, so a replay sees the same bytes.
        """
        return dumps(
            {
                "rounds": [
                    {"steps": [{"request": request, "response": json.loads(response)} for request, response in r.steps]}
                    for r in self._rounds
                ],
                "schema_version": RECORDING_SCHEMA_VERSION,
                "seed": self.seed,
            }
        )


def replay_recording(data: bytes, sim_map: SimMap, factory: PolicyFactory) -> list[list[bytes]]:
    """Feed the requests of a recording to a new brain; the answers per round, as the brain wrote them."""
    document = json.loads(data)
    if not isinstance(document, Mapping) or document.get("schema_version") != RECORDING_SCHEMA_VERSION:
        raise PolicyFormatError(f"recording: schema_version must be {RECORDING_SCHEMA_VERSION}")
    brain = PuppetBrain(sim_map, factory, int(document["seed"]))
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
            self.recording.write_bytes(self.brain.recording())


def attacker_brain(
    sim_map: SimMap,
    seed: int,
    *,
    fire: bool = True,
    hold: bool = False,
    intents: bool = False,
    strategy: Mapping[str, float] | None = None,
) -> PuppetBrain:
    """The brain the build worker runs: scripted attackers with the default parameters.

    With `intents`, the attackers play through the layered skills (`mapgen.sim.layered`) and the brain
    sends their level-0 intents, which the plugin carries out every tick. A `strategy` (an attackers' genome
    of the co-evolution, by parameter name) sets the level-1 and level-2 parameters of those layered attackers
    and so implies `intents`; it replays a simulated strategy in the engine with the same code.
    """
    factory: PolicyFactory
    if strategy is not None:
        factory = LayeredAttackerFactory(*decode(ATTACK, genome_vector(ATTACK, strategy)))
    else:
        factory = LayeredAttackerFactory() if intents else ScriptedAttackerFactory()
    return PuppetBrain(sim_map, factory, seed, fire=fire, hold=hold)
