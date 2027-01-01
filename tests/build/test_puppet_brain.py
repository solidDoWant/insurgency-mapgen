"""The puppet brain: scripted policies behind the plugin's HTTP protocol, recorded and replayable."""

import json
import math
import statistics
import time
import tracemalloc
import urllib.request
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.analyze.output import dumps
from mapgen.build.brain import (
    AGENT_SLOTS,
    PUPPET_SLOTS,
    BrainServer,
    PuppetBrain,
    area_locator,
    attacker_brain,
    brain_port,
    escape_area,
    recorded_answers,
    replay_recording,
)
from mapgen.build.puppet_level0 import (
    INSURGENT_TEAM,
    SECURITY_TEAM,
    SIDESTEP_DISTANCE,
    AimErrors,
    AimKey,
    EnginePlayer,
    aim_player,
    contacts,
    view_angles,
    wrap,
)
from mapgen.build.puppet_protocol import (
    PlantedCharge,
    PuppetStep,
    WireCommand,
    next_waypoint,
    read_request,
    read_response,
    to_wire,
    write_request,
    write_response,
)
from mapgen.sim import evolve
from mapgen.sim._jaxmotor_kinematics import idle_intents
from mapgen.sim.intent import PRIMITIVES, Intent, Primitive
from mapgen.sim.jaxlayered import JaxLayeredAttackerFactory
from mapgen.sim.jaxscripted import JaxScriptedAttackerFactory, JaxTeamPolicy
from mapgen.sim.map import MAX_RANGE, SimMap
from mapgen.sim.policy import (
    AimAgent,
    AimPoint,
    CarriedGun,
    Command,
    Contact,
    GunCount,
    ObjectiveState,
    Observation,
    PathToArea,
    PolicyFormatError,
    StageState,
    TeamOrders,
    Vec3,
    derive_seed,
    team_step,
)
from tests.sim.test_scripted import ATTACK, two_route_map

SEED = 11


def _observation(player: int, time: float, x: float, seen: bool, enemy_x: float = 400.0) -> Observation:
    enemies = (Contact(90, (enemy_x, 100.0, 0.0)),) if seen else ()
    return Observation(
        time=time,
        player=player,
        position=(x, 100.0, 0.0),
        nav_area=0,
        view=(0.0, 0.0),
        health=100,
        enemies=enemies,
        objective=ObjectiveState(0, (450.0, 100.0, 0.0), 0.0, False),
    )


def _requests(rounds: int = 1, enemy_x: float = 400.0) -> list[bytes]:
    out = []
    for _ in range(rounds):
        for i in range(80):
            t = round(0.1 * (i + 1), 1)
            seen = 30 <= i < 45
            step = PuppetStep(
                ATTACK, t, (_observation(12, t, 50.0 + i, seen, enemy_x), _observation(13, t, 60.0 + i, False))
            )
            out.append(write_request(step))
    return out


def _post(url: str, body: bytes) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, data=body, method="POST")) as response:
        return bytes(response.read())


def _serve(tmp_path: Path, bodies: list[bytes]) -> tuple[list[bytes], Path]:
    recording = tmp_path / "recording.json"
    with BrainServer(attacker_brain(two_route_map(), SEED), 0, recording) as server:
        answers = [_post(server.url, body) for body in bodies]
    return answers, recording


def test_a_recorded_stream_replays_to_the_commands_the_brain_sent(tmp_path: Path) -> None:
    answers, recording = _serve(tmp_path, _requests(rounds=2))
    data = recording.read_bytes()

    replayed = replay_recording(data, two_route_map(), JaxScriptedAttackerFactory())

    assert [a for round_ in replayed for a in round_] == answers
    assert recorded_answers(data) == replayed


# The brain gives the round's puppets the first slots and every other player the slots after them, in order
# of appearance; the simulator's policy sees the same agent numbers.
SLOT = {12: 0, 13: 1, 90: PUPPET_SLOTS}


def _slotted(o: Observation) -> Observation:
    def moved(cs: tuple[Contact, ...]) -> tuple[Contact, ...]:
        return tuple(replace(c, id=SLOT[c.id]) for c in cs)

    return replace(o, player=SLOT[o.player], enemies=moved(o.enemies), allies=moved(o.allies))


def _row(values: object, p: int) -> np.ndarray:
    return np.asarray(np.asarray(values)[0, p])


def _point(values: object, p: int) -> Vec3:
    x, y, z = (float(v) for v in _row(values, p))
    return (x, y, z)


def _simulated(
    sim: SimMap, factory: JaxScriptedAttackerFactory | JaxLayeredAttackerFactory, bodies: list[bytes]
) -> list[list[tuple[Command, Intent | None]]]:
    """The simulator's form of the JAX policy (one round of a batch) on the observations of the requests,
    with agent numbers given back as user ids."""
    user = {slot: player for player, slot in SLOT.items()}
    policy = factory.batch(sim, StageState(0), [derive_seed(SEED, ATTACK)], ATTACK)
    locate = area_locator(sim)
    out = []
    for body in bodies:
        observations = [_slotted(o) for o in read_request(body, locate).observations]
        commands = policy.act_batch(team_step([observations], range(PUPPET_SLOTS), AGENT_SLOTS))
        step = []
        for o in observations:
            p = o.player
            c = commands.command(0, p)
            if isinstance(c.aim, AimAgent):
                c = replace(c, aim=AimAgent(user[c.aim.agent]))
            intent = None
            arrays = policy.intents
            if arrays is not None:
                kind = int(_row(arrays.primitive, p))
                aim = int(_row(arrays.aim_at, p))
                move = int(_row(arrays.move_to, p))
                speed = float(_row(arrays.speed, p))
                intent = Intent(
                    move_to=None if move < 0 else move,
                    crouch=bool(_row(arrays.crouch, p)),
                    aim_at=None if aim < 0 else user[aim],
                    fire=bool(_row(arrays.fire, p)),
                    move_point=_point(arrays.move_point, p) if _row(arrays.has_move_point, p) else None,
                    aim_point=_point(arrays.aim_point, p) if _row(arrays.has_aim_point, p) else None,
                    speed=None if np.isnan(speed) else speed,
                    primitive=None
                    if kind == 0
                    else Primitive(
                        PRIMITIVES[kind - 1],
                        _point(arrays.primitive_point, p),
                        int(_row(arrays.primitive_side, p)),
                    ),
                )
            step.append((c, intent))
        out.append(step)
    return out


def _wire_aim_key(command: WireCommand) -> AimKey:
    if isinstance(command.aim, AimAgent):
        return ("agent", command.aim.agent)
    if isinstance(command.aim, AimPoint):
        return ("point", command.aim.point)
    return None


def _expected_wire(sim: SimMap, body: bytes, decided: list[tuple[Command, Intent | None]]) -> list[WireCommand]:
    graph = sim.graph()
    observations = read_request(body, area_locator(sim)).observations
    areas = {o.player: o.nav_area for o in observations}

    def waypoint(player: int, path: PathToArea) -> Vec3:
        return next_waypoint(graph, areas[player], path.area)

    return [to_wire(o.player, c, waypoint) for o, (c, _) in zip(observations, decided, strict=True)]


def _target_distance(body: bytes, sim: SimMap, command: WireCommand) -> float | None:
    """Units from the commanded puppet to the enemy it aims at, read from the request."""
    if not isinstance(command.aim, AimAgent):
        return None
    observation = next(o for o in read_request(body, area_locator(sim)).observations if o.player == command.player)
    enemy = next(c for c in observation.enemies if c.id == command.aim.agent)
    return math.dist(observation.position, enemy.position)


# The enemy 300 units away, and 2,300 units away, where the aim error is the same offset at the target.
@pytest.mark.parametrize("enemy_x", [400.0, 2400.0])
def test_the_brain_gives_the_commands_the_simulator_policy_gives_for_the_same_observations(enemy_x: float) -> None:
    sim = two_route_map()
    brain = PuppetBrain(sim, JaxScriptedAttackerFactory(), SEED)
    bodies = _requests(enemy_x=enemy_x)

    expected = _simulated(sim, JaxScriptedAttackerFactory(), bodies)
    # The brain adds the aim error of the round's draw to each command, as it does to an intent.
    errors = AimErrors(derive_seed(SEED, ATTACK) + 2)

    for body, decided in zip(bodies, expected, strict=True):
        # A held aim is drawn again as time passes, so the draw needs the time of the observation.
        now = read_request(body, area_locator(sim)).observations[0].time
        wire = [
            replace(w, aim_error=errors.error_for(w.player, _wire_aim_key(w), _target_distance(body, sim, w), now))
            for w in _expected_wire(sim, body, decided)
        ]
        assert read_response(brain.handle(body)) == read_response(write_response(wire))
    assert any(c.fire for step in expected for c, _ in step)


def test_a_request_that_goes_back_in_time_starts_a_new_round_with_a_new_policy() -> None:
    brain = PuppetBrain(two_route_map(), JaxScriptedAttackerFactory(), SEED)
    for body in _requests(rounds=2):
        brain.handle(body)

    assert derive_seed(SEED, ATTACK) != derive_seed(SEED + 1, ATTACK)
    assert len(brain._rounds) == 2


def test_the_recording_is_the_same_bytes_in_two_runs(tmp_path: Path) -> None:
    _, first = _serve(tmp_path, _requests())
    second_dir = tmp_path / "again"
    second_dir.mkdir()
    _, second = _serve(second_dir, _requests())

    assert first.read_bytes() == second.read_bytes()


def test_a_brain_does_not_hold_the_requests_and_answers_of_a_game_in_memory() -> None:
    brain = attacker_brain(two_route_map(), SEED)
    requests = _requests()[:12]
    padding = b" " * 1_000_000
    brain.handle(requests[0])
    tracemalloc.start()
    try:
        for request in requests[1:]:
            brain.handle(request + padding)
        held, _ = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert held < len(padding)


def test_a_puppet_walks_toward_the_objective_and_fires_at_the_enemy_it_sees() -> None:
    brain = PuppetBrain(two_route_map(), JaxScriptedAttackerFactory(), SEED)
    answers = [read_response(brain.handle(body)) for body in _requests()]

    assert (answers[2][0].aim, answers[2][0].fire) == (None, False)
    assert (answers[40][0].aim, answers[40][0].fire) == (AimAgent(90), True)
    assert any(not isinstance(c.move, str) for step in answers for c in step)


def test_a_body_that_is_not_a_request_is_refused() -> None:
    brain = PuppetBrain(two_route_map(), JaxScriptedAttackerFactory(), SEED)
    with pytest.raises(PolicyFormatError):
        brain.handle(b"{}")


def test_each_round_server_has_its_own_brain_port() -> None:
    assert [brain_port(n) for n in (1, 2, 3)] == [27080, 27081, 27082]


def test_a_brain_with_firing_off_never_fires_but_the_puppets_still_move() -> None:
    firing = PuppetBrain(two_route_map(), JaxScriptedAttackerFactory(), SEED)
    silent = attacker_brain(two_route_map(), SEED, fire=False)
    loud = [read_response(firing.handle(body)) for body in _requests()]
    quiet = [read_response(silent.handle(body)) for body in _requests()]

    assert any(c.fire for step in loud for c in step)
    assert not any(c.fire for step in quiet for c in step)
    assert [[c.move for c in step] for step in quiet] == [[c.move for c in step] for step in loud]
    assert any(not isinstance(c.move, str) for step in quiet for c in step)


def test_a_brain_in_hold_mode_sends_only_stop_commands_while_the_default_still_moves_and_fires() -> None:
    default = attacker_brain(two_route_map(), SEED)
    held = attacker_brain(two_route_map(), SEED, hold=True)
    free = [read_response(default.handle(body)) for body in _requests()]
    still = [read_response(held.handle(body)) for body in _requests()]

    assert any(c.fire for step in free for c in step)
    assert any(not isinstance(c.move, str) for step in free for c in step)
    assert all((c.move, c.fire, c.aim) == ("stop", False, None) for step in still for c in step)


def _check_intents(sim: SimMap, brain: PuppetBrain, factory: JaxLayeredAttackerFactory) -> list[WireCommand]:
    """Every wire command of the brain carries the simulator policy's intent and command."""
    locate = area_locator(sim)
    graph = sim.graph()
    bodies = _requests()
    sent = []
    for body, decided in zip(bodies, _simulated(sim, factory, bodies), strict=True):
        observations = read_request(body, locate).observations
        wire = read_response(brain.handle(body))
        for o, w, (c, i) in zip(observations, wire, decided, strict=True):
            assert i is not None
            point = None if i.move_to is None else next_waypoint(graph, o.nav_area, i.move_to)
            assert w.intent == replace(i, move_to=None, move_point=point if i.move_point is None else i.move_point)
            assert (w.stance, w.fire, w.aim) == (c.stance, c.fire, c.aim)
            sent.append(w)
    return sent


def test_a_brain_with_intents_sends_the_layered_policy_s_intents_in_wire_form() -> None:
    sim = two_route_map()
    sent = _check_intents(sim, attacker_brain(sim, SEED, intents=True), JaxLayeredAttackerFactory())

    assert any(w.intent is not None and w.intent.move_point is not None for w in sent)
    assert any(w.intent is not None and w.intent.aim_at is not None and w.aim_error != (0.0, 0.0) for w in sent)


def test_the_default_brain_sends_no_intents() -> None:
    brain = attacker_brain(two_route_map(), SEED)

    assert all(c.intent is None for body in _requests() for c in read_response(brain.handle(body)))


def test_a_brain_with_a_strategy_plays_the_layered_attackers_of_that_genome_in_wire_form() -> None:
    sim = two_route_map()
    names = evolve.names(evolve.ATTACK)
    genes = {n: high for n, (_, high) in zip(names, evolve.bounds(evolve.ATTACK), strict=True)}
    brain = attacker_brain(sim, SEED, strategy=genes)
    factory = JaxLayeredAttackerFactory(*evolve.decode(evolve.ATTACK, [genes[n] for n in names]))

    assert _check_intents(sim, brain, factory)


def test_a_strategy_outside_the_parameter_bounds_is_refused_by_the_brain() -> None:
    genes = dict.fromkeys(evolve.names(evolve.ATTACK), 0.0)
    genes[evolve.names(evolve.ATTACK)[0]] = 1e9
    with pytest.raises(evolve.EvolveError):
        attacker_brain(two_route_map(), SEED, strategy=genes)


# The plugin waits 2 game seconds for an answer; a tick must stay far inside that on any test machine.
ANSWER_TIMEOUT_SECONDS = 2.0


@pytest.mark.parametrize("intents", [False, True])
def test_a_tick_for_twenty_five_puppets_is_answered_well_inside_the_plugin_timeout(intents: bool) -> None:
    brain = attacker_brain(two_route_map(), SEED, intents=intents)
    bodies = []
    for i in range(40):
        t = round(0.1 * (i + 1), 1)
        players = tuple(_observation(100 + k, t, 50.0 + i + k, seen=k % 5 == 0 and i >= 10) for k in range(25))
        bodies.append(write_request(PuppetStep(ATTACK, t, players)))
    for body in bodies[:5]:
        brain.handle(body)

    times = []
    for body in bodies[5:]:
        start = time.perf_counter()
        brain.handle(body)
        times.append(time.perf_counter() - start)

    median = statistics.median(times)
    print(
        f"per-tick latency for 25 puppets (intents={intents}): "
        f"median {median * 1000:.1f} ms, max {max(times) * 1000:.1f} ms"
    )
    assert max(times) < ANSWER_TIMEOUT_SECONDS / 4


class _FireAtSlot:
    """A JAX policy factory whose every puppet aims at agent slot `slot` and fires."""

    def __init__(self, slot: int, intents: bool) -> None:
        self.slot = slot
        self.intents = intents

    def batch(self, sim_map: SimMap, stage: StageState, seeds: Sequence[int], team: int) -> JaxTeamPolicy:
        def fn(obs: object, state: object, params: object, key: object) -> tuple[object, object]:
            aim = jnp.full(PUPPET_SLOTS, self.slot, jnp.int32)
            fire = jnp.ones(PUPPET_SLOTS, jnp.bool_)
            if self.intents:
                return idle_intents(PUPPET_SLOTS)._replace(aim_at=aim, fire=fire), state
            stop = jnp.full(PUPPET_SLOTS, -1, jnp.int32)
            return TeamOrders(stop, jnp.zeros(PUPPET_SLOTS, jnp.int32), aim, fire), state

        return JaxTeamPolicy(fn, lambda players, agents: jnp.zeros(()), None, seeds, intents=self.intents)


def _contacts_steps() -> list[bytes]:
    # Puppet 12 first sees ally 13 and enemies 90 and 91, then 91 drops out of sight. The brain gives the
    # puppet slot 0 and the other players the slots after the puppets' ones, in order of id. The ally
    # stands off the line of fire, so only who the puppet aims at decides whether it fires.
    ally = (Contact(13, (60.0, 200.0, 0.0)),)
    first = replace(
        _observation(12, 0.1, 50.0, seen=True),
        enemies=(Contact(90, (400.0, 100.0, 0.0)), Contact(91, (400.0, 0.0, 0.0))),
        allies=ally,
    )
    second = replace(_observation(12, 0.2, 50.0, seen=True), allies=ally)
    return [write_request(PuppetStep(ATTACK, o.time, (o,))) for o in (first, second)]


@pytest.mark.parametrize("intents", [True, False])
@pytest.mark.parametrize(
    ("slot", "aimed", "fires"),
    [(PUPPET_SLOTS + 1, 90, True), (PUPPET_SLOTS + 2, 91, False), (PUPPET_SLOTS, 13, False), (0, 12, False)],
)
def test_the_brain_sends_fire_only_at_an_enemy_the_puppet_sees(
    slot: int, aimed: int, fires: bool, intents: bool
) -> None:
    brain = PuppetBrain(two_route_map(), _FireAtSlot(slot, intents), SEED)
    first, second = (read_response(brain.handle(body)) for body in _contacts_steps())

    assert first[0].fire is (aimed in (90, 91))
    wire = second[0]
    assert wire.fire is fires
    if intents:
        assert wire.intent is not None
        assert (wire.intent.aim_at, wire.intent.fire) == (aimed, fires)
    else:
        assert wire.aim == AimAgent(aimed)


def _engine_player(client: int, userid: int, team: int, x: float, y: float) -> EnginePlayer:
    return EnginePlayer(client, userid, team, (x, y, 0.0), (x, y, 64.0))


# Client indexes and userids differ, and the enemy's userid is the teammate's client index, so a
# mix-up of the two id spaces turns the aim onto the teammate.
PUPPET = _engine_player(1, 12, SECURITY_TEAM, 50.0, 100.0)
TEAMMATE = _engine_player(2, 3, SECURITY_TEAM, 50.0, 300.0)
ENEMY = _engine_player(3, 2, INSURGENT_TEAM, 400.0, 100.0)


@pytest.mark.parametrize("intents", [False, True])
def test_the_brain_s_aim_resolved_as_the_plugin_resolves_it_points_at_the_only_enemy_in_sight(intents: bool) -> None:
    players = (PUPPET, TEAMMATE, ENEMY)
    brain = attacker_brain(two_route_map(), SEED, intents=intents)
    enemies, allies = contacts(PUPPET, players)
    aims = []
    for i in range(40):
        t = round(0.1 * (i + 1), 1)
        observation = Observation(
            time=t,
            player=PUPPET.userid,
            position=PUPPET.origin,
            nav_area=0,
            view=(0.0, 0.0),
            health=100,
            enemies=enemies,
            allies=allies,
            objective=ObjectiveState(0, (450.0, 100.0, 0.0), 0.0, False),
        )
        [wire] = read_response(brain.handle(write_request(PuppetStep(ATTACK, t, (observation,)))))
        if wire.intent is not None:
            aim = wire.intent.aim_at
        else:
            aim = wire.aim.agent if isinstance(wire.aim, AimAgent) else None
        if aim is not None:
            aims.append((aim, wire.fire))

    assert any(fire for _, fire in aims)
    toward_enemy = view_angles(PUPPET.eye, ENEMY.eye)
    toward_teammate = view_angles(PUPPET.eye, TEAMMATE.eye)
    assert toward_enemy == pytest.approx((0.0, 0.0))
    assert toward_teammate == pytest.approx((0.0, 90.0))
    # Source pitch grows downward: a target up and ahead at 45 degrees is pitch -45.
    assert view_angles((0.0, 0.0, 0.0), (100.0, 0.0, 100.0)) == pytest.approx((-45.0, 0.0))
    for aim, _ in aims:
        target = aim_player(aim, players)
        assert target is not None
        pitch, yaw = view_angles(PUPPET.eye, target.eye)
        assert abs(wrap(yaw - toward_enemy[1])) < 1e-9
        assert abs(pitch - toward_enemy[0]) < 1e-9
        assert abs(wrap(yaw - toward_teammate[1])) > 45.0


@pytest.mark.parametrize("intents", [False, True])
@pytest.mark.parametrize(
    ("gun", "seen", "reloads"),
    [
        (GunCount(0, 3, 30, False), True, True),  # dry, with an enemy in sight
        (GunCount(0, 3, 30, False, chambered=True), True, False),  # one round is left to fire
        (GunCount(0, 3, 30, True), True, False),  # the reload runs
        (GunCount(10, 3, 30, False), False, True),  # low, with nobody in sight
        (GunCount(25, 3, 30, False), False, False),
        (None, False, False),  # a plugin that sends no count, or a puppet with no gun in its hands
    ],
)
def test_the_brain_orders_a_reload_by_the_rule_of_the_simulator(
    intents: bool, gun: GunCount | None, seen: bool, reloads: bool
) -> None:
    brain = attacker_brain(two_route_map(), SEED, intents=intents)
    # The other puppet has a full gun: the count is each puppet's own.
    pair = (
        replace(_observation(12, 0.1, 50.0, seen), gun=gun),
        replace(_observation(13, 0.1, 60.0, False), gun=GunCount(30, 3, 30, False)),
    )
    wire = read_response(brain.handle(write_request(PuppetStep(ATTACK, 0.1, pair))))
    assert [c.reload for c in wire] == [reloads, False]
    assert [c.intent is not None and c.intent.reload for c in wire] == [intents and reloads, False]


@pytest.mark.parametrize(
    ("rounds", "seen", "listed", "place"),
    [
        (0, True, True, 1),  # dry without a spare, with an enemy in sight: the second gun
        (0, False, True, None),  # nobody in sight
        (5, True, True, None),  # the first gun has rounds
        (0, True, False, None),  # a plugin that lists no guns
    ],
)
def test_a_puppet_with_a_dry_gun_takes_its_next_one_in_a_fight(
    rounds: int, seen: bool, listed: bool, place: int | None
) -> None:
    first, second = GunCount(rounds, 0, 30, False), GunCount(15, 2, 15, False)
    guns = (CarriedGun("weapon_ak74", first, 0, held=True), CarriedGun("weapon_m9", second, 1))
    full = (CarriedGun("weapon_m4a1", GunCount(30, 3, 30, False), 0, held=True), guns[1])
    pair = (
        replace(_observation(12, 0.1, 50.0, seen), gun=first, guns=guns if listed else None),
        # The other puppet sees the same enemy with a full gun: the order is each puppet's own.
        replace(_observation(13, 0.1, 60.0, seen), gun=full[0].count, guns=full if listed else None),
    )
    brain = attacker_brain(two_route_map(), SEED, intents=True)
    wire = read_response(brain.handle(write_request(PuppetStep(ATTACK, 0.1, pair))))
    assert [c.intent is not None and c.intent.weapon_place for c in wire] == [place, None]


@pytest.mark.parametrize("movement_helpers", [True, False])
@pytest.mark.parametrize("intents", [True, False])
def test_the_brain_holds_fire_while_a_teammate_stands_in_the_line_of_fire_and_steps_aside_only_if_set(
    intents: bool, movement_helpers: bool
) -> None:
    # Puppet 12 at (50, 100) aims at enemy 90 at (400, 100); teammate 13 stands 10 units ahead on that line.
    seen = replace(_observation(12, 0.1, 50.0, seen=True), allies=(Contact(13, (60.0, 100.0, 0.0)),))
    factory = _FireAtSlot(PUPPET_SLOTS + 1, intents)
    brain = PuppetBrain(two_route_map(), factory, SEED, movement_helpers=movement_helpers)
    request = write_request(PuppetStep(ATTACK, seen.time, (seen,)))
    wire = read_response(brain.handle(request))[0]

    assert not wire.fire
    if not movement_helpers:
        # The bot moves as its policy says: the same wire command as with nothing to shoot through, but no fire.
        clear = PuppetBrain(two_route_map(), factory, SEED)
        # The teammate stands off the line, so the players keep their slots.
        off = replace(seen, allies=(Contact(13, (60.0, 200.0, 0.0)),))
        free = read_response(clear.handle(write_request(PuppetStep(ATTACK, seen.time, (off,)))))[0]
        assert free.fire
        assert wire.move == free.move
        if intents:
            assert wire.intent is not None
            assert free.intent is not None
            assert wire.intent == replace(free.intent, fire=False)
        return
    if intents:
        assert wire.intent is not None
        assert wire.intent.fire is False
        assert wire.intent.move_point is not None
        assert wire.intent.move_point[0] == pytest.approx(50.0)
        assert abs(wire.intent.move_point[1] - 100.0) == pytest.approx(SIDESTEP_DISTANCE)
    else:
        assert wire.move in ("n", "s")


DEFEND = 3


@pytest.mark.parametrize("helpers", [True, False])
def test_a_walk_keeps_beside_a_teammate_ahead_only_with_the_movement_helpers(helpers: bool) -> None:
    brain = PuppetBrain(two_route_map(), JaxScriptedAttackerFactory(), SEED, movement_helpers=helpers)
    observation = replace(_observation(12, 0.1, 50.0, False), allies=(Contact(13, (150.0, 100.0, 0.0)),))
    intent = Intent(move_point=(350.0, 100.0, 0.0))

    kept = brain._kept_apart(intent, observation)

    assert (kept.move_point != intent.move_point) is helpers


def test_the_scripted_brain_of_the_build_worker_has_the_movement_helpers_and_no_other_brain_by_default() -> None:
    assert attacker_brain(two_route_map(), SEED).movement_helpers
    assert not PuppetBrain(two_route_map(), JaxScriptedAttackerFactory(), SEED).movement_helpers


def _two_team_requests(rounds: int = 1) -> list[bytes]:
    """Puppets 12 and 13 of Security and 22 and 23 of Insurgents, as one request per step."""
    out = []
    for _ in range(rounds):
        for i in range(60):
            t = round(0.1 * (i + 1), 1)
            seen = 30 <= i < 45
            observations = (
                _observation(12, t, 50.0 + i, seen),
                _observation(22, t, 300.0 - i, False),
                _observation(13, t, 60.0 + i, False),
                _observation(23, t, 310.0 - i, seen),
            )
            out.append(write_request(PuppetStep(ATTACK, t, observations, (ATTACK, DEFEND, ATTACK, DEFEND))))
    return out


def _only(body: bytes, team: int) -> bytes:
    """The request of `body` cut to the puppets of one team, sent as that team's own request."""
    step = read_request(body, lambda _: 0)
    keep = [i for i in range(len(step.observations)) if step.team_of(i) == team]
    return write_request(PuppetStep(team, step.time, tuple(step.observations[i] for i in keep)))


def test_an_observation_without_a_team_takes_the_team_of_the_request() -> None:
    bodies = _requests()
    plain = PuppetBrain(two_route_map(), JaxScriptedAttackerFactory(), SEED)
    other = PuppetBrain(two_route_map(), JaxScriptedAttackerFactory(), SEED)
    with_team = []
    for body in bodies:
        d = json.loads(body)
        for o in d["observations"]:
            o["team"] = ATTACK
        with_team.append(dumps(d))
    assert [plain.handle(b) for b in bodies] == [other.handle(b) for b in with_team]


def test_puppets_on_both_teams_get_the_commands_of_their_own_sides_policy_in_the_order_asked() -> None:
    sim = two_route_map()
    bodies = _two_team_requests()
    mixed = PuppetBrain(sim, JaxScriptedAttackerFactory(), SEED)
    again = PuppetBrain(sim, JaxScriptedAttackerFactory(), SEED)
    solo = {team: PuppetBrain(sim, JaxScriptedAttackerFactory(), SEED) for team in (ATTACK, DEFEND)}

    fired = False
    for body in bodies:
        answer = mixed.handle(body)
        assert answer == again.handle(body)
        by_player = {c.player: c for c in read_response(answer)}
        assert [c.player for c in read_response(answer)] == [12, 22, 13, 23]
        for team, brain in solo.items():
            for c in read_response(brain.handle(_only(body, team))):
                assert by_player[c.player] == c
                fired = fired or c.fire
    assert fired


def test_a_two_team_recording_replays_to_the_same_bytes() -> None:
    brain = PuppetBrain(two_route_map(), JaxScriptedAttackerFactory(), SEED)
    answers = [[brain.handle(b) for b in _two_team_requests()]]
    answers.append([brain.handle(b) for b in _two_team_requests()])

    replayed = replay_recording(brain.recording(), two_route_map(), JaxScriptedAttackerFactory())

    assert replayed == answers


# The cache of the two-route map's objective, and a blast radius that areas 3, 4, 6, 7 and 8 lie in
# while areas 1, 2 and 5 lie outside it.
CACHE: Vec3 = (450.0, 100.0, 0.0)
BLAST = PlantedCharge(CACHE, 250.0)


def _at_cache(player: int, t: float, position: Vec3) -> Observation:
    return Observation(
        time=t,
        player=player,
        position=position,
        nav_area=0,
        view=(0.0, 0.0),
        health=100,
        objective=ObjectiveState(0, CACHE, 0.0, False),
    )


def _walk_point(command: WireCommand) -> Vec3:
    if command.intent is not None:
        assert command.intent.move_point is not None
        assert command.intent.primitive is None
        return command.intent.move_point
    assert not isinstance(command.move, str)
    return command.move


def _distance(a: Vec3, b: Vec3) -> float:
    return float(np.linalg.norm(np.subtract(a, b)))


@pytest.mark.parametrize("intents", [False, True])
def test_a_puppet_at_a_planted_cache_walks_out_of_the_blast_radius_until_the_charge_is_gone(intents: bool) -> None:
    sim = two_route_map()
    assert SECURITY_TEAM == ATTACK
    brain = attacker_brain(sim, SEED, intents=intents)
    position: Vec3 = (440.0, 100.0, 0.0)
    t = 0.1
    for _ in range(30):
        step = PuppetStep(SECURITY_TEAM, t, (_at_cache(12, t, position),), charge=BLAST)
        (command,) = read_response(brain.handle(write_request(step)))
        point = _walk_point(command)
        if _distance(position, CACHE) > BLAST.radius:
            # Outside the radius the puppet holds there and never steps back in.
            assert _distance(point, CACHE) > BLAST.radius
        position = point
        t = round(t + 0.1, 1)
    assert _distance(position, CACHE) > BLAST.radius
    # The two areas just outside the radius, the nearest walk from the cache.
    assert position in {(150.0, 150.0, 0.0), (150.0, 50.0, 0.0)}

    # Once the charge is gone from the requests the policy leads the puppet back to the objective.
    step = PuppetStep(SECURITY_TEAM, t, (_at_cache(12, t, position),))
    (command,) = read_response(brain.handle(write_request(step)))
    assert _distance(_walk_point(command), CACHE) < _distance(position, CACHE)


def test_a_planted_charge_leaves_the_commands_of_the_insurgent_puppets_alone() -> None:
    sim = two_route_map()
    planted = PuppetBrain(sim, JaxScriptedAttackerFactory(), SEED)
    plain = PuppetBrain(sim, JaxScriptedAttackerFactory(), SEED)
    # The Insurgent puppets walk west to area 1, into this radius; a Security puppet would turn east.
    charge = PlantedCharge((50.0, 100.0, 0.0), 150.0)
    for i in range(5):
        t = round(0.1 * (i + 1), 1)
        observations = (_at_cache(22, t, (150.0, 150.0, 0.0)),)
        with_charge = PuppetStep(INSURGENT_TEAM, t, observations, charge=charge)
        without = PuppetStep(INSURGENT_TEAM, t, observations)
        assert planted.handle(write_request(with_charge)) == plain.handle(write_request(without))


def test_escape_area_is_the_nearest_walk_out_of_the_radius_with_ties_to_the_lower_id() -> None:
    graph = two_route_map().graph()

    assert escape_area(graph, 8, BLAST) == 2
    assert escape_area(graph, 1, BLAST) == 1
    assert escape_area(graph, 8, PlantedCharge(CACHE, 10_000.0)) is None


def _standing_requests(seconds: float, x: float = 50.0, start: float = 0.0) -> list[bytes]:
    """One puppet that never moves, asked every tenth of a second."""
    out = []
    for i in range(int(seconds * 10)):
        t = round(start + 0.1 * (i + 1), 1)
        out.append(write_request(PuppetStep(ATTACK, t, (_observation(12, t, x, False),))))
    return out


def _walk_targets(brain: PuppetBrain, bodies: list[bytes]) -> list[Vec3]:
    return [c.move for body in bodies for c in read_response(brain.handle(body)) if not isinstance(c.move, str)]


def test_a_puppet_that_stands_still_on_a_walk_is_sent_by_another_neighbour() -> None:
    brain = PuppetBrain(two_route_map(), JaxScriptedAttackerFactory(), SEED)
    targets = _walk_targets(brain, _standing_requests(20.0))

    assert targets
    graph = two_route_map().graph()
    shortest, other = (tuple(graph.nodes[a]["position"]) for a in (5, 2))
    assert targets[0] == shortest
    assert other in targets
    assert targets.index(other) >= 55  # not before the puppet has stood still for the window


def test_a_puppet_that_keeps_walking_keeps_its_route() -> None:
    brain = PuppetBrain(two_route_map(), JaxScriptedAttackerFactory(), SEED)
    bodies = []
    for i in range(200):
        t = round(0.1 * (i + 1), 1)
        walker = replace(_observation(12, t, 50.0, False), position=(50.0, 10.0 + 0.9 * i, 0.0))
        bodies.append(write_request(PuppetStep(ATTACK, t, (walker,))))
    targets = _walk_targets(brain, bodies)

    assert targets
    assert len(set(targets)) == 1


def _recovering_requests(seconds: float, spot: Vec3, asides: tuple[Vec3, Vec3]) -> list[bytes]:
    """One puppet pinned at `spot` that, as the plugin's stuck recovery does, jumps and steps aside for half a
    second after each second without moving, each time to the other of `asides`, and comes back."""
    out = []
    for i in range(int(seconds * 10)):
        t = round(0.1 * (i + 1), 1)
        phase, cycle = i % 15, i // 15
        position = asides[cycle % 2] if phase >= 10 else spot
        puppet = replace(_observation(12, t, 50.0, False), position=position)
        out.append(write_request(PuppetStep(ATTACK, t, (puppet,))))
    return out


@pytest.mark.parametrize(
    ("spot", "asides"),
    [
        ((50.0, 100.0, 0.0), ((50.0, 140.0, 40.0), (50.0, 60.0, 40.0))),
        # The step to one side ends in the next nav area of the upper lane.
        ((90.0, 100.0, 0.0), ((110.0, 140.0, 40.0), (70.0, 60.0, 40.0))),
    ],
)
def test_a_puppet_pinned_at_one_spot_through_its_stuck_recoveries_is_sent_by_another_neighbour(
    spot: Vec3, asides: tuple[Vec3, Vec3]
) -> None:
    brain = PuppetBrain(two_route_map(), JaxScriptedAttackerFactory(), SEED)
    targets = _walk_targets(brain, _recovering_requests(30.0, spot, asides))

    assert targets
    graph = two_route_map().graph()
    shortest, other = (tuple(graph.nodes[a]["position"]) for a in (5, 2))
    assert targets[0] == shortest
    assert other in targets


def test_a_puppet_routes_around_the_areas_its_stage_lost_to_a_broken_floor() -> None:
    sim = two_route_map()
    broken = replace(sim, stages=(replace(sim.stages[0], broken_areas=(5,)),))
    graph = sim.graph()
    shortest, other = (tuple(graph.nodes[a]["position"]) for a in (5, 2))

    before = _walk_targets(PuppetBrain(sim, JaxScriptedAttackerFactory(), SEED), _standing_requests(0.5))
    after = _walk_targets(PuppetBrain(broken, JaxScriptedAttackerFactory(), SEED), _standing_requests(0.5))

    assert before
    assert before[0] == shortest
    assert after
    assert set(after) == {other}


def test_a_puppet_with_no_walk_to_its_goal_walks_toward_the_objective_along_the_nav() -> None:
    sim = two_route_map()
    # Both lanes lose their last area, so no walk from the spawn reaches the objective area 8.
    broken = replace(sim, stages=(replace(sim.stages[0], broken_areas=(4, 7)),))
    graph = sim.graph()

    targets = _walk_targets(PuppetBrain(broken, JaxScriptedAttackerFactory(), SEED), _standing_requests(0.5))

    # Areas 3 and 6 are the nearest reachable to the objective, as near as each other; the lower id, 3, wins,
    # and the walk there starts at area 2, the next area along the upper lane, not at the puppet's own area 1.
    assert targets
    assert set(targets) == {tuple(graph.nodes[2]["position"])}


def test_a_puppet_standing_on_an_area_its_stage_lost_walks_off_to_a_neighbour_that_is_still_there() -> None:
    sim = two_route_map()
    broken = replace(sim, stages=(replace(sim.stages[0], broken_areas=(5,)),))
    bodies = []
    for i in range(5):
        t = round(0.1 * (i + 1), 1)
        puppet = replace(_observation(12, t, 150.0, False), position=(150.0, 50.0, 0.0))
        bodies.append(write_request(PuppetStep(ATTACK, t, (puppet,))))

    targets = _walk_targets(PuppetBrain(broken, JaxScriptedAttackerFactory(), SEED), bodies)

    neighbours = {tuple(sim.graph().nodes[a]["position"]) for a in (1, 6)}
    assert targets
    assert set(targets) <= neighbours


def _far_requests(distance: float) -> list[bytes]:
    """The usual round, with the enemy `distance` units ahead of the puppet that sees it."""
    out = []
    for i in range(80):
        t = round(0.1 * (i + 1), 1)
        seen = _observation(12, t, 50.0 + i, 30 <= i < 45)
        if seen.enemies:
            seen = replace(seen, enemies=(Contact(90, (50.0 + i + distance, 100.0, 0.0)),))
        out.append(write_request(PuppetStep(ATTACK, t, (seen, _observation(13, t, 60.0 + i, False)))))
    return out


@pytest.mark.parametrize(("distance", "aimed"), [(MAX_RANGE, AimAgent(90)), (MAX_RANGE + 1.0, None)])
def test_a_puppet_ignores_an_enemy_beyond_the_simulators_sight_range(distance: float, aimed: AimAgent | None) -> None:
    brain = PuppetBrain(two_route_map(), JaxScriptedAttackerFactory(), SEED)
    answers = [read_response(brain.handle(body)) for body in _far_requests(distance)]

    assert answers[40][0].aim == aimed
