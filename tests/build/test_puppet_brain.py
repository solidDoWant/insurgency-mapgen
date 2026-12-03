"""The puppet brain: scripted policies behind the plugin's HTTP protocol, recorded and replayable."""

import urllib.request
from dataclasses import replace
from pathlib import Path

import pytest

from mapgen.build.brain import (
    BrainServer,
    PuppetBrain,
    area_locator,
    attacker_brain,
    brain_port,
    recorded_answers,
    replay_recording,
)
from mapgen.build.puppet_protocol import (
    PuppetStep,
    next_waypoint,
    read_request,
    read_response,
    to_wire,
    write_request,
    write_response,
)
from mapgen.sim import evolve
from mapgen.sim.intent import IntentPolicy
from mapgen.sim.layered import LayeredAttackerFactory
from mapgen.sim.policy import (
    AimAgent,
    Contact,
    ObjectiveState,
    Observation,
    PathToArea,
    PolicyFormatError,
    StageState,
    Vec3,
    derive_seed,
    replay,
)
from mapgen.sim.scripted import ScriptedAttackerFactory
from tests.sim.test_scripted import ATTACK, two_route_map

SEED = 11


def _observation(player: int, time: float, x: float, seen: bool) -> Observation:
    enemies = (Contact(90, (400.0, 100.0, 0.0)),) if seen else ()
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


def _requests(rounds: int = 1) -> list[bytes]:
    out = []
    for _ in range(rounds):
        for i in range(80):
            t = round(0.1 * (i + 1), 1)
            seen = 30 <= i < 45
            step = PuppetStep(ATTACK, t, (_observation(12, t, 50.0 + i, seen), _observation(13, t, 60.0 + i, False)))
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

    replayed = replay_recording(data, two_route_map(), ScriptedAttackerFactory())

    assert [a for round_ in replayed for a in round_] == answers
    assert recorded_answers(data) == replayed


def test_the_brain_gives_the_commands_the_simulator_policy_gives_for_the_same_observations() -> None:
    sim = two_route_map()
    brain = PuppetBrain(sim, ScriptedAttackerFactory(), SEED)
    locate = area_locator(sim)
    bodies = _requests()
    graph = sim.graph()
    steps = [list(read_request(body, locate).observations) for body in bodies]

    expected = replay(ScriptedAttackerFactory(), sim, StageState(0), round_seed=SEED, team=ATTACK, steps=steps)

    for body, observations, commands in zip(bodies, steps, expected, strict=True):
        wire = read_response(brain.handle(body))
        areas = {o.player: o.nav_area for o in observations}

        def waypoint(player: int, path: PathToArea, areas: dict[int, int] = areas) -> Vec3:
            return next_waypoint(graph, areas[player], path.area)

        want = [to_wire(o.player, c, waypoint) for o, c in zip(observations, commands, strict=True)]
        assert wire == read_response(write_response(want))


def test_a_request_that_goes_back_in_time_starts_a_new_round_with_a_new_policy() -> None:
    brain = PuppetBrain(two_route_map(), ScriptedAttackerFactory(), SEED)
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


def test_a_puppet_walks_toward_the_objective_and_fires_at_the_enemy_it_sees() -> None:
    brain = PuppetBrain(two_route_map(), ScriptedAttackerFactory(), SEED)
    answers = [read_response(brain.handle(body)) for body in _requests()]

    assert (answers[2][0].aim, answers[2][0].fire) == (None, False)
    assert (answers[40][0].aim, answers[40][0].fire) == (AimAgent(90), True)
    assert any(not isinstance(c.move, str) for step in answers for c in step)


def test_a_body_that_is_not_a_request_is_refused() -> None:
    brain = PuppetBrain(two_route_map(), ScriptedAttackerFactory(), SEED)
    with pytest.raises(PolicyFormatError):
        brain.handle(b"{}")


def test_each_round_server_has_its_own_brain_port() -> None:
    assert [brain_port(n) for n in (1, 2, 3)] == [27080, 27081, 27082]


def test_a_brain_with_firing_off_never_fires_but_the_puppets_still_move() -> None:
    firing = PuppetBrain(two_route_map(), ScriptedAttackerFactory(), SEED)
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


def test_a_brain_with_intents_sends_the_layered_policy_s_intents_in_wire_form() -> None:
    sim = two_route_map()
    brain = attacker_brain(sim, SEED, intents=True)
    policy = LayeredAttackerFactory()(sim, StageState(0), derive_seed(SEED, ATTACK), ATTACK)
    assert isinstance(policy, IntentPolicy)
    locate = area_locator(sim)
    graph = sim.graph()
    sent = []
    for body in _requests():
        observations = read_request(body, locate).observations
        wire = read_response(brain.handle(body))
        intents = policy.act_intents(observations)
        for o, w, i in zip(observations, wire, intents, strict=True):
            point = None if i.move_to is None else next_waypoint(graph, o.nav_area, i.move_to)
            assert w.intent == replace(i, move_to=None, move_point=point if i.move_point is None else i.move_point)
            assert (w.stance, w.fire) == ("crouch" if i.crouch else "stand", i.fire)
            sent.append(w)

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
    policy = LayeredAttackerFactory(*evolve.decode(evolve.ATTACK, [genes[n] for n in names]))(
        sim, StageState(0), derive_seed(SEED, ATTACK), ATTACK
    )
    assert isinstance(policy, IntentPolicy)
    locate = area_locator(sim)
    graph = sim.graph()
    sent = 0
    for body in _requests():
        observations = read_request(body, locate).observations
        wire = read_response(brain.handle(body))
        for o, w, i in zip(observations, wire, policy.act_intents(observations), strict=True):
            point = None if i.move_to is None else next_waypoint(graph, o.nav_area, i.move_to)
            assert w.intent == replace(i, move_to=None, move_point=point if i.move_point is None else i.move_point)
            sent += 1
    assert sent


def test_a_strategy_outside_the_parameter_bounds_is_refused_by_the_brain() -> None:
    genes = dict.fromkeys(evolve.names(evolve.ATTACK), 0.0)
    genes[evolve.names(evolve.ATTACK)[0]] = 1e9
    with pytest.raises(evolve.EvolveError):
        attacker_brain(two_route_map(), SEED, strategy=genes)
