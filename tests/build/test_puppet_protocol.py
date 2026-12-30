"""The puppet wire protocol, read and written on the Python side."""

import inspect
import json
import math
import re
import urllib.error
import urllib.request
from dataclasses import fields, replace
from pathlib import Path

import networkx as nx
import pytest
from srctools import Keyvalues

from mapgen.build.aim_range import read_aim_range
from mapgen.build.engine_check import AIM_RANGE_OFFSETS
from mapgen.build.measure import MAX_INVENTORY, read_measurements
from mapgen.build.puppet_level0 import (
    BARREL_TRUST,
    LINE_OF_FIRE_RADIUS,
    LINE_OF_FIRE_RELEASE_MARGIN,
    MAX_BARREL_OFFSET,
    MIN_FIRE_CONE,
    OFFSET_GAIN,
    PITCH_LIMIT,
    RECOVER_SECONDS,
    SHOTGUN_LINE_OF_FIRE_RADIUS,
    SPRINT_SPEED,
    STUCK_SECONDS,
    STUCK_SPEED,
    TARGET_HALF_WIDTH,
    AimKnobs,
    TickAim,
    fire_cone,
    theater_turn_limits,
)
from mapgen.build.puppet_protocol import (
    WIRE_SCHEMA_VERSION,
    PlantedCharge,
    PluginSkill,
    PuppetStep,
    StandInBrain,
    TeamMember,
    WireCommand,
    next_waypoint,
    read_request,
    read_response,
    to_wire,
    write_request,
    write_response,
)
from mapgen.sim.intent import INTENT_SCHEMA_VERSION, PEEK, PIE_CORNER, PRIMITIVES, STRAFE_SHOOT, Intent, Primitive
from mapgen.sim.limits import MAX_CROUCH_SPEED, MIN_REACTION, RUN_SPEED, TURN_RATE
from mapgen.sim.motorconstants import (
    CORNER_RADIUS,
    FIRE_CONE,
    PEEK_HOLD,
    PEEK_OFFSET,
    PIE_SWEEP,
    STRAFE_PERIOD,
    STRAFE_SPEED_FACTOR,
)
from mapgen.sim.policy import (
    AimAgent,
    AimPoint,
    Command,
    Contact,
    Event,
    ObjectiveState,
    Observation,
    PathToArea,
    PolicyFormatError,
    Shot,
    Sound,
)
from tests.build.puppet_source import puppet_source
from tests.build.test_puppet_brain import _observation

FIXTURES = Path(__file__).parent.parent / "fixtures" / "puppet"
PLUGIN = Path(__file__).parents[2] / "images" / "builder" / "sourcemod" / "mapgen_puppet.sp"


def _lines(name: str) -> list[bytes]:
    return [line.encode() for line in (FIXTURES / name).read_text().splitlines() if line.strip()]


def test_recorded_plugin_requests_parse_into_policy_observations() -> None:
    steps = [read_request(line, lambda position: 7) for line in _lines("requests.jsonl")]

    assert [(s.team, s.time, len(s.observations)) for s in steps] == [(2, 0.1, 2), (2, 0.2, 1)]
    first = steps[0].observations[0]
    assert first == Observation(
        time=0.1,
        player=12,
        position=(-512.0, 1024.5, 64.03125),
        nav_area=7,
        view=(90.0, 0.0),
        health=100,
        allies=(Contact(13, (-480.0, 1024.0, 64.0)),),
        objective=ObjectiveState(0, (256.0, 2048.0, 72.0), 0.0, False),
    )
    hurt = steps[1].observations[0]
    assert hurt.enemies == (Contact(4, (200.0, 1900.0, 80.0)),)
    assert hurt.events == (Event("damaged", 0.15, (200.0, 1900.0, 80.0)), Event("heard_shot", 0.12, None))
    assert hurt.objective is None


def test_the_brain_finds_each_observation_s_area_from_its_position() -> None:
    seen = []

    def locate(position: tuple[float, float, float]) -> int:
        seen.append(position)
        return 40 + len(seen)

    step = read_request(_lines("requests.jsonl")[0], locate)

    assert seen == [(-512.0, 1024.5, 64.03125), (-480.0, 1024.0, 64.0)]
    assert [o.nav_area for o in step.observations] == [41, 42]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda d: d.update(schema_version=3), "schema_version"),
        (lambda d: d.pop("skill"), "skill"),
        (lambda d: d["observations"][0].update(nav_area=3), "nav_area"),
        (lambda d: d["observations"][0].update(health="full"), "health"),
        (lambda d: d["observations"][0].update(position=[1.0, 2.0]), "position"),
        (lambda d: d.pop("team"), "team"),
        (lambda d: d.update(charge=[1.0, 2.0, 3.0]), "charge"),
        (lambda d: d.update(charge={"position": [1.0, 2.0], "radius": 600.0}), "charge.position"),
        (lambda d: d.update(charge={"position": [1.0, 2.0, 3.0], "radius": 0.0}), "charge.radius"),
        (lambda d: d.update(charge={"position": [1.0, 2.0, 3.0]}), "charge.radius"),
    ],
)
def test_a_malformed_request_is_refused(change: object, message: str) -> None:
    document = json.loads(_lines("requests.jsonl")[0])
    change(document)  # ty: ignore[not-callable]

    with pytest.raises(PolicyFormatError, match=message):
        read_request(json.dumps(document).encode(), lambda position: 0)


def test_a_written_request_reads_back_to_the_same_observations() -> None:
    step = read_request(_lines("requests.jsonl")[1], lambda position: 5)

    assert read_request(write_request(step), lambda position: 5) == step


def test_a_planted_charge_in_a_request_reads_back_and_its_absence_reads_as_none() -> None:
    step = read_request(_lines("requests.jsonl")[1], lambda position: 5)
    assert step.charge is None
    planted = replace(step, charge=PlantedCharge((10.0, -20.5, 3.0), 600.0))

    assert read_request(write_request(planted), lambda position: 5) == planted
    document = json.loads(write_request(planted))
    assert document["charge"] == {"position": [10.0, -20.5, 3.0], "radius": 600.0}
    assert "charge" not in json.loads(write_request(step))


def test_recorded_brain_answers_parse_on_the_plugin_s_format() -> None:
    answers = [read_response(line) for line in _lines("responses.jsonl")]

    assert answers == [
        [
            WireCommand(12, (-384.0, 1152.0, 64.0), "stand", AimPoint((256.0, 2048.0, 72.0)), False),
            WireCommand(13, "ne", "crouch", None, False),
        ],
        [WireCommand(12, "stop", "prone", AimAgent(4), True)],
        # Walk north, stand, aim far north, fire; user id 64 is no puppet, and the plugin skips it.
        [
            WireCommand(9, "n", "stand", AimPoint((4000.0, 65536.0, 64.0)), True),
            WireCommand(64, "n", "stand", AimPoint((4000.0, 65536.0, 64.0)), True),
        ],
    ]


def test_every_policy_command_written_by_the_brain_parses_on_the_plugin_s_format() -> None:
    commands = [
        Command(move=PathToArea(9), stance="stand", aim=AimPoint((1.0, 2.0, 3.0)), fire=False),
        Command(move="sw", stance="crouch", aim=AimAgent(4), fire=True),
        Command(move="stop", stance="prone"),
    ]
    wire = [to_wire(12 + i, c, lambda player, path: (64.0 * path.area, 0.0, 8.0)) for i, c in enumerate(commands)]

    assert read_response(write_response(wire)) == [
        WireCommand(12, (576.0, 0.0, 8.0), "stand", AimPoint((1.0, 2.0, 3.0)), False),
        WireCommand(13, "sw", "crouch", AimAgent(4), True),
        WireCommand(14, "stop", "prone", None, False),
    ]


def test_a_written_answer_is_byte_identical_across_runs() -> None:
    wire = read_response(_lines("responses.jsonl")[0])

    assert write_response(wire) == write_response(read_response(write_response(wire)))


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda c: c.update(move="up"), "move"),
        (lambda c: c.update(move={"area": 9}), "move"),
        (lambda c: c.update(stance="lying"), "stance"),
        (lambda c: c.update(aim={"agent": 4, "point": [0, 0, 0]}), "aim"),
        (lambda c: c.update(fire=1), "fire"),
        (lambda c: c.pop("player"), "player"),
    ],
)
def test_an_answer_the_plugin_would_refuse_does_not_parse(change: object, message: str) -> None:
    document = json.loads(_lines("responses.jsonl")[0])
    change(document["commands"][0])  # ty: ignore[not-callable]

    with pytest.raises(PolicyFormatError, match=message):
        read_response(json.dumps(document).encode())


def test_the_wire_vocabulary_matches_the_plugin_source() -> None:
    source = puppet_source()

    directions = re.search(r"DIRECTION_NAMES(?:\[\])+\s*=\s*\{([^}]*)\}", source)
    stances = re.search(r"STANCE_NAMES(?:\[\])+\s*=\s*\{([^}]*)\}", source)
    assert directions is not None
    assert stances is not None
    assert tuple(re.findall(r'"(\w+)"', directions.group(1))) == ("stop", "n", "ne", "e", "se", "s", "sw", "w", "nw")
    assert tuple(re.findall(r'"(\w+)"', stances.group(1))) == ("stand", "crouch", "prone")
    assert re.search(rf"#define WIRE_SCHEMA_VERSION {WIRE_SCHEMA_VERSION}\b", source)


def test_path_to_area_becomes_the_centre_of_the_next_area_on_the_shortest_walk() -> None:
    graph: nx.DiGraph[int] = nx.DiGraph()
    centres = {
        1: (0.0, 0.0, 0.0),
        2: (100.0, 0.0, 0.0),
        3: (0.0, 300.0, 0.0),
        4: (200.0, 0.0, 0.0),
        5: (150.0, 0.0, 0.0),
    }
    for area, position in centres.items():
        graph.add_node(area, position=position)
    # Three short steps through 2 and 5 beat two steps through 3, which are longer.
    graph.add_edge(1, 2, distance=100.0)
    graph.add_edge(2, 5, distance=50.0)
    graph.add_edge(5, 4, distance=50.0)
    graph.add_edge(1, 3, distance=300.0)
    graph.add_edge(3, 4, distance=360.0)

    assert next_waypoint(graph, 1, 4) == (100.0, 0.0, 0.0)
    assert next_waypoint(graph, 4, 4) == (200.0, 0.0, 0.0)


def test_the_stand_in_brain_replays_fixed_answers_over_http() -> None:
    answers = [read_response(line) for line in _lines("responses.jsonl")][:2]
    requests = _lines("requests.jsonl")

    with StandInBrain(answers, lambda position: 3) as brain:
        bodies = []
        for request in [*requests, requests[0]]:
            post = urllib.request.Request(brain.url, data=request, method="POST")
            with urllib.request.urlopen(post, timeout=5) as reply:
                bodies.append(reply.read())

    assert [read_response(b) for b in bodies] == [answers[0], answers[1], answers[1]]
    assert [s.time for s in brain.requests] == [0.1, 0.2, 0.1]
    assert isinstance(brain.requests[0], PuppetStep)


def test_a_request_says_whether_the_round_runs() -> None:
    step = read_request(_lines("requests.jsonl")[1], lambda position: 5)
    assert step.running is None
    assert "running" not in json.loads(write_request(step))
    for running in (False, True):
        told = replace(step, running=running)
        assert read_request(write_request(told), lambda position: 5) == told
    body = json.loads(write_request(step))
    with pytest.raises(PolicyFormatError, match=r"request\.running"):
        read_request(json.dumps({**body, "running": 4}).encode(), lambda position: 5)
    sent = r'request\.SetBool\("running", GameRules_GetProp\("m_iGameState"\) == RR_GAME_RUNNING\);'
    assert re.search(sent, _function(puppet_source(), "Timer_Step"))


def test_a_request_says_which_skill_knobs_the_plugin_plays() -> None:
    step = PuppetStep(team=2, time=1.0, observations=(), skill=PluginSkill(0.4, 0.2, 300.0))
    body = json.loads(write_request(step))

    assert read_request(json.dumps(body).encode(), lambda position: 0).skill == step.skill
    add = _function(puppet_source(), "AddSkill")
    assert re.findall(r'skill\.SetFloat\("(\w+)", (\w+)\.FloatValue\)', add) == [
        ("reaction_time", "g_reactionTime"),
        ("tracking_lag", "g_trackingLag"),
        ("turn_rate", "g_turnRate"),
    ]
    assert "AddSkill(request);" in _function(puppet_source(), "Timer_Step")
    del body["skill"]["turn_rate"]
    with pytest.raises(PolicyFormatError, match=r"request\.skill"):
        read_request(json.dumps(body).encode(), lambda position: 0)


def test_a_plugin_of_an_older_version_is_refused_with_the_reason() -> None:
    old = {"schema_version": 1, "team": 2, "time": 1.0, "observations": []}
    with pytest.raises(PolicyFormatError, match="must be 2, not 1: the plugin mapgen_puppet and the brain are from"):
        read_request(json.dumps(old).encode(), lambda position: 0)


def test_the_stand_in_brain_refuses_a_malformed_request() -> None:
    answers = [read_response(_lines("responses.jsonl")[0])]

    with StandInBrain(answers, lambda position: 3) as brain:
        post = urllib.request.Request(brain.url, data=b'{"schema_version": 2}', method="POST")
        with pytest.raises(urllib.error.HTTPError) as error:
            urllib.request.urlopen(post, timeout=5)

    assert error.value.code == 400
    assert brain.requests == []


def test_a_recorded_intent_stream_parses_on_the_plugin_s_format() -> None:
    answers = [read_response(line) for line in _lines("intent_responses.jsonl")]

    first = answers[0][0]
    assert first.intent == Intent(move_point=(-384.0, 1152.0, 64.0), speed=150.0, aim_at=4, fire=True)
    assert first.aim_error == (1.25, -0.5)
    pie, peek = answers[1]
    assert pie.intent == Intent(primitive=Primitive(PIE_CORNER, (0.0, 512.0, 64.0), -1))
    assert peek.intent == Intent(crouch=True, primitive=Primitive(PEEK, (256.0, 2048.0, 72.0), 1))
    assert peek.aim_error == (-2.0, 0.75)
    strafe, plain = answers[2]
    assert strafe.intent is not None
    assert strafe.intent.primitive == Primitive(STRAFE_SHOOT, (256.0, 2048.0, 72.0))
    # A command without an intent runs on the old command path.
    assert (plain.intent, plain.move) == (None, "e")


def test_the_brain_s_intent_encoder_and_the_plugin_s_parser_agree() -> None:
    for line in _lines("intent_responses.jsonl"):
        wire = read_response(line)

        assert read_response(write_response(wire)) == wire
        assert write_response(read_response(write_response(wire))) == write_response(wire)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda i: i.update(move_to=7), "move_to"),
        (lambda i: i.update(schema_version=2), "schema_version"),
        (lambda i: i.update(primitive={"kind": "lean", "point": [0, 0, 0], "side": 1}), "lean"),
        (lambda i: i.update(primitive={"kind": "peek", "point": [0, 0, 0], "side": 0}), "side"),
        (lambda i: i.update(aim_error=[1.0]), "aim_error"),
        (lambda i: i.update(aim_point=[1.0, 2.0]), "aim_point"),
        (lambda i: i.update(crouch=None), "crouch"),
    ],
)
def test_an_intent_the_plugin_would_refuse_does_not_parse(change: object, message: str) -> None:
    document = json.loads(_lines("intent_responses.jsonl")[0])
    change(document["commands"][0]["intent"])  # ty: ignore[not-callable]

    with pytest.raises(PolicyFormatError, match=message):
        read_response(json.dumps(document).encode())


def test_the_brain_never_writes_a_nav_area_into_a_wire_intent() -> None:
    wire = WireCommand(12, "stop", "stand", None, False, intent=Intent(move_to=9))

    with pytest.raises(PolicyFormatError, match="move_to"):
        write_response([wire])


def test_the_plugin_runs_level_zero_with_the_simulator_s_constants() -> None:
    source = puppet_source()

    def define(name: str) -> float:
        found = re.search(rf"#define {name} (\S+)", source)
        assert found is not None, name
        return float(found.group(1))

    assert define("INTENT_SCHEMA_VERSION") == INTENT_SCHEMA_VERSION
    assert define("MAX_SPEED") == RUN_SPEED
    assert define("MAX_CROUCH_SPEED") == MAX_CROUCH_SPEED
    assert define("FIRE_CONE") == FIRE_CONE
    assert define("OFFSET_GAIN") == OFFSET_GAIN
    assert define("MAX_BARREL_OFFSET") == MAX_BARREL_OFFSET
    assert define("BARREL_TRUST") == BARREL_TRUST
    assert define("PITCH_LIMIT") == PITCH_LIMIT
    assert define("TARGET_HALF_WIDTH") == TARGET_HALF_WIDTH
    assert define("MIN_FIRE_CONE") == MIN_FIRE_CONE
    assert define("CORNER_RADIUS") == CORNER_RADIUS
    assert define("PIE_SWEEP") == PIE_SWEEP
    assert define("PEEK_OFFSET") == PEEK_OFFSET
    assert define("PEEK_HOLD") == PEEK_HOLD
    assert define("STRAFE_PERIOD") == STRAFE_PERIOD
    assert define("STRAFE_SPEED_FACTOR") == STRAFE_SPEED_FACTOR
    assert define("STUCK_SPEED") == STUCK_SPEED
    assert define("STUCK_SECONDS") == STUCK_SECONDS
    assert define("RECOVER_SECONDS") == RECOVER_SECONDS
    turn = re.search(r'"mapgen_puppet_turn_rate", "([\d.]+)"', source)
    assert turn is not None
    assert float(turn.group(1)) == TURN_RATE
    reaction = re.search(r'"mapgen_puppet_reaction_time", "([\d.]+)"', source)
    assert reaction is not None
    assert float(reaction.group(1)) == MIN_REACTION
    primitives = re.search(r"PRIMITIVE_NAMES(?:\[\])+\s*=\s*\{([^}]*)\}", source)
    assert primitives is not None
    assert tuple(re.findall(r'"(\w+)"', primitives.group(1))) == PRIMITIVES


def _function(source: str, name: str) -> str:
    """The body of the plugin function `name`, up to the next top-level closing brace."""
    found = re.search(rf"\n[\w ]+ {name}\([^)]*\)\n\{{\n(.*?)\n\}}\n", source, re.S)
    assert found is not None, name
    return found.group(1)


def test_the_plugin_holds_fire_while_the_engine_trace_or_the_radius_finds_a_teammate_in_the_line() -> None:
    source = puppet_source()

    rifle = re.search(r"#define LINE_OF_FIRE_RADIUS (\S+)", source)
    assert rifle is not None
    assert float(rifle.group(1)) == LINE_OF_FIRE_RADIUS
    shotgun = re.search(r"#define SHOTGUN_LINE_OF_FIRE_RADIUS (\S+)", source)
    assert shotgun is not None
    assert float(shotgun.group(1)) == SHOTGUN_LINE_OF_FIRE_RADIUS
    margin = re.search(r"#define LINE_OF_FIRE_RELEASE_MARGIN (\S+)", source)
    assert margin is not None
    assert float(margin.group(1)) == LINE_OF_FIRE_RELEASE_MARGIN

    blocker = _function(source, "TeammateInLineOfFire")
    assert "TR_TraceRayFilterEx(eye, target, MASK_SHOT, RayType_EndPoint, TraceSkipShooter, client)" in blocker
    assert "return entity != shooter;" in _function(source, "TraceSkipShooter")
    assert "TR_GetEntityIndex(trace)" in blocker
    assert "GetClientTeam(hit) == team" in blocker
    assert "GetClientTeam(other) != team" in blocker
    assert ">= radius" in blocker
    # The body of each teammate is checked against the shot to the target and the shot along the view.
    assert "BodyMiss(other, eye, target)" in blocker
    assert "BodyMiss(other, eye, aimed)" in blocker
    body = _function(source, "BodyMiss")
    assert "GetClientAbsOrigin(other, feet);" in body
    assert "GetClientEyePosition(other, head);" in body
    for point in ("feet", "middle", "head"):
        assert f"SegmentMiss({point}, start, end)" in body
    # The segment's ends count: a teammate pressed against the shooter, even behind its eyes, blocks.
    assert "Clamp(GetVectorDotProduct(offset, line) / length2, 0.0, 1.0)" in _function(source, "SegmentMiss")

    check = _function(source, "CheckLineOfFire")
    assert "GetAngleVectors(view, heading, NULL_VECTOR, NULL_VECTOR);" in check
    assert "TeammateInLineOfFire(client, eye, target, aimed, radius, miss, traced)" in check
    assert "fire = false;" in check
    assert "Sidestep(eye, target, at, dx, dy);" in check
    run = source[source.index("public Action OnPlayerRunCmd") :]
    assert "GetClientEyePosition(client, eye);" in run
    # Both the intent path and the held-command path set `fire` before the one check, which comes
    # before the fire button is pressed.
    checked = run.index("CheckLineOfFire(client, eye, view, fire, dx, dy, scale);")
    assert run.index("fire = RunIntent(") < checked
    assert run.index("fire = fire && g_aimKind[client] == AIM_AGENT") < checked
    assert checked < run.index("buttons |= TriggerButtons(client, fire);")
    # The fire button is pressed in one place only, after the check.
    assert run.count("TriggerButtons(") == 1
    assert "INS_ATTACK1;" not in run


def test_the_plugin_knows_a_shotgun_by_the_pellets_that_the_game_gives_its_round() -> None:
    source = puppet_source()
    radius = _function(source, "LineOfFireRadius")
    assert "PelletsOf(weapon) > 1 ? SHOTGUN_LINE_OF_FIRE_RADIUS : LINE_OF_FIRE_RADIUS;" in radius
    assert '"m_hActiveWeapon"' in radius
    pellets = _function(source, "PelletsOf")
    assert "SDKCall(g_ammoRow, table, SDKCall(g_primaryAmmoType, weapon))" in pellets
    assert "LoadFromAddress(row + view_as<Address>(g_ammoPellets), NumberType_Int32)" in pellets
    # A weapon without ammunition has no row, and nothing is read then.
    assert "row == Address_Null ? 1 :" in pellets
    assert "PelletsPrepare(conf);" in source
    assert "SHOTGUN_NAMES" not in source

    prepare = _function(source, "PelletsPrepare")
    games = Keyvalues.parse((PLUGIN.parent / "mapgen_director.games.txt").read_text())
    game = games.find_key("Games").find_key("insurgency")
    signatures = {entry.real_name for entry in game.find_key("Signatures")}
    asked = set(re.findall(r'SDKConf_Signature, "([^"]+)"', prepare))
    assert len(asked) == 3
    assert asked <= signatures
    (offset,) = re.findall(r'conf\.GetOffset\("([^"]+)"\)', prepare)
    (entry,) = [e for e in game.find_key("Offsets") if e.real_name == offset]
    assert entry.find_key("linux").value == "16"


def test_the_plugin_logs_a_line_each_time_a_teammate_starts_to_block_the_shot() -> None:
    source = puppet_source()
    note = _function(source, "NoteBlocker")

    assert '"mapgen_puppet line_of_fire uid=%d blocker=%d team=%d target=%d miss=%.1f trace=%d t=%.2f"' in note
    assert "if (g_lastBlocker[client] != g_blockedBy[client])" in note
    assert "NoteBlocker(client, blocker, userid, miss, traced);" in _function(source, "CheckLineOfFire")


def test_the_plugin_widens_the_radius_by_the_release_margin_after_a_block() -> None:
    source = puppet_source()
    check = _function(source, "CheckLineOfFire")

    held = "return g_lastBlocker[client] == 0 ? radius : radius + LINE_OF_FIRE_RELEASE_MARGIN;"
    assert held in _function(source, "HeldFireRadius")
    widen = check.index("float radius = HeldFireRadius(client);")
    assert widen < check.index("TeammateInLineOfFire(client, eye, target, aimed, radius, miss, traced)")
    # Clearing the block resets the hold, so the plain radius applies again.
    assert "g_lastBlocker[client] = 0;" in check


def test_the_plugin_logs_the_aimed_agent_with_its_team_target_and_angles() -> None:
    source = puppet_source()

    assert "agent:%d team=%d target_live=" in _function(source, "Timer_Diagnostic")
    assert "LiveTarget(other, target);" in _function(source, "CheckLineOfFire")
    assert "GetVectorAngles(direction, g_targetAngles[client]);" in _function(source, "CheckLineOfFire")


def test_the_plugin_s_measurement_lines_parse_with_the_measurement_reader() -> None:
    source = puppet_source() + (PLUGIN.parent / "mapgen_measure.inc").read_text()
    assert '#include "mapgen_measure.inc"' in source
    # Insurgency's own button bits, as tug2's insurgencydy.inc defines them.
    assert "#define INS_JUMP (1 << 1)" in source
    assert "#define INS_RELOAD (1 << 11)" in source
    assert re.search(r'CreateConVar\("mapgen_puppet_measure", "0"', source)
    assert re.search(r'CreateConVar\("mapgen_puppet_measure_weapons", ""', source)
    variants = re.search(r"MEASURE_VARIANTS(?:\[\])+\s*=\s*\{([^}]*)\}", source)
    assert variants is not None
    assert re.findall(r'"(\w+)"', variants.group(1)) == ["hold", "double", "crouch"]
    formats = {f.split()[2]: f for f in re.findall(r'LogToGame\("(mapgen_puppet measure [^"]*)"', source)}
    assert sorted(formats) == [
        "fire",
        "interrupt",
        "jump_apex",
        "magazines",
        "mantle",
        "rack",
        "rack_kit",
        "reload",
        "reload_round",
        "slide",
        "step",
    ]

    lines = [
        "L 12/03/2026 - 08:00:00: " + formats["jump_apex"] % ("fixture_measure", 7, 55.25),
        # Standing at -192, the face 64 units ahead: on top of the ledge, then at its foot.
        formats["mantle"] % ("fixture_measure", 7, "hold", 64, -192.0, 48.0, 0.0, -100.0, 48.0, 64.0, 1),
        formats["mantle"] % ("fixture_measure", 7, "double", 68, -192.0, 144.0, 0.0, -150.0, 144.0, 0.0, 1),
        formats["reload"] % ("fixture_measure", 7, "weapon_m4a1", "tactical", 2.5, 31, 1, 2.5, 2.5, 2.5, 1),
        formats["reload"] % ("fixture_measure", 7, "weapon_m4a1", "empty", 3.25, 30, 1, 3.25, 3.25, 3.25, 1),
        # The tactical reload took the fullest magazine and put the 17-round one back in its place.
        formats["magazines"] % ("fixture_measure", 7, "weapon_m4a1", 17, 31, "0.016", 2.5, "29_30_28", "29_17_28"),
        formats["fire"] % ("fixture_measure", 7, "weapon_m590", 8, 0.95, "semi", 1),
        formats["fire"] % ("fixture_measure", 7, "weapon_m4a1", 30, 0.0857, "auto", 11),
        # The reload time is the press to the end of the reload for every kind, the same as `end`.
        formats["reload"] % ("fixture_measure", 7, "weapon_m590", "tactical", 0.75, 8, 1, 0.5, 0.5, 0.75, 1),
        formats["reload"] % ("fixture_measure", 7, "weapon_m590", "empty", 5.85, 8, 1, 1.0, 4.85, 5.85, 1),
        formats["reload_round"] % ("fixture_measure", 7, "weapon_m590", 0.55),
        formats["interrupt"] % ("fixture_measure", 7, "weapon_m590", 3, 1, 0.6),
        formats["step"] % ("fixture_measure", 7, "jump", "none", "ok", "none", 1, 0),
        formats["step"]
        % ("fixture_measure", 7, "reload_interrupt", "weapon_m4a1", "skipped", "not_round_by_round", 1, 0),
        formats["slide"]
        % (
            "fixture_measure",
            7,
            "weapon_m4a1",
            "fire",
            "flat",
            2.0,
            "-1",
            1,
            287.5,
            110.0,
            "288_300_240_180_120",
            0.55,
            120.5,
            40.0,
            40.0,
            1,
            2,
            1,
            "none",
        ),
        formats["slide"]
        % (
            "fixture_measure",
            7,
            "weapon_m4a1",
            "hold",
            "flat",
            1.5,
            "2.250",
            0,
            280.0,
            108.0,
            "280",
            0.25,
            30.0,
            40.0,
            40.0,
            1,
            -1,
            -1,
            "m_iPlayerFlags_0x40",
        ),
        # The rack times arrive formatted, "-1" for a time the try does not have.
        formats["rack"] % ("fixture_measure", 7, "weapon_m4a1", "give", "wait", "1.5000", "1.5000", "0.0150"),
        formats["rack"] % ("fixture_measure", 7, "weapon_m4a1", "give", "fire", "-1", "0.0150", "1.6000"),
        formats["rack"] % ("fixture_measure", 7, "weapon_m4a1", "give", "redraw", "0.5000", "0.5000", "0.0150"),
        formats["rack_kit"] % ("fixture_measure", 7, "spawn", 2, 3.25),
    ]
    document = read_measurements(lines, {"weapon_m4a1": "rifle", "weapon_m590": "shotgun"})

    assert document["jump_apex"] == {"value": 55.25, "tries": 1}
    assert document["mantle"] == [
        {"variant": "double", "highest_cleared": None, "tries": 1},
        {"variant": "hold", "highest_cleared": 64.0, "tries": 1},
    ]
    assert document["reload"] == [
        {"weapon": "weapon_m4a1", "class": "rifle", "kind": "empty", "seconds": 3.25, "clip_after": 30, "tries": 1},
        {"weapon": "weapon_m4a1", "class": "rifle", "kind": "tactical", "seconds": 2.5, "clip_after": 31, "tries": 1},
        {"weapon": "weapon_m590", "class": "shotgun", "kind": "empty", "seconds": 5.85, "clip_after": 8, "tries": 1},
        {"weapon": "weapon_m590", "class": "shotgun", "kind": "tactical", "seconds": 0.75, "clip_after": 8, "tries": 1},
    ]
    assert document["fire"] == [
        {
            "weapon": "weapon_m4a1",
            "class": "rifle",
            "cycle_seconds": 0.0857,
            "magazine": 30,
            "mode": "auto",
            "tries": 1,
        },
        {"weapon": "weapon_m590", "class": "shotgun", "cycle_seconds": 0.95, "magazine": 8, "mode": "semi", "tries": 1},
    ]
    assert document["reload_round"] == [{"weapon": "weapon_m590", "class": "shotgun", "seconds": 0.55, "tries": 1}]
    assert document["next_magazine"] == {"rule": "fullest", "reason": None, "tries": 1}
    assert document["magazines"][0]["chambered_round"] == "yes"  # ty: ignore[not-subscriptable]
    assert document["round_by_round"] == [
        {
            "weapon": "weapon_m590",
            "class": "shotgun",
            "first_round_seconds": 0.5,
            "round_seconds": 0.55,
            "chamber_seconds": 1.25,
            "chamber_reason": None,
            "interrupt": {"tries": 1, "stopped": 1, "seconds": 0.6},
        }
    ]
    (fired,) = [row for row in document["slide"] if row["variant"] == "fire"]  # ty: ignore[not-iterable]
    assert (fired["distance"], fired["speeds"], fired["fires"], fired["aims"]) == (
        120.5,
        [288.0, 300.0, 240.0, 180.0, 120.0],
        "yes",
        "yes",
    )
    assert document["slide_thresholds"]["gap"] == {"shortest_slid": None, "longest_failed": 2.25}  # ty: ignore[not-subscriptable]
    assert document["rack_extra"] == [
        {
            "weapon": "weapon_m4a1",
            "class": "rifle",
            "source": "give",
            "draw_seconds": 1.0,
            "fire_seconds": 1.1,
            "reason": None,
        }
    ]
    assert document["rack_kit"] == [
        {"kit": "class", "source": "spawn", "weapons": 2, "tries": 1, "seconds": 3.25, "reason": None}
    ]
    assert document["steps"] == [
        {"name": "jump", "weapon": None, "status": "ok", "reason": None, "tries": 1, "failed": 0},
        {
            "name": "reload_interrupt",
            "weapon": "weapon_m4a1",
            "status": "skipped",
            "reason": "not_round_by_round",
            "tries": 1,
            "failed": 0,
        },
    ]


def test_the_magazines_of_a_tactical_try_make_each_next_magazine_rule_load_a_different_one() -> None:
    source = (PLUGIN.parent / "mapgen_measure.inc").read_text()
    found = re.search(r"MEASURE_TACTICAL_SHORT\[MEASURE_ADD_MAGAZINES\]\s*=\s*\{([^}]*)\}", source)
    assert found is not None
    size = 30
    rounds = [size - int(short) for short in found.group(1).split(",")]
    picks = {
        "first": rounds[0],
        "last": rounds[-1],
        "fullest": max(rounds),
    }
    assert len(set(picks.values())) == len(picks)
    assert rounds.count(max(rounds)) == 1
    # The write the tactical try makes uses these counts; other tries write full magazines.
    write = _function(source, "MeasureWriteMagazines")
    assert "MEASURE_TACTICAL_SHORT[i]" in write
    assert "MeasureAddMagazines(client, weapon, tactical);" in source
    assert "MeasureAddMagazines(client, weapon, false);" in source


def test_the_magazine_list_is_read_only_through_a_pointer_with_the_shape_of_the_list() -> None:
    source = _measure_source()
    body = _function(source, "MeasureReadMagazines")
    for check in (
        "memory != elements",
        "used < 0",
        "used > allocated",
        "allocated > MEASURE_MAGAZINE_SLOTS",
        "used > MEASURE_LIST_MAGAZINES",
    ):
        assert check in body
    guard = body.index("return false;", body.index("memory != elements"))
    assert guard < body.index("LoadFromAddress(memory")
    # The list is logged only for a tactical try that ended, with the list read at the press.
    run = _function(source, "MeasureRunCmd")
    assert "if (ended && g_measureListBefore[0] != '\\0')" in run
    assert "if (!tactical || !MeasureReadMagazines(" in run
    assert f"#define MEASURE_LIST_MAGAZINES {MAX_INVENTORY}\n" in source


def test_the_reader_takes_a_round_by_round_reload_logged_after_its_rounds_and_skips_the_clip_lines() -> None:
    source = (PLUGIN.parent / "mapgen_measure.inc").read_text()
    formats = {f.split()[2]: f for f in re.findall(r'LogToGame\("(mapgen_puppet measure [^"]*)"', source)}
    clip = re.search(r'"(mapgen_puppet measure_clip [^"]*)"', source)
    assert clip is not None
    # The plugin logs a round-by-round weapon's reload line once its reload ended, after its rounds,
    # with the clip lines of the reload before them.
    lines = [
        clip.group(1) % (7, "weapon_m590", 0.1, 0, 150, 1),
        formats["reload_round"] % ("fixture_measure", 7, "weapon_m590", 0.5),
        clip.group(1) % (7, "weapon_m590", 1.3, 2, 148, 1),
        formats["reload_round"] % ("fixture_measure", 7, "weapon_m590", 0.75),
        formats["reload"] % ("fixture_measure", 7, "weapon_m590", "empty", 2.2, 8, 1, 0.718, 1.968, 2.2, 1),
        clip.group(1) % (7, "weapon_m4a1", 2.0, 0, 0, 1),
        formats["reload"] % ("fixture_measure", 7, "weapon_m4a1", "empty", 3.1, 30, 1, 3.1, 3.1, 3.1, 1),
    ]
    document = read_measurements(lines, {"weapon_m4a1": "rifle", "weapon_m590": "shotgun"})

    assert document["reload"] == [
        {"weapon": "weapon_m4a1", "class": "rifle", "kind": "empty", "seconds": 3.1, "clip_after": 30, "tries": 1},
        {"weapon": "weapon_m590", "class": "shotgun", "kind": "empty", "seconds": 2.2, "clip_after": 8, "tries": 1},
    ]
    assert document["reload_round"] == [{"weapon": "weapon_m590", "class": "shotgun", "seconds": 0.625, "tries": 2}]


def test_the_plugin_fires_only_when_the_engine_shot_trace_reaches_the_target() -> None:
    source = puppet_source()

    reaches = _function(source, "ShotReaches")
    # A shot trace, the shooter skipped, to the target's eyes and chest, run past each point.
    assert "TR_TraceRayFilterEx(eye, end, MASK_SHOT, RayType_EndPoint, TraceSkipShooter, client)" in reaches
    assert "GetClientEyePosition(other, points[0]);" in reaches
    assert "(points[0][i] - feet[i]) * CHEST_HEIGHT_SHARE" in reaches
    assert "ScaleVector(ray, SHOT_TRACE_OVERSHOOT);" in reaches
    assert "if (hit == other)" in reaches

    check = _function(source, "CheckLineOfFire")
    gate = check.index("if (g_los[client] == 0)")
    assert check.index("g_los[client] = ShotReaches(client, other, eye) ? 1 : 0;") < gate
    assert check.index("fire = false;", gate) < check.index("TeammateInLineOfFire(")
    # The gate runs in every user command, before the fire button is pressed.
    run = source[source.index("public Action OnPlayerRunCmd") :]
    assert run.index("CheckLineOfFire(client, eye, view, fire, dx, dy, scale);") < run.index(
        "buttons |= TriggerButtons(client, fire);"
    )


def test_the_plugin_fires_only_when_the_bullet_from_the_muzzle_reaches_the_target() -> None:
    source = puppet_source()
    gamedata = (PLUGIN.parent / "mapgen_director.games.txt").read_text()

    # The game's FireBullet takes the bullet's start and direction from this function.
    entry = re.search(r'"CINSWeapon::FindMuzzle"\s*\{([^}]*)\}', gamedata)
    assert entry is not None
    assert '"linux"\t\t"@_ZN10CINSWeapon10FindMuzzleER6VectorS1_b"' in entry.group(1)
    start = source[source.index("public void OnPluginStart()") :]
    start = start[: start.index("\n}\n")]
    prep = start[start.index('"CINSWeapon::FindMuzzle"') - 200 :]
    assert "StartPrepSDKCall(SDKCall_Entity);" in prep
    assert prep.count("PrepSDKCall_AddParameter(SDKType_Vector, SDKPass_ByRef, _, VENCODE_FLAG_COPYBACK);") >= 2
    assert "g_findMuzzle = EndPrepSDKCall();" in prep

    path = _function(source, "BulletPath")
    # The gate traces from the eye along the aim direction the command carries, the bullets' path;
    # FindMuzzle described neither.
    assert "start = eye;" in path
    assert "GetAngleVectors(g_cmdAim[client], direction, NULL_VECTOR, NULL_VECTOR);" in path
    assert "g_findMuzzle" not in path

    check = _function(source, "CheckLineOfFire")
    gate = check.index(
        "if (blocker == 0 && AimedShotHit(client, eye, muzzleHit, GetVectorLength(toTarget), point, target) != other)"
    )
    trace = check.index(
        "int muzzleHit = ShotHit(client, muzzle, muzzleDirection, GetVectorLength(toTarget), point, target);"
    )
    assert check.index("BulletPath(client, eye, muzzle, muzzleDirection);") < trace < gate
    shot = _function(source, "ShotHit")
    assert "TR_TraceRayFilterEx(start, end, MASK_SHOT, RayType_EndPoint, TraceSkipShooter, client);" in shot
    assert "ScaleVector(end, distance + SHOT_TRACE_OVERSHOOT);" in shot
    # The gate's trace is the bullet's path with the drawn aim error taken out; with no error it is the
    # muzzle trace itself.
    aimed = _function(source, "AimedShotHit")
    assert aimed.index("return muzzleHit;") < aimed.index("AimedBulletPath(client, eye, start, direction);")
    assert aimed.index("AimedBulletPath(client, eye, start, direction);") < aimed.index(
        "return ShotHit(client, start, direction, distance, point, target);"
    )
    assert "angles = g_cmdAim[client];" in _function(source, "AimedBulletPath")
    assert "ShotPath(" not in check
    assert check.index("fire = false;", gate) < check.index("return;", gate)
    # The teammate check runs along the bullet's path too, from the muzzle, before the gate.
    assert check.index("TeammateInLineOfFire(client, muzzle, target, muzzleEnd, radius, miss, traced)") < gate


def test_the_plugin_turns_the_view_by_the_barrel_error_at_most_the_turn_rate() -> None:
    source = puppet_source()

    steer = _function(source, "SteerBarrel")
    # The barrel is where the bullets leave from and the way they go, read before the turn.
    read = steer.index("BulletPath(client, eye, muzzle, barrel);")
    assert read < steer.index("GetVectorAngles(barrel, barrelAngles);")
    assert "SubtractVectors(target, muzzle, direction);" in steer
    # The steps of TickAim.tick, in the same order: read the barrel off the view, reset or low-pass the
    # offset estimate, aim the view at the aimed point less the estimate, and turn at most a step.
    steps = [
        "float readPitch = WrapAngle(barrelAngles[0] - view[0]);",
        "float readYaw = WrapAngle(barrelAngles[1] - view[1]);",
        "float missYaw = WrapAngle(aimed[1] - view[1] - readYaw);",
        "if (FloatAbs(missYaw) > BARREL_TRUST || FloatAbs(missPitch) > BARREL_TRUST)",
        "g_barrelOffset[client][0] = 0.0;",
        "Clamp(g_barrelOffset[client][1] + OFFSET_GAIN * (readYaw - g_barrelOffset[client][1]),",
        "-MAX_BARREL_OFFSET, MAX_BARREL_OFFSET);",
        "float goalYaw = aimed[1] - g_barrelOffset[client][1];",
        "float goalPitch = Clamp(aimed[0] - g_barrelOffset[client][0], -PITCH_LIMIT, PITCH_LIMIT);",
        "view[1] = WrapAngle(view[1] + Clamp(WrapAngle(goalYaw - view[1]), -step, step));",
        "view[0] = Clamp(view[0] + Clamp(WrapAngle(goalPitch - view[0]), -step, step), -PITCH_LIMIT, PITCH_LIMIT);",
    ]
    places = [steer.index(step) for step in steps]
    assert read < places[0]
    assert places == sorted(places)
    mirror = inspect.getsource(TickAim.tick)
    python_steps = [
        "read_yaw = wrap(barrel[0])",
        "miss_yaw = wrap(aimed_yaw - self.yaw - read_yaw)",
        "if abs(miss_yaw) > BARREL_TRUST or abs(miss_pitch) > BARREL_TRUST:",
        "self.offset_yaw + OFFSET_GAIN * (read_yaw - self.offset_yaw), -MAX_BARREL_OFFSET, MAX_BARREL_OFFSET",
        "goal_yaw = aimed_yaw - self.offset_yaw",
        "goal_pitch = _clamp(aimed_pitch - self.offset_pitch, -PITCH_LIMIT, PITCH_LIMIT)",
        "self.yaw = wrap(self.yaw + _clamp(wrap(goal_yaw - self.yaw), -step, step))",
        "_clamp(self.pitch + _clamp(wrap(goal_pitch - self.pitch), -step, step), -PITCH_LIMIT, PITCH_LIMIT)",
    ]
    python_places = [mirror.index(step) for step in python_steps]
    assert python_places == sorted(python_places)
    # The error is never integrated into the view: the view moves toward a goal, not by a share of the error.
    assert "BARREL_GAIN" not in source
    # The steer error is measured on the barrel read in this tick, before the turn.
    measure = steer.index("g_steerErr[client] = AimError(barrelAngles, aimedDirection);")
    assert read < measure < places[-2]
    assert "aimed[0] = WrapAngle(wanted[0] - errorPitch);" in steer
    assert "aimed[1] = WrapAngle(wanted[1] + errorYaw);" in steer
    # A new target starts a new estimate, for an intent and for a held command.
    run_intent = _function(source, "RunIntent")
    since = run_intent.index("g_aimSince[client] = now;")
    assert run_intent.index("g_barrelOffset[client][0] = 0.0;") > since

    # Both the intent and a held command aim with it, at the turn limit of the puppet's state.
    run = _function(source, "RunIntent")
    assert "float step = TurnStep(client, tick);" in run
    assert (
        "SteerBarrel(client, eye, target, g_intentAimError[client][0], g_intentAimError[client][1], step, view);" in run
    )
    assert "TurnToward(view[1], wanted[1]" not in run
    held = _function(source, "HeldCommandView")
    # A command without an intent steers to its target plus the aim error the brain drew, as an intent does.
    assert "SteerBarrel(client, eye, target, g_aimError[client][0], g_aimError[client][1], step, view);" in held
    # Each command starts with no steer error, so a tick that does not steer cannot fire on an old one.
    command_start = source[source.index("public Action OnPlayerRunCmd") :]
    assert command_start.index("g_steerErr[client] = -1.0;") < command_start.index(
        "fire = RunIntent(client, origin, eye, view, dx, dy, input);"
    )
    # The muzzle gate still runs on the view the command carries, after the turn.
    command = source[source.index("public Action OnPlayerRunCmd") :]
    assert command.index("fire = RunIntent(client, origin, eye, view, dx, dy, input);") < command.index(
        "CheckLineOfFire(client, eye, view, fire, dx, dy, scale);"
    )


def test_the_plugin_writes_the_view_where_the_weapon_may_read_its_fire_direction() -> None:
    source = puppet_source()
    measure = (PLUGIN.parent / "mapgen_measure.inc").read_text()

    assert re.search(r'CreateConVar\("mapgen_puppet_fire_angles", "3", "[^"]*", _, true, 0\.0, true, 3\.0\)', source)
    assert "#define FIRE_ANGLES_EYE_PROP 1\n" in source
    assert "#define FIRE_ANGLES_VIEWMODEL 2\n" in source
    hold = _function(source, "HoldFireAngles")
    eye_prop = hold.index("if ((mode & FIRE_ANGLES_EYE_PROP) != 0")
    assert eye_prop < hold.index('SetEntPropFloat(client, Prop_Send, "m_angEyeAngles[0]", view[0]);')
    assert eye_prop < hold.index('SetEntPropFloat(client, Prop_Send, "m_angEyeAngles[1]", view[1]);')
    view_model = hold.index("if ((mode & FIRE_ANGLES_VIEWMODEL) != 0")
    assert view_model < hold.index('int viewModel = GetEntPropEnt(client, Prop_Send, "m_hViewModel", 0);')
    assert view_model < hold.index("TeleportEntity(viewModel, eye, view, NULL_VECTOR);")

    # Every puppet command and every measuring command writes the view there, after the player's view.
    run = source[source.index("public Action OnPlayerRunCmd(") :]
    teleport = run.index("TeleportEntity(client, NULL_VECTOR, view, NULL_VECTOR);")
    assert teleport < run.index("HoldFireAngles(client, view);") < run.index("buttons |= TriggerButtons(client, fire);")
    measure_run = _function(measure, "MeasureRunCmd")
    measure_teleport = measure_run.index("TeleportEntity(client, NULL_VECTOR, angles, NULL_VECTOR);")
    assert measure_teleport < measure_run.index("HoldFireAngles(client, angles);")
    assert measure_run.index("HoldFireAngles(client, angles);") < measure_run.index(
        "if (client != g_measureClient || g_measureState == MEASURE_DONE)"
    )


def test_each_queued_command_carries_the_held_view_as_its_aim_direction() -> None:
    source = puppet_source()

    # Insurgency's CUserCmd: vtable pointer, command_number, tick_count, viewangles (12 bytes), then
    # the aim direction the bullets leave along.
    assert "#define USERCMD_COMMAND_NUMBER 4\n" in source
    assert "#define USERCMD_TICK_COUNT 8\n" in source
    assert "#define USERCMD_AIM_DIRECTION 24\n" in source
    frame = _function(source, "OnGameFrame")
    held = frame.index("GetClientEyeAngles(client, aim);")
    kept = frame.index("g_cmdAim[client] = aim;")
    heading = frame.index("GetAngleVectors(aim, heading, NULL_VECTOR, NULL_VECTOR);")
    write = frame.index("WriteCommandInt(USERCMD_AIM_DIRECTION + 4 * axis, view_as<int>(heading[axis]));")
    assert "for (int axis = 0; axis < 3; axis++)" in frame
    # The muzzle angles: four QAngle and Vector fields and the scalar fields further on.
    assert "#define USERCMD_MUZZLE_ANGLES 112\n" in source
    muzzle = frame.index("WriteCommandInt(USERCMD_MUZZLE_ANGLES + 4 * axis, view_as<int>(aim[axis]));")
    assert held < muzzle < frame.index("SDKCall(g_processUsercmds, client, g_userCmd, 1, 1, 0, false);")
    queue = frame.index("SDKCall(g_processUsercmds, client, g_userCmd, 1, 1, 0, false);")
    assert held < kept < queue
    assert held < heading < write < queue
    # FindMuzzle steers and gates nothing: it is only logged.
    for name in ("SteerBarrel", "CheckLineOfFire", "BulletPath"):
        assert "g_findMuzzle" not in _function(source, name)
    assert "AXIS_TOLERANCE" not in source
    assert "ShotPath" not in source


def test_each_queued_command_gets_the_random_seed_of_its_own_command_number() -> None:
    source = puppet_source()
    games = (PLUGIN.parent / "mapgen_director.games.txt").read_text()

    # The seed field of Insurgency's CUserCmd, where the server's ReadUsercmd stores
    # MD5_PseudoRandom(command_number) & 0x7fffffff for a network client's command.
    assert "#define USERCMD_RANDOM_SEED 64\n" in source
    assert re.search(r'"MD5_PseudoRandom"\s*\{[^}]*"linux"\s*"@_Z16MD5_PseudoRandomj"', games)
    assert 'PrepSDKCall_SetFromConf(conf, SDKConf_Signature, "MD5_PseudoRandom")' in source
    seed = _function(source, "CommandSeed")
    assert "return SDKCall(g_md5PseudoRandom, commandNumber) & 0x7fffffff;" in seed
    # Without the symbol the number itself is the seed: still one seed per command.
    assert "return commandNumber & 0x7fffffff;" in seed

    # Every queued command takes a new number, and in an aim-distance or counterattack try its seed comes from it,
    # so no two commands (and no two shots) of the try share a seed. Other commands keep the seed 0.
    frame = _function(source, "OnGameFrame")
    number = frame.index("g_commandNumber++;")
    write = frame.index(
        "WriteCommandInt(USERCMD_RANDOM_SEED, "
        "MeasureAimRangeSeeds(client) || CounterattackOn() ? CommandSeed(g_commandNumber) : 0);"
    )
    queue = frame.index("SDKCall(g_processUsercmds, client, g_userCmd, 1, 1, 0, false);")
    assert number < write < queue
    assert frame.count("g_commandNumber++;") == 1
    assert frame.count("USERCMD_RANDOM_SEED") == 1
    measure = (PLUGIN.parent / "mapgen_measure.inc").read_text()
    seeds = _function(measure, "MeasureAimRangeSeeds")
    assert "client == g_measureClient" in seeds
    assert "g_tryRange[g_measureTry]" in seeds


def test_the_aim_range_line_logs_the_eye_read_at_the_trigger_press() -> None:
    measure = (PLUGIN.parent / "mapgen_measure.inc").read_text()

    # The press is in the command the shot fires from, read before the command moves the puppet.
    act = _function(measure, "MeasureWallAct")
    press = act.index("buttons |= INS_ATTACK1;\n        g_measureTriggerDown = true;\n        g_rangeFireTick")
    assert press < act.index("GetClientEyePosition(client, g_rangeFireEye);")
    damage = _function(measure, "MeasureAimRangeDamage")
    line = re.search(r'LogToGame\("(mapgen_puppet aim_range [^"]*)"', damage)
    fire = re.search(r'LogToGame\("(mapgen_puppet aim_range_fire [^"]*)", (.*)\);', damage)
    tick = re.search(r'LogToGame\("mapgen_puppet aim_range_tick ', damage)
    assert line is not None
    assert fire is not None
    assert tick is not None
    # The fire line comes after the shot's line, which an older reader then still takes, and before
    # the tick line.
    assert line.start() < fire.start() < tick.start()
    assert fire.group(2) == "g_rangeFireEye[0], g_rangeFireEye[1], g_rangeFireEye[2]"
    # The reader takes the logged line: the angle runs from the fire eye.
    shot = line.group(1) % (2, "weapon_m4a1", 250, 0.0, 0.0, 250.0, 0.0, 64.0, 0.0, 9.0, 64.0, 0.0, 0.0, 1.0)
    document = read_aim_range(
        [
            "L 12/05/2026 - 10:00:00: mapgen_puppet aim_range_mode stance=stand speed=0.0 sights=0",
            f"L 12/05/2026 - 10:00:00: {shot}",
            f"L 12/05/2026 - 10:00:00: {fire.group(1) % (0.0, 0.0, 64.0)}",
        ]
    )
    groups: list[dict[str, object]] = document["groups"]  # ty: ignore[invalid-assignment]
    (group,) = groups
    assert group["shots"] == 1


def test_the_plugin_wraps_every_angle_into_minus_180_exclusive_to_180_inclusive() -> None:
    source = puppet_source()

    wrap_angle = _function(source, "WrapAngle")
    assert "while (angle > 180.0)" in wrap_angle
    assert "while (angle <= -180.0)" in wrap_angle
    check = _function(source, "CheckLineOfFire")
    assert "g_targetAngles[client][1] = WrapAngle(g_targetAngles[client][1]);" in check


@pytest.mark.parametrize(
    ("distance", "cone"),
    [
        (48.0, FIRE_CONE),
        (16.0 / math.tan(math.radians(FIRE_CONE)), FIRE_CONE),
        (
            16.0 / math.tan(math.radians(FIRE_CONE)) + 1.0,
            math.degrees(math.atan2(16.0, 16.0 / math.tan(math.radians(FIRE_CONE)) + 1.0)),
        ),
        (300.0, math.degrees(math.atan2(16.0, 300.0))),
        (16.0 / math.tan(math.radians(1.5)), 1.5),
        (16.0 / math.tan(math.radians(1.5)) + 1.0, 1.5),
        (5000.0, 1.5),
        (0.0, FIRE_CONE),
    ],
)
def test_the_fire_cone_is_the_angle_half_a_body_covers_between_one_and_a_half_and_five_degrees(
    distance: float, cone: float
) -> None:
    assert fire_cone(distance) == pytest.approx(cone, abs=1e-9)


def test_the_plugin_fires_only_when_the_barrel_read_in_the_tick_is_inside_the_fire_cone() -> None:
    source = puppet_source()

    cone = _function(source, "FireCone")
    assert "float size = RadToDeg(ArcTangent2(TARGET_HALF_WIDTH, distance));" in cone
    assert "return Clamp(size, MIN_FIRE_CONE, FIRE_CONE);" in cone
    check = _function(source, "CheckLineOfFire")
    measured = check.index("g_fireCone[client] = FireCone(GetVectorLength(toTarget));")
    gate = check.index("if (g_steerErr[client] < 0.0 || g_steerErr[client] > g_fireCone[client])")
    assert measured < gate < check.index("if (g_los[client] == 0)")
    assert check.index("if (!fire)") < gate
    assert "fire = false;" in check[gate : check.index("if (g_los[client] == 0)")]


def test_the_plugin_logs_the_barrel_error_on_every_input_line_and_each_tick_after_a_new_target() -> None:
    source = puppet_source()

    diagnostic = _function(source, "Timer_Diagnostic")
    line = re.search(r'LogToGame\("(mapgen_puppet input [^"]*)"', diagnostic)
    assert line is not None
    assert " fire=%d muzzle_err=%.1f steer_err=%.1f fire_cone=%.1f usercmds=%d " in line.group(1)
    assert (
        "g_fire[client],\n            g_muzzleErr[client], g_steerErr[client], g_fireCone[client], g_userCmds[client],"
        in (diagnostic)
    )

    steer = _function(source, "LogSteer")
    line = re.search(r'LogToGame\("(mapgen_puppet steer [^"]*)"', steer)
    assert line is not None
    assert line.group(1) == (
        "mapgen_puppet steer uid=%d target=%d muzzle_err=%.1f steer_err=%.1f fire_cone=%.1f range=%.1f "
        "since=%.3f t=%.2f"
    )
    assert "if (now - g_steerSince[client] <= STEER_LOG_SECONDS)" in steer
    assert "g_steerSince[client] = now;" in steer[steer.index("if (g_steerTarget[client] != userid)") :]
    # Every tick with a living target writes it, after the barrel error of that tick is known.
    check = _function(source, "CheckLineOfFire")
    assert (
        check.index("g_fireCone[client] = FireCone(")
        < check.index("LogSteer(client, userid);")
        < check.index("if (!fire)")
    )


def test_the_plugin_logs_where_the_bullet_leaves_from_on_each_shot() -> None:
    source = puppet_source()

    check = _function(source, "CheckLineOfFire")
    assert "g_muzzleOffset[client] = GetVectorDistance(eye, muzzle);" in check
    assert "g_muzzleErr[client] = AimError(muzzleAngles, toTarget);" in check
    shot = _function(source, "NoteShot")
    line = re.search(r'LogToGame\("(mapgen_puppet shot [^"]*)"', shot)
    assert line is not None
    assert "los=%d muzzle_hit=%d muzzle_offset=%.1f muzzle_err=%.1f range=%.1f" in line.group(1)
    assert "g_los[client], g_muzzleHit[client], g_muzzleOffset[client], g_muzzleErr[client], g_range[client]" in shot


def test_the_plugin_logs_the_angle_between_the_view_and_the_target() -> None:
    source = puppet_source()

    error = _function(source, "AimError")
    assert "GetAngleVectors(view, heading, NULL_VECTOR, NULL_VECTOR);" in error
    assert "RadToDeg(ArcCosine(Clamp(GetVectorDotProduct(heading, unit), -1.0, 1.0)))" in error
    assert "g_aimErr[client] = AimError(view, direction);" in _function(source, "CheckLineOfFire")


def test_the_plugin_logs_every_hit_a_puppet_lands() -> None:
    hurt = _function(puppet_source(), "Event_PlayerHurt")

    assert '"mapgen_puppet hit uid=%d victim=%d victim_team=%d damage=%d hitgroup=%d weapon=%s t=%.2f"' in hurt
    assert "GetClientWeapon(attacker, weapon, sizeof(weapon));" in hurt
    assert "IsPuppet(attacker)" in hurt
    for field in ("attacker", "userid", "dmg_health", "hitgroup"):
        assert f'event.GetInt("{field}")' in hurt
    # The hit line comes before the return that skips victims that are not puppets.
    assert hurt.index("mapgen_puppet hit") < hurt.index("if (victim == 0 || !IsPuppet(victim))")


def test_the_plugin_turns_on_hit_logging_in_every_round_it_runs() -> None:
    configs = _function(puppet_source(), "OnConfigsExecuted")

    assert "HoldLogDetail();" in configs
    assert ".IntValue = LOG_DETAIL;" in _function(puppet_source(), "HoldLogDetail")


def test_the_plugin_taps_the_trigger_at_the_weapon_s_cycle_rate() -> None:
    source = puppet_source()
    # Insurgency's own button bits, as tug2's insurgencydy.inc defines them.
    assert "#define INS_ATTACK1 (1 << 0)" in source
    assert "#define INS_SPRINT (1 << 15)" in source

    trigger = _function(source, "TriggerButtons")
    # The trigger goes down only when it was up in the previous command and the weapon can fire again,
    # so a semi-automatic or pump weapon sees press, release, press.
    assert "fire && !g_triggerDown[client] && CanFire(client, weapon)" in trigger
    assert "g_triggerDown[client] = (buttons & INS_ATTACK1) != 0;" in trigger
    ready = _function(source, "WeaponReady")
    assert 'return GetEntPropFloat(weapon, Prop_Send, "m_flNextPrimaryAttack") <= GetGameTime();' in ready

    run = _function(source, "OnPlayerRunCmd")
    cleared = re.search(r"buttons &= ~\(([^)]*)\);", run)
    assert cleared is not None
    assert {"INS_ATTACK1", "INS_RELOAD", "INS_SPRINT"} <= {b.strip() for b in cleared.group(1).split("|")}
    assert "buttons |= TriggerButtons(client, fire);" in run
    # The fire button is pressed nowhere else: a held trigger fires a semi-automatic weapon only once.
    assert "buttons |= INS_ATTACK1;" not in run
    assert run.index("CheckLineOfFire(client, eye, view, fire, dx, dy, scale);") < run.index("TriggerButtons(")


def test_a_trigger_waits_for_the_clock_of_the_player() -> None:
    """The next attack time of a gun is on the player's clock, which runs ahead of the server's: a trigger that
    waits for the server's clock fires each round 2 ticks late."""
    can_fire = _function(puppet_source(), "CanFire")
    assert 'GetEntProp(client, Prop_Send, "m_nTickBase")' in can_fire
    assert "GetGameTime" not in can_fire


def test_an_empty_puppet_reloads_once_for_an_order_and_not_without_one() -> None:
    source = puppet_source()
    press = _function(source, "ReloadPress")
    # Without an order only a measurement reloads an empty gun: the convar is off in play.
    assert "(!g_reloadOrder[client] && (rounds != 0 || !ReloadsByItself(client)))" in press
    own = _function(source, "ReloadsByItself")
    assert "return g_autoReload.BoolValue || FireControlShooting(client);" in own
    assert 'CreateConVar("mapgen_puppet_auto_reload", "0"' in source
    # An order is one press: the press uses it up, and so does a reload that already runs.
    assert press.count("g_reloadOrder[client] = false;") == 2
    assert press.rindex("g_reloadOrder[client] = false;") < press.index("return true;")
    assert press.index("InReload(weapon)") < press.index("g_reloadDown[client]")

    trigger = _function(source, "TriggerButtons")
    assert trigger.count("INS_RELOAD;") == 1
    order = trigger.index("if (ReloadPress(client, weapon, rounds))")
    assert order < trigger.index("buttons |= INS_RELOAD;") < trigger.index("buttons |= INS_ATTACK1;")
    assert "g_reloadDown[client] = (buttons & INS_RELOAD) != 0;" in trigger


def test_a_reload_order_comes_from_the_intent_or_from_a_command_without_one() -> None:
    source = puppet_source()
    orders = _function(source, "OrdersReload")
    without = orders.index('!command.HasKey("intent") || command.IsNull("intent")')
    assert without < orders.index('command.GetBool("reload")') < orders.index('intent.GetBool("reload")')
    apply = _function(source, "ApplyCommand")
    # Only a command that is applied orders.
    assert apply.rindex("return COMMAND_BAD;") < apply.index("OrdersReload(command)") < apply.index("COMMAND_APPLIED")


def test_an_observation_tells_what_a_reload_depends_on() -> None:
    source = puppet_source()
    assert "AddGun(observation, client);" in _function(source, "Observe")
    gun = _function(source, "GunState")
    assert re.findall(r'gun\.Set\w+\("(\w+)"', gun) == [
        "rounds",
        "chambered",
        "magazines",
        "magazine_size",
        "reloading",
    ]
    # A value that cannot be read leaves the whole key out.
    assert gun.index("clip < 0 || spares < 0") < gun.index("return null;") < gun.index("new JSONObject()")


def test_the_plugin_logs_each_drop_of_the_magazine_as_a_shot() -> None:
    source = puppet_source()

    clip = _function(source, "ActiveWeapon")
    assert 'GetEntPropEnt(client, Prop_Send, "m_hActiveWeapon")' in clip
    assert 'GetEntProp(weapon, Prop_Send, "m_iClip1")' in clip
    # The clip before the command is read where the buttons are set, the clip after once it ran.
    assert "g_clipBefore[client] = clip;" in _function(source, "TriggerButtons")
    assert "NoteShot(client, buttons);" in _function(source, "OnPlayerRunCmdPost")

    shot = _function(source, "NoteShot")
    # The round in the chamber counts: the last round of a gun leaves the clip at 0, and a pump gun fills its chamber
    # from the clip only after the shot.
    assert "g_roundsBefore[client] - LoadedRounds(weapon, clip)" in shot
    assert "MagazineChambered(weapon) == 1" in _function(source, "LoadedRounds")
    assert "clip < 0 || fired <= 0" in shot
    assert "g_shots[client] += fired;" in shot
    line = re.search(r'LogToGame\("(mapgen_puppet shot [^"]*)"', shot)
    assert line is not None
    assert line.group(1).startswith("mapgen_puppet shot uid=%d weapon=%s clip_before=%d clip_after=%d sprint=%d ")
    assert "(buttons & INS_SPRINT) != 0" in shot

    diagnostic = re.search(r'LogToGame\("(mapgen_puppet input [^"]*)"', source)
    assert diagnostic is not None
    assert " weapon=%s clip=%d shots=%d sprint=%d t=%.2f" in diagnostic.group(1)
    assert "g_shots[client] = 0;" in _function(source, "Timer_Diagnostic")


def test_the_plugin_holds_hit_logging_at_level_three_and_logs_it_each_round() -> None:
    source = puppet_source()

    assert "#define LOG_DETAIL 3" in source
    # The value is set again at each round start, and put back whenever a config changes it.
    assert "HoldLogDetail();" in _function(source, "OnConfigsExecuted")
    assert "HoldLogDetail();" in _function(source, "Event_RoundStart")
    assert "AddChangeHook(LogDetailChanged)" in _function(source, "OnPluginStart")
    assert "convar.IntValue = LOG_DETAIL;" in _function(source, "LogDetailChanged")
    hold = _function(source, "HoldLogDetail")
    assert 'FindConVar("mp_logdetail")' in hold
    assert '"mapgen_puppet logdetail value=%d before=%d t=%.2f"' in hold
    assert '"mapgen_puppet logdetail value=missing t=%.2f"' in hold


def test_the_plugin_switches_a_weapon_that_fires_on_its_own_to_one_round_per_press() -> None:
    source = puppet_source()
    # Insurgency's own button bit, as tug2's insurgencydy.inc defines it.
    assert "#define INS_FIREMODE (1 << 12)" in source

    shot = _function(source, "NoteShot")
    # More than one round from one trigger press: a burst, which goes on after the trace fails.
    assert "g_roundsSincePress[client] += fired;" in shot
    assert "if (g_roundsSincePress[client] > 1)" in shot
    assert "g_switchMode[client] = ref;" in shot

    trigger = _function(source, "TriggerButtons")
    switch = trigger.index("buttons |= INS_FIREMODE;")
    assert trigger.index("g_switchMode[client] == g_clipWeapon[client]") < switch
    # The switch takes the place of the trigger in that command.
    assert switch < trigger.index("buttons |= INS_ATTACK1;")
    assert "g_roundsSincePress[client] = 0;" in trigger
    assert '"mapgen_puppet fire_mode uid=%d weapon=%s t=%.2f"' in trigger

    run = _function(source, "OnPlayerRunCmd")
    cleared = re.search(r"buttons &= ~\(([^)]*)\);", run)
    assert cleared is not None
    assert "INS_FIREMODE" in {b.strip() for b in cleared.group(1).split("|")}


def test_the_plugin_aims_the_view_at_the_lagged_target_and_traces_at_the_live_one() -> None:
    source = puppet_source()

    lead = _function(source, "Lead")
    assert 'GetEntPropVector(other, Prop_Data, "m_vecAbsVelocity", velocity);' in lead
    assert "ScaleVector(velocity, GetTickInterval());" in lead
    live = _function(source, "LiveTarget")
    assert "GetClientEyePosition(other, out);" in live
    assert "Lead(other, out);" in live
    # The view trails the target by the tracking lag on both paths; the line of fire checks the live target.
    for view in ("RunIntent", "HeldCommandView"):
        body = _function(source, view)
        assert "LaggedTarget(client, other, target);" in body
        assert "LiveTarget(" not in body
    assert "LiveTarget(other, target);" in _function(source, "CheckLineOfFire")
    lagged = _function(source, "LaggedTarget")
    assert "float lag = g_trackingLag.FloatValue + float(g_heldSteps[client]) * DECISION_STEP;" in lagged
    assert "float cutoff = GetGameTime() - lag + 0.000001;" in lagged
    assert "RecordEyeHistory();" in _function(source, "OnGameFrame")
    reaches = _function(source, "ShotReaches")
    assert "Lead(other, points[p]);" in reaches
    assert reaches.index("CHEST_HEIGHT_SHARE") < reaches.index("Lead(other, points[p]);")


def test_the_plugin_logs_the_live_target_the_brain_s_target_and_the_range() -> None:
    source = puppet_source()

    diagnostic = _function(source, "Timer_Diagnostic")
    assert (
        '"agent:%d team=%d target_live=%.1f,%.1f,%.1f target_brain=%s brain_shift=%.1f range=%.1f '
        'aim_angles=%.1f,%.1f blocked=%d los=%d aim_err=%.1f"'
    ) in diagnostic
    # The brain's target is the position the answered request showed it, kept when the answer comes.
    contacts = _function(source, "AddContacts")
    assert "g_seenPos[puppet][other] = position;" in contacts
    assert "g_seen[puppet][other] = true;" in contacts
    answer = _function(source, "OnAnswer")
    assert answer.index("KeepBrainView();") < answer.index("ApplyCommand(")
    check = _function(source, "CheckLineOfFire")
    assert "g_range[client] = GetVectorDistance(eye, target);" in check
    assert "GetVectorDistance(g_brainPos[client][other], feet)" in check
    assert "g_los[client] = 0;" in check
    assert check.index("g_los[client] = 0;") < check.index("if (other == 0")

    shot = _function(source, "NoteShot")
    line = re.search(r'LogToGame\("(mapgen_puppet shot [^"]*)"', shot)
    assert line is not None
    assert line.group(1) == (
        "mapgen_puppet shot uid=%d weapon=%s clip_before=%d clip_after=%d sprint=%d target=%d los=%d"
        " muzzle_hit=%d muzzle_offset=%.1f muzzle_err=%.1f range=%.1f find_muzzle_false=%s find_muzzle_true=%s t=%.2f"
    )


def test_the_measuring_puppet_never_calls_get_magazines() -> None:
    # GetMagazines creates the inventory entry it is asked for, so a probe that called it would change
    # what it measures. Only RoundCount, which reads, stays in the gamedata.
    games = Keyvalues.parse((PLUGIN.parent / "mapgen_director.games.txt").read_text())
    signatures = {
        kv.real_name: kv["linux"] for kv in games.find_key("Games").find_key("insurgency").find_key("Signatures")
    }
    assert "CINSPlayer::GetMagazines" not in signatures
    assert signatures["CINSWeaponMagazines::RoundCount"] == "@_ZN19CINSWeaponMagazines10RoundCountEv"
    source = _measure_source()
    assert '"CINSPlayer::GetMagazines"' not in source
    assert "g_getMagazines" not in source
    assert "MeasurePrepareMagazines();" in puppet_source()


def test_the_magazine_probe_reads_the_players_magazine_map_bounded_by_its_last_slot() -> None:
    source = _measure_source()
    assert "#define MEASURE_MAGAZINE_MAP 0x17d8" in source
    # The map's node numbers are 16 bits wide, as the words of the map on the round server show: the
    # last allocated slot shares its word with the first free one, and a node is four 16-bit links,
    # the key and the value.
    for define in (
        "#define MEASURE_MAP_ELEMENTS 0x04",
        "#define MEASURE_MAP_ALLOCATED 0x08",
        "#define MEASURE_MAP_LAST 0x16",
        "#define MEASURE_MAP_MIRROR 0x18",
        "#define MEASURE_NODE_SIZE 16",
        "#define MEASURE_NODE_KEY 0x08",
        "#define MEASURE_NODE_VALUE 0x0c",
    ):
        assert define in source
    find = _function(source, "MeasureMagazines")
    assert "GetEntityAddress(client)" in find
    assert "MEASURE_MAGAZINE_MAP" in find
    # The map is followed only when its element pointer and the tree's own copy of it agree, its
    # counts are in range and its last used slot is inside the allocation.
    assert "elements != mirror" in find
    assert "last >= allocated" in find
    assert "allocated > MEASURE_MAGAZINE_NODES" in find
    walk = find.index("for (int slot = 0; slot <= last; slot++)")
    assert find.index("last >= allocated") < walk
    assert find.index("MeasureIsPointer(elements)") < walk
    # A free slot links left to itself and is skipped; the value is followed only when it is a pointer.
    assert "left == slot" in find[walk:]
    assert "MEASURE_MAP_LAST), NumberType_Int16) & 0xFFFF" in find
    assert "LoadFromAddress(node, NumberType_Int16) & 0xFFFF" in find
    assert find.index("MeasureIsPointer(value)", walk) < find.index("LoadFromAddress(view_as<Address>(value)", walk)
    pointer = _function(source, "MeasureIsPointer")
    assert "0x10000" in pointer


def test_the_magazine_probe_logs_the_decoded_round_counts_not_raw_words() -> None:
    source = _measure_source()
    assert "MEASURE_MAGAZINE_WORDS" not in source
    probe = _function(source, "MeasureLogMagazines")
    assert "MeasureReadMagazines(magazines, list, sizeof(list))" in probe
    assert "SDKCall(g_roundCount, magazines)" in probe
    assert probe.index("if (magazines != Address_Null") < probe.index("SDKCall(g_roundCount, magazines)")
    line = re.search(r'"(mapgen_puppet measure_magazines [^"]*)"', probe)
    assert line is not None
    assert line.group(1).endswith(" rounds=%d magazines=%s")
    assert "words=" not in line.group(1)
    readme = (PLUGIN.parent / "README.md").read_text()
    assert "`mapgen_puppet measure_magazines uid=U weapon=W seconds=T type=Y address=A rounds=R magazines=M`" in readme


def test_the_magazine_probe_logs_with_every_clip_line_of_a_reload() -> None:
    source = (PLUGIN.parent / "mapgen_measure.inc").read_text()
    run = _function(source, "MeasureRunCmd")
    clip = run.index("MeasureLogClip(client, weapon, elapsed);")
    probe = run.index("MeasureLogMagazines(client, weapon, elapsed);")
    due = run.index("g_measureClipLogAt = now + MEASURE_CLIP_LOG_SECONDS;")
    assert clip < probe < due
    assert "#define MEASURE_CLIP_LOG_SECONDS 0.1" in source


def test_the_reader_ignores_the_magazine_probe_lines() -> None:
    source = (PLUGIN.parent / "mapgen_measure.inc").read_text()
    formats = {f.split()[2]: f for f in re.findall(r'LogToGame\("(mapgen_puppet measure [^"]*)"', source)}
    probe = re.search(r'"(mapgen_puppet measure_magazines [^"]*)"', source)
    assert probe is not None
    fields = (7, "weapon_m4a1", 0.1, 75, 123456, 87, "29_29_29")
    lines = [
        probe.group(1) % fields,
        formats["reload"] % ("fixture_measure", 7, "weapon_m4a1", "empty", 3.1, 30, 1, 3.1, 3.1, 3.1, 1),
    ]
    document = read_measurements(lines, {"weapon_m4a1": "rifle"})

    assert document["reload"] == [
        {"weapon": "weapon_m4a1", "class": "rifle", "kind": "empty", "seconds": 3.1, "clip_after": 30, "tries": 1},
    ]


def _measure_source() -> str:
    return (PLUGIN.parent / "mapgen_measure.inc").read_text()


def _fire_part(run: str) -> str:
    """The fire part of a weapon try in MeasureRunCmd: its first shot and the held trigger."""
    start = run.index("if (g_measureStep == 0 && WeaponReady(weapon) && !InReload(weapon))")
    return run[start : run.index("else if (g_measureStep == 4)")]


def test_the_measured_magazine_size_comes_from_the_weapon_s_data() -> None:
    games = Keyvalues.parse((PLUGIN.parent / "mapgen_director.games.txt").read_text())
    offsets = {kv.real_name: kv["linux"] for kv in games.find_key("Games").find_key("insurgency").find_key("Offsets")}
    # The Linux vtable index of CBaseCombatWeapon::GetMaxClip1 in tug2's corrected insurgency.games.txt.
    assert offsets["CBaseCombatWeapon::GetMaxClip1"] == "324"
    source = _measure_source()
    prepare = _function(source, "MeasurePrepareMagazines")
    max_clip = prepare.index('"CBaseCombatWeapon::GetMaxClip1"')
    assert "StartPrepSDKCall(SDKCall_Entity);" in prepare[:max_clip]
    assert "SDKConf_Virtual" in prepare[max_clip - 80 : max_clip]
    assert "SDKCall(g_getMaxClip, weapon)" in _function(source, "MeasureMaxClip")
    fire = _fire_part(_function(source, "MeasureRunCmd"))
    assert "g_measureMagazine = MeasureMaxClip(weapon);" in fire
    # The size is never a clip read.
    assert "g_measureMagazine = clip" not in fire
    assert 'MeasureFail(client, "no_max_clip");' in fire


def test_the_measured_clips_are_read_only_while_the_weapon_is_idle() -> None:
    run = _function(_measure_source(), "MeasureRunCmd")
    # The first shot waits for an idle weapon before it reads the clip it compares.
    assert "if (g_measureStep == 0 && WeaponReady(weapon) && !InReload(weapon))" in run
    # The clip after a reload is logged only when the reload ended and the weapon can fire again.
    assert "bool ended = g_measureEndAt >= 0.0 && WeaponReady(weapon);" in run
    end = run.index("else if (g_measureEndAt < 0.0 && clip > 0 && g_measureRises > 0)")
    assert "if (InReload(weapon))" in run[end - 120 : end]


def test_the_measuring_puppet_taps_the_first_shot_so_a_bolt_or_pump_weapon_shows_it() -> None:
    fire = _fire_part(_function(_measure_source(), "MeasureRunCmd"))
    first = fire[: fire.index("else if (g_measureStep == 0)")]
    wait = fire[fire.index("else if (g_measureStep == 1)") : fire.index("else if (g_measureStep == 5)")]
    # Attack goes down in the command of the first press only: a bolt or pump weapon drops its clip
    # when the trigger is released, so the wait for the first shot sends no attack.
    assert "buttons |= INS_ATTACK1;" in first
    assert "INS_ATTACK1" not in wait
    assert "if (clip >= 0 && clip < g_measureLastClip)" in wait
    assert 'g_measureSemiCycle = GetEntPropFloat(weapon, Prop_Send, "m_flNextPrimaryAttack") - g_measureShot;' in wait
    assert "g_measureStep = 5;" in wait
    assert 'MeasureFail(client, "no_shot");' in wait


def test_the_measuring_puppet_holds_the_trigger_and_times_ten_shots_of_an_automatic_weapon() -> None:
    source = _measure_source()
    intervals = re.search(r"#define MEASURE_AUTO_INTERVALS (\d+)\n", source)
    assert intervals is not None
    assert int(intervals.group(1)) >= 10
    fire = _fire_part(_function(source, "MeasureRunCmd"))
    held = fire[fire.index("else if (g_measureStep == 5)") :]
    # The hold starts only once the weapon can fire again after the tapped shot.
    ready = held.index("if (g_measureHoldAt < 0.0 && !(WeaponReady(weapon) && !InReload(weapon)))")
    assert ready < held.index("g_measureHoldAt = now;")
    # The trigger stays down until the timing is done, and each drop of the clip counts as a shot.
    assert held.rstrip().endswith("buttons |= INS_ATTACK1;\n        }\n    }")
    assert "if (clip >= 0 && clip < g_measureLastClip)" in held
    assert "g_measureShots++;" in held
    assert "bool timed = g_measureShots > MEASURE_AUTO_INTERVALS;" in held
    # A held trigger that fires nothing ends too: a bolt or pump weapon shows no held shot.
    assert "float quiet = g_measureShots > 0 ? g_measureLastShotAt : g_measureHoldAt;" in held
    assert "now - quiet >= g_measureSemiCycle + MEASURE_SEMI_WAIT" in held
    assert "(g_measureLastShotAt - g_measureFirstShotAt) / float(g_measureShots - 1)" in held
    line = re.search(r'LogToGame\("(mapgen_puppet measure fire [^"]*)", ([^;]*)\);', held)
    assert line is not None
    assert line.group(1).endswith(" mode=%s shots=%d")
    assert line.group(2).endswith('automatic ? "auto" : "semi", g_measureShots + 1')


def test_every_reload_kind_is_timed_from_the_press_to_the_end_of_the_reload() -> None:
    run = _function(_measure_source(), "MeasureRunCmd")
    assert "float seconds = ended ? g_measureEndAt - g_measureSince : elapsed;" in run
    # No kind or weapon times a different span: the first round is its own field only.
    assert "roundByRound ? g_measureFirstRound" not in run
    line = re.search(r'LogToGame\("mapgen_puppet measure reload [^"]*", ([^;]*)\);', run)
    assert line is not None
    args = [a.strip() for a in line.group(1).split(",")]
    # seconds and end are the same value.
    assert args[4] == "seconds"
    assert args[9] == "seconds"


def test_a_reload_try_adds_loaded_magazines_and_waits_for_the_clip_to_rise() -> None:
    games = Keyvalues.parse((PLUGIN.parent / "mapgen_director.games.txt").read_text())
    signatures = {
        kv.real_name: kv["linux"] for kv in games.find_key("Games").find_key("insurgency").find_key("Signatures")
    }
    # The Linux symbol tug2's insurgency.games.txt gives for AddMags.
    assert signatures["CINSWeaponMagazines::AddMags"] == "@_ZN19CINSWeaponMagazines7AddMagsEi"
    source = _measure_source()
    prepare = _function(source, "MeasurePrepareMagazines")
    add = prepare.index('"CINSWeaponMagazines::AddMags"')
    assert "StartPrepSDKCall(SDKCall_Raw);" in prepare[add - 120 : add]
    adds = _function(source, "MeasureAddMagazines")
    assert "SDKCall(g_addMags, magazines, MEASURE_ADD_MAGAZINES);" in adds
    run = _function(source, "MeasureRunCmd")
    # The magazines go in before the reload press, so the game has a loaded one to swap in.
    assert run.index("MeasureAddMagazines(client, weapon, tactical);") < run.index("buttons |= INS_RELOAD;")
    # A reload that ended without a rise of the clip fails at once with its reason, and the reload
    # line needs a rise: the try waits for the ammo change.
    assert '"no_loaded_magazine"' in run
    assert "else if (g_measureEndAt < 0.0 && clip > 0 && g_measureRises > 0)" in run


def test_without_add_mags_a_reload_try_fills_the_magazines_with_the_game_s_resupply() -> None:
    games = Keyvalues.parse((PLUGIN.parent / "mapgen_director.games.txt").read_text())
    signatures = {
        kv.real_name: kv["linux"] for kv in games.find_key("Games").find_key("insurgency").find_key("Signatures")
    }
    # The Linux symbol tug2's insurgency.games.txt gives for Resupply.
    assert signatures["CINSPlayer::Resupply"] == "@_ZN10CINSPlayer8ResupplyEv"
    source = _measure_source()
    prepare = _function(source, "MeasurePrepareMagazines")
    resupply = prepare.index('"CINSPlayer::Resupply"')
    assert "StartPrepSDKCall(SDKCall_Player);" in prepare[resupply - 120 : resupply]
    assert "g_resupply = EndPrepSDKCall();" in prepare[resupply:]
    adds = _function(source, "MeasureAddMagazines")
    add = adds.index("if (magazines != Address_Null && g_addMags != null)")
    assert add < adds.index("else if (g_resupply != null)") < adds.index("SDKCall(g_resupply, client);")
    # The count after is read from the object the player holds after the call.
    assert adds.rindex("magazines = MeasureMagazines(client, weapon);") > adds.index("SDKCall(g_resupply, client);")
    line = re.search(r'"(mapgen_puppet measure_add_mags [^"]*)"', adds)
    assert line is not None
    assert " call=%s " in line.group(1)


def test_the_measurement_logs_which_game_calls_it_prepared() -> None:
    source = _measure_source()
    calls = _function(source, "MeasureLogCalls")
    for handle in ("g_weaponSwitch", "g_roundCount", "g_addMags", "g_resupply", "g_getMaxClip"):
        assert f"{handle} != null" in calls
    begin = _function(source, "MeasureBegin")
    assert begin.index("mapgen_puppet measure_start") < begin.index("MeasureLogCalls(client);")
    readme = (PLUGIN.parent / "README.md").read_text()
    assert "`mapgen_puppet measure_calls uid=U weapon_switch=S round_count=R add_mags=A" in readme


def test_a_reload_that_loads_a_part_used_magazine_is_still_logged_and_marked_not_full() -> None:
    run = _function(_measure_source(), "MeasureRunCmd")
    # A failed fill leaves only a part-used magazine to load: the reload's time still counts, so the
    # try is not failed for it, and the line says the clip is not the magazine size.
    assert "partial_magazine" not in run
    full = run.index("bool full = clip >= g_measureMagazine;")
    line = re.search(r'LogToGame\("(mapgen_puppet measure reload [^"]*)", ([^;]*)\);', run)
    assert line is not None
    assert " clip_after=%d full=%d " in line.group(1)
    args = [a.strip() for a in line.group(2).split(",")]
    assert args[5:7] == ["clip", "full"]
    assert full < run.index("mapgen_puppet measure reload ")
    readme = (PLUGIN.parent / "README.md").read_text()
    assert "`partial_magazine`" not in readme


def test_without_either_fill_call_a_reload_try_writes_full_magazines_and_keeps_only_a_checked_write() -> None:
    source = _measure_source()
    adds = _function(source, "MeasureAddMagazines")
    resupply = adds.index("else if (g_resupply != null)")
    write = adds.index("MeasureWriteMagazines(magazines, MEASURE_ADD_MAGAZINES, g_measureMagazine, staggered)")
    assert resupply < write < adds.index('strcopy(call, sizeof(call), "write");')
    body = _function(source, "MeasureWriteMagazines")
    # The words read must have the shape of the list before anything is written.
    for check in (
        "!MeasureIsPointer(view_as<int>(memory))",
        "memory != elements",
        "allocated < count",
        "allocated > MEASURE_MAGAZINE_SLOTS",
        "used > allocated",
        "count > MEASURE_ADD_MAGAZINES",
    ):
        assert check in body
    guard = body.index("return false;", body.index("memory != elements"))
    assert guard < body.index("StoreToAddress(")
    # The game's own count decides whether the write stays; otherwise the old values go back.
    # The rounds compared are the ones written: full magazines, or the staggered ones of a tactical try.
    assert "total += rounds;" in body
    kept = body.index("if (SDKCall(g_roundCount, magazines) == total)")
    assert body.index("StoreToAddress(magazines + view_as<Address>(20), count, NumberType_Int32);") < kept
    restore = body[kept:]
    assert "StoreToAddress(memory + view_as<Address>(4 * i), old[i], NumberType_Int32);" in restore
    assert "StoreToAddress(magazines + view_as<Address>(20), used, NumberType_Int32);" in restore
    readme = (PLUGIN.parent / "README.md").read_text()
    assert "`write`" in readme


TIMING_LINE = "mapgen_puppet timing callback=%s calls=%d mean_us=%.1f p99_us=%.1f max_us=%.1f t=%.2f"


@pytest.mark.parametrize(
    ("callback", "kind", "work"),
    [
        ("OnPlayerRunCmd", "COST_RUN_CMD", "buttons |= TriggerButtons(client, fire);"),
        ("OnGameFrame", "COST_GAME_FRAME", "SDKCall(g_processUsercmds, client, g_userCmd, 1, 1, 0, false);"),
    ],
)
def test_the_plugin_times_its_own_work_in_each_callback(callback: str, kind: str, work: str) -> None:
    source = puppet_source()
    timed = _function(source, callback)
    start = timed.index(f"g_costProfiler[{kind}].Start();")
    # Every way out of the callback after the start stops its profiler first, so each call counts.
    exits = [m.start() for m in re.finditer(r"\breturn\b[^;]*;", timed) if m.start() > start]
    assert exits
    for end in exits:
        assert timed.rfind(f"StopCost({kind});", start, end) > timed.rfind("return", start, end - 1)
    # The callback's work runs between the start and the last stop, also when no return ends it.
    assert start < timed.index(work) < timed.rindex(f"StopCost({kind});")
    last = timed.rstrip().splitlines()[-1].strip()
    assert last.startswith("return") or last == f"StopCost({kind});"
    stop = _function(source, "StopCost")
    assert stop.index("g_costProfiler[c].Stop();") < stop.index("RecordCost(c, g_costProfiler[c].Time);")


def test_the_run_cmd_cost_counts_only_calls_for_a_living_puppet_in_a_live_round() -> None:
    timed = _function(puppet_source(), "OnPlayerRunCmd")
    guard = timed.index("if (!g_roundLive || !IsPuppet(client) || !IsPlayerAlive(client))")
    assert guard < timed.index("return Plugin_Continue;") < timed.index("g_costProfiler[COST_RUN_CMD].Start();")


def test_the_plugin_keeps_its_cost_in_a_fixed_histogram_that_does_not_grow_with_the_round() -> None:
    source = puppet_source()
    assert "int g_costBins[COST_CALLBACKS][COST_BINS + 1];" in source
    record = _function(source, "RecordCost")
    # A call longer than the histogram counts in the last bin instead of past the array.
    assert "else if (bin > COST_BINS)\n    {\n        bin = COST_BINS;" in record
    assert "if (bin < 0)\n    {\n        bin = 0;" in record
    assert "g_costBins[c][bin]++;" in record
    # No list or growing buffer holds the calls.
    cost_code = record + _function(source, "Timer_Cost") + _function(source, "CostP99")
    assert not re.search(r"ArrayList|\.Push\(|PushArray", cost_code)


def test_the_plugin_reports_its_cost_every_ten_game_seconds_and_starts_a_new_window() -> None:
    source = puppet_source()
    seconds = re.search(r"#define COST_SECONDS (\S+)", source)
    assert seconds is not None
    assert float(seconds.group(1)) == 10.0
    # A plugin timer runs on game time.
    assert "CreateTimer(COST_SECONDS, Timer_Cost, _, TIMER_REPEAT);" in _function(source, "OnPluginStart")
    report = _function(source, "Timer_Cost")
    assert "for (int c = 0; c < COST_CALLBACKS; c++)" in report
    assert report.index("LogToGame(") < report.index("g_costCalls[c] = 0;")
    for cleared in ("g_costSum[c] = 0.0;", "g_costMax[c] = 0.0;", "g_costBins[c][bin] = 0;"):
        assert cleared in report


def test_the_timing_line_names_each_callback_with_its_calls_mean_p99_and_max() -> None:
    source = puppet_source()
    report = _function(source, "Timer_Cost")
    assert f'LogToGame("{TIMING_LINE}",' in report
    assert 'char COST_NAMES[][] = {"run_cmd", "game_frame"};' in source
    line = TIMING_LINE % ("run_cmd", 3000, 12.25, 31.0, 140.5, 42.5)
    fields = dict(field.split("=") for field in line.split()[2:])
    assert fields == {
        "callback": "run_cmd",
        "calls": "3000",
        "mean_us": "12.2",
        "p99_us": "31.0",
        "max_us": "140.5",
        "t": "42.50",
    }
    # The documented line is the one the plugin writes.
    doc = (Path(__file__).parents[2] / "docs" / "dev" / "puppet-protocol.md").read_text()
    assert "`mapgen_puppet timing callback=C calls=N mean_us=M p99_us=P max_us=X t=T`" in doc


def test_the_timing_p99_is_the_bin_of_the_ninety_ninth_percentile_call() -> None:
    p99 = _function(puppet_source(), "CostP99")
    assert "int rank = (g_costCalls[c] * 99 + 99) / 100;" in p99
    assert "if (seen >= rank)" in p99
    assert "return float((bin + 1) * COST_BIN_US);" in p99
    # A 99th percentile call past the last bin reads as the largest call.
    assert p99.rstrip().endswith("return g_costMax[c];")


def _bullet_source() -> str:
    return (PLUGIN.parent / "mapgen_bullet.inc").read_text()


def test_the_wall_test_logs_where_each_puppet_bullet_strikes_the_aim_wall() -> None:
    source = puppet_source()
    bullet = _bullet_source()
    measure = (PLUGIN.parent / "mapgen_measure.inc").read_text()
    assert '#include "mapgen_bullet.inc"' in source
    assert "images/builder/sourcemod/mapgen_bullet.inc" in (PLUGIN.parents[1] / "Dockerfile").read_text()
    # The engine's Impact effect never came in a bots-only round, so the plugin no longer listens for it.
    assert "AddTempEntHook" not in source + bullet
    assert "FindStringTable" not in source + bullet
    assert "bullet_impact" not in source + bullet + measure

    # The wall test hooks the aim wall when it begins, once per entity however often it begins.
    begin = _function(measure, "MeasureBegin")
    assert begin.index("if (wall)") < begin.index("BulletHookAimWall();")
    hook = _function(bullet, "BulletHookAimWall")
    assert 'FindEntityByClassname(entity, "func_breakable")' in hook
    assert "StrEqual(name, BULLET_AIM_WALL)" in hook
    assert '#define BULLET_AIM_WALL "measure_aim_wall"' in bullet
    unhook = hook.index("SDKUnhook(entity, SDKHook_OnTakeDamagePost, BulletWallDamage);")
    assert unhook < hook.index("SDKHook(entity, SDKHook_OnTakeDamagePost, BulletWallDamage);")

    damage = _function(bullet, "BulletWallDamage")
    assert "(damagetype & BULLET_DAMAGE) == 0" in damage
    assert "!IsPuppet(attacker)" in damage
    assert "TR_" not in bullet
    line = re.search(r'LogToGame\("(mapgen_puppet wall_hit [^"]*)"', damage)
    assert line is not None
    assert line.group(1) == (
        "mapgen_puppet wall_hit uid=%d weapon=%s pos=%.2f,%.2f,%.2f eye=%.2f,%.2f,%.2f view=%.2f,%.2f t=%.2f"
    )
    assert "damagePosition[0], damagePosition[1], damagePosition[2]" in damage


def test_the_plugin_logs_the_damage_position_of_each_bullet_a_puppet_lands() -> None:
    source = puppet_source()
    bullet = _bullet_source()
    assert "#include <sdkhooks>" in source
    assert "BulletHookClient(client);" in _function(source, "OnClientPutInServer")
    assert "SDKHook(client, SDKHook_OnTakeDamagePost, BulletDamage);" in _function(bullet, "BulletHookClient")
    damage = _function(bullet, "BulletDamage")
    assert "(damagetype & BULLET_DAMAGE) == 0" in damage
    assert "!IsPuppet(attacker)" in damage
    assert "#define BULLET_DAMAGE (1 << 1)" in bullet
    line = re.search(r'LogToGame\("(mapgen_puppet bullet_hit [^"]*)"', damage)
    assert line is not None
    assert line.group(1) == (
        "mapgen_puppet bullet_hit uid=%d weapon=%s victim=%d victim_team=%d damage=%.1f pos=%.1f,%.1f,%.1f"
        " eye=%s view=%s t=%.2f"
    )
    assert "damagePosition[0],\n        damagePosition[1], damagePosition[2]" in damage


def test_the_wall_test_fires_the_chosen_rounds_in_the_chosen_stances_only() -> None:
    measure = (PLUGIN.parent / "mapgen_measure.inc").read_text()
    assert re.search(
        r'CreateConVar\("mapgen_puppet_measure_wall_rounds", "30", "[^"]*", _, true, 1\.0, true, '
        r"float\(MEASURE_WALL_ROUNDS\)\);",
        measure,
    )
    assert re.search(r'CreateConVar\("mapgen_puppet_measure_wall_stances", "stand,crouch,prone"', measure)

    begin = _function(measure, "MeasureBegin")
    assert "g_wallRounds = g_measureWallRounds.IntValue;" in begin
    # Every stance starts off; only a stance the ConVar names turns on.
    cleared = begin.index("g_wallStances[stance] = false;")
    named = begin.index("int stance = IndexOf(stances[i], STANCE_NAMES, sizeof(STANCE_NAMES));")
    assert cleared < named < begin.index("g_wallStances[stance] = true;")
    skip = begin.index("if (!g_wallStances[stance])")
    assert skip < begin.index("MeasureAdd(MEASURE_WALL, station, 0, stance, weapons[w]);")
    assert "if (g_measureShots >= g_wallRounds)" in _function(measure, "MeasureWallAct")


def test_each_shot_line_carries_both_find_muzzle_results() -> None:
    source = puppet_source()
    muzzles = _function(_bullet_source(), "BulletMuzzles")
    assert muzzles.index("SDKCall(g_findMuzzle, weapon, start, direction, false);") < muzzles.index(
        "Format(eyeFalse, size,"
    )
    assert muzzles.index("SDKCall(g_findMuzzle, weapon, start, direction, true);") < muzzles.index(
        "Format(eyeTrue, size,"
    )
    shot = _function(source, "NoteShot")
    assert "BulletMuzzles(client, muzzleFalse, muzzleTrue, sizeof(muzzleFalse));" in shot
    assert "muzzleFalse,\n        muzzleTrue, RoundTime());" in shot


def test_the_wall_test_fires_thirty_rounds_per_weapon_and_stance_at_fixed_view_angles() -> None:
    measure = (PLUGIN.parent / "mapgen_measure.inc").read_text()
    assert re.search(r'CreateConVar\("mapgen_puppet_measure_wall", "0"', measure)
    assert re.search(r'CreateConVar\("mapgen_puppet_measure_wall_angles", "0 0"', measure)
    assert "#define MEASURE_WALL_ROUNDS 30\n" in measure

    begin = _function(measure, "MeasureBegin")
    # Several views, separated by commas, each a pitch and a yaw separated by a space.
    split = begin.index('int count = ExplodeString(text, ",", views, sizeof(views), sizeof(views[]));')
    assert split < begin.index("for (int v = 0; v < count && v < MEASURE_WALL_MAX_VIEWS; v++)")
    assert split < begin.index('ExplodeString(views[v], " ", parts, sizeof(parts), sizeof(parts[]));')
    assert "g_wallAngles[g_wallViews][1] = StringToFloat(parts[1]);" in begin
    # One try per weapon, view and stance; each try holds its own view.
    views = begin.index("for (int v = 0; v < g_wallViews; v++)")
    stances = begin.index("for (int stance = 0; stance < sizeof(STANCE_NAMES); stance++)", views)
    add = begin.index("MeasureAdd(MEASURE_WALL, station, 0, stance, weapons[w]);")
    assert views < stances < add < begin.index("g_tryView[g_measureTries - 1] = v;")
    assert '!wall && MeasureStation("measure_jump", station)' in begin

    run = _function(measure, "MeasureRunCmd")
    # The fixed view goes to the command and to the player.
    held = run.index("int view = g_tryView[g_measureTry];")
    assert held < run.index("angles[1] = g_wallAngles[view][1];")
    assert run.index("angles[1] = g_wallAngles[view][1];") < run.index(
        "TeleportEntity(client, NULL_VECTOR, angles, NULL_VECTOR);"
    )
    assert "MeasureWallAct(client, buttons, elapsed);" in run
    act = _function(measure, "MeasureWallAct")
    assert "if (g_measureShots >= g_wallRounds)" in act
    assert "buttons |= INS_ATTACK1;" in act
    assert "buttons |= INS_RELOAD;" in act
    done = re.search(r'LogToGame\("(mapgen_puppet wall_done [^"]*)"', act)
    assert done is not None
    assert done.group(1) == "mapgen_puppet wall_done uid=%d weapon=%s stance=%s shots=%d"

    assert "MeasureWallShot(client);" in _function(measure, "MeasureRunCmdPost")
    shot = _function(measure, "MeasureWallShot")
    assert "g_measureShots += g_measureLastClip - clip;" in shot
    line = re.search(r'LogToGame\("(mapgen_puppet wall_shot [^"]*)"', shot)
    assert line is not None
    assert line.group(1) == (
        "mapgen_puppet wall_shot uid=%d weapon=%s stance=%s shot=%d clip=%d eye=%s view=%s"
        " find_muzzle_false=%s find_muzzle_true=%s fire_angles=%d t=%.3f"
    )


def test_the_fire_control_shooter_runs_the_real_fire_gate_from_its_station() -> None:
    source = puppet_source()
    control = (PLUGIN.parent / "mapgen_fire_control.inc").read_text()
    assert '#include "mapgen_fire_control.inc"' in source
    assert re.search(r'CreateConVar\("mapgen_puppet_measure_fire_control", "0"', control)
    run = _function(source, "OnPlayerRunCmd")
    # The shooter skips the measurement command and takes the normal path, the brain's, gate included.
    shooting = run.index("bool fireControl = FireControlShooting(client);")
    assert shooting < run.index("if (Measuring() && !fireControl)")
    gate = run.index("CheckLineOfFire(client, eye, view, fire, dx, dy, scale);")
    held = run.index("if (fireControl)", gate)
    assert gate < held < run.index("dx = 0.0;", held) < run.index("dy = 0.0;", held) < run.index("GuardStuck(")
    command = _function(control, "FireControlShooting")
    for line in (
        "g_hasIntent[client] = false;",
        "g_move[client] = 0;",
        "g_aimKind[client] = AIM_POINT;",
        "g_aimPoint[client] = g_fcStations[FIRE_CONTROL_TARGET];",
        "g_fire[client] = true;",
    ):
        assert line in command
    assert "(g_fcState != FIRE_CONTROL_BLOCKED && g_fcState != FIRE_CONTROL_CLEAR)" in command
    # No enemy stands at the point, so the enemy check is skipped for the shooter, and the line of fire decides.
    enemy = run.index("fire = fire && g_aimKind[client] == AIM_AGENT && EnemyInSight(client, g_aimAgent[client]);")
    point = run.index("if (fireControl)", enemy)
    assert point < run.index("fire = g_fire[client];", point) < gate


def test_the_fire_control_gate_checks_the_line_to_the_point_on_the_wall_in_place_of_a_target_player() -> None:
    source = puppet_source()
    control = (PLUGIN.parent / "mapgen_fire_control.inc").read_text()
    target = _function(control, "FireControlTarget")
    assert target.index("if (!FireControlShooting(client))") < target.index(
        "target = g_fcStations[FIRE_CONTROL_TARGET];"
    )
    check = _function(source, "CheckLineOfFire")
    point = check.index("bool point = FireControlTarget(client, target);")
    assert point < check.index("if (!point)") < check.index("if (other == 0 || !IsClientInGame(other)")
    # The eye's trace must stop in the wall at the point, and so must the bullet from the muzzle.
    los = check.index("if (point)\n    {\n        g_los[client] = PointReached(client, eye, target) ? 1 : 0;")
    assert los < check.index("if (g_los[client] == 0)")
    # A point target has no player: `other` is 0, the world, so only a muzzle stop in the wall at the point
    # keeps the muzzle hit equal to it.
    assert "int other = userid != 0 ? GetClientOfUserId(userid) : 0;" in check
    shot = _function(source, "ShotHit")
    off = shot.index("if (point && GetVectorDistance(stop, target) > FIRE_CONTROL_TARGET_RADIUS)")
    assert off < shot.index("hit = -1;", off) < shot.index("return hit;")
    # Both the muzzle trace and the gate's trace carry the point rule.
    assert (
        "int muzzleHit = ShotHit(client, muzzle, muzzleDirection, GetVectorLength(toTarget), point, target);" in check
    )
    assert "return ShotHit(client, start, direction, distance, point, target);" in _function(source, "AimedShotHit")
    assert check.index("int muzzleHit = ShotHit(") < check.index("if (blocker == 0 && AimedShotHit(")
    assert "if (g_los[client] == 0)" in check
    reached = _function(source, "PointReached")
    assert "TR_TraceRayFilterEx(from, end, MASK_SHOT, RayType_EndPoint, TraceSkipShooter, client);" in reached
    assert "return hit == 0 && GetVectorDistance(stop, target) <= FIRE_CONTROL_TARGET_RADIUS;" in reached


def test_the_fire_control_test_fails_with_its_reason_instead_of_waiting_out_the_run() -> None:
    control = (PLUGIN.parent / "mapgen_fire_control.inc").read_text()
    assert "#define FIRE_CONTROL_WAIT_SECONDS 60.0\n" in control
    assert "g_fcSince = GetGameTime();" in _function(control, "FireControlReset")
    run = _function(control, "FireControlRunCmd")
    # Every puppet's command checks the limit, before the commands of all but the shooter return.
    limit = run.index("if (g_fcState == FIRE_CONTROL_WAIT && now - g_fcSince >= FIRE_CONTROL_WAIT_SECONDS)")
    assert (
        limit
        < run.index('FireControlFail(client, "fire_control_wait");')
        < run.index("if (client != FireControlPuppet(FIRE_CONTROL_SHOOTER))")
    )
    assert 'FireControlFail(client, "fire_control_stations");' in run
    assert "fire_control_team" not in control
    fail = _function(control, "FireControlFail")
    step = fail.index(
        "mapgen_puppet measure step map=%s uid=%d name=fire_control weapon=none status=failed"
        " reason=%s tries=1 failed=1"
    )
    assert (
        step < fail.index('"mapgen_puppet measure_done uid=%d tries=1"') < fail.index("g_fcState = FIRE_CONTROL_DONE;")
    )
    measure = (PLUGIN.parent / "mapgen_measure.inc").read_text()
    begin = _function(measure, "MeasureRunCmd")
    assert begin.index("return FireControlRunCmd(client, buttons, vel);") < begin.index("MeasureBegin(client);")


def test_each_fire_control_command_logs_how_far_the_teammate_is_from_the_line() -> None:
    control = (PLUGIN.parent / "mapgen_fire_control.inc").read_text()
    post = _function(control, "FireControlRunCmdPost")
    line = post.index(
        '"mapgen_puppet fire_control_command uid=%d phase=%s command=%d teammate_miss=%.1f radius=%.1f clip=%d"'
    )
    # Every command of both phases, before the phase can end.
    assert post.index("g_fcCommands++;") < line < post.index("if (g_fcCommands < FIRE_CONTROL_COMMANDS)")
    miss = post.index(
        "float miss = BodyMiss(FireControlPuppet(FIRE_CONTROL_TEAMMATE), eye, g_fcStations[FIRE_CONTROL_TARGET]);"
    )
    radius = post.index("float radius = LineOfFireRadius(client);")
    call = post[line : post.index(";", line)]
    assert max(miss, radius) < line
    assert "g_fcCommands, miss," in call
    assert "radius, clip)" in call
    # A blocked-phase command with the teammate inside the gate's radius counts as in the line.
    count = post.index("if (g_fcState == FIRE_CONTROL_BLOCKED && miss < radius)")
    assert radius < count < post.index("g_fcInLine++;") < line
    readme = (PLUGIN.parent / "README.md").read_text()
    assert "`mapgen_puppet fire_control_command uid=U phase=P command=N teammate_miss=D radius=R clip=C`" in readme


def test_the_fire_control_test_counts_shots_with_the_teammate_in_line_and_after_it_steps_aside() -> None:
    source = puppet_source()
    control = (PLUGIN.parent / "mapgen_fire_control.inc").read_text()
    assert "#define FIRE_CONTROL_COMMANDS 192\n" in control
    for station in ("measure_fire_shooter", "measure_fire_teammate", "measure_fire_target", "measure_fire_aside"):
        assert f'MeasureStation("{station}"' in control
    post = _function(control, "FireControlRunCmdPost")
    assert "g_fcShotsInLine += g_fcClip - clip;" in post
    assert "g_fcClearShots += g_fcClip - clip;" in post
    # After the blocked phase the teammate leaves the line; only after the clear phase is the line logged.
    aside = post.index("FIRE_CONTROL_ASIDE")
    line = re.search(r'LogToGame\("(mapgen_puppet measure fire_control [^"]*)"', post)
    assert line is not None
    assert aside < post.index(line.group(0))
    assert line.group(1) == (
        "mapgen_puppet measure fire_control map=%s uid=%d teammate=%d commands=%d"
        " shots_in_line=%d teammate_hits=%d clear_shots=%d in_line=%d"
    )
    assert "g_fcShotsInLine, g_fcTeammateHits, g_fcClearShots, g_fcInLine);" in post
    # Then the step line, failed when the teammate never stood in the line, and the end of the run.
    never = post.index("if (g_fcInLine == 0)")
    failed = post.index(
        "mapgen_puppet measure step map=%s uid=%d name=fire_control weapon=none status=failed"
        " reason=teammate_never_in_line tries=1 failed=1"
    )
    ok = post.index(
        "mapgen_puppet measure step map=%s uid=%d name=fire_control weapon=none status=ok reason=none tries=1 failed=0"
    )
    done = post.index('"mapgen_puppet measure_done uid=%d tries=1"')
    assert post.index(line.group(0)) < never < failed < ok < done
    assert "g_fcInLine = 0;" in _function(control, "FireControlReset")
    hit = _function(control, "FireControlHit")
    assert "g_fcState == FIRE_CONTROL_BLOCKED" in hit
    assert "victim == FireControlPuppet(FIRE_CONTROL_TEAMMATE)" in hit
    assert "g_fcTeammateHits++;" in hit
    assert "FireControlHit(victim, attacker);" in _function(_bullet_source(), "BulletDamage")
    assert "FireControlRunCmdPost(client);" in _function(source, "OnPlayerRunCmdPost")
    assert "FireControlReset();" in _function(source, "Event_RoundStart")


def test_an_observation_names_its_own_team_and_a_team_other_than_security_or_insurgents_is_refused() -> None:
    step = PuppetStep(2, 1.0, (_observation(1, 1.0, 0.0, False), _observation(2, 1.0, 5.0, False)), (2, 3))

    read = read_request(write_request(step), lambda _: 0)

    assert [read.team_of(0), read.team_of(1)] == [2, 3]
    bad = json.loads(write_request(step))
    bad["observations"][1]["team"] = 4
    with pytest.raises(PolicyFormatError, match="team"):
        read_request(json.dumps(bad).encode(), lambda _: 0)


def test_the_plugin_s_aim_settings_default_to_the_aim_knobs() -> None:
    source = puppet_source()
    knobs = AimKnobs()

    def default(name: str) -> float:
        found = re.search(rf'"mapgen_puppet_{name}", "([\d.]+)"', source)
        assert found is not None, name
        return float(found.group(1))

    assert default("reaction_time") == knobs.reaction_time
    assert default("tracking_lag") == knobs.tracking_lag
    assert default("turn_rate") == knobs.turn_rate
    assert default("decision_noise") == knobs.decision_noise
    for state, limit in theater_turn_limits().items():
        assert default(f"turn_limit_{state}") == limit
    assert default("sprint_speed") == SPRINT_SPEED
    # Each line the build writes sets a setting the plugin creates.
    for line in knobs.convar_lines():
        assert f'CreateConVar("{line.split()[0]}"' in source


def test_both_aim_paths_wait_the_reaction_time_from_when_the_target_is_in_sight() -> None:
    source = puppet_source()

    waits = _function(source, "AimWaits")
    assert "if (!Sees(client, other))" in waits
    assert "since = -1.0;" in waits
    assert "since + g_reactionTime.FloatValue" in waits
    assert "AimWaits(client, other, now, g_aimSince[client])" in _function(source, "RunIntent")
    held = _function(source, "HeldCommandView")
    assert "AimWaits(client, other, now, g_commandAimSince[client])" in held
    assert "if (aiming && !waits)" in held
    assert "g_commandAimSince[client] = GetGameTime();" in _function(source, "ApplyCommand")


def test_a_command_without_an_intent_carries_its_aim_error_to_the_plugin() -> None:
    aimed = WireCommand(player=3, move="stop", stance="stand", aim=AimAgent(9), fire=True, aim_error=(1.25, -0.5))
    idle = WireCommand(player=4, move="stop", stance="stand", aim=None, fire=False)

    body = write_response([aimed, idle])
    sent = json.loads(body)["commands"]

    assert sent[0]["aim_error"] == [1.25, -0.5]
    assert "aim_error" not in sent[1]
    assert read_response(body) == [aimed, idle]
    sent[0]["aim_error"] = [1.25]
    short = json.dumps({"commands": sent, "schema_version": WIRE_SCHEMA_VERSION}).encode()
    with pytest.raises(PolicyFormatError, match="aim_error"):
        read_response(short)
    apply = _function(puppet_source(), "ApplyCommand")
    assert "if (!ReadAimError(command, aimError))" in apply
    assert "g_aimError[client][0] = aimError[0];" in apply


def test_the_slide_reads_the_eye_height_from_the_eye_position_not_a_view_offset_send_prop() -> None:
    # The Insurgency player has no m_vecViewOffset send prop: reading it raises on every command.
    measure = _measure_source()
    assert "m_vecViewOffset" not in measure
    eye = _function(measure, "MeasureEyeHeight")
    assert "GetClientEyePosition(client, eye);" in eye
    assert "GetClientAbsOrigin(client, feet);" in eye
    assert "return eye[2] - feet[2];" in eye


def test_a_try_that_runs_out_of_time_fails_its_step_and_the_next_step_runs() -> None:
    measure = _measure_source()
    assert "#define MEASURE_TRY_LIMIT_SECONDS 180.0\n" in measure
    run = _function(measure, "MeasureRunCmd")
    # The limit is checked before any act runs, so an act that raises on every command still ends.
    limit = run.index("if (now - g_tryBegan >= MEASURE_TRY_LIMIT_SECONDS)")
    assert limit < run.index('MeasureFail(client, "try_timeout");') < run.index("MeasureSlideAct(")
    assert limit < run.index("if (g_measureState == MEASURE_TELEPORT)")
    assert "g_stepAbort = true;" in run[limit:]
    following = _function(measure, "MeasureNext")
    # The rest of the timed-out step is dropped, and the next step's first try starts its own clock.
    assert "while (g_stepAbort && next < g_measureTries && MeasureSameStep(t, next))" in following
    assert following.index("g_measureState = MEASURE_TELEPORT;") < following.index("g_tryBegan = GetGameTime();")
    assert "g_tryBegan = GetGameTime();" in _function(measure, "MeasureBegin")
    # The timed-out try counts as a failure, so the step's line has the status failed.
    fail = _function(measure, "MeasureFail")
    assert "g_stepFailed++;" in fail
    assert "g_stepAbort = false;" in _function(measure, "MeasureClearStep")


def test_a_round_that_ends_mid_run_resumes_at_the_step_it_cut_short() -> None:
    # A run longer than one round must not start over at the jump in the next round.
    measure = _measure_source()
    reset = _function(measure, "MeasureReset")
    assert reset.index("g_measureResume = first;") < reset.index("g_measureTry = 0;")
    assert "MeasureSameStep(first - 1, g_measureTry)" in reset
    begin = _function(measure, "MeasureBegin")
    assert begin.index("MeasureClearStep();") < begin.index("g_measureTry = g_measureResume;")


def test_an_aim_range_try_cut_by_a_round_end_resumes_at_that_try() -> None:
    # The aim-distance step outlasts a round: starting it over each round never reaches its late modes.
    reset = _function(_measure_source(), "MeasureReset")
    assert "int first = g_measureTry;" in reset
    loop = reset[reset.index("while (") : reset.index("{", reset.index("while ("))]
    assert loop.startswith("while (!g_tryRange[g_measureTry] && ")
    assert reset.index("int first = g_measureTry;") < reset.index("g_measureResume = first;")


def test_the_slide_state_is_bit_0x40_of_the_player_flags() -> None:
    # The Insurgency player has no slide-state netprop of its own: the slide is a bit of m_iPlayerFlags.
    measure = _measure_source()
    for guessed in ("m_bIsSliding", "m_bSliding", "m_iSlideState", "m_flSlideStartTime"):
        assert guessed not in measure
    assert "MEASURE_SLIDE_PROPS" not in measure
    assert "#define MEASURE_SLIDE_FLAG 0x40\n" in measure
    sliding = _function(measure, "MeasureSliding")
    assert 'GetEntProp(client, Prop_Send, "m_iPlayerFlags") & MEASURE_SLIDE_FLAG' in sliding
    assert '#define MEASURE_SLIDE_STATE "m_iPlayerFlags_0x40"\n' in measure
    act = _function(measure, "MeasureSlideAct")
    assert "if (g_slideState[0] == '\\0' && MeasureSliding(client))" in act
    assert "strcopy(g_slideState, sizeof(g_slideState), MEASURE_SLIDE_STATE);" in act
    # The reader takes the logged name as the slide state.
    formats = {f.split()[2]: f for f in re.findall(r'LogToGame\("(mapgen_puppet measure [^"]*)"', measure)}
    line = formats["slide"] % (
        "fixture_measure",
        7,
        "weapon_m4a1",
        "hold",
        "flat",
        2.0,
        "-1",
        1,
        287.5,
        110.0,
        "288_300_240",
        0.55,
        120.5,
        40.0,
        40.0,
        1,
        -1,
        -1,
        "m_iPlayerFlags_0x40",
    )
    document = read_measurements([line], {"weapon_m4a1": "rifle"})
    assert [row["state"] for row in document["slide"]] == ["m_iPlayerFlags_0x40"]  # ty: ignore[not-iterable]


def test_a_rack_try_gets_its_weapon_only_when_it_acts_so_the_draw_is_timed() -> None:
    measure = _measure_source()
    run = _function(measure, "MeasureRunCmd")
    teleport = run[
        run.index("if (g_measureState == MEASURE_TELEPORT)") : run.index("if (g_measureState == MEASURE_SETTLE)")
    ]
    rack = teleport[teleport.index("else if (g_tryKind[t] == MEASURE_RACK)") :]
    assert "MeasureStripWeapons(client);" in rack
    assert "GivePlayerItem" not in rack
    act = _function(measure, "MeasureRackAct")
    # The give, the pickup and the resupply each start the clock of the timed part.
    assert act.index("GivePlayerItem(client, g_tryWeapon[t])") < act.index(
        "MeasureRackDraw(client, given, now, false);"
    )
    assert act.index("MeasureOwned(client, g_tryWeapon[t])") < act.index("MeasureRackDraw(client, given, now, false);")
    # The pickup drops the weapon after its shot; the second resupply starts the clock.
    assert "SDKHooks_DropWeapon(client, weapon, NULL_VECTOR, NULL_VECTOR);" in act
    resupplied = act.index("g_rackResupplied = true;")
    assert act.rindex("MeasureResupply(client);", 0, resupplied) < act.index("g_rackDrawAt = now;", resupplied)
    draw = _function(measure, "MeasureRackDraw")
    assert draw.index("RemovePlayerItem(client, weapon);") < draw.index("EquipPlayerWeapon(client, weapon);")
    assert "g_rackDrawAt = now;" in draw


def test_a_rack_try_logs_minus_one_for_a_time_it_does_not_have() -> None:
    measure = _measure_source()
    seconds = _function(measure, "MeasureRackSeconds")
    assert 'strcopy(out, size, "-1");' in seconds
    assert 'Format(out, size, "%.4f", seconds);' in seconds
    act = _function(measure, "MeasureRackAct")
    assert "MeasureRackSeconds(g_rackReadyAt < 0.0 ? -1.0 : g_rackReadyAt - g_rackDrawAt" in act
    # The shot is the weapon_fire event or a drop of the clip after the press.
    shot = _function(measure, "MeasureRackShot")
    assert "if (g_measureFiredAt >= 0.0)" in shot
    assert "clip < g_rackClip" in shot


def test_every_weapon_gets_a_rack_try_for_each_source_and_input_and_the_kit_tries_come_first() -> None:
    measure = _measure_source()
    assert 'char MEASURE_RACK_VARIANTS[][] = {"wait", "fire", "redraw"};' in measure
    assert 'char MEASURE_RACK_SOURCES[][] = {"give", "pickup", "resupply", "spawn"};' in measure
    begin = _function(measure, "MeasureBegin")
    assert "for (int source = MEASURE_SOURCE_GIVE; source <= MEASURE_SOURCE_RESUPPLY; source++)" in begin
    assert "MeasureAddRack(MEASURE_RACK, station, input, source, weapons[w]);" in begin
    # The resupply tries stand in the spawn zone.
    assert "MeasureAddRack(MEASURE_RACK, zone, input, source, weapons[w]);" in begin
    spawn = begin.index('MeasureAddRack(MEASURE_RACK_KIT, zone, 0, MEASURE_SOURCE_SPAWN, "");')
    assert spawn < begin.index('MeasureAdd(MEASURE_JUMP, station, 0, 0, "");')
    assert spawn < begin.index('MeasureAddRack(MEASURE_RACK_KIT, zone, 0, MEASURE_SOURCE_RESUPPLY, "");')
    kit = _function(measure, "MeasureListKit")
    assert "MeasureMaxClip(weapon) > 0" in kit
    assert "g_kitCount < MEASURE_KIT_WEAPONS" in kit


def test_the_aim_range_test_turns_each_shot_by_the_drawn_offset_and_logs_a_line_the_reader_takes() -> None:
    measure = (PLUGIN.parent / "mapgen_measure.inc").read_text()
    assert re.search(r'CreateConVar\("mapgen_puppet_measure_aim_range", "0"', measure)
    begin = _function(measure, "MeasureBegin")
    assert "bool wall = g_measureWall.BoolValue || range;" in begin
    assert begin.index("MeasureLoadAimRange();") < begin.index("MeasureAddAimRange(weapons[w]);")

    # The plugin reads the offsets where the engine check writes them, one "distance yaw pitch" a line.
    folder = re.search(r'#define MEASURE_AIM_RANGE_FILE "([^"]+)"', measure)
    assert folder is not None
    assert f"addons/sourcemod/{folder.group(1)}" == AIM_RANGE_OFFSETS
    load = _function(measure, "MeasureLoadAimRange")
    assert "BuildPath(Path_SM, path, sizeof(path), MEASURE_AIM_RANGE_FILE);" in load
    assert "g_rangeOffset[shots][0] = StringToFloat(parts[1]);" in load
    assert "g_rangeOffset[shots][1] = StringToFloat(parts[2]);" in load
    assert '"%s%d", MEASURE_AIM_RANGE_PREFIX, distance' in _function(measure, "MeasureAimRangeWall")
    assert '#define MEASURE_AIM_RANGE_PREFIX "measure_aim_range_"' in measure

    # Each shot turns the view toward the wall's centre by its offset: pitch by the second, yaw by the first.
    view = _function(measure, "MeasureAimRangeView")
    assert "angles[0] += g_rangeOffset[shot][1];" in view
    assert "angles[1] += g_rangeOffset[shot][0];" in view
    assert "MeasureAimRangeView(client, angles);" in _function(measure, "MeasureRunCmd")
    act = _function(measure, "MeasureWallAct")
    assert "GetGameTime() - g_rangeLastShot >= MEASURE_AIM_RANGE_GAP" in act
    assert act.index("g_wallRounds = g_tryBurst[t] ? MEASURE_BURST_SHOTS : g_rangeCount[g_tryView[t]];") < act.index(
        "if (g_measureShots >= g_wallRounds)"
    )

    damage = _function(measure, "MeasureAimRangeDamage")
    line = re.search(r'LogToGame\("(mapgen_puppet aim_range [^"]*)"', damage)
    assert line is not None
    values = (2, "weapon_m4a1", 250, 1.5, -0.5, 6.54, 250.0, 64.0, 0.0, 0.0, 64.0, 0.0, 90.0, 1.0)
    logged = line.group(1) % values
    mode = re.search(r'LogToGame\("(mapgen_puppet aim_range_mode [^"]*)"', damage)
    assert mode is not None
    # The mode line comes before the shot's line, which keeps the fields an older reader takes.
    assert mode.start() < line.start()
    logged_mode = mode.group(1) % ("crouch", 92.4, 1)
    tick = re.search(r'LogToGame\("(mapgen_puppet aim_range_tick [^"]*)"', damage)
    assert tick is not None
    logged_tick = tick.group(1) % ("weapon_m4a1", 250, 500, 501)
    document = read_aim_range([f"L 12/05/2026 - 10:00:00: {text}" for text in (logged_mode, logged, logged_tick)])
    assert document["groups"] == [
        {
            "weapon": "weapon_m4a1",
            "distance": 250.0,
            "stance": "crouch",
            "speed_band": {"min": 75.0, "max": 100.0},
            "sights": True,
            "shots": 1,
            "yaw": {"measured_std": 0.0, "residual_std": 0.0},
            "pitch": {"measured_std": 0.0, "residual_std": 0.0},
            "delay_ticks": {"min": 1, "max": 1},
        }
    ]
    assert "g_rangeDistance[wall], g_rangeFireTick, GetGameTickCount());" in damage
    assert "g_rangeFireTick = GetGameTickCount();" in _function(measure, "MeasureWallAct")
    assert "drawn[0] = g_rangeOffset[shot][0];" in damage
    assert "drawn[1] = g_rangeOffset[shot][1];" in damage
    assert "g_rangeDistance[wall], drawn[0], drawn[1]," in damage
    assert "g_rangeView[0], g_rangeView[1]" in damage
    # The stance, speed and sights of the line are read at the trigger press, and the press waits until
    # the stance and the sights are those of the try's mode.
    assert "STANCE_NAMES[g_rangeFireStance], g_rangeFireSpeed, g_rangeFireSights" in damage
    act = _function(measure, "MeasureWallAct")
    assert "MeasureAimRangeReady(client)" in act
    assert "g_rangeFireSpeed = MeasureHorizontalSpeed(client);" in act
    ready = _function(measure, "MeasureAimRangeReady")
    assert '"m_iCurrentStance") == g_tryVariant[t]' in ready
    assert "MeasureAimRangeSights(client) == g_tryAimSights[t]" in ready


def test_an_aim_range_try_takes_the_inputs_of_its_mode() -> None:
    measure = (PLUGIN.parent / "mapgen_measure.inc").read_text()
    assert "MeasureAimRangeMove(client, buttons, vel);" in _function(measure, "MeasureRunCmd")
    move = _function(measure, "MeasureAimRangeMove")
    # Iron sights hold the aim input; a moving try strafes across the line of fire and turns back past
    # the strafe width; walk holds the walk input and no mode sprints.
    assert "buttons |= MEASURE_AIM_INPUT;" in move
    assert "buttons &= ~(MEASURE_AIM_INPUT | INS_WALK_SLOW | INS_SPRINT);" in move
    assert "vel[1] = g_rangeSide * MOVE_INPUT;" in move
    assert "side * g_rangeSide > MEASURE_AIM_RANGE_STRAFE" in move
    assert "buttons |= INS_WALK_SLOW;" in move
    assert "#define MEASURE_AIM_INPUT (1 << 18)" in measure
    assert "#define INS_WALK_SLOW (1 << 16)" in measure
    add = _function(measure, "MeasureAddAimRange")
    for convar in ("g_measureAimStances", "g_measureAimSpeeds", "g_measureAimSights"):
        assert convar in add
    for name, default in (("stances", "stand"), ("speeds", "still"), ("sights", "0")):
        assert f'"mapgen_puppet_measure_aim_range_{name}", "{default}"' in measure


def test_an_aim_range_try_refills_its_clip_in_place_and_fails_at_once_without_a_refill() -> None:
    # The magazine inventory of a weapon the plugin gave has no refill call on the round server, so an
    # empty clip of an aim-distance try never reloads: the try fills the clip itself, and a fill that
    # does not hold ends the try with its reason instead of looping to the time limit.
    act = _function((PLUGIN.parent / "mapgen_measure.inc").read_text(), "MeasureWallAct")
    empty = act.index("if (clip == 0 && !InReload(weapon) && !reloadDown)")
    refill = act.index("if (g_tryRange[t] && clip == 0)")
    assert refill < empty
    branch = act[refill:empty]
    assert 'SetEntProp(weapon, Prop_Send, "m_iClip1", size);' in branch
    assert "MeasureClip(weapon) != size" in branch
    assert branch.index("MeasureClip(weapon) != size") < branch.index('MeasureFail(client, "no_refill");')
    assert "g_measureLastClip = size;" in branch
    assert "MeasureAddMagazines" not in branch
    # The fill returns before the reload path, so an aim-distance try never presses reload.
    assert branch.rstrip().endswith("g_measureLastClip = size;\n        return;\n    }")


def _grenade_formats() -> dict[str, str]:
    source = (PLUGIN.parent / "mapgen_grenade.inc").read_text()
    return {f.split()[2]: f for f in re.findall(r'LogToGame\("(mapgen_puppet measure grenade[^"]*)"', source)}


def test_the_plugin_s_grenade_lines_read_as_the_reader_s_grenade_rows() -> None:
    formats = _grenade_formats()
    assert sorted(formats) == ["grenade", "grenade_cancel", "grenade_death"]
    lines = [
        formats["grenade"] % ("fixture_measure", 7, "weapon_m67", "overhand", 0.0, "0.5000", "4.0000", "812.5"),
        formats["grenade"] % ("fixture_measure", 7, "weapon_m67", "overhand", 1.0, "1.5000", "4.0000", "800.0"),
        formats["grenade_cancel"] % ("fixture_measure", 7, "weapon_m67", "switch", 1.0, 0, 1, "0.7500"),
        formats["grenade_death"] % ("fixture_measure", 7, "weapon_molotov", 1.0, 1, "12.5", "0.6000", 1, 40),
    ]
    document = read_measurements(lines, {})
    grenade = document["grenade"]
    assert isinstance(grenade, list)
    assert [(g["weapon"], g["mode"], g["cook"], g["release"], g["from_pin"], g["distance"]) for g in grenade] == [
        ("weapon_m67", "overhand", 0.0, 0.5, 4.0, 812.5),
        ("weapon_m67", "overhand", 1.0, 1.5, 4.0, 800.0),
    ]
    fuse = document["grenade_fuse"]
    assert isinstance(fuse, list)
    assert [(f["weapon"], f["fuse_seconds"], f["fuse_start"]) for f in fuse] == [("weapon_m67", 4.0, "pin")]
    cancel = document["grenade_cancel"]
    assert isinstance(cancel, list)
    assert [(c["weapon"], c["input"], c["detonated"], c["kept"], c["seconds"]) for c in cancel] == [
        ("weapon_m67", "switch", "no", "yes", 0.75)
    ]
    death = document["grenade_death"]
    assert isinstance(death, list)
    assert [
        (d["weapon"], d["dropped"], d["offset"], d["detonate"], d["fire"], d["teammate_damage"]) for d in death
    ] == [("weapon_molotov", "yes", 12.5, 0.6, "yes", 40)]


def test_the_measured_throws_press_the_attack_the_aim_and_the_bipod_input() -> None:
    source = (PLUGIN.parent / "mapgen_grenade.inc").read_text()
    assert 'MEASURE_GRENADE_MODES[][] = {"overhand", "overhand_aim", "underhand"};' in source
    for number, mode in enumerate(("OVERHAND", "OVERHAND_AIM", "UNDERHAND")):
        assert f"#define MEASURE_GRENADE_{mode} {number}\n" in source
    pressed = _function(source, "GrenadeInput")
    assert "return INS_ATTACK1;" in pressed
    assert "return mode == MEASURE_GRENADE_OVERHAND_AIM ? INS_AIM : INS_BIPOD;" in pressed
    # Each try releases all three inputs before it presses its own.
    throw = _function(source, "GrenadeThrowAct")
    assert throw.index("buttons &= ~(INS_ATTACK1 | INS_AIM | INS_BIPOD);") < throw.index("buttons |= input;")
    add = _function(source, "GrenadeAddTries")
    assert "for (int mode = MEASURE_GRENADE_OVERHAND_AIM; mode <= MEASURE_GRENADE_UNDERHAND; mode++)" in add


def test_a_throwable_that_did_not_go_off_logs_minus_one_for_its_times() -> None:
    source = (PLUGIN.parent / "mapgen_grenade.inc").read_text()
    seconds = _function(source, "GrenadeSeconds")
    assert seconds.index("if (seconds < 0.0)") < seconds.index('strcopy(out, size, "-1");')
    line = _grenade_formats()["grenade"] % ("fixture_measure", 7, "weapon_m18", "overhand", 0.0, "0.5000", "-1", "-1")
    document = read_measurements([line], {})
    grenade = document["grenade"]
    assert isinstance(grenade, list)
    assert (grenade[0]["detonated"], grenade[0]["from_pin"], grenade[0]["distance"]) == (0, None, None)


def test_the_plugin_turns_at_the_smaller_of_the_turn_rate_and_the_theater_limit_of_the_puppet_s_state() -> None:
    source = puppet_source()

    step = _function(source, "TurnStep")
    # The state follows the simulator's motor: prone and moving crawls, standing above the sprint speed sprints.
    assert "state = speed > CRAWL_SPEED ? TURN_CRAWL : TURN_PRONE;" in step
    assert "else if (g_sprinting[client] || speed > g_sprintSpeed.FloatValue)" in step
    assert "return (limit < rate ? limit : rate) * tick;" in step
    # Every turn of the view, on both aim paths and toward the wished move, takes this step.
    assert "g_turnRate.FloatValue * " not in source.replace(step, "")
    # The turn that a policy orders (OrderTurnStep) gets this step from RunIntent.
    assert len(re.findall(r"\bTurnStep\(client, ", source)) == 3
    assert "OrderTurnStep(client, step, tick, view);" in source


def test_the_plugin_draws_the_decision_noise_hold_back_at_each_decision_step() -> None:
    source = puppet_source()

    draw = _function(source, "DrawDecisionLag")
    assert "int most = RoundToFloor(g_decisionNoise.FloatValue / DECISION_STEP + 0.000001);" in draw
    # Never back to an older decision than the step before: the steps grow by one at most.
    assert "g_heldSteps[client] = drawn < next ? drawn : next;" in draw
    timer = _function(source, "Timer_Step")
    assert "DrawDecisionLag(g_puppets[i]);" in timer
    assert timer.index("DrawDecisionLag(") < timer.index("if (g_inFlight)")
    assert "g_heldSteps[client] = 0;" in _function(source, "ResetCommand")


def test_an_aim_range_try_holds_its_suppression_level_and_logs_it_before_the_mode_line() -> None:
    measure = (PLUGIN.parent / "mapgen_measure.inc").read_text()
    names = re.search(r"char MEASURE_AIM_LEVELS\[\]\[\] = \{([^}]*)\};", measure)
    assert names is not None
    assert [float(n.strip().strip('"')) for n in names.group(1).split(",")] == [0.0, 50.0, 100.0]
    assert '"mapgen_puppet_measure_aim_range_levels", ""' in measure
    add = _function(measure, "MeasureAddAimRange")
    assert "MeasureAimRangeChosen(g_measureAimLevels, MEASURE_AIM_LEVELS, sizeof(MEASURE_AIM_LEVELS), levels);" in add
    assert "g_tryAimLevel[before] = level >= 0 ? StringToFloat(MEASURE_AIM_LEVELS[level]) : -1.0;" in add
    # Every command of the try writes the level, so it never falls between commands.
    move = _function(measure, "MeasureAimRangeMove")
    assert "SuppressionSetLevel(client, g_tryAimLevel[t]);" in move
    assert "MeasureAimRangeMove(" in _function(measure, "MeasureRunCmd")
    damage = _function(measure, "MeasureAimRangeDamage")
    level = re.search(r'LogToGame\("(mapgen_puppet aim_range_level [^"]*)", g_tryAimLevel\[t\]\);', damage)
    mode = re.search(r'LogToGame\("(mapgen_puppet aim_range_mode [^"]*)"', damage)
    line = re.search(r'LogToGame\("(mapgen_puppet aim_range [^"]*)"', damage)
    assert level is not None
    assert mode is not None
    assert line is not None
    # The level line comes before the mode line, which stays right before the shot's line.
    assert level.start() < mode.start() < line.start()
    logged = line.group(1) % (2, "weapon_m4a1", 250, 0.0, 0.0, 250.0, 0.0, 64.0, 0.0, 0.0, 64.0, 0.0, 0.0, 1.0)
    document = read_aim_range(
        [
            f"L 12/05/2026 - 10:00:00: {level.group(1) % 50.0}",
            f"L 12/05/2026 - 10:00:00: {mode.group(1) % ('stand', 0.0, 1)}",
            f"L 12/05/2026 - 10:00:00: {logged}",
        ]
    )
    groups: list[dict[str, object]] = document["groups"]  # ty: ignore[invalid-assignment]
    (group,) = groups
    assert group["suppression_level"] == 50.0


def test_a_burst_try_holds_the_trigger_with_no_offset_and_logs_the_round_number_before_the_mode_line() -> None:
    measure = (PLUGIN.parent / "mapgen_measure.inc").read_text()
    assert re.search(r'CreateConVar\("mapgen_puppet_measure_burst", "0"', measure)
    assert "bool range = g_measureAimRange.BoolValue || g_measureBurst.BoolValue;" in _function(measure, "MeasureBegin")
    # Every weapon of the run gets burst tries, not only the first.
    assert "if (w == 0 || g_measureBurst.BoolValue)" in _function(measure, "MeasureBegin")
    assert "g_tryBurst[before] = true;" in _function(measure, "MeasureAddAimRange")
    # No wait between rounds and no offset on the view.
    assert "(g_tryBurst[t] || GetGameTime() - g_rangeLastShot >= MEASURE_AIM_RANGE_GAP)" in _function(
        measure, "MeasureWallAct"
    )
    assert "!g_tryBurst[t] && g_measureShots < g_rangeCount[wall]" in _function(measure, "MeasureAimRangeView")
    damage = _function(measure, "MeasureAimRangeDamage")
    assert damage.index("mapgen_puppet aim_burst weapon=%s distance=%d shot=%d tick=%d") < damage.index(
        "aim_range_mode"
    )
    assert "g_measureShots + 1" in damage
    # The seeds come from the shared aim-range path, so each command has its own.
    assert "g_tryRange[g_measureTry]" in _function(measure, "MeasureAimRangeSeeds")


def test_each_puppet_gets_the_sounds_of_its_enemies() -> None:
    shot = Sound(3, (1.0, 2.0, 3.0), 0.0, Shot("weapon_ak74", 0.05, new=False, silenced=True))
    steps = Sound(2, (4.0, 5.0, 6.0), 120.0)
    a, b = (Observation(1.0, i, (0.0, 0.0, 0.0), 0, (0.0, 0.0), 100) for i in (1, 2))
    step = PuppetStep(2, 1.0, (replace(a, sounds=(shot,)), replace(b, sounds=(steps,))), (2, 3))
    wire = write_request(step)
    assert len(json.loads(wire)["sounds"]) == 2
    assert read_request(wire, lambda _: 0) == step
    quiet = replace(step, observations=(replace(a, sounds=()), replace(b, sounds=())))
    assert read_request(write_request(quiet), lambda _: 0) == quiet
    # A plugin that reports no sounds is not one that hears nothing.
    old = replace(step, observations=(a, b))
    assert "sounds" not in json.loads(write_request(old))
    assert read_request(write_request(old), lambda _: 0) == old
    for key, value in (("team", 4), ("position", [1.0]), ("speed", None), ("shot", {"weapon": "x", "age": 1.0})):
        document = json.loads(wire)
        document["sounds"][0][key] = value
        with pytest.raises(PolicyFormatError):
            read_request(json.dumps(document).encode(), lambda _: 0)


OBS_V2_BODY: dict[str, object] = {
    "on_ladder": True,
    "stance_changing": False,
    "gun_lowered": True,
    "fire_left": 0.4,
    "reload_time": 1.5,
    "crawl_blocks_reload": False,
    "in_zone": True,
    "has_light": True,
    "light_on": False,
}
OBS_V2_OBJECTIVE: dict[str, object] = {"is_cache": False, "round_left": 412.5, "counterattack_left": 0.0}


def _obs_v2_request(
    body: dict[str, object] | None = None, objective: dict[str, object] | None = None, **more: object
) -> bytes:
    """A request of one puppet with `body`, more fields of the objective and more fields of the observation."""
    place = {"index": 0, "position": [1.0, 2.0, 3.0], "captured_fraction": 0.0, "contested": True}
    observation = {
        "player": 12,
        "time": 1.0,
        "position": [0.0, 0.0, 0.0],
        "view": [0.0, 0.0],
        "health": 100,
        "enemies": [],
        "allies": [],
        "events": [],
        "body": body or {},
        "objective": {**place, **(objective or {})},
        **more,
    }
    skill = {"reaction_time": 0.3, "tracking_lag": 0.05, "turn_rate": 580.0}
    document = {"schema_version": 2, "team": 2, "time": 1.0, "skill": skill, "observations": [observation]}
    return json.dumps(document).encode()


def test_a_request_can_say_the_ladder_the_hands_the_zone_and_the_clocks() -> None:
    step = read_request(_obs_v2_request(OBS_V2_BODY, OBS_V2_OBJECTIVE, team_alive=6, team_size=8), lambda _: 7)
    (seen,) = step.observations
    assert seen.body is not None
    assert seen.objective is not None
    assert {name: getattr(seen.body, name) for name in OBS_V2_BODY} == OBS_V2_BODY
    assert {name: getattr(seen.objective, name) for name in OBS_V2_OBJECTIVE} == OBS_V2_OBJECTIVE
    assert seen.team_alive == 6
    assert seen.team_size == 8
    assert seen.objective.contested
    assert read_request(write_request(step), lambda _: 7) == step


def test_a_request_without_the_new_fields_reads_as_before() -> None:
    (seen,) = read_request(_obs_v2_request({"on_ground": True}), lambda _: 7).observations
    assert seen.body is not None
    assert seen.objective is not None
    assert seen.body.to_dict() == {"on_ground": True}
    assert not set(seen.objective.to_dict()) & set(OBS_V2_OBJECTIVE)
    assert not {"team_alive", "team_size"} & set(seen.to_dict())


@pytest.mark.parametrize(
    ("body", "objective", "counts"),
    [
        ({"on_ladder": 1}, {}, {}),
        ({"in_zone": "yes"}, {}, {}),
        ({"has_light": 1}, {}, {}),
        ({"light_on": "on"}, {}, {}),
        ({"fire_left": -0.1}, {}, {}),
        ({"reload_time": True}, {}, {}),
        ({}, {"is_cache": 0}, {}),
        ({}, {"round_left": -1.0}, {}),
        ({}, {}, {"team_alive": -1}),
        ({}, {}, {"team_size": -1}),
        ({}, {}, {"team_size": 1.5}),
    ],
)
def test_a_wrong_new_field_is_refused(
    body: dict[str, object], objective: dict[str, object], counts: dict[str, object]
) -> None:
    with pytest.raises(PolicyFormatError):
        read_request(_obs_v2_request(body, objective, **counts), lambda _: 7)


def test_a_request_lists_the_team_of_the_puppets() -> None:
    body = json.loads(_obs_v2_request(OBS_V2_BODY, OBS_V2_OBJECTIVE, team_alive=1, team_size=2))
    assert read_request(json.dumps(body).encode(), lambda _: 7).team_members is None
    body["team_members"] = [
        {"id": 12, "puppet": True, "alive": True, "health": 100, "position": [1.0, 2.0, 3.0]},
        {"id": 3, "puppet": False, "alive": False, "health": 0, "position": [4.0, 5.0, 6.0]},
    ]
    step = read_request(json.dumps(body).encode(), lambda _: 7)
    assert step.team_members == (
        TeamMember(12, True, True, 100, (1.0, 2.0, 3.0)),
        TeamMember(3, False, False, 0, (4.0, 5.0, 6.0)),
    )
    assert read_request(write_request(step), lambda _: 7).team_members == step.team_members
    for name in ("id", "puppet", "alive", "health", "position"):
        broken = {**body, "team_members": [{k: v for k, v in body["team_members"][0].items() if k != name}]}
        with pytest.raises(PolicyFormatError, match=name):
            read_request(json.dumps(broken).encode(), lambda _: 7)


def test_the_plugin_reports_the_names_the_brain_reads() -> None:
    body = (PLUGIN.parent / "mapgen_body.inc").read_text()
    sent = re.findall(r'member\.Set\w*\("(\w+)"', body) + re.findall(r'member\.Set\("(\w+)"', body)
    assert set(sent) == {f.name for f in fields(TeamMember)}
    assert 'request.Set("team_members", members);' in body
    assert "AddTeamMembers(request);" in PLUGIN.read_text()
