"""The puppet wire protocol, read and written on the Python side."""

import json
import re
import urllib.error
import urllib.request
from pathlib import Path

import networkx as nx
import pytest

from mapgen.build.puppet_protocol import (
    PuppetStep,
    StandInBrain,
    WireCommand,
    next_waypoint,
    read_request,
    read_response,
    to_wire,
    write_request,
    write_response,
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
)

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
        (lambda d: d.update(schema_version=2), "schema_version"),
        (lambda d: d["observations"][0].update(nav_area=3), "nav_area"),
        (lambda d: d["observations"][0].update(health="full"), "health"),
        (lambda d: d["observations"][0].update(position=[1.0, 2.0]), "position"),
        (lambda d: d.pop("team"), "team"),
    ],
)
def test_a_malformed_request_is_refused(change: object, message: str) -> None:
    document = json.loads(_lines("requests.jsonl")[0])
    change(document)  # type: ignore[operator]

    with pytest.raises(PolicyFormatError, match=message):
        read_request(json.dumps(document).encode(), lambda position: 0)


def test_a_written_request_reads_back_to_the_same_observations() -> None:
    step = read_request(_lines("requests.jsonl")[1], lambda position: 5)

    assert read_request(write_request(step), lambda position: 5) == step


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
    change(document["commands"][0])  # type: ignore[operator]

    with pytest.raises(PolicyFormatError, match=message):
        read_response(json.dumps(document).encode())


def test_the_wire_vocabulary_matches_the_plugin_source() -> None:
    source = PLUGIN.read_text()

    directions = re.search(r"DIRECTION_NAMES(?:\[\])+\s*=\s*\{([^}]*)\}", source)
    stances = re.search(r"STANCE_NAMES(?:\[\])+\s*=\s*\{([^}]*)\}", source)
    assert directions is not None
    assert stances is not None
    assert tuple(re.findall(r'"(\w+)"', directions.group(1))) == ("stop", "n", "ne", "e", "se", "s", "sw", "w", "nw")
    assert tuple(re.findall(r'"(\w+)"', stances.group(1))) == ("stand", "crouch", "prone")
    assert re.search(r"#define WIRE_SCHEMA_VERSION 1\b", source)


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


def test_the_stand_in_brain_refuses_a_malformed_request() -> None:
    answers = [read_response(_lines("responses.jsonl")[0])]

    with StandInBrain(answers, lambda position: 3) as brain:
        post = urllib.request.Request(brain.url, data=b'{"schema_version": 1}', method="POST")
        with pytest.raises(urllib.error.HTTPError) as error:
            urllib.request.urlopen(post, timeout=5)

    assert error.value.code == 400
    assert brain.requests == []
