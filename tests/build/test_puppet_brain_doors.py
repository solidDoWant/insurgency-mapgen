"""The puppet brain at doors and windows: it presses use, waits, and plans around intact glass."""

import json
from dataclasses import replace
from typing import Any

import jax.numpy as jnp
import pytest

from mapgen.build.brain import (
    BODY_HALF_WIDTH,
    PUPPET_SLOTS,
    USE_REACH,
    PuppetBrain,
    recorded_answers,
    replay_recording,
)
from mapgen.build.puppet_protocol import (
    DoorReport,
    PuppetStep,
    WireCommand,
    read_door_map,
    read_request,
    read_response,
    write_request,
    write_response,
)
from mapgen.sim.intent import Intent
from mapgen.sim.jaxscripted import JaxScriptedAttackerFactory
from mapgen.sim.map import SimDoor, SimMap
from mapgen.sim.policy import PolicyFormatError, Vec3
from tests.build.test_puppet_brain import SEED, _observation
from tests.build.test_puppet_orders import _Model, _Orders
from tests.sim.test_scripted import ATTACK, two_route_map

HAMMERID = 4711


def _with(kind: str, mode: str, hammerid: int | None = HAMMERID) -> SimMap:
    """The two-route map with one door or window across the shortest lane's first connection."""
    sim = two_route_map()
    graph = sim.graph()
    a, b = graph.nodes[1]["position"], graph.nodes[5]["position"]
    middle = tuple((x + y) / 2 for x, y in zip(a, b, strict=True))
    door = SimDoor(
        entity=30,
        kind=kind,
        mins=(middle[0] - 5, middle[1] - 30, middle[2]),
        maxs=(middle[0] + 5, middle[1] + 30, middle[2] + 72),
        opening_mode=mode,
        locked=False,
        closed=True,
        crossings=((1, 5),),
        hammerid=hammerid,
    )
    return replace(sim, doors=(door,))


def _step(t: float, x: float, states: tuple[DoorReport, ...], y: float = 100.0) -> bytes:
    puppet = replace(_observation(12, t, x, False), position=(x, y, 0.0))
    return write_request(PuppetStep(ATTACK, t, (puppet,), doors=states))


def _commands(brain: PuppetBrain, body: bytes) -> list[WireCommand]:
    return read_response(brain.handle(body))


def _brain(sim: SimMap) -> PuppetBrain:
    return PuppetBrain(sim, JaxScriptedAttackerFactory(), SEED)


def _door_x() -> float:
    nodes = two_route_map().graph().nodes
    return float(nodes[1]["position"][0] + nodes[5]["position"][0]) / 2


def _lane(brain: PuppetBrain, bodies: list[bytes]) -> list[Vec3]:
    """Where each answer sends the puppet, as the centre of a nav area."""
    return [c.move for b in bodies for c in _commands(brain, b) if not isinstance(c.move, str)]


@pytest.mark.parametrize(("extra", "presses"), [(0.0, True), (1.0, False)])
def test_a_puppet_presses_use_at_a_closed_use_door_only_within_reach(extra: float, presses: bool) -> None:
    brain = _brain(_with("door", "use"))
    # The door's box is 10 units thick, and the puppet stands level with its middle.
    x = _door_x() - 5.0 - USE_REACH - extra

    (command,) = _commands(brain, _step(0.1, x, (DoorReport("closed", HAMMERID),), y=50.0))

    assert command.use is presses
    assert (command.move == "stop") is presses


@pytest.mark.parametrize(
    ("way", "away", "presses"),
    [
        ((100.0, 0.0), 63.0 - BODY_HALF_WIDTH, True),
        ((100.0, 0.0), 65.0 + BODY_HALF_WIDTH, False),
        ((100.0, 30.0), 40.0, True),
        # Along the wall, past the door, and away from it, also with the shoulder at the door.
        ((0.0, 100.0), 40.0, False),
        ((100.0, 200.0), 40.0, False),
        ((-100.0, 0.0), 40.0, False),
        ((-100.0, 0.0), 10.0, False),
        ((100.0, 0.0), 10.0, True),
    ],
)
def test_a_puppet_of_a_model_presses_use_while_it_walks_at_a_closed_door(
    way: tuple[float, float], away: float, presses: bool
) -> None:
    sim = _with("door", "use")
    x, y = sim.doors[0].mins[0] - away, (sim.doors[0].mins[1] + sim.doors[0].maxs[1]) / 2
    point = (x + way[0], y + way[1], 0.0)
    model = _Model(Intent(move_point=point, view_change=(1.0, 0.0, 0.0)))
    model.sim_map = sim

    (command,) = _commands(PuppetBrain(sim, model, SEED), _step(0.1, x, (DoorReport("closed", HAMMERID),), y=y))

    assert command.use is presses
    # The model alone walks and looks.
    assert command.intent is not None
    assert (command.intent.move_point, command.intent.view_change) == (point, (1.0, 0.0, 0.0))
    assert (command.intent.aim_point, command.aim) == (None, None)


@pytest.mark.parametrize(
    ("changes", "state", "presses"),
    [
        ({}, "closing", True),
        ({}, "opening", False),
        ({}, "open", False),
        ({"opening_mode": "touch"}, "closed", False),
        ({"opening_mode": "none"}, "closed", False),
        ({"locked": True}, "closed", False),
        ({"kind": "breakable"}, "closed", False),
    ],
)
def test_a_puppet_of_a_model_presses_only_at_a_shut_door_that_opens_on_use(
    changes: dict[str, Any], state: str, presses: bool
) -> None:
    sim = _with("door", "use")
    sim = replace(sim, doors=(replace(sim.doors[0], **changes),))
    x, y = sim.doors[0].mins[0] - 40.0, (sim.doors[0].mins[1] + sim.doors[0].maxs[1]) / 2
    model = _Model(Intent(move_point=(x + 100.0, y, 0.0)))
    model.sim_map = sim
    (command,) = _commands(PuppetBrain(sim, model, SEED), _step(0.1, x, (DoorReport(state, HAMMERID),), y=y))
    assert command.use is presses


@pytest.mark.parametrize(("beside", "presses"), [(BODY_HALF_WIDTH - 1.0, True), (BODY_HALF_WIDTH + 1.0, False)])
@pytest.mark.parametrize("left", [True, False])
def test_a_shoulder_at_the_door_is_enough(beside: float, presses: bool, left: bool) -> None:
    sim = _with("door", "use")
    door = sim.doors[0]
    x, y = door.mins[0] - 40.0, door.maxs[1] + beside if left else door.mins[1] - beside
    model = _Model(Intent(move_point=(x + 100.0, y, 0.0)))
    model.sim_map = sim
    (command,) = _commands(PuppetBrain(sim, model, SEED), _step(0.1, x, (DoorReport("closed", HAMMERID),), y=y))
    assert command.use is presses


def test_only_the_puppet_of_a_model_gets_the_press_at_a_door_off_its_route() -> None:
    sim = _with("door", "use")
    sim = replace(sim, doors=(replace(sim.doors[0], crossings=()),))
    door = sim.doors[0]
    x, y = door.mins[0] - 40.0, (door.mins[1] + door.maxs[1]) / 2
    point = (x + 100.0, y, 0.0)
    model = _Model(Intent(move_point=point))
    model.sim_map = sim
    scripted = _Orders(has_move_point=True, move_point=jnp.tile(jnp.asarray(point), (PUPPET_SLOTS, 1)))
    for factory, presses in ((model, True), (scripted, False)):
        (command,) = _commands(PuppetBrain(sim, factory, SEED), _step(0.1, x, (DoorReport("closed", HAMMERID),), y=y))
        assert command.intent is not None
        assert command.intent.move_point == pytest.approx(point)
        assert command.use is presses


def test_a_puppet_of_a_model_presses_no_door_on_another_floor_or_without_a_walk() -> None:
    sim = _with("door", "use")
    door = sim.doors[0]
    x, y = door.mins[0] - 40.0, (door.mins[1] + door.maxs[1]) / 2
    for shift, point, presses in (
        (0.0, (x + 100.0, y, 0.0), True),
        (0.0, None, False),
        (73.0, (x + 100.0, y, 0.0), False),
        (-73.0, (x + 100.0, y, 0.0), False),
    ):
        moved = replace(
            door,
            mins=(door.mins[0], door.mins[1], door.mins[2] + shift),
            maxs=(door.maxs[0], door.maxs[1], door.maxs[2] + shift),
        )
        model = _Model(Intent(move_point=point))
        model.sim_map = replace(sim, doors=(moved,))
        brain = PuppetBrain(model.sim_map, model, SEED)
        (command,) = _commands(brain, _step(0.1, x, (DoorReport("closed", HAMMERID),), y=y))
        assert command.use is presses, (shift, point)


def test_a_puppet_does_not_press_use_on_a_door_that_is_opening_and_waits_for_it() -> None:
    brain = _brain(_with("door", "use"))
    near = _door_x() - 20.0

    (opening,) = _commands(brain, _step(0.1, near, (DoorReport("opening", HAMMERID),)))
    (open_door,) = _commands(brain, _step(0.2, near, (DoorReport("open", HAMMERID),)))

    assert opening.move == "stop"
    assert not opening.use
    assert not open_door.use
    assert not isinstance(open_door.move, str)


def test_a_puppet_presses_use_again_on_a_door_that_closes() -> None:
    brain = _brain(_with("door", "use"))

    (command,) = _commands(brain, _step(0.1, _door_x() - 20.0, (DoorReport("closing", HAMMERID),)))

    assert command.use


def test_a_puppet_walks_into_a_closed_door_that_opens_on_touch() -> None:
    brain = _brain(_with("door", "touch"))

    (command,) = _commands(brain, _step(0.1, _door_x() - 20.0, (DoorReport("closed", HAMMERID),)))

    assert not command.use
    assert not isinstance(command.move, str)


def test_a_door_is_found_by_its_lump_index_when_it_has_no_hammerid() -> None:
    brain = _brain(_with("door", "use", hammerid=None))

    (command,) = _commands(brain, _step(0.1, _door_x() - 20.0, (DoorReport("closed", lump=30),)))

    assert command.use


def test_the_first_answer_of_a_round_lists_the_doors_without_a_hammerid_and_no_later_one_does() -> None:
    brain = _brain(_with("door", "use", hammerid=None))

    first = brain.handle(_step(0.1, 50.0, ()))
    second = brain.handle(_step(0.2, 50.0, ()))
    again = brain.handle(_step(0.05, 50.0, ()))

    (entry,) = read_door_map(first)
    assert entry.lump == 30
    assert entry.origin[0] == pytest.approx(_door_x())
    assert read_door_map(second) == []
    assert len(read_door_map(again)) == 1


def test_no_door_map_is_sent_for_doors_that_have_a_hammerid() -> None:
    assert read_door_map(_brain(_with("door", "use")).handle(_step(0.1, 50.0, ()))) == []


def _upper_lane(sim: SimMap) -> Vec3:
    x, y, z = sim.graph().nodes[2]["position"]
    return (float(x), float(y), float(z))


def test_a_route_avoids_an_intact_window_and_goes_through_a_broken_one() -> None:
    sim = _with("breakable", "none")
    lower = tuple(sim.graph().nodes[5]["position"])
    intact = _lane(_brain(sim), [_step(0.1, 50.0, ())])
    declared = _lane(_brain(sim), [_step(0.1, 50.0, (DoorReport("closed", HAMMERID),))])
    broken = _lane(_brain(sim), [_step(0.1, 50.0, (DoorReport("broken", HAMMERID),))])

    assert intact == declared == [_upper_lane(sim)]
    assert broken == [lower]


def test_a_window_that_broke_stays_broken_when_later_requests_name_it_again_as_closed() -> None:
    brain = _brain(_with("breakable", "none"))
    lower = tuple(brain.sim_map.graph().nodes[5]["position"])

    after = _lane(
        brain,
        [_step(0.1, 50.0, (DoorReport("broken", HAMMERID),)), _step(0.2, 50.0, (DoorReport("closed", HAMMERID),))],
    )

    assert after == [lower, lower]


def test_a_route_through_an_intact_window_is_the_fallback_when_no_other_route_exists() -> None:
    sim = _with("breakable", "none")
    sim = replace(sim, stages=(replace(sim.stages[0], broken_areas=(2,)),))
    lower = tuple(sim.graph().nodes[5]["position"])

    assert _lane(_brain(sim), [_step(0.1, 50.0, ())]) == [lower]


def test_a_route_avoids_a_closed_door_that_no_player_opens() -> None:
    sim = _with("door", "none")

    assert _lane(_brain(sim), [_step(0.1, 50.0, ())]) == [_upper_lane(sim)]


def test_a_recording_with_door_states_replays_to_the_same_bytes() -> None:
    sim = _with("door", "use", hammerid=None)
    brain = _brain(sim)
    states = ("closed", "closed", "opening", "open")
    for i, state in enumerate(states):
        brain.handle(_step(0.1 * (i + 1), _door_x() - 20.0, (DoorReport(state, lump=30),)))

    data = brain.recording()

    assert replay_recording(data, sim, JaxScriptedAttackerFactory()) == recorded_answers(data)


def test_a_door_report_is_written_and_read_back() -> None:
    step = PuppetStep(
        ATTACK, 1.0, (_observation(12, 1.0, 50.0, False),), doors=(DoorReport("open", 5), DoorReport("broken", None, 9))
    )

    assert read_request(write_request(step), lambda _: 0).doors == step.doors


@pytest.mark.parametrize(
    "door",
    [{"state": "open"}, {"hammerid": 1, "state": "ajar"}, {"hammerid": "1", "state": "open"}, 3],
)
def test_a_malformed_door_report_is_refused(door: object) -> None:
    body = write_request(PuppetStep(ATTACK, 1.0, (_observation(12, 1.0, 50.0, False),)))
    document = json.loads(body)
    document["doors"] = [door]

    with pytest.raises(PolicyFormatError):
        read_request(json.dumps(document).encode(), lambda _: 0)


def test_a_command_without_use_writes_no_use_field_and_one_with_it_reads_back() -> None:
    plain = WireCommand(1, "stop", "stand", None, False)

    assert b"use" not in write_response([plain])
    assert read_response(write_response([replace(plain, use=True)]))[0].use
