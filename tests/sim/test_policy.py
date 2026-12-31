import json
import operator
from collections.abc import Sequence
from dataclasses import replace

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from mapgen.sim.map import SimArea, SimEdge, SimMap, SimObjective, SimStage, SimZone, visibility_matrix
from mapgen.sim.policy import (
    DECISION_STEP,
    DIRECTIONS,
    STANCES,
    AimAgent,
    AimPoint,
    Command,
    Contact,
    Event,
    ObjectiveState,
    Observation,
    PathToArea,
    Policy,
    PolicyFormatError,
    StageState,
    derive_seed,
    read_commands,
    read_observations,
    replay,
    write_commands,
    write_observations,
)

# Multiples of 1/64 have at most six decimals, which the writer keeps exactly.
coord = st.integers(-2_000_000, 2_000_000).map(lambda n: n / 64)
vec = st.tuples(coord, coord, coord)
small = st.integers(0, 10_000)
contacts = st.builds(Contact, id=small, position=vec)
events = st.builds(Event, kind=st.text(max_size=8), time=coord, position=st.none() | vec)
objectives = st.builds(
    ObjectiveState,
    index=small,
    position=vec,
    captured_fraction=st.integers(0, 64).map(lambda n: n / 64),
    contested=st.booleans(),
)
observations = st.builds(
    Observation,
    time=coord,
    player=small,
    position=vec,
    nav_area=small,
    view=st.tuples(coord, coord),
    health=st.integers(0, 100),
    enemies=st.lists(contacts, max_size=4).map(tuple),
    allies=st.lists(contacts, max_size=4).map(tuple),
    objective=st.none() | objectives,
    events=st.lists(events, max_size=3).map(tuple),
)
moves = st.sampled_from(DIRECTIONS) | st.builds(PathToArea, area=small)
aims = st.none() | st.builds(AimAgent, agent=small) | st.builds(AimPoint, point=vec)
commands = st.builds(Command, move=moves, stance=st.sampled_from(STANCES), aim=aims, fire=st.booleans())


@given(observations)
def test_observation_survives_write_and_read(obs: Observation) -> None:
    assert read_observations(write_observations([[obs]])) == [[obs]]
    assert Observation.from_dict(obs.to_dict()) == obs


@given(commands)
def test_command_survives_write_and_read(cmd: Command) -> None:
    assert read_commands(write_commands([[cmd]])) == [[cmd]]
    assert Command.from_dict(cmd.to_dict()) == cmd


def _sim_map() -> SimMap:
    origin = (0, 0, 0)
    corners = (origin, origin, origin, origin)
    return SimMap(
        "tiny",
        2,
        (SimArea(1, (0, 0, 0), 0, corners, None), SimArea(2, (64, 0, 0), 0, corners, None)),
        (SimEdge(1, 2, 64.0, 0.3, "walk"),),
        visibility_matrix([1, 2], {1: (2,), 2: ()}),
        (SimStage(0, SimObjective("cache", (64, 0, 0), (2,)), SimZone("a", 2, ((0, 0, 0),), (1,)), None),),
    )


class SeededWalker:
    """A policy with state and a seed: each agent heads for a random direction, fires every third call."""

    def __init__(self, seed: int) -> None:
        self.rng = np.random.default_rng(seed)
        self.calls = 0

    def act(self, observations: Sequence[Observation]) -> list[Command]:
        self.calls += 1
        out = []
        for obs in observations:
            move = DIRECTIONS[int(self.rng.integers(len(DIRECTIONS)))]
            aim = AimAgent(obs.enemies[0].id) if obs.enemies else None
            out.append(Command(move=move, aim=aim, fire=self.calls % 3 == 0))
        return out


def _factory(sim_map: SimMap, stage: StageState, seed: int, team: int) -> Policy:
    return SeededWalker(seed)


def _stream() -> list[list[Observation]]:
    enemy = (Contact(id=4, position=(10.0, 10.0, 0.0)),)
    steps = []
    for i in range(6):
        t = round(i * DECISION_STEP, 6)
        steps.append(
            [
                Observation(time=t, player=1, position=(0.0, 0.0, 0.0), nav_area=1, view=(90.0, 0.0), health=100),
                Observation(
                    time=t, player=2, position=(1.0, 0.0, 0.0), nav_area=2, view=(90.0, 0.0), health=90, enemies=enemy
                ),
            ]
        )
    return steps


def _replay(round_seed: int, team: int) -> bytes:
    recorded = read_observations(write_observations(_stream()))
    return write_commands(replay(_factory, _sim_map(), StageState(0), round_seed=round_seed, team=team, steps=recorded))


def test_replaying_twice_gives_identical_command_bytes() -> None:
    first = _replay(7, 2)
    assert first == _replay(7, 2)
    steps = read_commands(first)
    assert len(steps) == 6
    assert all(len(step) == 2 for step in steps)
    assert steps[2][1].aim == AimAgent(4)
    assert steps[2][1].fire


def test_a_different_round_seed_or_team_changes_the_commands() -> None:
    base = _replay(7, 2)
    assert base != _replay(8, 2)
    assert base != _replay(7, 1)


def test_policy_seed_is_stable_and_depends_on_round_seed_and_team() -> None:
    assert derive_seed(7, 2) == derive_seed(7, 2)
    assert len({derive_seed(7, 2), derive_seed(8, 2), derive_seed(7, 1)}) == 3


def test_replay_refuses_a_policy_that_returns_the_wrong_number_of_commands() -> None:
    class Short:
        def act(self, observations: Sequence[Observation]) -> list[Command]:
            return []

    def short_factory(sim_map: SimMap, stage: StageState, seed: int, team: int) -> Policy:
        return Short()

    with pytest.raises(PolicyFormatError):
        replay(short_factory, _sim_map(), StageState(0), round_seed=1, team=1, steps=_stream())


def test_written_documents_carry_the_schema_version() -> None:
    assert b'"schema_version": 4' in write_observations(_stream())
    assert b'"schema_version": 4' in write_commands([[Command()]])
    assert Command().to_dict()["schema_version"] == 4


def test_wrong_schema_version_is_refused() -> None:
    with pytest.raises(PolicyFormatError):
        read_commands(b'{"steps": [], "schema_version": 1}')


def test_move_outside_the_set_is_refused() -> None:
    with pytest.raises(PolicyFormatError):
        Command(move="up")
    with pytest.raises(PolicyFormatError):
        # Called by name, so the wrong type reaches the constructor.
        operator.methodcaller("__call__", move=3)(Command)


def test_unknown_stance_is_refused() -> None:
    with pytest.raises(PolicyFormatError):
        Command(stance="fly")


@pytest.mark.parametrize(
    "extra",
    [{}, {"yaw": -135.5}, {"weapon": "weapon_ak74"}, {"stance": 2, "yaw": 0.0, "weapon": "weapon_m67"}],
)
def test_a_contact_reads_and_writes_its_optional_fields(extra: dict[str, object]) -> None:
    written = {"id": 4, "position": [1.0, 2.0, 3.0], **extra}
    contact = Contact.from_dict(written)
    assert contact.to_dict() == written
    assert (contact.yaw, contact.weapon) == (extra.get("yaw"), extra.get("weapon"))


@pytest.mark.parametrize("extra", [{"yaw": "north"}, {"weapon": 7}])
def test_a_contact_field_of_the_wrong_type_is_refused(extra: dict[str, object]) -> None:
    with pytest.raises(PolicyFormatError):
        Contact.from_dict({"id": 4, "position": [1.0, 2.0, 3.0], **extra})


def _written(**overrides: object) -> bytes:
    command = Command().to_dict() | overrides
    return json.dumps({"schema_version": 4, "steps": [[command]]}).encode()


@pytest.mark.parametrize(
    "overrides",
    [
        {"move": "up"},
        {"move": 5},
        {"move": {"area": "x"}},
        {"move": {"area": 1, "extra": 2}},
        {"stance": "fly"},
        {"stance": 3},
        {"aim": "enemy"},
        {"aim": {"agent": "x"}},
        {"aim": {"agent": 1.5}},
        {"aim": {"point": [1, 2]}},
        {"aim": {"point": 5}},
        {"aim": {"agent": 1, "point": [1, 2, 3]}},
        {"aim": []},
        {"fire": "yes"},
    ],
)
def test_malformed_command_is_refused_when_read(overrides: dict[str, object]) -> None:
    with pytest.raises(PolicyFormatError):
        read_commands(_written(**overrides))


def test_wellformed_written_command_reads_back() -> None:
    assert read_commands(_written(move={"area": 4}, aim={"agent": 2})) == [
        [Command(move=PathToArea(4), aim=AimAgent(2))]
    ]


def test_an_observation_carries_whether_the_map_has_fog_and_no_numbers() -> None:
    observation = replace(_stream()[0][0], fog_present=True)
    document = observation.to_dict()
    assert document["fog_present"] is True
    assert Observation.from_dict(document) == observation
    assert _stream()[0][0].to_dict()["fog_present"] is False
