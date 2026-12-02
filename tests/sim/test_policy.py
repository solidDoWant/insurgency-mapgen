import pytest
from hypothesis import given
from hypothesis import strategies as st

from mapgen.sim.policy import (
    DIRECTIONS,
    STANCES,
    Command,
    Contact,
    Event,
    ObjectiveState,
    Observation,
    PolicyFormatError,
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
events = st.builds(Event, kind=st.text(max_size=8), tick=small, position=st.none() | vec)
objectives = st.builds(
    ObjectiveState,
    index=small,
    position=vec,
    captured_fraction=st.integers(0, 64).map(lambda n: n / 64),
    contested=st.booleans(),
)
observations = st.builds(
    Observation,
    tick=small,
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


@st.composite
def commands(draw: st.DrawFn) -> Command:
    target = draw(st.none() | vec)
    direction = "none" if target is not None else draw(st.sampled_from(DIRECTIONS))
    return Command(
        move_target=target,
        move_direction=direction,
        stance=draw(st.sampled_from(STANCES)),
        aim_target=draw(st.none() | vec),
        fire=draw(st.booleans()),
    )


@given(observations)
def test_observation_survives_write_and_read(obs: Observation) -> None:
    assert read_observations(write_observations([obs])) == [obs]
    assert Observation.from_dict(obs.to_dict()) == obs


@given(commands())
def test_command_survives_write_and_read(cmd: Command) -> None:
    assert read_commands(write_commands([cmd])) == [cmd]
    assert Command.from_dict(cmd.to_dict()) == cmd


class ChaseNearest:
    """A trivial policy with state: it counts calls and fires on every third."""

    def __init__(self) -> None:
        self.calls = 0

    def act(self, observation: Observation) -> Command:
        self.calls += 1
        if observation.enemies:
            return Command(aim_target=observation.enemies[0].position, fire=self.calls % 3 == 0, stance="crouch")
        if observation.objective is not None:
            return Command(move_target=observation.objective.position)
        return Command(move_direction="n")


def _stream() -> list[Observation]:
    objective = ObjectiveState(index=0, position=(1.0, 2.0, 3.0), captured_fraction=0.25, contested=False)
    return [
        Observation(tick=0, player=1, position=(0.0, 0.0, 0.0), nav_area=7, view=(90.0, 0.0), health=100),
        Observation(
            tick=1, player=1, position=(0.0, 1.0, 0.0), nav_area=7, view=(90.0, 0.0), health=100, objective=objective
        ),
        Observation(
            tick=2,
            player=1,
            position=(0.0, 2.0, 0.0),
            nav_area=8,
            view=(80.0, 5.0),
            health=90,
            enemies=(Contact(id=4, position=(10.0, 10.0, 0.0)),),
            events=(Event(kind="damaged", tick=2),),
        ),
    ]


def test_replaying_twice_gives_identical_command_bytes() -> None:
    recorded = write_observations(_stream())
    first = write_commands(replay(ChaseNearest(), read_observations(recorded)))
    second = write_commands(replay(ChaseNearest(), read_observations(recorded)))
    assert first == second
    commands_out = read_commands(first)
    assert commands_out[0] == Command(move_direction="n")
    assert commands_out[1] == Command(move_target=(1.0, 2.0, 3.0))
    assert commands_out[2] == Command(aim_target=(10.0, 10.0, 0.0), stance="crouch", fire=True)


def test_written_documents_carry_the_schema_version() -> None:
    assert b'"schema_version": 1' in write_observations(_stream())
    assert b'"schema_version": 1' in write_commands([Command()])


def test_wrong_schema_version_is_refused() -> None:
    with pytest.raises(PolicyFormatError):
        read_commands(b'{"commands": [], "schema_version": 2}')


def test_command_with_target_and_direction_is_refused() -> None:
    with pytest.raises(PolicyFormatError):
        Command(move_target=(0.0, 0.0, 0.0), move_direction="n")


def test_unknown_stance_is_refused() -> None:
    with pytest.raises(PolicyFormatError):
        Command(stance="fly")
