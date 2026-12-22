"""The state lines of the measured shots: a try whose gun, stance or upgrades change is not read as one condition."""

from __future__ import annotations

import pytest

from mapgen.build.measured_state import MeasuredState, MeasuredStateError, read_states

BARE = ",".join(["255"] * 10)
GRIP = "255,255,255,255,255,255,201,255,255,255"


def _line(
    rounds: int, slots: str = GRIP, *, number: int = 2, entity: int = 197, held: int = 197, stance: int = 0
) -> str:
    return (
        f"L 12/22/2026 - 08:00:51: mapgen_puppet measure_state try={number} tick={900 + rounds} rounds={rounds}"
        f" weapon=weapon_m4a1 entity={entity} held={held} stance={stance} flags=4352 slots={slots}"
    )


def test_a_try_has_the_upgrades_and_the_stance_of_its_rounds() -> None:
    states = read_states([_line(1), _line(2), _line(1, BARE, number=3, stance=1), _line(1, "-", number=4)])
    assert states == {
        ("weapon_m4a1", 2): MeasuredState(0, ((6, 201),)),
        ("weapon_m4a1", 3): MeasuredState(1, ()),
        ("weapon_m4a1", 4): MeasuredState(0, ()),
    }


@pytest.mark.parametrize(
    "second", [_line(2, BARE), _line(2, stance=1), _line(2, entity=198, held=198), _line(2, held=196), _line(2) + " x"]
)
def test_a_state_that_changes_between_two_rounds_stops_the_read(second: str) -> None:
    with pytest.raises(MeasuredStateError, match="line 2"):
        read_states([_line(1), second])


def test_a_try_that_plays_again_counts_from_its_last_start() -> None:
    assert read_states([_line(1, BARE), _line(1), _line(2)]) == {("weapon_m4a1", 2): MeasuredState(0, ((6, 201),))}
