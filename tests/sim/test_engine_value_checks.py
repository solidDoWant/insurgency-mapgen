"""Level 0's stance, lean and slide play the values in `tests/fixtures/engine_golden.json`.

Each test reads the measured number from the golden file and compares the motor's outcome with it, so the mechanics
ledger can name it as the engine check of its row."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mapgen.sim import guns, jaxdrops, jaxmotor
from tests.sim.test_crouch import DT as CROUCH_DT
from tests.sim.test_crouch import _eye_after
from tests.sim.test_lean import _leaning
from tests.sim.test_slide import _slid_at, _sprint, _step

GOLDEN = json.loads((Path(__file__).parent.parent / "fixtures" / "engine_golden.json").read_text())
VALUES = {v["name"]: v.get("expected") for v in GOLDEN["values"]}


def test_the_eye_takes_the_measured_ticks_to_lower_and_to_rise() -> None:
    lower = int(VALUES["stance_ticks.weapon_m4a1.stand.crouch.ticks"])
    rise = int(VALUES["stance_ticks.weapon_m4a1.crouch.stand.ticks"])
    crouch_eye, stand_eye = float(VALUES["crouch_eye"]), jaxmotor.STAND_EYE_HEIGHT
    assert _eye_after(lower - 1, True) > crouch_eye + 0.1
    assert _eye_after(lower, True) == pytest.approx(crouch_eye, abs=0.5)
    assert _eye_after(rise - 1, False, jaxmotor.CROUCH_EYE_HEIGHT) < stand_eye - 0.1
    assert _eye_after(rise, False, jaxmotor.CROUCH_EYE_HEIGHT) == pytest.approx(stand_eye)


@pytest.mark.parametrize("side", [-1, 1])
def test_a_lean_reaches_full_in_the_measured_ticks_and_not_before(side: int) -> None:
    ticks = int(VALUES["lean.0.left.ticks"])
    assert float(_leaning(ticks - 1, side).lean) * side < 1.0
    assert float(_leaning(ticks, side).lean) == side


def test_a_slide_covers_the_measured_distance_in_the_measured_seconds() -> None:
    seconds = float(VALUES["slide.hold.flat.weapon_m4a1.seconds"])
    distance = float(VALUES["slide.hold.flat.weapon_m4a1.distance"])
    assert seconds == jaxmotor.SLIDE_SECONDS
    ticks = int(seconds / CROUCH_DT)
    assert _slid_at(ticks) < distance
    assert _slid_at(ticks + 2) == pytest.approx(distance, abs=1e-3)


def test_a_sprint_slides_from_the_measured_least_sprint_and_not_from_a_shorter_one() -> None:
    shortest = float(VALUES["slide_thresholds.sprint.shortest_slid"])
    assert shortest == jaxmotor.SLIDE_MIN_SPRINT

    def slid(sprint_seconds: float) -> bool:
        state, now = _sprint(sprint_seconds)
        begin = float(state.position[0])
        state = _step(state, now, slide=True, move=False)
        for i in range(1, 40):
            state = _step(state, now + i * CROUCH_DT, move=False)
        return float(state.position[0]) - begin > 100.0

    assert slid(shortest)
    assert not slid(1.2)


@pytest.mark.parametrize("weapon", ["weapon_m590", "weapon_m40a1"])
def test_a_round_by_round_gun_loads_in_the_measured_seconds(weapon: str) -> None:
    gun = guns.MEASURED[weapon]
    assert gun.first_round == pytest.approx(float(VALUES[f"round_by_round.{weapon}.first_round_seconds"]), abs=0.05)
    assert gun.per_round == pytest.approx(float(VALUES[f"round_by_round.{weapon}.round_seconds"]), abs=0.016)
    assert gun.per_round == pytest.approx(float(VALUES[f"reload_round.{weapon}.seconds"]), abs=0.016)


def test_a_pickup_reaches_the_measured_distance_and_takes_the_measured_time() -> None:
    name = "pickup.weapon_m4a1.weapon_m4a1"
    assert float(VALUES[f"{name}.longest_picked"]) == jaxdrops.PICKUP_RANGE
    assert float(VALUES[f"{name}.shortest_missed"]) == jaxdrops.PICKUP_REACH
    assert pytest.approx(float(VALUES[f"{name}.seconds"]), abs=0.016) == jaxdrops.PICKUP_SECONDS
