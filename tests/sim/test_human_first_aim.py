"""A bot misses by what people miss with the first round of a burst, at a new enemy and later in the same fight.

`tests/fixtures/human_first_aim.json` holds totals over all rounds, written by
`scripts/sim/measure-human-first-aim.py`."""

from __future__ import annotations

import functools
import json
from pathlib import Path
from typing import Any

import jax
import numpy as np
import pytest

from mapgen.sim import limits
from mapgen.sim._jaxmotor_kinematics import aim_error, aim_noise, aim_pitch_at, aim_spread_at
from mapgen.sim.settings import DEFAULT_KNOBS, MEASURED_AIM_RANGE, MEASURED_AIM_SPREAD

MEASURED = json.loads((Path(__file__).parents[1] / "fixtures" / "human_first_aim.json").read_text(encoding="utf-8"))
BANDS = ["40_150", "150_400", "400_800", "800_2000"]
# The cone in which a round counts as aimed at the enemy, in degrees: twice as wide within 150 units.
CONE = {"40_150": 40.0, "150_400": 20.0, "400_800": 20.0, "800_2000": 20.0}


def _values(part: str) -> dict[str, dict[str, Any]]:
    values: dict[str, dict[str, Any]] = MEASURED[part]["values"]
    return values


@functools.cache
def _middle_miss(distance: float, cone: float) -> tuple[float, float]:
    """The middle size of a bot's miss sideways and vertically, in units, of the rounds inside the cone."""
    draws = aim_noise(jax.random.key(5), (2, 200_000))
    spread = DEFAULT_KNOBS.aim_spread
    yaw = np.asarray(aim_error(draws[0], aim_spread_at(spread, distance)))
    pitch = np.asarray(aim_error(draws[1], aim_pitch_at(spread, distance)))
    inside = np.hypot(yaw, pitch) < cone
    side, up = (distance * np.tan(np.radians(np.abs(angle[inside]))) for angle in (yaw, pitch))
    return float(np.median(side)), float(np.median(up))


def test_the_fixture_holds_totals_over_many_connections_only() -> None:
    assert MEASURED["rounds"] >= 100
    assert MEASURED["connections"] >= 100
    for part in set(MEASURED) - {"schema", "schema_version", "rounds", "map_runs", "connections"}:
        assert set(MEASURED[part]) == {"n", "values"}
        assert all(set(value) == {"value", "range", "halves"} for value in _values(part).values())


@pytest.mark.parametrize(
    ("name", "played"),
    [
        ("side_units", limits.AIM_OFFSET_UNITS),
        ("up_ratio", limits.AIM_VERTICAL_RATIO),
        ("up_units", limits.AIM_VERTICAL_OFFSET_UNITS),
        ("freedom", limits.AIM_TAIL_DF),
    ],
)
def test_the_aim_model_is_the_measured_one(name: str, played: float) -> None:
    value = _values("model_20")[name]
    assert played == pytest.approx(value["value"], rel=0.03)
    assert value["halves"][0] == pytest.approx(value["halves"][1], rel=0.15)


@pytest.mark.parametrize("band", BANDS)
def test_a_bot_misses_a_new_enemy_by_what_people_miss(band: str) -> None:
    people = _values(f"first_{band}")
    side, up = _middle_miss(people["distance"]["value"], CONE[band])
    assert side == pytest.approx(people["side_p50"]["value"], rel=0.15)
    assert up == pytest.approx(people["up_p50"]["value"], rel=0.15)


# Within 150 units one half of the rounds has misses 25% smaller than the fit of the other half gives; the hits agree in
# both (row `aim.error.human`).
@pytest.mark.parametrize("band", BANDS[1:])
def test_the_fit_of_one_half_of_the_rounds_gives_the_misses_of_the_other(band: str) -> None:
    values = _values(f"first_{band}")
    for people, bot in zip(values["side_p50"]["halves"], values["bot_side_p50"]["halves"], strict=True):
        assert bot == pytest.approx(people, rel=0.15)


@pytest.mark.parametrize("band", BANDS)
@pytest.mark.parametrize("which", ["first", "later"])
def test_a_bot_hits_as_often_as_people_at_the_same_enemies(which: str, band: str) -> None:
    # The fit never sees a hit. The bot stays 2 to 5 points better (row `aim.error.human`).
    values = _values(f"{which}_{band}")
    low, high = values["hits"]["range"]
    assert low - 0.02 <= values["bot_hits"]["value"] <= max(high, values["hits"]["value"] + 0.05)


def test_the_bot_of_the_fixture_plays_the_limits_of_today() -> None:
    for band in BANDS:
        values = _values(f"first_{band}")
        side, up = _middle_miss(values["distance"]["value"], CONE[band])
        assert side == pytest.approx(values["bot_side_p50"]["value"], rel=0.05)
        assert up == pytest.approx(values["bot_up_p50"]["value"], rel=0.05)


def test_the_range_of_training_lies_round_the_measured_aim() -> None:
    low, high = MEASURED_AIM_RANGE
    assert (low * high) ** 0.5 == pytest.approx(MEASURED_AIM_SPREAD, rel=0.02)
