"""The default limits of the bots play what recorded rounds measured of people.

`tests/fixtures/human_limits.json` holds totals over all rounds, written by `scripts/sim/measure-human-limits.py`."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import jax
import numpy as np
import pytest
from scipy import stats

from mapgen.sim.jaxmotor import aim_noise
from mapgen.sim.limits import AIM_TAIL_DF, aim_pitch_at, aim_spread_at
from mapgen.sim.settings import DEFAULT_KNOBS, Concealment, Level0Knobs
from tests.sim.test_level0_knobs import DT, MOTORS

MEASURED = json.loads((Path(__file__).parents[1] / "fixtures" / "human_limits.json").read_text(encoding="utf-8"))


def _values(part: str) -> dict[str, dict[str, Any]]:
    values: dict[str, dict[str, Any]] = MEASURED[part]["values"]
    return values


def test_the_fixture_holds_totals_over_many_connections_only() -> None:
    assert MEASURED["rounds"] >= 100
    # A person has a new id for each connection, so connections are counted and not people.
    assert MEASURED["connections"] >= 100
    allowed = {"schema", "schema_version", "rounds", "map_runs", "player_entries", "connections"}
    for part in set(MEASURED) - allowed:
        assert set(MEASURED[part]) == {"n", "values"}
        for value in _values(part).values():
            assert set(value) == {"value", "range", "halves"}


@MOTORS
def test_a_bot_turns_as_fast_as_people_do_at_most(yaws: Any) -> None:
    knobs = Level0Knobs(reaction_time=0.0, aim_spread=0.0, tracking_lag=0.0)
    seen = yaws(knobs, 8, 1e6)
    fastest = max(b - a for a, b in zip([0.0, *seen], seen, strict=False)) / DT
    low, high = _values("turn_rate")["p99"]["range"]
    assert low <= fastest <= high


@MOTORS
def test_a_bot_aims_as_far_behind_a_crossing_target_as_people_do(yaws: Any) -> None:
    speed, steps = 200.0, 24
    knobs = Level0Knobs(reaction_time=0.0, aim_spread=0.0, turn_rate=1e5)
    view = yaws(knobs, steps, speed)[-1]
    place = math.tan(math.radians(view)) * 500.0
    behind = (300.0 + speed * (steps - 1) * DT - place) / speed
    # Two estimators bracket the lag: a line through all frames, and the middle of the ratios.
    line, middle = _values("tracking_lag")["lag"], _values("tracking_lag")["lag_by_median"]
    assert line["range"][0] <= behind <= middle["range"][1]
    assert behind == pytest.approx((line["value"] + middle["value"]) / 2, abs=0.02)


@pytest.mark.parametrize("band", ["near", "mid", "far"])
def test_a_bot_misses_by_what_the_first_rounds_of_people_miss(band: str) -> None:
    values = {k.removesuffix(f"_{band}"): v["value"] for k, v in _values("aim_miss").items() if k.endswith(band)}
    distance = values["distance"]
    for axis, spread_at in (("side", aim_spread_at), ("up", aim_pitch_at)):
        scale = distance * math.tan(math.radians(spread_at(DEFAULT_KNOBS.aim_spread, distance)))
        # The size of a miss is |t|: its median is the 75th percentile of t and its 90th the 95th. The tail of people
        # grows with the range and the model has one tail, so no scale comes closer than about 13% at every range.
        for share, name in ((0.75, "p50"), (0.95, "p90")):
            assert scale * stats.t.ppf(share, AIM_TAIL_DF) == pytest.approx(values[f"{axis}_{name}"], rel=0.15)


@pytest.mark.parametrize("name", ["side_degrees", "side_units", "up_degrees", "up_units"])
def test_two_halves_of_the_rounds_give_the_same_aim(name: str) -> None:
    value = _values("aim_model")[name]
    assert value["halves"][0] == pytest.approx(value["halves"][1], rel=0.15)


def _hiding_depth(depth: float) -> float:
    """The depth that counts for the middle target behind `depth` units of smoke: less for those that move."""
    moving = _values("sight")["moving_share"]["value"]
    return depth * (1 - moving + moving * Concealment().moving_scale)


@pytest.mark.parametrize("band", ["50_150", "150_300", "300_500"])
def test_a_bot_misses_an_enemy_in_smoke_on_as_many_looks_as_people_do(band: str) -> None:
    values = _values("sight")
    seen = math.exp(-Concealment().miss_per_depth * _hiding_depth(values[f"depth_{band}"]["value"]))
    low, high = values[f"smoke_factor_{band}"]["range"]
    assert low <= seen <= high


@pytest.mark.parametrize("band", ["100_300", "300_600"])
def test_a_bot_misplaces_an_enemy_in_smoke_as_people_do(band: str) -> None:
    low, high = _values("hidden_aim")[f"error_per_depth_{band}"]["range"]
    assert low <= Concealment().per_depth * _hiding_depth(1.0) <= high


@pytest.mark.parametrize(
    ("part", "name"),
    [("turn_rate", "p99"), *(("aim_model", n) for n in ("side_degrees", "side_units", "up_degrees", "up_units"))],
)
def test_a_few_long_connections_do_not_set_the_turn_rate_and_the_aim(part: str, name: str) -> None:
    low, high = _values(f"{part}_by_connection")[name]["range"]
    assert low <= _values(part)[name]["value"] <= high


def test_the_aim_draws_are_student_t() -> None:
    draws = np.asarray(aim_noise(jax.random.key(3), (200_000, 2)))
    assert np.isfinite(draws).all()
    shares = [0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99]
    expected = stats.t.ppf(shares, AIM_TAIL_DF)
    ours = np.quantile(draws, shares, axis=0)
    np.testing.assert_allclose(ours, np.stack([expected, expected], axis=1), rtol=0.03, atol=0.015)
    assert abs(np.corrcoef(np.clip(draws, -5, 5).T)[0, 1]) < 0.01
