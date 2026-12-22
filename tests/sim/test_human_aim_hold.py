"""A bot corrects its aim while it keeps its target, as soon as people in recorded rounds do.

`tests/fixtures/human_aim_hold.json` holds totals over all rounds, written by
`scripts/sim/measure-human-aim-hold.py`."""

from __future__ import annotations

import functools
import json
import math
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim.jaxmotor import idle_intents, motor_state, motor_step
from mapgen.sim.level0env import DEFAULT_KNOB_RANGES
from mapgen.sim.level1env import KNOB_RANGES
from mapgen.sim.limits import AIM_HOLD_SECONDS, aim_hold_at
from mapgen.sim.settings import DEFAULT_KNOBS, MEASURED_AIM_RANGE, Level0Knobs
from tests.sim.test_level0_knobs import DT, MOTORS

MEASURED = json.loads((Path(__file__).parents[1] / "fixtures" / "human_aim_hold.json").read_text(encoding="utf-8"))
HOLDS = [part for part in MEASURED if part.startswith("hold_")]
TICK = 1 / 60
# Half the width of a standing body, and how far it reaches below and above the chest that a bot aims at.
BODY = (10.0, 34.0, 27.0)
LOWEST, HIGHEST = MEASURED_AIM_RANGE


def _values(part: str) -> dict[str, dict[str, Any]]:
    values: dict[str, dict[str, Any]] = MEASURED[part]["values"]
    return values


@functools.cache
def _errors(spread: float, distance: float, tick: float = TICK, seconds: float = 6.0) -> np.ndarray[Any, Any]:
    """The aim errors (steps x bots x yaw and pitch, degrees) of 1,024 bots that aim at a target that stands still."""
    knobs = Level0Knobs(reaction_time=0.0, aim_spread=spread, tracking_lag=0.0)
    state = motor_state((0.0, 0.0, 0.0), knobs=knobs)
    intent = jax.tree.map(lambda x: x[0], idle_intents(1))._replace(aim_at=jnp.int32(0))
    target, present = jnp.asarray([[distance, 0.0, 0.0]], jnp.float32), jnp.ones(1, jnp.bool_)

    def bot(key: jax.Array) -> Any:
        def step(held: Any, k: Any) -> Any:
            new = motor_step(
                held, intent, k * tick, tick, target, present, jnp.zeros(3), False, jax.random.fold_in(key, k)
            )
            return new, new.error

        return jax.lax.scan(step, state, jnp.arange(round(seconds / tick)))[1]

    return np.asarray(jax.jit(jax.vmap(bot, out_axes=1))(jax.random.split(jax.random.key(1), 1024)))


def _not_hit(spread: float, distance: float, seconds: float) -> float:
    """The share of bots whose rounds, one each 0.1 s, have all missed after `seconds`."""
    rounds = _errors(spread, distance)[:: round(0.1 / TICK)][: int(seconds / 0.1 + 1e-6) + 1]
    side, up = np.moveaxis(distance * np.tan(np.radians(rounds)), -1, 0)
    hit = (np.abs(side) <= BODY[0]) & (up >= -BODY[1]) & (up <= BODY[2])
    return float((~hit.any(axis=0)).mean())


def test_the_fixture_holds_totals_over_many_connections_only() -> None:
    assert MEASURED["rounds"] >= 100
    assert MEASURED["connections"] >= 100
    for part in set(MEASURED) - {"schema", "schema_version", "rounds", "map_runs", "connections"}:
        assert set(MEASURED[part]) == {"n", "values"}
        assert all(set(value) == {"value", "range", "halves"} for value in _values(part).values())


@pytest.mark.parametrize("part", HOLDS)
def test_the_hold_is_the_measured_one(part: str) -> None:
    values = _values(part)
    assert aim_hold_at(values["distance"]["value"]) == pytest.approx(values["seconds"]["value"], rel=0.05)
    assert values["seconds"]["halves"][0] == pytest.approx(values["seconds"]["halves"][1], rel=0.25)


def test_outside_the_measured_distances_the_hold_is_the_one_at_their_end() -> None:
    assert (aim_hold_at(10.0), aim_hold_at(5000.0)) == (AIM_HOLD_SECONDS[0], AIM_HOLD_SECONDS[-1])


@pytest.mark.parametrize("tick", [1 / 60, 1 / 15])
@pytest.mark.parametrize("part", HOLDS)
def test_two_errors_at_one_target_agree_for_as_long_as_those_of_people(part: str, tick: float) -> None:
    people = _values(part)
    errors, hold = _errors(DEFAULT_KNOBS.aim_spread, people["distance"]["value"], tick), people["seconds"]["value"]
    for seconds in (0.2, 0.6, 1.2):
        kept = (errors[round(seconds / tick)] == errors[0]).all(axis=-1).mean()
        assert kept == pytest.approx(math.exp(-seconds / hold), abs=0.05)


@MOTORS
def test_a_bot_that_keeps_its_target_changes_its_aim(yaws: Any) -> None:
    knobs = Level0Knobs(reaction_time=0.0, tracking_lag=0.0, turn_rate=1e5)
    seen = yaws(knobs, round(6.0 / DT), 0.0)
    assert len({round(yaw, 3) for yaw in seen}) > 4


BANDS = [(60.0, "30_90"), (100.0, "70_140"), (250.0, "200_400"), (300.0, "200_400"), (1000.0, "700_1200")]


@pytest.mark.parametrize("spread", [LOWEST, DEFAULT_KNOBS.aim_spread, HIGHEST])
@pytest.mark.parametrize(("distance", "band"), BANDS)
def test_a_bot_that_missed_first_hits_within_six_seconds(distance: float, band: str, spread: float) -> None:
    left = _not_hit(spread, distance, 5.9)
    # A bot that kept its first error would leave this share without a hit for ever.
    assert left < 0.5 * _not_hit(spread, distance, 0.0)
    # The measured share is that of all people. At 1,000 units people come closer with each correction and a bot does
    # not: after 6 s more bots than people have no hit yet (row `aim.error.hold`).
    if distance < 1000.0:
        assert left <= _values(f"not_hit_{band}")["after_6"]["range"][1]


@pytest.mark.parametrize("band", ["30_90", "70_140", "200_400", "700_1200"])
def test_a_bot_turns_its_first_misses_into_hits_as_soon_as_people_do(band: str) -> None:
    # The share of those that missed with the first round and have no hit yet: how large the first miss is does not
    # count, only how soon it is corrected.
    distance = float(np.mean([float(edge) for edge in band.split("_")]))
    people = {seconds: _values(f"not_hit_{band}")[f"after_{seconds:g}"]["value"] for seconds in (0.0, 0.5, 1.0)}
    first = _not_hit(DEFAULT_KNOBS.aim_spread, distance, 0.0)
    for seconds in (0.5, 1.0):
        left = _not_hit(DEFAULT_KNOBS.aim_spread, distance, seconds) / first
        assert left == pytest.approx(people[seconds] / people[0.0], abs=0.15)


def test_training_samples_the_aim_of_people() -> None:
    assert KNOB_RANGES["aim_spread"] == DEFAULT_KNOB_RANGES["aim_spread"] == MEASURED_AIM_RANGE
    people = _values("people")
    assert people["p5"]["value"] == pytest.approx(LOWEST, abs=0.15)
    assert people["p95"]["value"] == pytest.approx(HIGHEST, abs=0.2)
