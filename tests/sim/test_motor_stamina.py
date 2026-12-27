"""Sprint stamina in the motor, and what it masks in the level-1 heads."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import bullet_hits, stamina, theater_values
from mapgen.sim.jaxmotor import (
    MotorState,
    RoundTurns,
    hit_model,
    idle_intents,
    motor_state,
    motor_step,
    with_stamina,
)
from mapgen.sim.level0env import _with_weapon_lowering
from mapgen.sim.level1heads import SPRINT, fire_mask, head_masks
from mapgen.sim.movement import RUN_SPEED, SPRINT_SPEED
from tests.sim.test_level1_heads import _env, _obs

DT = 0.1
GOLDEN = json.loads((Path(__file__).parents[1] / "fixtures" / "engine_golden.json").read_text(encoding="utf-8"))[
    "values"
]
FAR = [1000000.0, 0.0, 0.0]
_STEP: Any = jax.jit(motor_step, static_argnames=("dt",))


def _theater(key: str) -> float:
    values = theater_values.load()
    value = theater_values.stock_value(values, "player", "player_settings", f"stamina/{key}")
    assert isinstance(value, int | float | str)
    return float(value)


def _intent(speed: float, **fields: Any) -> Any:
    one = jax.tree.map(lambda a: a[0], idle_intents(1))
    return one._replace(
        has_move_point=jnp.bool_(True), move_point=jnp.asarray(FAR, jnp.float32), speed=jnp.float32(speed), **fields
    )


def _run(
    state: MotorState, ticks: int, intent: Any, start: int = 0, **paths: Any
) -> tuple[list[MotorState], list[float]]:
    """The states of `ticks` steps, and the speed of each, with a target to aim at that is always straight ahead."""
    states, speeds = [], []
    for i in range(start, start + ticks):
        ahead = state.position + jnp.asarray([500.0, 0.0, 0.0], jnp.float32)
        new = _STEP(
            state,
            intent._replace(has_aim_point=jnp.bool_(True), aim_point=ahead),
            jnp.float32(i * DT),
            DT,
            jnp.zeros((1, 3), jnp.float32),
            jnp.zeros(1, jnp.bool_),
            jnp.zeros(3, jnp.float32),
            jnp.bool_(False),
            jax.random.key(0),
            **paths,
        )
        speeds.append(float(jnp.linalg.norm(new.position - state.position)) / DT)
        states.append(new)
        state = new
    return states, speeds


def _bot(weight: float) -> MotorState:
    knobs_free = motor_state([0.0, 0.0, 0.0])
    return with_stamina(knobs_free._replace(reaction_time=jnp.float32(0.0), aim_spread=jnp.float32(0.0)), weight)


@pytest.mark.parametrize(("weight", "key"), [(0.0, "60"), (60.0, "60"), (640.0, "640"), (900.0, "640")])
def test_the_full_bar_follows_the_carried_weight(weight: float, key: str) -> None:
    assert stamina.stamina_max(weight) == _theater(f"staminamaxbyweight/{key}")
    assert float(_bot(weight).stamina) == _theater(f"staminamaxbyweight/{key}")


def test_the_full_bar_is_linear_between_the_curve_points() -> None:
    ends = _theater("staminamaxbyweight/60") + _theater("staminamaxbyweight/640")
    assert stamina.stamina_max(350.0) == pytest.approx(ends / 2)


def test_a_long_sprint_empties_the_bar_and_goes_on() -> None:
    full = _theater("staminamaxbyweight/640")
    last = round(full / (_theater("stamina_sprint_take") * DT))  # the tick that takes the last of the bar
    states, speeds = _run(_bot(640.0), last + 20, _intent(SPRINT_SPEED))
    assert float(states[0].stamina) == pytest.approx(full - _theater("stamina_sprint_take") * DT)
    assert float(states[last - 2].stamina) > 0.0
    assert [float(s.stamina) for s in states[last - 1 :]] == [0.0] * 21
    # The game does not read the bar: the sprint goes on at its speed.
    assert speeds == pytest.approx([SPRINT_SPEED] * len(speeds), rel=1e-3)
    states, _ = _run(states[-1], 10, _intent(RUN_SPEED), start=last + 20)
    assert float(states[-1].stamina) == pytest.approx(10 * _theater("stamina_regain") * DT)


def test_the_regain_stops_at_the_full_bar() -> None:
    full = _bot(640.0)
    almost = full._replace(stamina=full.stamina - 0.1)
    states, _ = _run(almost, 3, _intent(RUN_SPEED))
    assert [float(s.stamina) for s in states] == [float(full.stamina)] * 3


def test_the_attack_button_ends_a_sprint_and_keeps_one_from_starting() -> None:
    shoot = _intent(SPRINT_SPEED, fire=jnp.bool_(True))
    states, speeds = _run(_bot(60.0), 20, shoot)
    assert speeds == pytest.approx([RUN_SPEED] * 20, rel=1e-3)
    assert all(bool(s.fired) for s in states)
    sprint, speeds = _run(_with_weapon_lowering(_bot(60.0), True), 10, _intent(SPRINT_SPEED))
    assert speeds == pytest.approx([SPRINT_SPEED] * 10, rel=1e-3)
    states, speeds = _run(sprint[-1], 10, shoot, start=10)
    assert speeds == pytest.approx([RUN_SPEED] * 10, rel=1e-3)
    # The first round leaves the measured ticks after the button (the m4a1, sprint released or still held).
    ticks = next(v for v in GOLDEN if v["name"] == "sprint_fire.weapon_m4a1.first_round_ticks")["expected"]
    assert ([bool(s.fired) for s in states].index(True) + 1) * DT == pytest.approx(ticks / 64, abs=DT / 2)


@pytest.mark.parametrize("path", ["bullet", "pellets", "melee"])
def test_a_bot_that_fires_out_of_a_sprint_lands_the_hits_of_a_running_one(path: str) -> None:
    weapon = "weapon_m4a1"
    paths: dict[str, Any] = {"hits": hit_model(weapon)}
    if path == "pellets":
        paths["hits"] = paths["hits"]._replace(pellet_mask=jnp.ones(2, jnp.bool_))
        paths["turns"] = RoundTurns(jnp.zeros((2, 2), jnp.float32), (0, 0), (0, 1))
    if path == "melee":
        paths = {"melee": jnp.asarray([1000.0, 50.0], jnp.float32)}
    sprint, _ = _run(_bot(60.0), 5, _intent(SPRINT_SPEED), **paths)
    assert [int(jnp.ravel(s.landing)[0]) for s in sprint] == [bullet_hits.MISS] * 5
    fired, _ = _run(_bot(60.0), 5, _intent(SPRINT_SPEED, fire=jnp.bool_(True)), **paths)
    states, _ = _run(_bot(60.0), 5, _intent(RUN_SPEED, fire=jnp.bool_(True)), **paths)
    landings = [jnp.ravel(s.landing) for s in states]
    assert all(int(group) != bullet_hits.MISS and float(lost) > 0.0 for group, lost in landings)
    np.testing.assert_array_equal([s.landing for s in fired], [s.landing for s in states])


def _turned(angle: float, speed: float) -> tuple[float, bool]:
    """The speed of a bot that orders `speed` along +x and looks `angle` degrees off it, and whether it sprints."""
    way = np.radians(angle)
    look = jnp.asarray([10000.0 * np.cos(way), 10000.0 * np.sin(way), 0.0], jnp.float32)
    bot = motor_state([0.0, 0.0, 0.0], yaw=angle)
    new = _STEP(
        bot,
        _intent(speed)._replace(has_aim_point=jnp.bool_(True), aim_point=look),
        jnp.float32(0.0),
        DT,
        jnp.zeros((1, 3), jnp.float32),
        jnp.zeros(1, jnp.bool_),
        jnp.zeros(3, jnp.float32),
        jnp.bool_(False),
        jax.random.key(0),
    )
    return float(jnp.linalg.norm(new.position)) / DT, float(new.sprint_time) > 0.0


# Forward: the theater's sprint speed, and with a side key too its fractions. With no forward key the player runs, at
# the speeds the engine check measured for a run to the side (102) and back (110.5).
@pytest.mark.parametrize(
    ("angle", "speed", "sprints"),
    [
        (0.0, 288.0, True),
        (45.0, 237.5, True),
        (90.0, 102.0, False),
        (135.0, 170.0 * np.hypot(0.65, 0.6) / np.sqrt(2.0), False),
        (180.0, 110.5, False),
    ],
)
def test_a_bot_sprints_only_with_the_forward_key(angle: float, speed: float, sprints: bool) -> None:
    for side in (1.0, -1.0):
        made, sprinted = _turned(side * angle, SPRINT_SPEED)
        assert made == pytest.approx(speed, abs=0.1)
        assert sprinted is sprints


def test_level_one_can_always_choose_a_sprint_and_never_fires_in_it() -> None:
    masks = head_masks(_obs(_env()))
    assert np.asarray(masks["speed"])[..., SPRINT].all()
    fire = np.asarray(fire_mask(masks["fire"], np.full(np.shape(masks["fire"])[:2], SPRINT)))
    assert not fire[..., 1].any()
