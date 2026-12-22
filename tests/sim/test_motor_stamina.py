"""Sprint stamina in the motor, and what it masks in the level-1 heads."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import bullet_hits, stamina, theater_values
from mapgen.sim.jaxmotor import MotorState, hit_model, idle_intents, motor_state, motor_step, with_stamina
from mapgen.sim.level1heads import SPRINT, head_masks
from mapgen.sim.movement import RUN_SPEED, SPRINT_SPEED
from tests.sim.test_level1_heads import _env, _obs

DT = 0.1
FAR = [1000000.0, 0.0, 0.0]
_STEP: Any = jax.jit(motor_step, static_argnames=("dt",))


def _theater(key: str) -> float:
    values = theater_values.load()
    return float(theater_values.stock_value(values, "player", "player_settings", f"stamina/{key}"))  # type: ignore[arg-type]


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


def test_a_long_sprint_empties_the_bar_and_ends_the_sprint() -> None:
    full = _theater("staminamaxbyweight/640")
    last = round(full / (_theater("stamina_sprint_take") * DT))  # the tick that takes the last of the bar
    states, speeds = _run(_bot(640.0), last + 50, _intent(SPRINT_SPEED))
    assert float(states[0].stamina) == pytest.approx(full - _theater("stamina_sprint_take") * DT)
    assert float(states[last - 2].stamina) > 0.0
    assert float(states[last - 1].stamina) == 0.0
    assert speeds[:last] == pytest.approx([SPRINT_SPEED] * last, rel=1e-3)
    # Still asking to sprint: the run speed on every tick, although the bar refills.
    assert speeds[last:] == pytest.approx([RUN_SPEED] * 50, rel=1e-3)
    assert float(states[-1].stamina) == pytest.approx(50 * _theater("stamina_regain") * DT)


def test_a_released_sprint_starts_again_on_the_regained_stamina() -> None:
    empty = _bot(640.0)._replace(stamina=jnp.float32(0.0))
    states, _ = _run(empty, 20, _intent(SPRINT_SPEED))
    states, speeds = _run(states[-1], 5, _intent(RUN_SPEED), start=20)
    assert speeds == pytest.approx([RUN_SPEED] * 5, rel=1e-3)
    _, speeds = _run(states[-1], 3, _intent(SPRINT_SPEED), start=25)
    assert speeds == pytest.approx([SPRINT_SPEED] * 3, rel=1e-3)


def test_the_regain_stops_at_the_full_bar() -> None:
    full = _bot(640.0)
    almost = full._replace(stamina=full.stamina - 0.1)
    states, _ = _run(almost, 3, _intent(RUN_SPEED))
    assert [float(s.stamina) for s in states] == [float(full.stamina)] * 3


def test_a_sprinting_bot_does_not_fire() -> None:
    shoot = _intent(SPRINT_SPEED, fire=jnp.bool_(True))
    states, speeds = _run(_bot(60.0), 20, shoot)
    assert speeds == pytest.approx([SPRINT_SPEED] * 20, rel=1e-3)
    assert not any(bool(s.fired) for s in states)
    states, _ = _run(_bot(60.0), 20, _intent(RUN_SPEED, fire=jnp.bool_(True)))
    assert all(bool(s.fired) for s in states)


@pytest.mark.parametrize("path", ["bullet", "pellets", "melee"])
def test_a_sprinting_bot_lands_no_hit(path: str) -> None:
    weapon = "weapon_m4a1"
    paths: dict[str, Any] = {"hits": hit_model(weapon)}
    if path == "pellets":
        paths["hits"] = paths["hits"]._replace(pellet_mask=jnp.ones(2, jnp.bool_))
        paths["pellet_punch"] = jnp.zeros((2, 2), jnp.float32)
    if path == "melee":
        paths = {"melee": jnp.asarray([1000.0, 50.0], jnp.float32)}
    states, _ = _run(_bot(60.0), 5, _intent(SPRINT_SPEED, fire=jnp.bool_(True)), **paths)
    assert [int(s.landing[0]) for s in states] == [bullet_hits.MISS] * 5
    assert [float(s.landing[1]) for s in states] == [0.0] * 5
    states, _ = _run(_bot(60.0), 5, _intent(RUN_SPEED, fire=jnp.bool_(True)), **paths)
    assert all(int(s.landing[0]) != bullet_hits.MISS and float(s.landing[1]) > 0.0 for s in states)


def test_a_bot_with_an_empty_bar_runs_and_fires() -> None:
    empty = _bot(60.0)._replace(stamina=jnp.float32(0.0))
    states, _ = _run(empty, 20, _intent(SPRINT_SPEED, fire=jnp.bool_(True)))
    assert all(bool(s.fired) for s in states)


def test_the_level_one_mask_opens_sprint_only_with_stamina_left() -> None:
    obs = _obs(_env())
    shape = np.asarray(obs.alive).shape
    some = np.zeros(shape, np.float32)
    some.flat[0] = 0.25
    mask = np.asarray(head_masks(obs._replace(stamina=jnp.asarray(some)))["speed"])
    assert mask[..., :SPRINT].all()
    np.testing.assert_array_equal(mask[..., SPRINT], some > 0.0)
    assert not np.asarray(head_masks(obs)["speed"])[..., SPRINT].any()
