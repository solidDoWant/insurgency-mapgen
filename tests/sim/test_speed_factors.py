"""What a reload, sights up and a bullet hit take from the top speed of a bot."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import speedfactors
from mapgen.sim.bullet_damage import HIT_GROUPS
from mapgen.sim.jaxbullets import BulletHits
from mapgen.sim.jaxmotor import idle_intents, motor_state, motor_step
from mapgen.sim.movement import CROUCH_RUN_SPEED, PRONE_SPEED, RUN_SPEED, SPRINT_SPEED

DT = 0.1
_STEP: Any = jax.jit(motor_step, static_argnames=("dt",))
CHEST, LEG, ARM = (HIT_GROUPS.index(group) for group in ("chest", "leftleg", "rightarm"))


def _walk(steps: int, *, slowed: float = 1.0, **fields: Any) -> tuple[float, float]:
    """The distance of a bot in `steps` steps from a hit that left it the factor `slowed`, and the factor at the end.
    `reloading` and `grounded` go to the motor and the other fields to the intent."""
    paths = {k: jnp.bool_(fields.pop(k)) for k in ("reloading", "grounded") if k in fields}
    intent = jax.tree.map(lambda a: a[0], idle_intents(1))._replace(
        has_move_point=jnp.bool_(True), move_point=jnp.asarray([1e6, 0.0, 0.0], jnp.float32)
    )
    intent = intent._replace(**{k: jnp.asarray(v) for k, v in fields.items()})
    state, factor = motor_state([0.0, 0.0, 0.0]), jnp.float32(slowed)
    if "sights" in fields:
        state = state._replace(sights=jnp.float32(0.0))
    for k in range(steps):
        state = _STEP(
            state,
            intent,
            jnp.float32(k * DT),
            DT,
            jnp.zeros((1, 3), jnp.float32),
            jnp.zeros(1, jnp.bool_),
            jnp.zeros(3, jnp.float32),
            jnp.bool_(False),
            jax.random.key(0),
            slowed=factor,
            **paths,
        )
        factor = speedfactors.recovered(factor, paths.get("grounded", True), DT)
    return float(state.position[0]), float(factor)


def test_a_reload_in_a_sprint_goes_at_the_measured_speed() -> None:
    # The engine check of a reload in a sprint measured 216 units a second, with and without the TUG switch.
    assert _walk(10, speed=SPRINT_SPEED, reloading=True)[0] == pytest.approx(216.0, abs=0.5)


def test_the_measured_run_speeds_with_a_reload_and_with_sights_up() -> None:
    assert _walk(10, speed=RUN_SPEED, reloading=True)[0] == pytest.approx(127.5, abs=0.3)
    assert _walk(10, speed=RUN_SPEED, sights=True)[0] == pytest.approx(102.0, abs=0.3)


@pytest.mark.parametrize(
    ("group", "speed", "seconds", "covered"), [(LEG, 34.0, 2.4, 244.8), (CHEST, 102.0, 1.2, 163.2)]
)
def test_a_hit_slows_a_run_to_the_measured_speed_for_the_measured_time(
    group: int, speed: float, seconds: float, covered: float
) -> None:
    slowed = float(speedfactors.after_hit(1.0, group))
    # The mean speed of the first step is a little over the measured one, because the speed grows back at once.
    assert speed <= _walk(1, slowed=slowed, speed=RUN_SPEED)[0] / DT < speed + RUN_SPEED * DT / 3
    steps = round(seconds / DT)
    assert _walk(steps - 1, slowed=slowed, speed=RUN_SPEED)[1] < 1.0
    walked, factor = _walk(steps, slowed=slowed, speed=RUN_SPEED)
    assert factor == pytest.approx(1.0, abs=1e-5)
    # The measured way until the full speed is back.
    assert walked == pytest.approx(covered, abs=1.0)


@pytest.mark.parametrize(
    ("fields", "speed"),
    [
        ({"speed": RUN_SPEED}, RUN_SPEED),
        ({"speed": 80.0}, 80.0),
        ({"speed": RUN_SPEED, "crouch": True}, CROUCH_RUN_SPEED),
        ({"prone": True}, PRONE_SPEED),
    ],
)
def test_a_reload_and_raised_sights_slow_every_gait_and_multiply(fields: dict[str, Any], speed: float) -> None:
    assert _walk(5, **fields)[0] == pytest.approx(0.5 * speed, abs=0.1)
    assert _walk(5, reloading=True, **fields)[0] == pytest.approx(0.5 * speed * 0.75, abs=0.1)
    assert _walk(5, sights=True, **fields)[0] == pytest.approx(0.5 * speed * 0.6, abs=0.1)
    assert _walk(5, sights=True, reloading=True, **fields)[0] == pytest.approx(0.5 * speed * 0.45, abs=0.1)


@pytest.mark.parametrize(
    ("group", "distance"),
    # By hand, from the factors 1, 0.6 and 0.2 and a growth of 1/3 a second. 288 x 2.4 is 691. A chest hit takes
    # 0.4 at first and nothing after 1.2 s: 0.4 x 1.2 / 2 x 288 is 69 less. A leg hit takes 0.8 at first and nothing
    # after 2.4 s: 0.8 x 2.4 / 2 x 288 is 276 less.
    [(ARM, 691.0), (CHEST, 622.0), (LEG, 415.0)],
)
def test_a_hit_shortens_a_sprint_by_its_hit_group(group: int, distance: float) -> None:
    slowed = float(speedfactors.after_hit(1.0, group))
    walked, left = _walk(24, slowed=slowed, speed=SPRINT_SPEED)
    assert walked == pytest.approx(distance, abs=1.0)
    assert left == pytest.approx(1.0, abs=1e-5)


def test_the_last_hit_counts() -> None:
    leg = speedfactors.after_hit(1.0, LEG)
    assert float(speedfactors.after_hit(leg, ARM)) == 1.0
    assert float(speedfactors.after_hit(leg, -1)) == float(leg) == pytest.approx(0.2)


def test_a_hit_slows_only_a_standing_bot_on_the_ground_and_grows_back_only_there() -> None:
    assert _walk(1, slowed=0.2, crouch=True)[0] == pytest.approx(CROUCH_RUN_SPEED * DT, abs=0.01)
    assert _walk(1, slowed=0.2, prone=True)[0] == pytest.approx(PRONE_SPEED * DT, abs=0.01)
    # A crouched bot that stands up at once is slow.
    assert _walk(1, slowed=_walk(1, slowed=0.2, crouch=True)[1])[0] < 0.3 * RUN_SPEED * DT
    in_air, factor = _walk(3, slowed=0.2, grounded=False)
    assert in_air == pytest.approx(3 * RUN_SPEED * DT, abs=0.01)
    assert factor == pytest.approx(0.2)


def test_the_bullets_of_a_tick_name_the_last_group_that_each_agent_was_hit_in() -> None:
    bullets = BulletHits(["weapon_m4a1"] * 3, [0.1] * 3, aim_spread=[0.0] * 3)
    groups = jnp.asarray([LEG, CHEST, CHEST], jnp.int32)
    shot: dict[str, Any] = {
        "key": jax.random.key(3),
        "target": jnp.asarray([2, 2, 0], jnp.int32),
        "distance": jnp.full(3, 200.0, jnp.float32),
        "stance": jnp.zeros(3, jnp.int32),
        "aim_group": groups,
        "spread_tan": jnp.zeros(3, jnp.float32),
        # The armour of agent 2 stops all damage, and the hit still counts.
        "armour": jnp.asarray([[1.0] * len(HIT_GROUPS)] * 2 + [[0.0] * len(HIT_GROUPS)], jnp.float32),
    }
    struck = bullets.tick(shots=jnp.asarray([1, 0, 0], jnp.int32), **shot).group
    aimed = HIT_GROUPS[int(struck[2])]
    assert aimed in ("leftleg", "rightleg")
    assert np.asarray(struck[:2]).tolist() == [-1, -1]
    both = bullets.tick(shots=jnp.asarray([1, 1, 0], jnp.int32), **shot)
    assert float(both.lost[2]) == 0.0
    assert HIT_GROUPS[int(both.group[2])] in ("chest", "stomach")
