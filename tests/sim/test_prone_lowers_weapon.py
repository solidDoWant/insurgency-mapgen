"""The weapon is down while a bot lies down and while it crawls, and a bot that fires does not crawl: the motor against
what the engine gave for a puppet that holds the trigger."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import pytest

from mapgen.sim import jaxmotor
from mapgen.sim.jaxmotor import MotorState, idle_intents, motor_step
from mapgen.sim.level0env import _with_weapon_lowering
from tests.sim.test_motor_prone import DT, FAR, _prone_state

GOLDEN = json.loads((Path(__file__).parents[1] / "fixtures" / "engine_golden.json").read_text(encoding="utf-8"))
CRAWL_FIRE = {
    row["name"].rsplit(".", 1)[1]: float(row["expected"])
    for row in GOLDEN["values"]
    if row["name"].startswith("movement.weapon_m4a1.crawl_fire.fire.")
}
HELD = {
    row["name"].rsplit(".", 1)[1]: int(row["expected"])
    for row in GOLDEN["values"]
    if row["name"].startswith("held_attack.weapon_m4a1.")
}
# Ticks after the prone press, with the trigger held: the next round leaves, and the prone stance begins.
NEXT_ROUND = HELD["prone_first_round_ticks"]
STANCE_BEGINS = NEXT_ROUND - HELD["prone_pause_ticks"]
STAND, CROUCH = 0, 1
# Far enough not to be reached, near enough for a round that leaves to hit what stands there (`fired` says both).
AHEAD = [2000.0, 0.0, 0.0]


@jax.jit
def _tick(state: MotorState, now: Any, dt: Any, fire: Any) -> MotorState:
    intent = jax.tree.map(lambda a: a[0], idle_intents(1))._replace(
        has_move_point=jnp.bool_(True), move_point=jnp.asarray(FAR, jnp.float32),
        has_aim_point=jnp.bool_(True), aim_point=jnp.asarray(AHEAD, jnp.float32),
        prone=jnp.bool_(True), fire=fire,
    )  # fmt: skip
    nowhere = jnp.zeros((1, 3), jnp.float32)
    return motor_step(
        state, intent, now, dt, nowhere, jnp.zeros(1, jnp.bool_), nowhere[0], jnp.bool_(False), jax.random.key(0)
    )


def _play(ticks: int, *, fire_from: int, stance: int = STAND, dt: float = DT) -> tuple[list[bool], list[float]]:
    """Whether a round can leave in each step after a prone order, and how far the bot goes in it."""
    state = _with_weapon_lowering(_prone_state(), True)._replace(stance=jnp.int32(stance), aim_spread=jnp.float32(0.0))
    state = state._replace(reaction_time=jnp.float32(0.0))
    fired, moved = [], []
    for i in range(ticks):
        after = _tick(state, jnp.float32(i * dt), jnp.float32(dt), i >= fire_from)
        fired.append(bool(after.fired))
        moved.append(float(jnp.linalg.norm(after.position - state.position)))
        state = after
    return fired, moved


def test_a_player_who_goes_prone_with_the_trigger_held_fires_again_when_the_game_lets_it() -> None:
    fired, moved = _play(80, fire_from=0)
    down = [i + 1 for i, shot in enumerate(fired) if not shot]
    assert down == list(range(down[0], down[-1] + 1))
    assert down[0] == pytest.approx(STANCE_BEGINS, abs=1)
    assert down[-1] + 1 == pytest.approx(NEXT_ROUND, abs=1)
    # Forward is held all the time: it goes on until the prone stance begins, and stays there while it fires.
    assert min(moved[: down[0] - 1]) > 0.0
    assert max(moved[down[0] :]) == 0.0


def test_a_crouched_player_has_the_weapon_down_for_the_whole_change() -> None:
    fired, _ = _play(60, fire_from=0, stance=CROUCH)
    assert not any(fired[: round((jaxmotor.PRONE_FROM_CROUCH_SECONDS or 0.0) / DT)])


def test_a_crawling_player_who_fires_stops_and_fires_after_the_measured_time() -> None:
    crawl = 100
    fired, moved = _play(140, fire_from=crawl)
    assert moved[crawl - 1] > 0.0
    assert moved[crawl] == CRAWL_FIRE["end_speed"]
    assert (fired.index(True) + 1 - crawl) * DT == pytest.approx(CRAWL_FIRE["shot_seconds"], abs=2 * DT)


def test_the_steps_of_the_simulator_hold_the_fire_as_long() -> None:
    fired, _ = _play(12, fire_from=0, dt=0.1)
    # The fire stops for the three steps in which the body goes down, and the first round after them leaves by 0.7 s.
    assert fired == [True] * 3 + [False] * 3 + [True] * 6
