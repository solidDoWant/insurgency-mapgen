"""Suppression of the JAX engagement model: the rise per round, walls, the hold and decay, and the sway curves."""

import json
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import jaxsuppression as sup
from mapgen.sim.core import TICK, AgentSpec
from mapgen.sim.guns import GUNS
from mapgen.sim.jaxbatch import JaxBatch, JaxEngagement
from mapgen.sim.jaxbullets import BulletHits
from tests.sim.jax_support import ATTACK, DEFEND, corridor_map

GOLDEN = {
    row["name"]: row["expected"]
    for row in json.loads((Path(__file__).parents[1] / "fixtures" / "engine_golden.json").read_text())["values"]
    if "expected" in row
}
ROWS = {
    row["name"]: row
    for row in json.loads((Path(__file__).parents[1] / "fixtures" / "engine_golden.json").read_text())["values"]
}
ONE = jnp.zeros(1, jnp.int32)


def _rise(distance: float) -> float:
    model = sup.Suppression(["weapon_m4a1"])
    return float(model.round_rise(ONE, jnp.asarray([distance]), jnp.asarray([0.0]), jnp.asarray([True]))[0])


@pytest.mark.parametrize("distance", [16, 32, 48, 64, 128, 256])
def test_a_round_raises_the_level_by_the_measured_amount_at_its_miss_distance(distance: int) -> None:
    expected = GOLDEN[f"suppression.weapon_m4a1.open.{distance}.0.rise"]
    # The measured rises sit up to 0.2 away from the formula: the puppet's offsets are not exact to the unit.
    assert abs(_rise(distance) - expected) <= 0.25


def test_a_round_that_a_wall_stops_adds_nothing() -> None:
    model = sup.Suppression(["weapon_m4a1"])
    args = (ONE, jnp.asarray([16.0]), jnp.asarray([0.0]))
    assert float(model.round_rise(*args, jnp.asarray([False]))[0]) == 0.0
    assert float(model.round_rise(*args, jnp.asarray([True]))[0]) > 0.0
    assert GOLDEN["suppression.weapon_m4a1.wall.16.0.rise"] == 0.0


def test_the_level_holds_then_falls_at_the_measured_rate() -> None:
    level, hold = sup.step(jnp.zeros(1), jnp.zeros(1), jnp.asarray([40.0]), TICK)
    assert float(level[0]) == pytest.approx(40.0)
    ticks_held = int(GOLDEN["suppression_decay.hold"] / TICK)
    for _ in range(ticks_held):
        level, hold = sup.step(level, hold, jnp.zeros(1), TICK)
    assert float(level[0]) == pytest.approx(40.0)
    seconds = 2.0
    for _ in range(round(seconds / TICK)):
        level, hold = sup.step(level, hold, jnp.zeros(1), TICK)
    fell = 40.0 - float(level[0])
    expected = GOLDEN["suppression_decay.rate"] * (seconds + ticks_held * TICK - GOLDEN["suppression_decay.hold"])
    assert fell == pytest.approx(expected, abs=0.1)


def test_the_level_never_passes_100_or_goes_below_0() -> None:
    level, _ = sup.step(jnp.asarray([99.0]), jnp.zeros(1), jnp.asarray([50.0]), TICK)
    assert float(level[0]) == 100.0
    level, _ = sup.step(jnp.asarray([0.2]), jnp.zeros(1), jnp.zeros(1), 1.0)
    assert float(level[0]) == 0.0


@pytest.mark.parametrize(
    ("level", "radius", "speed"), [(0, 1.0, 1.0), (50, 2.0, 1.25), (100, 3.0, 1.5), (150, 3.0, 1.5)]
)
def test_sway_follows_the_game_curves(level: int, radius: float, speed: float) -> None:
    assert float(sup.sway_radius_factor(jnp.asarray(float(level)))) == pytest.approx(radius)
    assert float(sup.sway_speed_factor(jnp.asarray(float(level)))) == pytest.approx(speed)


# Standing is measured in the engine; crouched is the theater's fraction of it, marked so in the golden file.
@pytest.mark.parametrize("level", [0, 50, 100])
@pytest.mark.parametrize(("stance", "prefix"), [(0, "suppression_sway"), (1, "sway_crouch")])
def test_the_sway_of_a_round_matches_the_engine_s_sway_angle_at_a_held_level(
    level: int, stance: int, prefix: str
) -> None:
    row = ROWS[f"{prefix}.weapon_m4a1.{level}.0.median"]
    radius = sup.sway_degrees(["weapon_m4a1"])[0, stance] * sup.sway_radius_factor(jnp.asarray(float(level)))
    yaw, pitch = sup.sway_offsets(jax.random.PRNGKey(0), jnp.full(4096, radius))
    median = float(jnp.median(jnp.hypot(yaw, pitch)))
    assert abs(median - row["expected"]) <= row["tolerance"]
    # The direction is uniform: the offsets have no mean side.
    assert abs(float(jnp.mean(yaw))) < 0.05 * float(radius)
    assert abs(float(jnp.mean(pitch))) < 0.05 * float(radius)


def _swayed_hits(sway: bool, level: float) -> int:
    hits = BulletHits(["weapon_m4a1"] * 2, [0.02, 0.02], aim_spread=[0.0, 0.0], suppression=True, sway=sway)
    _, landed, _ = hits.tick(
        key=jax.random.PRNGKey(1),
        shots=jnp.asarray([hits.rounds, 0]),
        target=jnp.asarray([1, 0]),
        distance=jnp.asarray([2000.0, 2000.0], jnp.float32),
        stance=jnp.zeros(2, jnp.int32),
        aim_group=jnp.ones(2, jnp.int32),
        spread_tan=jnp.zeros(2, jnp.float32),
        level=jnp.asarray([level, 0.0], jnp.float32),
    )
    return int(landed[0])


def test_the_sway_switch_moves_a_suppressed_shooter_s_rounds_off_a_far_target() -> None:
    rounds = BulletHits(["weapon_m4a1"] * 2, [0.02, 0.02]).rounds
    # Without sway every round of an exact aim lands; at level 100 the 1.2 degree sway is 42 units at 2000.
    assert _swayed_hits(False, 100.0) == rounds
    assert _swayed_hits(True, 100.0) == 0


def _tick(hits: BulletHits, distance: float, blocked: Any = None) -> Any:
    return hits.tick(
        key=jax.random.PRNGKey(0),
        shots=jnp.asarray([5, 0]),
        target=jnp.asarray([1, 0]),
        distance=jnp.asarray([distance, distance], jnp.float32),
        stance=jnp.zeros(2, jnp.int32),
        aim_group=jnp.ones(2, jnp.int32),
        spread_tan=jnp.zeros(2, jnp.float32),
        blocked=blocked,
    )


def _hits(suppression: bool) -> BulletHits:
    return BulletHits(["weapon_m4a1"] * 2, [0.1, 0.1], suppression=suppression)


def test_rounds_aimed_at_an_agent_suppress_it_only_with_the_switch_on() -> None:
    assert _tick(_hits(False), 300.0)[2] is None
    gained = np.asarray(_tick(_hits(True), 300.0)[2])
    assert gained[1] > 0.0
    assert gained[0] == 0.0


def test_rounds_stopped_by_a_wall_and_rounds_far_from_the_head_add_nothing() -> None:
    blocked = _tick(_hits(True), 300.0, blocked=jnp.asarray([True, False]))[2]
    assert float(np.asarray(blocked).sum()) == 0.0
    far = _tick(_hits(True), 20000.0)[2]
    assert float(np.asarray(far).sum()) == 0.0


def _duel(suppression: bool) -> JaxBatch:
    gun = GUNS["weapon_m4a1"]
    engagement = JaxEngagement(
        ["rifle", "rifle"],
        reactions=[0.1, 0.1],
        rate_scales=[0.0, 0.0],
        guns=[gun, gun],
        bullet_weapons=["weapon_m4a1", "weapon_m4a1"],
        suppression=suppression,
    )
    agents = [AgentSpec(ATTACK, ((1,),)), AgentSpec(DEFEND, ((10,),))]
    return JaxBatch(
        corridor_map(), agents, seed=3, rounds=1, time_limit=20.0, hooks=(engagement,), ends_on_arrival=False
    )


def test_a_played_duel_suppresses_agents_with_the_switch_on_and_leaves_no_trace_with_it_off() -> None:
    off = _duel(False)
    assert "suppression" not in off.state
    on = _duel(True)
    peak = 0.0
    for _ in range(60):
        on.step()
        peak = max(peak, float(np.asarray(on.state["suppression"]).max()))
    assert 0.0 < peak <= 100.0


def test_the_switch_does_not_change_the_health_the_duel_takes() -> None:
    def run(suppression: bool) -> bytes:
        batch = _duel(suppression)
        seen = b""
        for _ in range(60):
            batch.step()
            seen += np.asarray(batch.health).tobytes()
        return seen

    assert run(False) == run(True)
