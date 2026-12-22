"""Suppression of the JAX engagement model: the rise per round, walls, the hold and decay, the sway curves, and
rounds that the level does not move."""

import json
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import bullet_damage
from mapgen.sim import jaxsuppression as sup
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.constants import TICK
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
def test_the_sway_radius_at_a_held_level_matches_the_engine_s_sway_angle(level: int, stance: int, prefix: str) -> None:
    row = ROWS[f"{prefix}.weapon_m4a1.{level}.0.median"]
    radius = sup.sway_degrees(["weapon_m4a1"])[0, stance] * sup.sway_radius_factor(jnp.asarray(float(level)))
    assert abs(float(radius) - row["expected"]) <= row["tolerance"]


# The spread of 30 shots is known to about 13 percent: a spread that followed the sway radius would triple.
SHOT_NOISE = 0.13


@pytest.mark.parametrize("axis", ["yaw", "pitch"])
@pytest.mark.parametrize("level", [50, 100])
def test_the_engine_s_shot_spread_does_not_follow_the_sway_radius(level: int, axis: str) -> None:
    spread = GOLDEN[f"aim_range_suppressed.weapon_m4a1.{level}.{axis}_std"]
    base = GOLDEN[f"aim_range_suppressed.weapon_m4a1.0.{axis}_std"]
    sway = GOLDEN[f"suppression_sway.weapon_m4a1.{level}.0.median"] / GOLDEN["suppression_sway.weapon_m4a1.0.0.median"]
    assert abs(spread / base - 1.0) <= SHOT_NOISE
    assert sway - 1.0 > SHOT_NOISE


def _held_duel(level: float) -> np.ndarray[Any, Any]:
    batch = _duel(True)
    seen = []
    for _ in range(60):
        batch.state["suppression"][:] = level
        batch.step()
        seen.append(np.asarray(batch.health).copy())
    return np.stack(seen)


def test_a_shooter_held_at_any_suppression_level_lands_the_same_rounds() -> None:
    # The engine's shot spread stays within the noise at levels 0, 50 and 100, so the level moves no round.
    base = _held_duel(0.0)
    assert (base < 100.0).any()
    assert np.array_equal(_held_duel(50.0), base)
    assert np.array_equal(_held_duel(100.0), base)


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


def test_a_round_suppresses_every_enemy_whose_head_it_passes() -> None:
    """The target of the round, an enemy beside the target, one farther from the line than the measured 64 units, and
    a teammate beside the line."""
    places = [(0.0, 0.0, 0.0), (300.0, 0.0, 0.0), (300.0, 40.0, 0.0), (300.0, 120.0, 0.0), (300.0, -40.0, 0.0)]
    count = len(places)
    gained = np.asarray(
        BulletHits(["weapon_m4a1"] * count, [0.1] * count, aim_spread=[0.0] * count, suppression=True)
        .tick(
            key=jax.random.PRNGKey(0),
            shots=jnp.asarray([1, 0, 0, 0, 0]),
            target=jnp.asarray([1, 0, 0, 0, 0]),
            distance=jnp.full(count, 300.0),
            stance=jnp.zeros(count, jnp.int32),
            aim_group=jnp.full(count, bullet_damage.HIT_GROUPS.index("head")),
            spread_tan=jnp.zeros(count),
            positions=jnp.asarray(places, jnp.float32),
            bodies=~jnp.eye(count, dtype=jnp.bool_),
            mates=jnp.zeros((count, count), jnp.bool_).at[0, 4].set(True),
        )
        .gained
    )
    assert gained[1] > gained[2] > 0.0
    assert gained[0] == gained[3] == gained[4] == 0.0
