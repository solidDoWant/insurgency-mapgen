"""The velocity rule of a bot that carries weight. `GOLDEN` holds what an engine run measured; the other expected times
and distances are the ones a static read of the server library gives."""

import json
from pathlib import Path
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import kit_values
from mapgen.sim import weightmotion as wm

LIGHT, HEAVY = 60.0, 640.0
RUN, SPRINT, WALK, SIDE = 170.0, 288.0, 80.0, 102.0
GOLDEN = {
    v["name"]: v.get("expected")
    for v in json.loads((Path(__file__).parents[1] / "fixtures" / "engine_golden.json").read_text("utf-8"))["values"]
}
TICK = 1.0 / 64.0
DT = 0.01  # small steps, to read off when a speed is reached


def test_curves_are_linear_between_the_theater_points_and_held_past_them() -> None:
    assert wm.curves_at(LIGHT) == pytest.approx((4.2, 4.2, 300.0, 240.0, 0.6))
    assert wm.curves_at(HEAVY) == pytest.approx((4.1, 5.0, 450.0, 180.0, 0.5))
    assert wm.curves_at(350.0) == pytest.approx((4.15, 4.6, 375.0, 210.0, 0.55))
    assert wm.curves_at(0.0) == pytest.approx(wm.curves_at(LIGHT))
    assert wm.curves_at(900.0) == pytest.approx(wm.curves_at(HEAVY))


def _top(speed: float) -> wm.TopSpeed:
    return wm.TopSpeed(jnp.float32(speed), jnp.float32(speed), jnp.float32(0.0))


def _play(
    weight: float,
    start: tuple[float, float],
    wish: tuple[float, float],
    seconds: float,
    *,
    top: float = RUN,
    dt: float = DT,
) -> tuple[np.ndarray, np.ndarray]:
    """The velocity after each step and the place after each step of a bot at the velocity `start` that orders its top
    speed in the direction `wish`."""
    velocity, place = jnp.asarray(start, jnp.float32), np.zeros(2)
    motion = jnp.asarray(wm.curves_at(weight), jnp.float32)
    share = float(np.hypot(*wish))  # the side fraction of the bot's view, or 0 with no order
    way = jnp.asarray(wish, jnp.float32) * 1e5
    velocities, places = [], []
    for _ in range(round(seconds / dt)):
        velocity, move = wm.step(velocity, way, jnp.inf, _top(top), motion, dt, lambda ahead: ahead * share)
        place = place + np.asarray(move)
        velocities.append(np.asarray(velocity))
        places.append(place)
    return np.stack(velocities), np.stack(places)


def _first(reached: np.ndarray) -> float:
    """The time of the first step for which `reached` holds."""
    assert reached.any()
    return (int(np.argmax(reached)) + 1) * DT


def test_a_light_kit_stops_from_the_run_speed_in_the_games_time_and_distance() -> None:
    velocities, places = _play(LIGHT, (RUN, 0.0), (0.0, 0.0), 1.0)
    assert _first(velocities[:, 0] == 0.0) == pytest.approx(0.43, abs=0.015)
    # The game's ticks are longer than these, which takes about a unit off its distance.
    assert places[-1][0] == pytest.approx(29.5, abs=2.1)
    # In steps of the simulator, with ticks near the game's.
    assert _play(LIGHT, (RUN, 0.0), (0.0, 0.0), 1.0, dt=0.1)[1][-1][0] == pytest.approx(29.5, abs=0.8)


@pytest.mark.parametrize("weapon", ["weapon_m4a1", "weapon_m1014"])
def test_each_measured_kit_stops_from_a_run_in_the_measured_time_and_distance(weapon: str) -> None:
    weight = kit_values.carried_weight(kit_values.load(), weapon)
    # One step of the simulator holds ticks near the game's, and small steps show the time.
    places = _play(weight, (RUN, 0.0), (0.0, 0.0), 1.0, dt=0.1)[1]
    velocities = _play(weight, (RUN, 0.0), (0.0, 0.0), 1.0, dt=TICK)[0]
    ticks = int(np.argmax(velocities[:, 0] < 1.0)) + 1
    assert ticks * TICK == pytest.approx(GOLDEN[f"movement.{weapon}.stop.release.seconds"], abs=1.5 * TICK)
    assert places[-1][0] == pytest.approx(GOLDEN[f"movement.{weapon}.stop.release.distance"], abs=1.0)


def test_a_strafe_from_side_to_side_turns_around_in_the_measured_time() -> None:
    velocities, _ = _play(LIGHT, (0.0, SIDE), (0.0, -SIDE / RUN), 0.5, dt=TICK)
    turned = (int(np.argmax(velocities[:, 1] <= 0.0)) + 1) * TICK
    full = (int(np.argmax(velocities[:, 1] <= -SIDE + 0.5)) + 1) * TICK
    assert turned == pytest.approx(GOLDEN["movement.weapon_m4a1.reversal.right.turn_seconds"], abs=1.5 * TICK)
    assert full == pytest.approx(GOLDEN["movement.weapon_m4a1.reversal.right.seconds"], abs=1.5 * TICK)


def test_a_strafe_ramps_toward_the_side_speed() -> None:
    velocities, _ = _play(LIGHT, (0.0, 0.0), (0.0, SIDE / RUN), 0.5)
    assert _first(velocities[:, 1] >= SIDE - 0.1) == pytest.approx(0.14, abs=0.015)
    assert velocities[-1][1] == pytest.approx(SIDE, rel=1e-4)


def test_a_strafe_that_turns_around_first_loses_its_speed() -> None:
    velocities, places = _play(LIGHT, (0.0, SIDE), (0.0, -SIDE / RUN), 0.5)
    assert _first(velocities[:, 1] <= 0.0) == pytest.approx(0.08, abs=0.015)
    assert _first(velocities[:, 1] <= -SIDE + 0.1) == pytest.approx(0.22, abs=0.015)
    assert places[:, 1].max() > 2.0


def test_a_turn_to_the_side_keeps_some_of_the_old_velocity() -> None:
    velocities, _ = _play(LIGHT, (RUN, 0.0), (0.0, 1.0), 0.05)
    assert 100.0 < velocities[-1][0] < RUN
    assert velocities[-1][1] > 20.0


def test_a_lower_top_speed_cuts_the_velocity_in_the_first_step() -> None:
    velocities, _ = _play(LIGHT, (RUN, 0.0), (1.0, 0.0), 0.01, top=WALK)
    assert velocities[0][0] == pytest.approx(WALK, rel=1e-4)


def test_the_top_speed_falls_by_its_rate_down_to_its_end() -> None:
    motion = jnp.asarray(wm.curves_at(LIGHT), jnp.float32)
    velocity, start = jnp.asarray([SPRINT, 0.0], jnp.float32), SPRINT
    speeds = []
    for _ in range(60):
        top = wm.TopSpeed(jnp.float32(start), jnp.float32(RUN), jnp.float32(-300.0))
        velocity, _ = wm.step(velocity, jnp.asarray([1e5, 0.0], jnp.float32), jnp.inf, top, motion, DT)
        start = max(start - 300.0 * DT, RUN)
        speeds.append(float(velocity[0]))
    assert _first(np.asarray(speeds) <= RUN + 0.1) == pytest.approx(0.39, abs=0.015)
    assert speeds[-1] == pytest.approx(RUN, rel=1e-4)


@pytest.mark.parametrize("top", [80.0, 108.0, 170.0])
def test_every_kit_reaches_the_speed_it_orders_on_foot(top: float) -> None:
    for weight in (LIGHT, HEAVY):
        velocities, _ = _play(weight, (0.0, 0.0), (1.0, 0.0), 3.0, top=top, dt=0.1)
        assert velocities[-1][0] == pytest.approx(top, rel=1e-4)


def test_a_heavy_kit_sprints_slower_by_the_curves() -> None:
    light, _ = _play(LIGHT, (0.0, 0.0), (1.0, 0.0), 5.0, top=SPRINT, dt=0.1)
    heavy, _ = _play(HEAVY, (0.0, 0.0), (1.0, 0.0), 5.0, top=SPRINT, dt=0.1)
    assert light[-1][0] == pytest.approx(SPRINT, rel=1e-3)
    assert heavy[-1][0] == pytest.approx(SPRINT * 4.1 / 5.0, rel=1e-3)


def test_a_heavy_kit_gains_speed_slower_from_a_stop() -> None:
    light, heavy = (_play(w, (0.0, 0.0), (1.0, 0.0), 0.1)[0][-1][0] for w in (LIGHT, HEAVY))
    assert heavy < light


def test_a_heavy_kit_stops_in_a_shorter_distance() -> None:
    light, heavy = (_play(w, (RUN, 0.0), (0.0, 0.0), 2.0)[1][-1][0] for w in (LIGHT, HEAVY))
    assert 0.0 < heavy < light


def test_a_blocked_step_leaves_the_speed_that_was_made() -> None:
    walk = wm.Walk(jnp.asarray([[RUN, 0.0], [RUN, 0.0]], jnp.float32), jnp.full(2, RUN))
    start, wanted = jnp.zeros((2, 3)), jnp.asarray([[17.0, 0.0, 0.0], [17.0, 0.0, 0.0]])
    reached = jnp.asarray([[17.0, 0.0, 5.0], [4.0, 3.0, 0.0]])
    kept = np.asarray(wm.held_back(walk, start, wanted, reached, 0.1).velocity)
    assert kept[0].tolist() == pytest.approx([RUN, 0.0])
    assert kept[1].tolist() == pytest.approx([40.0, 30.0])


def test_the_kit_weight_input_is_the_weight_over_the_heaviest_kit() -> None:
    weight = kit_values.weapon_kit_weight(kit_values.load(), "weapon_m4a1")
    assert float(wm.weight_input(weight)) == pytest.approx(weight / 640.0)


def _fly(start: tuple[float, float], wish: tuple[float, float], seconds: float, dt: float = 0.1) -> tuple[Any, Any]:
    """The velocity at the end of a fall of `seconds` with the run order `wish` (0, 0: none), and the way it covers."""
    velocity, place = jnp.asarray(start, jnp.float32), np.zeros(2)
    for _ in range(round(seconds / dt)):
        velocity, move = wm.air_step(velocity, jnp.asarray(wish, jnp.float32) * 1e5, jnp.inf, _top(RUN), dt)
        place = place + np.asarray(move)
    return np.asarray(velocity), place


def test_a_bot_in_the_air_with_no_order_keeps_its_velocity() -> None:
    velocity, place = _fly((RUN, 0.0), (0.0, 0.0), 0.5)
    assert velocity == pytest.approx([RUN, 0.0], abs=1e-3)
    assert place == pytest.approx([RUN * 0.5, 0.0], abs=0.01)


def test_an_order_to_the_side_adds_a_little_speed_in_the_air() -> None:
    # The first tick starts across the wish, so the bot gains the whole share, and no more in all later ticks.
    velocity, _ = _fly((RUN * 0.9, 0.0), (0.0, 1.0), 1.0)
    assert velocity == pytest.approx([RUN * 0.9, wm.AIR_GAIN_SPEED], abs=0.05)


def test_an_order_along_the_flight_adds_nothing_above_the_gain_speed() -> None:
    velocity, _ = _fly((100.0, 0.0), (1.0, 0.0), 1.0)
    assert velocity == pytest.approx([100.0, 0.0], abs=1e-3)
    velocity, _ = _fly((0.0, 0.0), (1.0, 0.0), 1.0)
    assert velocity == pytest.approx([wm.AIR_GAIN_SPEED, 0.0], abs=1e-3)


def test_a_player_that_holds_forward_in_a_jump_has_the_measured_speed() -> None:
    """From a standstill it gets no faster than the gain allows, and at the run speed it keeps its speed. The simulator
    has no jump, but the same rule moves a player in any flight."""
    for start, name in ((0.0, "standing_jump"), (RUN, "running_jump")):
        velocity, _ = _fly((start, 0.0), (1.0, 0.0), 0.7)
        assert velocity == pytest.approx([GOLDEN[f"air_speed.{name}"], 0.0], abs=0.5)


def test_an_order_to_go_back_brakes_a_flight_and_takes_it_back_slowly() -> None:
    velocity, place = _fly((RUN, 0.0), (-1.0, 0.0), 0.1)
    assert velocity == pytest.approx([RUN - wm.AIR_ACCELERATION * RUN * 0.1, 0.0], abs=0.5)
    assert 5.0 < place[0] < RUN * 0.1
    velocity, _ = _fly((RUN, 0.0), (-1.0, 0.0), 1.0)
    assert velocity == pytest.approx([-wm.AIR_GAIN_SPEED, 0.0], abs=1e-2)


def test_a_top_speed_below_the_flight_cuts_it() -> None:
    velocity, _ = wm.air_step(jnp.array([RUN, 0.0]), jnp.zeros(2), jnp.inf, _top(60.0), 0.1)
    assert np.asarray(velocity) == pytest.approx([60.0, 0.0], abs=1e-3)
