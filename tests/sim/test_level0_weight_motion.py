"""The carried weight sets how a bot speeds up and stops, and the learner can read its weight."""

from __future__ import annotations

import itertools
from dataclasses import replace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import kit_values, theater_reads, trainer, weightmotion
from mapgen.sim.jaxmotor import (
    CROUCH_SECONDS,
    NEVER,
    PRONE_DOWN_SECONDS,
    MotorState,
    idle_intents,
    motor_state,
    motor_step,
)
from mapgen.sim.level0env import LEARNER, Level0Config, reset, step
from mapgen.sim.trainer import TrainConfig
from tests.sim.test_hull_clip import _yard

BATCH = 8
CONFIG = Level0Config(batch=BATCH, episode_seconds=8.0, map_seeds=2, own_weight=True)
RUN = 170.0
SPRINT = 288.0
SIDE = 102.0


def _run_then_stop(weight: float, run_steps: int, stop_steps: int) -> tuple[float, float]:
    """The largest distance any episode's learner covers while it runs for `run_steps` steps along its heading, and
    then, with no order, in `stop_steps` more. Episodes that a wall stops short cover less, so the largest shows the
    unblocked ones."""
    state, _ = reset(jax.random.key(3), CONFIG)
    curves = jnp.asarray(weightmotion.curves_at(weight), jnp.float32)
    motion = jnp.broadcast_to(curves, (BATCH, *curves.shape))
    state = state._replace(weight_motion=motion)
    start = np.asarray(state.motors.position[:, LEARNER])
    heading = np.asarray(state.motors.heading[:, LEARNER])
    ahead = jnp.asarray(start + np.concatenate([heading, np.zeros((BATCH, 1))], axis=1) * 5000.0, jnp.float32)
    run = idle_intents(BATCH)._replace(
        has_move_point=jnp.ones(BATCH, jnp.bool_), move_point=ahead, speed=jnp.full(BATCH, RUN, jnp.float32)
    )
    for _ in range(run_steps):
        state = step(state, run).state
    mid = np.asarray(state.motors.position[:, LEARNER])
    for _ in range(stop_steps):
        state = step(state, idle_intents(BATCH)).state
    end = np.asarray(state.motors.position[:, LEARNER])
    return float(np.linalg.norm((mid - start)[:, :2], axis=1).max()), float(
        np.linalg.norm((end - mid)[:, :2], axis=1).max()
    )


def test_a_heavy_learner_covers_less_ground_in_the_same_run_from_a_stop() -> None:
    assert _run_then_stop(640.0, 6, 0)[0] < _run_then_stop(60.0, 6, 0)[0]


def test_a_learner_keeps_moving_after_its_order_ends_and_a_heavy_one_stops_sooner() -> None:
    # After three steps the bots run and most have not met a wall yet.
    light, heavy = _run_then_stop(60.0, 3, 12)[1], _run_then_stop(640.0, 3, 12)[1]
    assert 0.0 < heavy < light


def _bot(weight: float, velocity: tuple[float, float] = (0.0, 0.0), **fields: Any) -> MotorState:
    walk = weightmotion.at_rest(RUN)._replace(velocity=jnp.asarray(velocity, jnp.float32))
    motion = jnp.asarray(weightmotion.curves_at(weight), jnp.float32)
    # No aim error: a bot that aims walks by its view, and an error turns the view.
    state = motor_state([0.0, 0.0, 0.0], 0.0)._replace(walk=walk, motion=motion, aim_spread=jnp.float32(0.0))
    return state._replace(**fields)


def _to(point: tuple[float, float], speed: float = RUN, **fields: Any) -> Any:
    """The order to go to `point` at `speed`."""
    return jax.tree.map(lambda a: a[0], idle_intents(1))._replace(
        has_move_point=jnp.bool_(True),
        move_point=jnp.asarray([*point, 0.0], jnp.float32),
        speed=jnp.float32(speed),
        **fields,
    )


_STEP: Any = jax.jit(motor_step, static_argnames=("dt",))


def _play(state: MotorState, intent: Any, steps: int, *, start: int = 0, dt: float = 0.1) -> list[MotorState]:
    agents, present = jnp.zeros((2, 3), jnp.float32), jnp.zeros(2, jnp.bool_)
    states = []
    for k in range(start, start + steps):
        now, nowhere = jnp.float32(k * dt), jnp.zeros(3, jnp.float32)
        state = _STEP(state, intent, now, dt, agents, present, nowhere, jnp.bool_(False), jax.random.key(0))
        states.append(state)
    return states


FAR = (1e5, 0.0)
IDLE = jax.tree.map(lambda a: a[0], idle_intents(1))


def _walk(weight: float, steps: int, goal: bool, speed: float = 0.0, *, order: float = RUN) -> list[float]:
    """The distance a bot covers in each of `steps` steps in an open field: it walks at `order` toward a far point
    (`goal`), or has no order, starting at `speed` along +x."""
    states = _play(_bot(weight, (speed, 0.0)), _to(FAR, order) if goal else IDLE, steps)
    places = [0.0] + [float(s.position[0]) for s in states]
    return [b - a for a, b in itertools.pairwise(places)]


def _velocities(states: list[MotorState]) -> np.ndarray:
    return np.stack([np.asarray(s.walk.velocity) for s in states])


def _speeds(covered: list[float]) -> float:
    """The speed of the last step, in units a second, from the distances of the steps of 0.1 s."""
    return covered[-1] / 0.1


@pytest.mark.parametrize("weight", [60.0, 350.0, 640.0])
def test_the_motor_walks_at_the_ordered_run_speed_with_any_kit(weight: float) -> None:
    assert _speeds(_walk(weight, 15, goal=True)) == pytest.approx(RUN, rel=1e-4)


def test_a_heavy_loadout_sprints_slower_than_a_light_one_by_the_read_amount() -> None:
    reads = theater_reads.load()
    weights = reads["weapons"]
    heavy = (
        weights["weapon_m1014"]["weapon_weight"]["value"]
        + weights["weapon_m1911seriespistol"]["weapon_weight"]["value"]
    )
    light = weights["weapon_m4a1"]["weapon_weight"]["value"]
    curves = reads["player"]["curves"]
    top = {}
    for name, weight in (("heavy", heavy), ("light", light)):
        accel, friction = (
            float(np.interp(weight, [p["x"] for p in curves[c]], [p["y"] for p in curves[c]]))
            for c in ("speed/AccelerationByWeight", "speed/FrictionByWeight")
        )
        top[name] = SPRINT * min(accel / friction, 1.0)
        assert _speeds(_walk(weight, 30, goal=True, order=SPRINT)) == pytest.approx(top[name], rel=1e-3)
    assert top["heavy"] < top["light"] - 10.0


def test_the_motor_stops_a_running_bot_in_the_games_distance() -> None:
    # The time and distance that the audit of the server library gives for a light kit.
    states = _play(_bot(60.0, (RUN, 0.0)), IDLE, 10)
    assert float(states[-1].position[0]) == pytest.approx(29.5, abs=0.8)
    assert _velocities(states)[3][0] > 0.0
    assert _velocities(states)[4][0] == 0.0


def test_a_strafing_bot_that_turns_around_slows_down_first() -> None:
    aim: dict[str, Any] = {"has_aim_point": jnp.bool_(True), "aim_point": jnp.asarray([1e5, 0.0, 0.0], jnp.float32)}
    left = _play(_bot(60.0), _to((0.0, 1e5), **aim), 10)
    assert _velocities(left)[-1].tolist() == pytest.approx([0.0, SIDE], abs=0.5)
    # In steps of 0.02 s: zero after about 0.08 s, and the full side speed the other way after about 0.22 s.
    right = _velocities(_play(left[-1], _to((0.0, -1e5), **aim), 15, start=50, dt=0.02))[:, 1]
    assert right[2] > 0.0 > right[4]
    assert right[8] > -SIDE + 1.0
    assert right[11] == pytest.approx(-SIDE, abs=0.5)


def test_a_strafe_reaches_the_side_speed_in_the_games_time() -> None:
    aim: dict[str, Any] = {"has_aim_point": jnp.bool_(True), "aim_point": jnp.asarray([1e5, 0.0, 0.0], jnp.float32)}
    speeds = _velocities(_play(_bot(60.0), _to((0.0, 1e5), **aim), 10, dt=0.02))[:, 1]
    assert speeds[5] < SIDE - 1.0
    assert speeds[7] == pytest.approx(SIDE, abs=0.5)


@pytest.mark.parametrize(("order", "crouch", "top"), [(80.0, False, 80.0), (RUN, True, 108.0), (46.0, True, 46.0)])
def test_a_slower_gait_or_stance_cuts_the_speed_in_its_first_step(order: float, crouch: bool, top: float) -> None:
    after = _play(_bot(60.0, (RUN, 0.0)), _to(FAR, order, crouch=jnp.bool_(crouch)), 1)[0]
    assert float(after.position[0]) == pytest.approx(top * 0.1, rel=1e-3)


def test_a_bot_that_ends_a_sprint_slows_to_the_run_speed_at_the_deceleration_of_its_weight() -> None:
    fast = _play(_bot(60.0), _to(FAR, SPRINT), 40)[-1]
    assert _velocities([fast])[0][0] == pytest.approx(SPRINT, rel=1e-3)
    speeds = _velocities(_play(fast, _to(FAR), 25, start=200, dt=0.02))[:, 0]
    # From 288 to 170 at 300 units a second: about 0.39 s.
    assert speeds[9] == pytest.approx(SPRINT - 300.0 * 0.2, abs=3.0)
    assert speeds[17] > RUN + 5.0
    assert speeds[20] == pytest.approx(RUN, rel=1e-3)
    # A walk is slower at once, and a run after it does not get the sprint's speed back.
    walk = _play(fast, _to(FAR, 80.0), 5)[-1]
    assert _velocities([walk])[0][0] == pytest.approx(80.0, rel=1e-3)
    assert _velocities(_play(walk, _to(FAR), 10))[:, 0].max() == pytest.approx(RUN, rel=1e-3)


def test_a_bot_that_slows_down_after_a_sprint_can_raise_its_weapon() -> None:
    sprinting = _play(_bot(60.0), _to(FAR, SPRINT), 20)[-1]
    assert float(sprinting.sprint_time) > 1.0
    slowing = _play(sprinting, _to(FAR), 1)[-1]
    assert float(slowing.position[0] - sprinting.position[0]) > 20.0
    assert float(slowing.sprint_time) == 0.0


def test_a_running_bot_that_goes_prone_follows_the_top_speed_of_the_change() -> None:
    stance = {
        "stance": jnp.int32(0),
        "stance_until": jnp.float32(NEVER),
        "stance_from": jnp.int32(0),
        "prone_ready_at": jnp.float32(NEVER),
    }
    dt = 1 / 64
    states = _play(_bot(60.0, (RUN, 0.0), **stance), _to(FAR, prone=jnp.bool_(True)), 40, dt=dt)
    speeds = _velocities(states)[:, 0]
    # The change goes through a crouch: the limit falls to the crouched speed at once and to the crawl at the start of
    # the second part, and rises again toward the end of each part (measured by tick in the engine).
    crouched, down = round(CROUCH_SECONDS / dt), round((PRONE_DOWN_SECONDS or 0.0) / dt)
    assert speeds[0] == pytest.approx(108.0, abs=0.5)
    assert speeds[crouched] == pytest.approx(54.0, abs=0.5)
    assert speeds[down - 1] > 60.0
    assert speeds[down + 1] == pytest.approx(54.0, rel=1e-3)
    # With no order to move, friction alone stops it: the change does not.
    idle = _play(_bot(60.0, (RUN, 0.0), **stance), IDLE._replace(prone=jnp.bool_(True)), 1, dt=dt)[0]
    assert 100.0 < _velocities([idle])[0][0] < RUN


def test_a_bot_stops_on_the_point_it_walks_to_and_stays_there() -> None:
    states = _play(_bot(60.0), _to((100.0, 40.0)), 20)
    assert np.asarray(states[-1].position)[:2].tolist() == pytest.approx([100.0, 40.0], abs=0.01)
    assert _velocities(states)[-1].tolist() == [0.0, 0.0]


def test_a_bot_that_comes_from_the_side_settles_on_its_point() -> None:
    states = _play(_bot(60.0, (0.0, RUN)), _to((60.0, 0.0)), 25)
    assert np.linalg.norm(np.asarray(states[-1].position)[:2] - np.asarray([60.0, 0.0])) < 1.0


def test_the_input_is_the_kit_weight_over_the_heaviest_kit() -> None:
    state, obs = reset(jax.random.key(3), CONFIG)
    weight = kit_values.weapon_kit_weight(kit_values.load(), CONFIG.weapon)
    shown = np.asarray(obs.own_weight)
    assert shown.shape == (BATCH, 1)
    assert shown[:, 0].tolist() == pytest.approx([weight / 640.0] * BATCH)
    assert np.asarray(state.weight_motion)[0].tolist() == pytest.approx(list(weightmotion.curves_at(weight)))


def test_with_the_switch_off_the_learner_has_no_weight_and_stops_at_once() -> None:
    off = replace(CONFIG, weight_motion=False, own_weight=False)
    state, obs = reset(jax.random.key(3), off)
    assert state.weight_motion is None
    assert obs.own_weight is None
    assert state.walk is None
    start = np.asarray(state.motors.position[:, LEARNER])
    for _ in range(3):
        state = step(state, idle_intents(BATCH)).state
    assert np.asarray(state.motors.position[:, LEARNER]).tolist() == start.tolist()


def test_the_weight_is_on_by_default_and_its_input_is_not() -> None:
    state, obs = reset(jax.random.key(3), Level0Config(batch=BATCH, episode_seconds=8.0, map_seeds=2))
    assert state.weight_motion is not None
    assert obs.own_weight is None


def test_the_learner_reaches_the_run_speed_and_carries_its_speed_between_steps() -> None:
    state, _ = reset(jax.random.key(3), CONFIG)
    start = np.asarray(state.motors.position[:, LEARNER])
    heading = np.asarray(state.motors.heading[:, LEARNER])
    ahead = jnp.asarray(start + np.concatenate([heading, np.zeros((BATCH, 1))], axis=1) * 5000.0, jnp.float32)
    run = idle_intents(BATCH)._replace(
        has_move_point=jnp.ones(BATCH, jnp.bool_), move_point=ahead, speed=jnp.full(BATCH, RUN, jnp.float32)
    )
    for _ in range(3):
        state = step(state, run).state
    # The largest is of an episode that no wall stopped.
    assert float(np.linalg.norm(np.asarray(state.walk.velocity), axis=1).max()) == pytest.approx(RUN, rel=1e-3)


def test_a_learner_that_a_wall_stops_keeps_only_the_speed_it_made() -> None:
    config = Level0Config(
        batch=3, episode_seconds=6.0, region_sources={"yard_coop": _yard("yard_coop")}, region_count=1, held_out=()
    )
    state, _ = reset(jax.random.key(3), config)
    # The west face of the yard's first crate is at x 40 and goes from y -30 to y 30. The first learner runs straight
    # into it, the second along it at an angle, and the third runs past it in the open.
    starts = jnp.asarray([[-30.0, 0.0, 0.0], [10.0, -30.0, 0.0], [-30.0, 96.0, 0.0]], jnp.float32)
    ways = jnp.asarray([[5000.0, 0.0, 0.0], [5000.0, 5000.0, 0.0], [5000.0, 0.0, 0.0]], jnp.float32)
    state = state._replace(motors=state.motors._replace(position=state.motors.position.at[:, LEARNER].set(starts)))
    run = idle_intents(3)._replace(
        has_move_point=jnp.ones(3, jnp.bool_), move_point=starts + ways, speed=jnp.full(3, RUN, jnp.float32)
    )
    before = starts
    for _ in range(6):
        before = state.motors.position[:, LEARNER]
        state = step(state, run).state
    made = np.asarray(state.motors.position[:, LEARNER] - before)[:, :2] / np.asarray(state.dt).reshape(-1, 1)
    velocity = np.asarray(state.walk.velocity)
    np.testing.assert_allclose(velocity, made, atol=0.5)
    assert np.linalg.norm(velocity[0]) < 1.0
    assert abs(velocity[1][0]) < 1.0
    assert velocity[1][1] > 50.0
    assert velocity[2][0] == pytest.approx(RUN, rel=0.01)


def test_the_trainer_input_grows_by_the_weight() -> None:
    assert trainer.feature_count(own_weight=True) == trainer.feature_count() + 1
    _, obs = reset(jax.random.key(3), CONFIG)
    assert trainer.features(obs).shape[-1] == trainer.feature_count(own_weight=True)
    assert not TrainConfig().own_weight
    assert trainer.feature_count(orders=True, own_weight=True) == trainer.feature_count(orders=True) + 1
    assert TrainConfig(orders=True, own_weight=True).own_weight


def test_a_trainer_environment_and_network_follow_the_switch(tmp_path: Any) -> None:
    config = TrainConfig(own_weight=True)
    env = trainer.Trainer(tmp_path, config)._env(4)
    assert env.own_weight
    assert env.weight_motion
    off = config.model_copy(update={"own_weight": False})
    env = trainer.Trainer(tmp_path / "off", off)._env(4)
    assert not env.own_weight
    assert env.weight_motion
    width = {}
    for c in (config, off):
        params = trainer.initial_params(trainer.level0_net(c), c)
        width[c.own_weight] = min(leaf.shape[0] for leaf in jax.tree.leaves(params) if leaf.ndim == 2)
    assert width[True] - width[False] == 1
