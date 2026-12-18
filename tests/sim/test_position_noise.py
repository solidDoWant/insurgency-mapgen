"""Seen enemies and seen shots are observed with an error that grows with the range, when the switch is on."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim import fireperception as fp
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.jaxbatch import JaxBatch, JaxEngagement, JaxPolicies, JaxTeam
from mapgen.sim.policy import TeamObservations, TeamOrders
from mapgen.sim.settings import PositionNoise
from tests.sim.jax_support import ATTACK, DEFEND, corridor_map
from tests.sim.test_fire_perception import POSITIONS, _shots

TARGET, SHOOTER = 6, 10


def _fire(noise: PositionNoise | None, seed: int, *, near: bool = True) -> fp.FireBuffers:
    shots = _shots()
    return fp.observe_fire(
        fp.empty_buffers(3),
        shots,
        now=1.0,
        players=jnp.array([1, 2, 3]),
        positions=jnp.asarray(POSITIONS),
        yaw=jnp.zeros(3, jnp.float32),
        alive=jnp.ones(3, bool),
        impact_visible=jnp.array([[True, True], [False, False], [True, True]]),
        origin_visible=jnp.zeros((3, 2), bool),
        key=jax.random.PRNGKey(seed),
        noise=noise,
    )


def test_a_seen_shot_is_exact_without_the_switch_and_off_by_the_range_with_it() -> None:
    exact = _fire(None, 0)
    assert np.array_equal(np.asarray(exact.seen_fire_position[0, 0]), [1000.0, 0.0, 0.0])
    assert float(exact.seen_fire_time[0, 0]) == 1.0
    noise = PositionNoise(near=1.0, per_range=0.1, fire_time=0.2)
    errors, times = [], []
    for seed in range(200):
        b = _fire(noise, seed)
        errors.append(np.asarray(b.seen_fire_position[0, 0]) - [1000.0, 0.0, 0.0])
        times.append(float(b.seen_fire_time[0, 0]))
    gap = np.linalg.norm([400.0, -100.0, 0.0])  # player 1 at (600, 100) to the impact at (1000, 0)
    sd = np.std(np.asarray(errors))
    assert 0.7 * (1.0 + 0.1 * gap) < sd < 1.3 * (1.0 + 0.1 * gap)
    assert 0.1 < np.std(times) < 0.3
    assert max(times) <= 1.0


def _record(obs: TeamObservations, state: Any, params: Any, key: Any) -> tuple[TeamOrders, Any]:
    count = obs.alive.shape[0]
    orders = TeamOrders(
        jnp.full(count, -1, jnp.int32),
        jnp.zeros(count, jnp.int32),
        jnp.full(count, -1, jnp.int32),
        jnp.zeros(count, bool),
    )
    return orders, jnp.where(obs.enemies.any(axis=0)[:, None], obs.positions, state)


def _positions(noise: PositionNoise | None) -> np.ndarray[Any, Any]:
    agents = [AgentSpec(ATTACK, ((TARGET,),)), AgentSpec(DEFEND, ((SHOOTER,),))]
    sim_map = corridor_map(sight=4)
    init = lambda players: jnp.zeros((2, 3), jnp.float32)  # noqa: E731
    teams = {ATTACK: JaxTeam(_record, init, jnp.float32(0)), DEFEND: JaxTeam(_record, init, jnp.float32(0))}
    batch = JaxBatch(
        sim_map,
        agents,
        seed=5,
        rounds=64,
        time_limit=30.0,
        hooks=(
            JaxEngagement(["rifle"] * 2, rate_scales=[0.0] * 2),
            JaxPolicies(sim_map, teams, [TARGET], fire_perception=True, position_noise=noise),
        ),
        ends_on_arrival=False,
    )
    for _ in range(5):
        batch.step()
    state = batch.hook_state[-1]
    key = next(k for k in state if k.startswith(f"state.{ATTACK}."))
    return np.asarray(state[key])


def test_a_seen_enemy_is_observed_off_its_true_position_only_with_the_switch() -> None:
    exact = _positions(None)
    noisy = _positions(PositionNoise(near=5.0, per_range=0.0, fire_time=0.0))
    assert np.all(np.abs(exact[:, 1] - exact[0, 1]) < 1e-3)
    error = noisy[:, 1] - exact[:, 1]
    assert np.all(np.any(error != 0.0, axis=1))
    assert 3.0 < np.std(error) < 7.0


def test_the_newest_heard_shot_is_published_for_the_view_only_with_the_switch() -> None:
    agents = [AgentSpec(ATTACK, ((TARGET,),)), AgentSpec(DEFEND, ((SHOOTER,),))]
    sim_map = corridor_map(sight=4)
    init = lambda players: jnp.zeros((2, 3), jnp.float32)  # noqa: E731
    teams = {ATTACK: JaxTeam(_record, init, jnp.float32(0)), DEFEND: JaxTeam(_record, init, jnp.float32(0))}

    def run(noise: PositionNoise | None) -> JaxBatch:
        batch = JaxBatch(
            sim_map,
            agents,
            seed=5,
            rounds=8,
            time_limit=30.0,
            hooks=(
                JaxEngagement(["rifle"] * 2),
                JaxPolicies(sim_map, teams, [TARGET], fire_perception=True, position_noise=noise),
            ),
            ends_on_arrival=False,
        )
        for _ in range(40):
            batch.step()
        return batch

    assert "view_heard_tick" not in run(None).state
    state = run(PositionNoise()).state
    heard = np.asarray(state["view_heard_tick"])
    assert (heard >= 0).any()
    # Each agent heard the other one: the point is on the far side of its own position, near the shooter.
    positions = np.asarray(state["positions"])
    point = np.asarray(state["view_heard_point"])
    gap = np.linalg.norm(point - positions[:, ::-1], axis=-1)
    own_gap = np.linalg.norm(positions - positions[:, ::-1], axis=-1)
    assert (gap[heard >= 0] < own_gap[heard >= 0]).all()
