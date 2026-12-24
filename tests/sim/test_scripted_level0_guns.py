"""The scripted rounds (`mapgen.sim.play` and `mapgen.sim.jaxplay`) play level 0's gun and walk with its motor."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import jaxplay, play
from mapgen.sim.constants import TICK
from mapgen.sim.jaxbatch import DeviceState, JaxBatch, JaxEngagement, JaxPolicies, JaxTeam, TeamOrders
from mapgen.sim.jaxscripted import scripted_policies
from mapgen.sim.level0hook import Level0Hook, on_nav
from mapgen.sim.movement import RUN_SPEED
from mapgen.sim.workload import objective_scenario
from tests.sim.jax_support import ATTACK, DEFEND, corridor_map

WAIT = 25  # ticks: the reaction to an order and several decision steps


def _still(reload: bool | None) -> Any:
    """A team that stays where it is and orders a reload at every decision, or none, or leaves its reloads to the
    simulator (None)."""

    def policy(obs: Any, state: Any, params: Any, key: Any) -> tuple[TeamOrders, Any]:
        del params, key
        count = obs.alive.shape[0]
        none = jnp.full(count, -1, jnp.int32)
        orders = TeamOrders(none, jnp.zeros(count, jnp.int32), none, jnp.zeros(count, bool))
        return orders._replace(reload=None if reload is None else jnp.full(count, reload)), state

    return JaxTeam(policy, jnp.zeros, jnp.float32(0))


def _jaxplay_batch(policies: Callable[..., JaxPolicies]) -> JaxBatch:
    return jaxplay.prepare(
        corridor_map(sight=3), policies, attackers=1, defenders=1, seed=1, rounds=1, time_limit=60.0
    ).batch


def _play_batch(policies: Callable[..., JaxPolicies]) -> JaxBatch:
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(play, "scripted_policies", lambda *_, **__: policies(2))
        scenario = objective_scenario(corridor_map(sight=3), 1, 1, time_limit=60.0)
        return play._Play(scenario, seed=1, rounds=1, first_round=0).batch


@pytest.mark.parametrize("build", [_play_batch, _jaxplay_batch])
def test_a_dry_gun_stays_dry_until_a_reload_order(build: Callable[..., JaxBatch]) -> None:
    sim = corridor_map(sight=3)

    def reloads(order: bool) -> Any:
        batch = build(lambda _: JaxPolicies(sim, {ATTACK: _still(order), DEFEND: _still(order)}, [1]))
        index = next(i for i, h in enumerate(batch.hooks) if isinstance(h, JaxEngagement))
        batch.step()  # the resupply of the spawn fills every gun
        gun = dict(batch.hook_state[index])
        gun["gun_clip"], gun["gun_estimate"] = np.zeros((1, 2), np.int32), np.zeros((1, 2), np.float32)
        batch.hook_state[index] = DeviceState({**batch.hook_state[index], **gun})
        kinds = []
        for _ in range(WAIT):
            batch.step()
            kinds.append(np.asarray(batch.hook_state[index]["gun_kind"])[0] != 0)
        return np.any(kinds, axis=0)

    assert not reloads(False).any()
    assert reloads(True).all()


@pytest.mark.parametrize("build", [_play_batch, _jaxplay_batch])
def test_a_scripted_bot_reloads_a_dry_gun_and_not_the_full_gun_it_starts_with(build: Callable[..., JaxBatch]) -> None:
    sim = corridor_map(sight=3)
    batch = build(lambda _: JaxPolicies(sim, {ATTACK: _still(None), DEFEND: _still(None)}, [1]))
    index = next(i for i, h in enumerate(batch.hooks) if isinstance(h, JaxEngagement))

    def reloads() -> Any:
        kinds = []
        for _ in range(WAIT):
            batch.step()
            kinds.append(np.asarray(batch.hook_state[index]["gun_kind"])[0] != 0)
        return np.any(kinds, axis=0)

    assert not reloads().any()
    batch.hook_state[index]["gun_clip"] = np.zeros((1, 2), np.int32)
    batch.hook_state[index]["gun_estimate"] = np.zeros((1, 2), np.float32)
    assert reloads().all()


@pytest.mark.parametrize("build", [_play_batch, _jaxplay_batch])
def test_the_attackers_gun_is_ready_at_the_round_start_and_the_bot_team_draws_anew(
    build: Callable[..., JaxBatch],
) -> None:
    """The attackers' first draw runs in the freeze before the round. The bot team spawns again when the freeze ends,
    so its first draw begins with the round, and these bots, puppets to the game, rack their guns in it."""
    sim = corridor_map(sight=3)
    batch = build(lambda _: JaxPolicies(sim, {ATTACK: _still(None), DEFEND: _still(None)}, [1]))
    index = next(i for i, h in enumerate(batch.hooks) if isinstance(h, JaxEngagement))
    batch.step()
    assert np.asarray(batch.state["racking"])[0].tolist() == [False, True]
    assert np.asarray(batch.hook_state[index]["gun_racked"])[0].tolist() == [True, False]
    for _ in range(round(2.0 / TICK)):
        batch.step()
    assert not np.asarray(batch.state["racking"]).any()
    assert np.asarray(batch.hook_state[index]["gun_racked"]).all()


def test_the_bots_of_jaxplay_move_no_faster_than_the_motor_and_reach_the_objective() -> None:
    batch = _jaxplay_batch(lambda _: scripted_policies(corridor_map(sight=3), attackers=ATTACK, defenders=DEFEND))
    assert isinstance(batch.hooks[0], Level0Hook)
    xs = [float(batch.positions[0, 0, 0])]
    for _ in range(150):
        batch.step()
        xs.append(float(batch.positions[0, 0, 0]))
        if xs[-1] > 200.0:  # the first objective is the third area, 200 to 300
            break
    steps = np.abs(np.diff(xs))
    assert xs[-1] > 200.0
    assert steps.max() <= 1.6 * RUN_SPEED * TICK


def test_a_scripted_bot_with_no_walk_stays_where_it_stands() -> None:
    sim = corridor_map(sight=3)
    batch = _jaxplay_batch(lambda _: JaxPolicies(sim, {ATTACK: _still(False), DEFEND: _still(False)}, [1]))
    batch.step()
    start = np.asarray(batch.positions).copy()
    for _ in range(WAIT):
        batch.step()
    np.testing.assert_allclose(np.asarray(batch.positions), start, atol=1e-3)


def test_a_bot_without_a_mesh_stays_on_its_areas_and_crosses_a_gap_to_the_next() -> None:
    here, ahead = jnp.asarray([0.0, 0.0, 100.0, 100.0]), jnp.asarray([120.0, 60.0, 220.0, 160.0])
    assert on_nav(jnp.asarray([50.0, 20.0]), here, ahead).tolist() == [50.0, 20.0]  # on its area: unchanged
    assert on_nav(jnp.asarray([-30.0, 20.0]), here, ahead).tolist() == [0.0, 20.0]  # off it: back to its border
    assert on_nav(jnp.asarray([110.0, 80.0]), here, ahead).tolist() == [110.0, 80.0]  # in the gap between the two
    # Straight steps to the middle of the next area get there, though the line leaves both areas on the way.
    at, goal = jnp.asarray([90.0, 5.0]), jnp.asarray([170.0, 110.0])
    for _ in range(40):
        way = goal - at
        at = on_nav(at + way / jnp.maximum(jnp.linalg.norm(way), 1.0) * 10.0, here, ahead)
    assert float(jnp.linalg.norm(at - goal)) < 10.0
