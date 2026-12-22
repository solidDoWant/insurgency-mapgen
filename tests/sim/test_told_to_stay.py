"""A bot with no move order stands still, and a bot that is told to stay where it is stops, at levels 1 and 2."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.jaxbatch import JaxBatch, JaxPolicies, JaxTeam, next_power_of_two
from mapgen.sim.jaxmotor import command, idle_intents
from mapgen.sim.level0hook import Level0Hook
from mapgen.sim.level1env import LEARNER_TEAM, OPPONENT_TEAM
from mapgen.sim.level2env import Level2Env, no_orders
from tests.sim import parity_world as world
from tests.sim import test_step_together as together

CORNER: world.Point = (192.0, 192.0, 0.0)


def _idle(obs: Any, state: Any, params: Any, key: Any) -> Any:
    return command(idle_intents(obs.alive.shape[0])), state


def _walked(env: Level2Env, ticks: int) -> float:
    """The farthest the attacker gets from where it stands now, over `ticks` steps."""
    start = np.asarray(env.batch.positions)[0, 0].copy()
    far = 0.0
    for _ in range(ticks):
        env.tick()
        far = max(far, float(np.linalg.norm(np.asarray(env.batch.positions)[0, 0] - start)))
    return far


def _batch(ids: tuple[int, ...], policy: Any, targets: list[int]) -> JaxBatch:
    """One scripted bot of each team on areas of the fixture, both played by `policy`; the first starts in area 2."""
    sim = together._region(ids)
    team = JaxTeam(policy, jnp.zeros, together._PARAMS)
    policies = JaxPolicies(sim, {LEARNER_TEAM: team, OPPONENT_TEAM: team}, targets)
    hook = Level0Hook(policies, LEARNER_TEAM, None, (), scripted_teams=(LEARNER_TEAM, OPPONENT_TEAM), latency=0)
    agents = [AgentSpec(t, tuple((i,) for i in ids)) for t in (LEARNER_TEAM, OPPONENT_TEAM)]
    batch = JaxBatch(
        sim, agents, seed=7, rounds=1, time_limit=40.0, hooks=(hook,), ends_on_arrival=False, bucket=next_power_of_two
    )
    batch.place(np.ones((1, 2), bool), np.asarray([[2, 1]]))
    return batch


def _steps(batch: JaxBatch, ticks: int) -> np.ndarray[Any, Any]:
    """The first bot's place after each of `ticks` steps."""
    places = []
    for _ in range(ticks):
        batch.step()
        places.append(np.asarray(batch.positions)[0, 0].copy())
    return np.asarray(places)


def test_a_level_2_bot_with_no_order_stays_where_it_is() -> None:
    env = world.level2_env(world.yard(), (192.0, 0.0, 0.0), CORNER)
    env.set_orders(jax.tree.map(lambda v: v[None], no_orders(1)))
    assert _walked(env, 60) < 2.0


def test_a_bot_on_a_walk_stops_when_it_is_told_to_stay_in_an_area_no_walk_goes_to() -> None:
    def turn(obs: Any, state: Any, params: Any, key: Any) -> Any:
        """Walk to area 3 for a second, then stay."""
        to = jnp.where(obs.time < 1.0, 3, obs.nav_area).astype(jnp.int32)
        return command(idle_intents(obs.alive.shape[0])._replace(move_to=to)), state

    batch = _batch((1, 2, 3, 5, 9, 10), turn, [3])
    walk = _steps(batch, 10)
    assert np.linalg.norm(walk[-1] - walk[0]) > 60.0, "the bot is not on a walk"
    assert int(batch.area_ids[0, 0]) != 3
    # The bot slows down from a run.
    rest = _steps(batch, 20)[3:]
    np.testing.assert_allclose(rest, np.broadcast_to(rest[0], rest.shape), atol=2.0)


def test_a_bot_on_a_walk_stops_when_its_order_is_taken_away() -> None:
    env = world.level2_env(world.yard(), (192.0, 0.0, 0.0), CORNER)
    assert _walked(env, 5) > 10.0
    env.set_orders(jax.tree.map(lambda v: v[None], no_orders(1)))
    # Friction takes about half a second to stop a run; a bot that went on would go 60 units in that time.
    assert _walked(env, 6) < 55.0
    assert _walked(env, 30) < 2.0


def test_an_idle_scripted_bot_stays_on_a_region_that_fills_its_area_bucket() -> None:
    ids = (1, 2, 5, 9)
    assert next_power_of_two(len(ids)) == len(ids)
    batch = _batch(ids, _idle, list(ids))
    start = np.asarray(batch.positions)[0, 0].copy()
    np.testing.assert_allclose(_steps(batch, 30), np.broadcast_to(start, (30, 3)), atol=1.0)
