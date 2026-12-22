"""A learned policy's aim-group order sets where its rounds go with the bullet-damage switch."""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
import numpy as np

from mapgen.sim import bullet_damage as bd
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.guns import Gun
from mapgen.sim.jaxbatch import JaxBatch, JaxEngagement, JaxPolicies, JaxTeam
from mapgen.sim.jaxmotor import command, idle_intents
from mapgen.sim.policy import TeamObservations, TeamOrders
from tests.sim.jax_support import ATTACK, DEFEND, corridor_map

RIFLE = Gun(cycle=0.08, magazine=30, spares=3, chamber=True, tactical=2.0, empty=3.0, rack=0.0)
ROUNDS = 6
UNKILLABLE = 1e4


def _team(group: str | None) -> JaxTeam:
    """A team of one that stands still, aims at the enemy and fires, at the named hit group (`None`: no order)."""

    def fn(obs: TeamObservations, state: Any, params: Any, key: Any) -> tuple[TeamOrders, Any]:
        n = obs.alive.shape[0]
        extra: dict[str, Any] = {}
        if group is not None:
            extra["aim_group"] = jnp.full(n, bd.HIT_GROUPS.index(group), jnp.int32)
        orders = TeamOrders(
            jnp.full(n, -1, jnp.int32), jnp.zeros(n, jnp.int32), jnp.full(n, 1, jnp.int32), jnp.ones(n, bool), **extra
        )
        return orders, state

    return JaxTeam(fn, jnp.zeros, jnp.float32(0))


def _duel(group: str | None, rounds: int) -> JaxBatch:
    """An attacker that aims at `group` and a scripted defender, in sight of each other."""
    sim = corridor_map(sight=10)
    agents = [AgentSpec(ATTACK, ((1,),)), AgentSpec(DEFEND, ((6,),))]
    engagement = JaxEngagement(
        ["rifle", "rifle"],
        reactions=[0.1, 0.1],
        rate_scales=[0.0, 0.0],
        guns=[RIFLE, RIFLE],
        bullet_weapons=["weapon_m4a1"] * 2,
    )
    hooks: list[Any] = [JaxPolicies(sim, {ATTACK: _team(group)}, [1]), engagement]
    return JaxBatch(sim, agents, seed=5, rounds=rounds, time_limit=30.0, hooks=tuple(hooks), ends_on_arrival=False)


def _health(group: str | None, *, ticks: int = 12, rounds: int = ROUNDS) -> np.ndarray:
    """The health of the attacker and the defender in each round (R x 2) after `ticks` ticks of fire."""
    batch = _duel(group, rounds)
    for _ in range(ticks):
        batch.step()
    return np.asarray(batch.health)


def _lost_by_tick(group: str | None, ticks: int = 12) -> np.ndarray:
    """The health that the attacker and the defender lose in each tick (T x R x 2) when no loss can kill them."""
    batch, lost = _duel(group, ROUNDS), []
    for _ in range(ticks):
        batch.state["health"] = np.full((ROUNDS, 2), UNKILLABLE, np.float32)
        batch.step()
        lost.append(UNKILLABLE - np.asarray(batch.health))
    return np.stack(lost)


def _aimed_at(name: str | None, rounds: int = ROUNDS) -> np.ndarray:
    """The defender's health in each round."""
    return _health(name, rounds=rounds)[:, 1]


def test_a_learned_agent_that_aims_at_the_head_takes_more_health_than_one_that_aims_at_a_leg() -> None:
    head, leg = _aimed_at("head", 64), _aimed_at("leftleg", 64)
    assert (head < 100).sum() > 10, "the head rounds land"
    assert (leg < 100).sum() > 10, "the leg rounds land"
    # Each defender that was hit: a round at the head misses more often, so the mean over all of them is close to a tie.
    assert (100 - head)[head < 100].mean() > (100 - leg)[leg < 100].mean() + 10


def test_a_learned_agent_without_an_aim_order_shoots_at_the_chest() -> None:
    assert _aimed_at("chest").tobytes() == _aimed_at(None).tobytes()
    assert _aimed_at("chest").sum() != _aimed_at("leftleg").sum()


def test_the_aim_order_of_one_agent_leaves_a_scripted_agents_rounds_alone() -> None:
    # The defender has no policy: its rounds at the attacker are the same whatever the attacker aims at. Nobody dies
    # here, because a dead defender fires no more, and the aim decides when it dies.
    head, leg = _lost_by_tick("head"), _lost_by_tick("leftleg")
    assert head[..., 0].tobytes() == leg[..., 0].tobytes()
    assert (head[..., 0] > 0.0).any(axis=0).all(), "the defender hits in every round"
    assert head[..., 1].tobytes() != leg[..., 1].tobytes(), "the aim changes the attacker's own rounds"


def test_command_passes_the_aim_group_of_the_intents() -> None:
    intents = idle_intents(2)._replace(aim_group=jnp.asarray([2, 5], jnp.int32))
    assert np.asarray(command(intents).aim_group).tolist() == [2, 5]
    assert command(idle_intents(2)).aim_group is None
