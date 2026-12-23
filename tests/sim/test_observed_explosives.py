"""A player's observation holds the explosives it carries, by kind: they fall on a throw and refill on a resupply."""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
import numpy as np

from mapgen.analyze.output import dumps
from mapgen.geometry.collision import CollisionMesh
from mapgen.sim import explosives
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.explosive_use import KINDS, ExplosiveFeatures
from mapgen.sim.jaxbatch import JaxBatch, JaxPolicies, JaxTeam
from mapgen.sim.jaxexplosives import JaxExplosives
from mapgen.sim.policy import TeamObservations, TeamOrders
from tests.sim.jax_support import ATTACK, DEFEND, corridor_map

FRAG, SMOKE = KINDS.index("frag"), KINDS.index("smoke")


class _Resupply:
    """A hook that resupplies the attacker at one tick, in place of the zone-based hook."""

    def __init__(self, at: int) -> None:
        self.at = at

    def trace_key(self) -> Any:
        return ("resupply-at", self.at)

    def setup(self, batch: JaxBatch) -> dict[str, Any]:
        batch.state["resupplied"] = np.zeros(batch.alive.shape, dtype=bool)
        return {}

    def tick(self, batch: JaxBatch, core: Any, own: Any, *, sight: Any, key: Any, tick: Any) -> Any:
        now = (jnp.arange(core["alive"].shape[0]) == 0) & (tick == self.at)
        return {**core, "resupplied": now}, own


def _team(throw_until: int) -> JaxTeam:
    """A team of one that throws a frag at area 6 for the first decision steps; its state is what it last saw."""

    def fn(obs: TeamObservations, state: Any, params: Any, key: Any) -> tuple[TeamOrders, Any]:
        n = obs.alive.shape[0]
        throwing = obs.time < throw_until
        orders = TeamOrders(
            jnp.full(n, -1, jnp.int32),
            jnp.zeros(n, jnp.int32),
            jnp.full(n, -1, jnp.int32),
            jnp.zeros(n, bool),
            throw_kind=jnp.where(throwing, FRAG, -1) * jnp.ones(n, jnp.int32),
            throw_area=jnp.full(n, 6, jnp.int32),
        )
        return orders, obs.explosives

    return JaxTeam(fn, lambda n: jnp.zeros((n, len(KINDS)), jnp.int32), jnp.float32(0))


def _batch(resupply_at: int | None = None) -> JaxBatch:
    sim = corridor_map(sight=10)
    agents = [AgentSpec(ATTACK, ((1,),)), AgentSpec(DEFEND, ((6,),))]
    tables = explosives.build_tables(sim, CollisionMesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=int)))
    shooter = JaxExplosives(
        tables,
        [{"frag": 2, "smoke": 1}, {}],
        features=ExplosiveFeatures(frag=True, smoke=True),
        policy_throws=True,
    )
    hooks: list[Any] = [JaxPolicies(sim, {ATTACK: _team(throw_until=1)}, [1])]
    if resupply_at is not None:
        hooks.append(_Resupply(resupply_at))
    hooks.append(shooter)
    return JaxBatch(sim, agents, seed=3, rounds=2, time_limit=20.0, hooks=tuple(hooks), ends_on_arrival=False)


def _seen(batch: JaxBatch) -> list[int]:
    """The counts of the attacker in the first round, as the policy saw them last."""
    counts: list[int] = np.asarray(batch.hook_state[0][f"state.{ATTACK}.0"])[0, 0].tolist()
    return counts


def _of(**counts: int) -> list[int]:
    """These counts in the order of the kinds, and none of every other kind."""
    return [counts.get(kind, 0) for kind in KINDS]


def test_the_observation_holds_the_starting_counts_by_kind() -> None:
    batch = _batch()
    batch.step()
    assert _seen(batch) == _of(frag=2, smoke=1)


def test_the_counts_fall_after_a_throw() -> None:
    batch = _batch()
    for _ in range(3):
        batch.step()
    assert _seen(batch) == _of(frag=1, smoke=1)


def test_the_counts_refill_on_a_resupply() -> None:
    batch = _batch(resupply_at=100)
    for _ in range(99):
        batch.step()
    assert _seen(batch) == _of(frag=1, smoke=1)
    for _ in range(3):
        batch.step()
    assert _seen(batch) == _of(frag=2, smoke=1)


def test_the_same_seed_gives_the_same_bytes() -> None:
    def play() -> bytes:
        batch = _batch(resupply_at=100)
        batch.run()
        return dumps(batch.document())

    assert play() == play()
