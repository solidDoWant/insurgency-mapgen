"""Each team walks the graph of its movement class, which its policy decides, in both backends."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.analyze.output import dumps
from mapgen.sim.climbs import ClimbFeatures, apply_climbs, movement_of
from mapgen.sim.core import AgentSpec
from mapgen.sim.drive import PolicyDriver
from mapgen.sim.jaxbatch import JaxPolicies, JaxTeam
from mapgen.sim.jaxscripted import JaxTeamPolicy
from mapgen.sim.jaxstock import (
    StockDefenderFactory,
    StockTables,
    stock_defenders,
    stock_params,
    stock_policies,
    stock_state,
)
from mapgen.sim.map import SimMap
from mapgen.sim.policy import Policy, StageState, TeamObservations, TeamOrders
from tests.sim.support import BACKENDS, new_batch
from tests.sim.test_climbs import _climbs

HUMAN, STOCK = 2, 3
# Both teams spawn in room 3, two rooms from room 1, whose ledge only a jump reaches.
SPAWN = 3


def _surface(sim: SimMap) -> int:
    (surface,) = sim.climb_areas
    return surface.id


def _tables_holding(area: int) -> StockTables:
    """Stock-defender tables whose one hold area is `area`, so every bot is ordered there."""
    return StockTables(
        areas=jnp.asarray([[area]], jnp.int32),
        distance=jnp.zeros((1, 1), jnp.float32),
        counts=jnp.asarray([1], jnp.int32),
        objective=jnp.asarray([-1], jnp.int32),
        zone=jnp.asarray([[[np.inf, np.inf, -np.inf, -np.inf]]], jnp.float32),
        hunt_areas=jnp.asarray([area], jnp.int32),
        hunt_xy=jnp.zeros((1, 2), jnp.float32),
    )


def _go_to(area: int) -> Any:
    """A human-like policy that orders every player to `area`."""

    def go(obs: TeamObservations, state: Any, params: Any, key: jax.Array) -> tuple[TeamOrders, Any]:
        count = obs.alive.shape[0]
        orders = TeamOrders(
            move_area=jnp.full(count, area, jnp.int32),
            stance=jnp.zeros(count, jnp.int32),
            aim_agent=jnp.full(count, -1, jnp.int32),
            fire=jnp.zeros(count, bool),
        )
        return orders, state

    return go


class _GoToFactory:
    """The human-like policy for the NumPy core's driver."""

    def __init__(self, area: int) -> None:
        self.area = area

    def __call__(self, sim_map: SimMap, stage: StageState, seed: int, team: int) -> Policy:
        raise NotImplementedError

    def batch(self, sim_map: SimMap, stage: StageState, seeds: Sequence[int], team: int) -> JaxTeamPolicy:
        return JaxTeamPolicy(_go_to(self.area), lambda players, _: jnp.zeros(players), jnp.float32(0), seeds)


class _StockHolding(StockDefenderFactory):
    """The stock defenders with one hold area."""

    def __init__(self, area: int) -> None:
        super().__init__()
        self.area = area

    def tables(self, sim_map: SimMap) -> StockTables:
        return _tables_holding(self.area)


def _hooks(backend: str, sim: SimMap, target: int, stock_fn: Any = None) -> list[Any]:
    if backend == "jax":
        stock = stock_fn if stock_fn is not None else stock_defenders(_tables_holding(target))
        teams = {
            HUMAN: JaxTeam(_go_to(target), lambda players: jnp.zeros(players), jnp.float32(0)),
            STOCK: JaxTeam(stock, stock_state, stock_params()),
        }
        return [JaxPolicies(sim, teams, [target])]
    return [PolicyDriver(sim, {HUMAN: _GoToFactory(target), STOCK: _StockHolding(target)})]


def _play(backend: str, sim: SimMap, target: int, *, seed: int = 5, stock_fn: Any = None) -> tuple[Any, bytes]:
    agents = [AgentSpec(team=HUMAN, routes=((SPAWN,),)), AgentSpec(team=STOCK, routes=((SPAWN,),))]
    batch = new_batch(
        backend,
        sim,
        agents,
        seed=seed,
        rounds=3,
        time_limit=8.0,
        ends_on_arrival=False,
        hooks=_hooks(backend, sim, target, stock_fn),
    )
    visited: list[np.ndarray[Any, Any]] = []
    while not batch.finished:
        batch.step()
        visited.append(np.asarray(batch.area_ids, dtype=np.int64))
    trace = np.stack(visited)
    return trace, dumps(batch.document()) + trace.tobytes()


def test_the_stock_defender_policy_is_a_stock_bot_and_others_are_human_like() -> None:
    tables = _tables_holding(1)
    assert movement_of(stock_defenders(tables)) == "stock_bot"
    assert movement_of(StockDefenderFactory()) == "stock_bot"
    assert movement_of(_go_to(1)) == "human"
    assert movement_of(_GoToFactory(1)) == "human"
    policies = stock_policies(apply_climbs(_climbs(), ClimbFeatures()), attackers=HUMAN, defenders=STOCK)
    assert policies.movements == {HUMAN: "human", STOCK: "stock_bot"}


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_human_like_agent_climbs_onto_a_surface_and_a_stock_defender_does_not(backend: str) -> None:
    sim = _climbs()
    surface = _surface(sim)
    played = apply_climbs(sim, ClimbFeatures(surfaces=True))
    trace, _ = _play(backend, played, surface)
    assert (trace[-1, :, 0] == surface).all()
    assert (trace[:, :, 1] == SPAWN).all()


@pytest.mark.parametrize("backend", BACKENDS)
def test_with_the_flags_off_a_stock_defender_walks_as_a_human_like_agent(backend: str) -> None:
    # On the map as built every edge is a stock bot's, so the class changes nothing: the stock defenders
    # play the same bytes as the same function in a wrapper that is not marked as a stock-bot policy.
    sim = _climbs()
    played = apply_climbs(sim, ClimbFeatures())
    stock = stock_defenders(_tables_holding(1))

    def unmarked(*args: Any) -> Any:
        return stock(*args)

    assert movement_of(unmarked) == "human"
    trace, as_stock = _play(backend, played, 1)
    assert (trace[-1, :, :] == 1).all()
    if backend == "jax":
        _, as_human = _play(backend, played, 1, stock_fn=unmarked)
        assert as_stock == as_human


@pytest.mark.parametrize("backend", BACKENDS)
def test_mixed_classes_play_the_same_bytes_for_the_same_seed(backend: str) -> None:
    sim = _climbs()
    played = apply_climbs(sim, ClimbFeatures(ladders=True, surfaces=True))
    surface = _surface(sim)
    assert _play(backend, played, surface, seed=9)[1] == _play(backend, played, surface, seed=9)[1]
