"""Each team walks the graph of its movement class, which its policy decides, on the JAX core."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.analyze.output import dumps
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.botpath import nav_areas_under
from mapgen.sim.climbs import ClimbFeatures, apply_climbs, movement_of, stock_bot_policy
from mapgen.sim.jaxbatch import JaxPolicies, JaxTeam
from mapgen.sim.jaxscripted import JaxTeamPolicy
from mapgen.sim.jaxstock import (
    Places,
    StockDefenderFactory,
    StockTables,
    stock_defenders,
    stock_params,
    stock_policies,
    stock_state,
)
from mapgen.sim.map import SimMap
from mapgen.sim.policy import Policy, StageState, TeamObservations, TeamOrders
from tests.sim.support import BACKENDS, new_batch, on_motor
from tests.sim.test_climbs import _climbs

HUMAN, STOCK = 2, 3
# Both teams spawn in room 3, two rooms from room 1, whose ledge only a jump reaches.
SPAWN = 3


def _surface(sim: SimMap) -> int:
    (surface,) = sim.climb_areas
    return surface.id


def _blind(sim: SimMap) -> SimMap:
    """No room sees another, so that no stock bot stops for an enemy."""
    blind = np.zeros_like(sim.visibility)
    return replace(sim, visibility=blind, ray_visibility=blind)


def _tables_holding(area: int) -> StockTables:
    """Stock-defender tables with the one place `area`: the bot (agent 1) guards it in the first seconds."""
    place = Places(jnp.asarray([[area]], jnp.int32), jnp.ones((1, 1), jnp.float32), jnp.ones(1, jnp.float32))
    return StockTables(
        spots=place,
        holds=place,
        guards=place,
        zone_areas=place,
        around=place,
        objective=jnp.zeros((1, 3), jnp.float32),
        zone=jnp.asarray([[[np.inf, np.inf, -np.inf, -np.inf]]], jnp.float32),
        reach=jnp.asarray([area], jnp.int32),
        ids=jnp.asarray([area], jnp.int32),
        centers=jnp.zeros((1, 3), jnp.float32),
        floors=jnp.zeros((1, 8), jnp.float32),
        cover=jnp.full((1, 1), -1, jnp.int32),
        retreat=jnp.full((1, 1), -1, jnp.int32),
        sees=jnp.full((1, 1), 0x80, jnp.uint8),
        throws=jnp.full((1, 1), 0x80, jnp.uint8),
        spot_counts=jnp.zeros(1, jnp.int32),
        covers=jnp.zeros(1, jnp.uint8),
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
    """The human-like policy as a factory."""

    def __init__(self, area: int) -> None:
        self.area = area

    def __call__(self, sim_map: SimMap, stage: StageState, seed: int, team: int) -> Policy:
        raise NotImplementedError

    def batch(self, sim_map: SimMap, stage: StageState, seeds: Sequence[int], team: int) -> JaxTeamPolicy:
        return JaxTeamPolicy(_go_to(self.area), lambda players, _: jnp.zeros(players), jnp.float32(0), seeds)


def _hooks(backend: str, sim: SimMap, target: int, stock_fn: Any = None) -> list[Any]:
    assert backend == "jax"
    stock = stock_fn if stock_fn is not None else stock_defenders(_tables_holding(target))
    teams = {
        HUMAN: JaxTeam(_go_to(target), jnp.zeros, jnp.float32(0)),
        STOCK: JaxTeam(stock, stock_state, stock_params()),
    }
    return [on_motor(JaxPolicies(sim, teams, [target]), (HUMAN, STOCK))]


def _play(
    backend: str,
    sim: SimMap,
    target: int,
    *,
    seed: int = 5,
    stock_fn: Any = None,
    human_at: int = SPAWN,
    stock_at: int = SPAWN,
) -> tuple[Any, bytes]:
    agents = [AgentSpec(team=HUMAN, routes=((human_at,),)), AgentSpec(team=STOCK, routes=((stock_at,),))]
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
    # The surface stands in area 2, and the map export links a surface from the areas next to it. The walk goes there.
    link = next(e for e in sim.climb_edges if e.target == surface)
    sim = replace(sim, climb_edges=(*sim.climb_edges, replace(link, source=2)))
    played = _blind(apply_climbs(sim, ClimbFeatures(surfaces=True)))
    trace, _ = _play(backend, played, surface, human_at=1)
    assert (trace[-1, :, 0] == surface).all()
    # The game's bot walks to the nav area that the place is in, and stays below.
    assert (trace[-1, :, 1] == 2).all()
    assert (trace[:, :, 1] != surface).all()


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_stock_bot_on_a_surface_outside_the_nav_walks_away_from_it(backend: str) -> None:
    # It stepped or was pushed onto it. The game's bot starts its path at the nearest area of the nav.
    sim = _climbs()
    surface = _surface(sim)
    played = _blind(apply_climbs(sim, ClimbFeatures(surfaces=True)))
    # The human-like agent starts at the goal of both, away from the other.
    trace, _ = _play(backend, played, SPAWN, stock_at=surface)
    assert (trace[0, :, 1] == surface).all()
    assert (trace[-1, :, 1] == SPAWN).all()


def test_the_nav_area_of_a_surface_is_the_one_under_it() -> None:
    sim = _climbs()
    played = apply_climbs(sim, ClimbFeatures(surfaces=True))
    under = nav_areas_under(played)
    assert [played.areas[i].id for i in under] == [a.id for a in sim.areas] + [2]
    assert nav_areas_under(sim).tolist() == list(range(len(sim.areas)))


@pytest.mark.parametrize("backend", BACKENDS)
def test_with_the_flags_off_a_stock_defender_walks_as_a_human_like_agent(backend: str) -> None:
    # On the map as built every edge is a stock bot's, so the class changes nothing: the stock defenders
    # play the same bytes as the same function that is not marked as a stock-bot policy. Neither gets what only a
    # stock bot has: the facts, the aim error, the sprint rule, the turns of its head and the fire at a place. The
    # attacker stands in the defender's goal and no room sees another, because the two classes turn to a lost enemy by
    # different rules, and a bot that looks aside walks slower.
    played = _blind(apply_climbs(_climbs(), ClimbFeatures()))
    stock = stock_defenders(_tables_holding(1))

    def unmarked(obs: Any, *rest: Any) -> Any:
        orders, state = stock(obs._replace(stock=None, enemies=jnp.zeros_like(obs.enemies)), *rest)
        return orders._replace(
            aim_error=None,
            aim_path=None,
            hip=None,
            turn_rate=None,
            hurry_over=None,
            route_kind=None,
            view_kick=None,
            look=None,
            suppress_at=None,
        ), state

    @stock_bot_policy
    def marked(*args: Any) -> Any:
        return unmarked(*args)

    assert (movement_of(unmarked), movement_of(marked)) == ("human", "stock_bot")
    trace, as_stock = _play(backend, played, 1, stock_fn=marked, human_at=1)
    assert (trace[0, :, 1] == SPAWN).all()
    assert (trace[-1, :, :] == 1).all()
    _, as_human = _play(backend, played, 1, stock_fn=unmarked, human_at=1)
    assert as_stock == as_human


@pytest.mark.parametrize("backend", BACKENDS)
def test_mixed_classes_play_the_same_bytes_for_the_same_seed(backend: str) -> None:
    sim = _climbs()
    played = apply_climbs(sim, ClimbFeatures(ladders=True, surfaces=True))
    surface = _surface(sim)
    assert _play(backend, played, surface, seed=9)[1] == _play(backend, played, surface, seed=9)[1]
