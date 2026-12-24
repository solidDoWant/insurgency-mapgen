"""Health per agent in both cores: blasts lower it, bullets still kill outright, spawns fill it, and the
array observations carry it."""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Final

import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.analyze.output import dumps
from mapgen.geometry.collision import CollisionMesh
from mapgen.sim import explosives, thrown
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.explosive_use import ExplosiveCommand, ExplosiveFeatures
from mapgen.sim.healthbit import HURT
from mapgen.sim.jaxbatch import JaxPolicies, JaxTeam
from mapgen.sim.jaxexplosives import BLAST_RISE, REST_HEIGHT, STAND_EYE_HEIGHT, JaxExplosives
from mapgen.sim.policy import TeamObservations, TeamOrders, TeamStep, team_observations
from tests.sim.jax_support import ATTACK, DEFEND, corridor_map
from tests.sim.support import BACKENDS, engagement, new_batch

NO_WALL = CollisionMesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=int))
FRAGS = ExplosiveFeatures(frag=True)
# The stock fuse of a frag (grenade_m67), in ticks of 0.1 s.
FRAG_FUSE = 40

# The frag that plays where no kit says which one is thrown.
USUAL_FRAG: Final = thrown.default_definitions()["frag"]


def _facts(damage: float) -> dict[str, dict[str, explosives.Fact]]:
    """The stock facts with the frag's `detonatedamage` set to `damage`."""
    facts = explosives.explosive_facts()
    frag = facts[USUAL_FRAG]
    return {**facts, USUAL_FRAG: {**frag, "damage": replace(frag["damage"], value=damage)}}


def _blasted(backend: str, damage: float, ticks: int, extra: tuple[Any, ...] = ()) -> tuple[Any, list[Any]]:
    """A batch of two rounds where the attacker throws three frags of `damage` at the defender, and each
    tick's health."""
    sim = corridor_map()
    tables = explosives.build_tables(sim, NO_WALL)
    commands = [ExplosiveCommand(r, 1 + 5 * i, 0, "frag", 6) for r in range(2) for i in range(3)]
    hook = JaxExplosives(tables, [{"frag": 3}, {}], commands, features=FRAGS, facts=_facts(damage))
    agents = [AgentSpec(ATTACK, ((1,),)), AgentSpec(DEFEND, ((6,),))]
    batch = new_batch(
        backend, sim, agents, seed=3, rounds=2, time_limit=30.0, hooks=(hook, *extra), ends_on_arrival=False
    )
    trace = []
    for _ in range(ticks):
        batch.step()
        trace.append(np.asarray(batch.health).astype(np.float64).round(3).tolist())
    return batch, trace


def _taken(damage: float) -> float:
    """What a standing player loses to a frag of `damage` at its feet. The game measures from 1 unit above the origin of
    the grenade, which lies 2 units up, to the eye, and the damage falls to 0 at the radius."""
    radius = explosives.explosive_facts()[USUAL_FRAG]["radius"].value
    return damage * (1.0 - (STAND_EYE_HEIGHT - REST_HEIGHT - BLAST_RISE) / radius)


def test_three_blasts_of_30_take_three_times_what_reaches_the_eye() -> None:
    _, trace = _blasted("jax", 30.0, FRAG_FUSE + 15)
    assert 27.3 < _taken(30.0) < 27.4
    assert trace[-1][0][1] == pytest.approx(100.0 - 3 * _taken(30.0), abs=0.01)


@pytest.mark.parametrize("backend", BACKENDS)
def test_the_same_seed_gives_the_same_health_bytes(backend: str) -> None:
    assert dumps({"health": _blasted(backend, 30.0, FRAG_FUSE + 15)[1]}) == dumps(
        {"health": _blasted(backend, 30.0, FRAG_FUSE + 15)[1]}
    )


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_bullet_still_kills_at_full_health_and_the_dead_have_no_health(backend: str) -> None:
    sim = corridor_map()
    agents = [AgentSpec(ATTACK, ((5,),)), AgentSpec(DEFEND, ((6,),))]
    guns = engagement(backend, ["rifle", "rifle"])
    batch = new_batch(backend, sim, agents, seed=2, rounds=4, time_limit=30.0, hooks=(guns,), ends_on_arrival=False)
    batch.run()
    alive, health = np.asarray(batch.alive), np.asarray(batch.health)
    assert (~alive).any(), "the duel kills someone"
    assert np.all(health[~alive] == 0.0)
    assert np.all(health[alive] == 100.0), "a bullet hit kills outright and never leaves a wound"


def _watch(obs: TeamObservations, state: Any, params: Any, key: Any) -> tuple[TeamOrders, Any]:
    count = obs.alive.shape[0]
    orders = TeamOrders(
        jnp.full(count, -1, jnp.int32),
        jnp.zeros(count, jnp.int32),
        jnp.full(count, -1, jnp.int32),
        jnp.zeros(count, bool),
    )
    return orders, obs.health


def test_the_jax_observations_carry_each_players_health() -> None:
    teams = {DEFEND: JaxTeam(_watch, lambda players: jnp.zeros(players, jnp.float32), jnp.float32(0))}
    batch, trace = _blasted("jax", 40.0, FRAG_FUSE + 3, extra=(JaxPolicies(corridor_map(), teams, [6]),))
    observed = np.asarray(batch.hook_state[1][f"state.{DEFEND}.0"])  # R x P
    assert trace[-1][0][1] == pytest.approx(100.0 - _taken(40.0), abs=0.01)
    assert observed[:, 0].tolist() == [HURT, HURT], "a hurt player reads the one hurt value, not its health"


def test_the_array_form_of_a_batch_step_carries_health() -> None:
    step = TeamStep(
        time=1.0,
        players=(1,),
        active=np.array([True]),
        alive=np.array([[True]]),
        positions=np.zeros((1, 2, 3)),
        nav_area=np.array([[6]]),
        enemies=np.zeros((1, 1, 2), dtype=bool),
        objective_index=np.array([-1]),
        objective_position=np.zeros((1, 3)),
        captured_fraction=np.zeros(1),
        contested=np.zeros(1, dtype=bool),
        counterattack=np.zeros(1, dtype=bool),
        health=np.array([[60.0]]),
    )
    health = team_observations(step).health
    assert health is not None
    assert health.tolist() == [[60.0]]
