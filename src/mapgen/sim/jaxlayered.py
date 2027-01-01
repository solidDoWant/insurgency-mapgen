"""The layered policy as pure JAX functions: the scripted team commander, the level-1 skills and level 0.

`mapgen.sim.layered` plays the commander's orders through `SkillBrain`; these are the same policies as
functions `(TeamObservations, state, params, key) -> (TeamOrders, state)` that `jax.vmap` plays over rounds
and the JAX core calls inside its loop (`mapgen.sim.jaxbatch.JaxPolicies`). The commanders are those of
`mapgen.sim.jaxscripted`, the skills are `mapgen.sim.jaxskills` and the motor control is
`mapgen.sim.jaxmotor.command`. A route becomes a `FOLLOW_ROUTE` goal, a hold becomes "hold an angle" toward
the objective and a counterattack is a move to the objective.

The params of a team are a `LayeredParams` pytree: the commander's numbers and the skills' numbers. Arrays of
the same shapes from a checkpoint replace them with no change to the code.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim._jaxmotor_kinematics import IntentArrays, command, scripted_command
from mapgen.sim.jaxscripted import (
    AttackState,
    AttackTables,
    DefendTables,
    JaxScriptedParams,
    JaxTeamPolicy,
    PolicyFn,
    attack_commander,
    attack_state,
    attack_tables,
    defend_commander,
    defend_state,
    defend_tables,
    jax_params,
    reset_dead_attackers,
)
from mapgen.sim.jaxskills import (
    FOLLOW_ROUTE,
    HOLD_ANGLE,
    MOVE_TO,
    NO_GOAL,
    Goals,
    JaxSkillParams,
    SkillState,
    jax_skill_params,
    no_goals,
    skill_state,
    skills,
)
from mapgen.sim.map import SimMap
from mapgen.sim.policy import Policy, StageState, TeamObservations
from mapgen.sim.routes import DEFAULT_PARAMS, RouteBook, ScriptedParams
from mapgen.sim.skill_params import SkillParams

if TYPE_CHECKING:
    from mapgen.sim.jaxbatch import JaxPolicies

IntentFn = Callable[[TeamObservations, Any, Any, jax.Array], tuple[IntentArrays, Any]]


class LayeredParams(NamedTuple):
    """A team's params: what the commander reads and what the skills read."""

    commander: JaxScriptedParams
    skills: JaxSkillParams


def layered_params(commander: ScriptedParams = DEFAULT_PARAMS, skill: SkillParams | None = None) -> LayeredParams:
    return LayeredParams(jax_params(commander), jax_skill_params(skill or SkillParams()))


class LayeredState(NamedTuple):
    """The commander's state and the skills' state."""

    commander: Any
    skills: SkillState


def _stage(obs: TeamObservations) -> jax.Array:
    return jnp.where(obs.objective_index >= 0, obs.objective_index, 0)


def orders_of(intent_fn: IntentFn, *, requests: bool = False) -> PolicyFn:
    """The policy that gives level 0's commands (`mapgen.sim.jaxmotor.command`) for an intent policy's intents;
    `requests` carries its reload and throw intents."""

    def act(obs: TeamObservations, state: Any, params: Any, key: jax.Array) -> tuple[Any, Any]:
        intents, new = intent_fn(obs, state, params, key)
        return command(intents, requests=True) if requests else scripted_command(intents, obs), new

    return act


def layered_attackers(tables: AttackTables) -> PolicyFn:
    """The layered attackers' policy on a map's routes."""
    return functools.partial(_layered_attack, tables)


def layered_defenders(tables: DefendTables, looks: Any) -> PolicyFn:
    """The layered defenders' policy on a map's hold positions; `looks` (S x 3) is each stage's objective position."""
    return functools.partial(_layered_defend, (tables, looks))


def layered_attacker_intents(tables: AttackTables) -> IntentFn:
    """The layered attackers on a map's routes, giving the level-1 intents."""
    return functools.partial(_layered_attack_intents, tables)


def layered_defender_intents(tables: DefendTables, looks: Any) -> IntentFn:
    """The layered defenders on a map's hold positions, giving the level-1 intents."""
    return functools.partial(_layered_defend_intents, (tables, looks))


def armed_intents(intent_fn: IntentFn) -> IntentFn:
    """The intents of a scripted team with the order for the gun that it takes in a fight, by the rule that
    `scripted_command` has for its commands: a puppet's level 0 plays the intents and never sees the commands."""

    def act(obs: TeamObservations, state: Any, params: Any, key: jax.Array) -> tuple[IntentArrays, Any]:
        intents, new = intent_fn(obs, state, params, key)
        if obs.best_gun is None:
            return intents, new
        return intents._replace(switch_to=scripted_command(intents, obs).switch_to), new

    return act


def _layered_attack(
    tables: AttackTables, obs: TeamObservations, state: LayeredState, params: LayeredParams, key: jax.Array
) -> tuple[Any, LayeredState]:
    intents, new = _layered_attack_intents(tables, obs, state, params, key)
    return scripted_command(intents, obs), new


def _layered_defend(
    bound: tuple[DefendTables, Any], obs: TeamObservations, state: LayeredState, params: LayeredParams, key: jax.Array
) -> tuple[Any, LayeredState]:
    intents, new = _layered_defend_intents(bound, obs, state, params, key)
    return scripted_command(intents, obs), new


def _layered_attack_intents(
    tables: AttackTables, obs: TeamObservations, state: LayeredState, params: LayeredParams, key: jax.Array
) -> tuple[IntentArrays, LayeredState]:
    width = tables.waypoints.shape[2]
    commander_key, skill_key = jax.random.split(key)
    players = obs.alive.shape[0]
    live = obs.alive & obs.active
    before: AttackState = reset_dead_attackers(obs, state.commander)
    decided = attack_commander(tables, obs, before, params.commander, commander_key)
    stage = jnp.maximum(decided.stage_of, 0)
    route = jnp.maximum(decided.route, 0)
    has_route = live & (decided.route >= 0) & (decided.stage_of >= 0)
    count = jnp.where(has_route, tables.lengths[stage, route], 0)
    row = jnp.where(has_route[:, None], tables.waypoints[stage, route], -1)
    goals = no_goals(players, width)._replace(
        kind=jnp.where(live, FOLLOW_ROUTE, NO_GOAL).astype(jnp.int32),
        waypoints=row.astype(jnp.int32),
        count=count.astype(jnp.int32),
        depart_at=decided.depart_at,
    )
    intents, skill = skills(obs, goals, state.skills, params.skills, skill_key)
    new_commander = before._replace(
        stage=decided.stage_of, route=decided.route, depart_at=decided.depart_at, group_route=decided.group_route
    )
    return intents, LayeredState(new_commander, skill)


def _layered_defend_intents(
    bound: tuple[DefendTables, Any], obs: TeamObservations, state: LayeredState, params: LayeredParams, key: jax.Array
) -> tuple[IntentArrays, LayeredState]:
    tables, looks = bound
    commander_key, skill_key = jax.random.split(key)
    players = obs.alive.shape[0]
    decided = defend_commander(tables, obs, state.commander, params.commander, commander_key)
    stage = _stage(obs)
    own = obs.positions[obs.players]
    look = jnp.where(jnp.isnan(looks[stage][0]), own, jnp.broadcast_to(looks[stage], own.shape))
    kind = jnp.where(decided.counter, MOVE_TO, jnp.where(decided.holding, HOLD_ANGLE, NO_GOAL))
    goals: Goals = no_goals(players, 1)._replace(
        kind=kind.astype(jnp.int32), area=decided.area, point=look.astype(jnp.float32)
    )
    intents, skill = skills(obs, goals, state.skills, params.skills, skill_key)
    return intents, LayeredState(decided.state, skill)


def layered_policies(
    sim_map: SimMap,
    *,
    attackers: int,
    defenders: int,
    agents: int,
    attack: ScriptedParams = DEFAULT_PARAMS,
    defend: ScriptedParams = DEFAULT_PARAMS,
    attack_skills: SkillParams | None = None,
    defend_skills: SkillParams | None = None,
) -> JaxPolicies:
    """The layered attackers and defenders as the JAX core's policy hook, with a walk to every area they name.

    `agents` is the number of agents in the batch.
    """
    # Imported here: only the old match needs them, and the live puppets must not load it.
    from mapgen.sim.jaxbatch import JaxPolicies, JaxTeam  # noqa: PLC0415

    attack_table = attack_tables(sim_map, RouteBook(attack))
    defend_table = defend_tables(sim_map, defend)
    named = np.concatenate(
        [np.asarray(t).ravel() for t in (attack_table.waypoints, defend_table.holds, defend_table.objective)]
    )
    stages = len(sim_map.stages)
    looks = jnp.asarray(
        [st.objective.position if st.objective is not None else (np.nan, np.nan, np.nan) for st in sim_map.stages]
        or [(np.nan, np.nan, np.nan)],
        jnp.float32,
    )
    width = attack_table.waypoints.shape[2]

    def attack_init(players: int) -> LayeredState:
        return LayeredState(attack_state(players, stages), skill_state(players, agents, width))

    def defend_init(players: int) -> LayeredState:
        return LayeredState(defend_state(players), skill_state(players, agents, 1))

    teams = {
        attackers: JaxTeam(layered_attackers(attack_table), attack_init, layered_params(attack, attack_skills)),
        defenders: JaxTeam(layered_defenders(defend_table, looks), defend_init, layered_params(defend, defend_skills)),
    }
    return JaxPolicies(sim_map, teams, sorted({int(a) for a in named if a >= 0}))


class JaxLayeredAttackerFactory:
    """The JAX layered attackers in batch form, giving their intents as well as their commands."""

    def __init__(self, params: ScriptedParams = DEFAULT_PARAMS, skills: SkillParams | None = None) -> None:
        self.book = RouteBook(params)
        self.params = params
        self.skills = skills or SkillParams()

    def __call__(self, sim_map: SimMap, stage: StageState, seed: int, team: int) -> Policy:
        raise NotImplementedError("the JAX policies play one round as a batch of one")

    def batch(self, sim_map: SimMap, stage: StageState, seeds: Sequence[int], team: int) -> JaxTeamPolicy:
        tables = attack_tables(sim_map, self.book)
        stages, width = len(sim_map.stages), tables.waypoints.shape[2]

        def init(players: int, agents: int) -> LayeredState:
            return LayeredState(attack_state(players, stages), skill_state(players, agents, width))

        return JaxTeamPolicy(
            armed_intents(layered_attacker_intents(tables)),
            init,
            layered_params(self.params, self.skills),
            seeds,
            intents=True,
        )


__all__ = [
    "IntentFn",
    "JaxLayeredAttackerFactory",
    "LayeredParams",
    "LayeredState",
    "layered_attacker_intents",
    "layered_attackers",
    "layered_defender_intents",
    "layered_defenders",
    "layered_params",
    "layered_policies",
    "orders_of",
]
