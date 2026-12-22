"""The scripted policies as pure JAX functions.

JAX draws other random numbers than NumPy, so the JAX policies play other rounds than the Python classes
from the same seed. Where draws matter, the rates they produce match the Python classes' within three standard
errors.
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

import jax
import numpy as np

from mapgen.analyze.output import dumps
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.commander import DefendCommander, HoldArea
from mapgen.sim.jaxbatch import JaxBatch, JaxCheckpointRules, JaxEngagement
from mapgen.sim.jaxplay import ATTACK as JAX_ATTACK
from mapgen.sim.jaxplay import DEFEND as JAX_DEFEND
from mapgen.sim.jaxplay import play
from mapgen.sim.jaxscripted import (
    attack_state,
    attack_tables,
    defend_state,
    defend_tables,
    jax_params,
    round_keys,
    scripted_attackers,
    scripted_defenders,
    scripted_policies,
)
from mapgen.sim.map import SimArea, SimEdge, SimMap, visibility_matrix
from mapgen.sim.policy import STANCES, ObjectiveState, TeamStep, team_observations
from mapgen.sim.routes import RouteBook
from mapgen.sim.scripted import (
    BatchAttackers,
    BatchDefenders,
    ScriptedParams,
    stage_routes,
)
from tests.sim.support import with_rays_like_nav
from tests.sim.test_policy_levels import MAPS, PARAMS, SETTINGS, SIDE, _observation
from tests.sim.test_scripted import ATTACK, DEFEND, two_route_map

# Waits that end between two decision steps: on a step, float64 and float32 times can round either way.
NO_DRAW = ScriptedParams(spread=0.0, reaction=0.35, calm_seconds=3.05, spacing_seconds=2.05, rotate_seconds=5.0)
ROUNDS = 2000


def _play(sim: SimMap, *, rounds: int, limit: float, first: int = 0) -> Any:
    """Six against six on a map, the JAX scripted policies on the JAX core."""
    return play(
        sim,
        lambda agents: scripted_policies(sim, attackers=JAX_ATTACK, defenders=JAX_DEFEND, attack=PARAMS, defend=PARAMS),
        attackers=SIDE,
        defenders=SIDE,
        seed=11,
        rounds=rounds,
        first_round=first,
        time_limit=limit,
    ).batch


def test_a_round_plays_the_same_in_a_batch_of_one_and_of_a_thousand() -> None:
    sim = MAPS["open_two_routes"]()
    whole = _play(sim, rounds=32, limit=8.0)
    rounds = whole.document()["rounds"]
    assert isinstance(rounds, list)
    for r in (0, 17, 31):
        single = _play(sim, rounds=1, limit=8.0, first=r).document()["rounds"]
        assert isinstance(single, list)
        assert dumps(single[0]) == dumps(rounds[r])


# The rate tests feed both forms the same observations of many rounds, each round with its own seed.


def _step(time: float, players: tuple[int, ...], agents: int, area: int, enemy: int | None = None) -> TeamStep:
    count = len(players)
    enemies = np.zeros((ROUNDS, count, agents), dtype=np.bool_)
    if enemy is not None:
        enemies[:, :, enemy] = True
    positions = np.zeros((ROUNDS, agents, 3))
    positions[:, :, 0] = np.arange(agents) * 10.0
    return TeamStep(
        time=time,
        players=players,
        active=np.ones(ROUNDS, dtype=np.bool_),
        alive=np.ones((ROUNDS, count), dtype=np.bool_),
        positions=positions,
        nav_area=np.full((ROUNDS, count), area, dtype=np.int64),
        enemies=enemies,
        objective_index=np.zeros(ROUNDS, dtype=np.int64),
        objective_position=np.tile([450.0, 100.0, 0.0], (ROUNDS, 1)),
        captured_fraction=np.zeros(ROUNDS),
        contested=np.zeros(ROUNDS, dtype=np.bool_),
        counterattack=np.zeros(ROUNDS, dtype=np.bool_),
    )


def _seeds() -> list[int]:
    return [2**40 + 7919 * r for r in range(ROUNDS)]


def _call(fn: Any, state: Any, params: ScriptedParams, step: TeamStep, number: int) -> tuple[Any, Any]:
    keys = jax.vmap(jax.random.fold_in, in_axes=(0, None))(round_keys(_seeds()), number)
    out: tuple[Any, Any] = jax.jit(jax.vmap(fn, in_axes=(0, 0, None, 0)))(
        team_observations(step), state, jax_params(params), keys
    )
    return out


def _batched(state: Any) -> Any:
    return jax.tree_util.tree_map(lambda leaf: np.broadcast_to(leaf, (ROUNDS, *leaf.shape)), state)


def _same_rate(python: np.ndarray[Any, Any], port: np.ndarray[Any, Any]) -> None:
    """The two samples' means differ by no more than three standard errors of their difference."""
    a, b = python.astype(np.float64), port.astype(np.float64)
    error = math.sqrt(a.var() / a.size + b.var() / b.size)
    assert error > 0
    assert abs(a.mean() - b.mean()) <= 3 * error, (a.mean(), b.mean(), error)


ATTACKERS = (0, 1, 2, 3, 4, 5)


def test_groups_pick_their_routes_at_the_python_rates() -> None:
    sim = two_route_map()
    params = ScriptedParams(spread=0.7)
    assert len(stage_routes(sim, 0)) == 2
    python = BatchAttackers(sim, RouteBook(params), _seeds())
    step = _step(0.0, ATTACKERS, 8, 1)
    python.act_batch(step)
    fn = scripted_attackers(attack_tables(sim, RouteBook(params)))
    _, state = _call(fn, _batched(attack_state(6, 1)), params, step, 0)
    # One sample per group of three: its first member's route.
    python_routes = python.commander.route[:, ::3]
    port_routes = np.asarray(state.route)[:, ::3]
    assert set(np.unique(port_routes).tolist()) == {0, 1}
    _same_rate(python_routes == 1, port_routes == 1)


def test_engaged_attackers_keep_walking_at_the_python_aggression_rate() -> None:
    sim = two_route_map()
    params = ScriptedParams(aggression=0.6, reaction=0.3)
    python = BatchAttackers(sim, RouteBook(params), _seeds())
    fn = scripted_attackers(attack_tables(sim, RouteBook(params)))
    state = _batched(attack_state(6, 1))
    for number, time in ((0, 0.0), (5, 0.5)):
        step = _step(time, ATTACKERS, 8, 1, enemy=7)
        commands = python.act_batch(step)
        orders, state = _call(fn, state, params, step, number)
    crouch = STANCES.index("crouch")
    _same_rate(commands.stance == crouch, np.asarray(orders.stance) == crouch)


DEFENDERS = (6, 7)


def test_defenders_hold_within_the_radius_and_pick_and_rotate_at_the_python_rates() -> None:
    sim = two_route_map()
    params = ScriptedParams(hold_radius=150.0, rotate_seconds=25.0)
    tables = defend_tables(sim, params)
    holds = np.asarray(tables.holds)[0, : int(tables.counts[0])].tolist()
    assert len(holds) > 1
    centres = {a.id: a.center for a in sim.areas}
    assert all(math.dist(centres[h], (450.0, 100.0, 0.0)) <= 150.0 for h in holds)
    python = BatchDefenders(sim, _seeds(), params)
    step = _step(0.0, DEFENDERS, 8, 8)
    commands = python.act_batch(step)
    orders, state = _call(scripted_defenders(tables), _batched(defend_state(2)), params, step, 0)
    moves = np.asarray(orders.move_area)
    assert set(np.unique(moves).tolist()) == set(holds)
    for h in holds:
        _same_rate(commands.move_area == h, moves == h)
    _same_rate(python.commander.next_move, np.asarray(state.next_move))


def test_a_defender_leaves_the_last_stages_hold_as_soon_as_the_stage_changes() -> None:
    base = two_route_map()
    stage = base.stages[0]
    assert stage.objective is not None
    # A second stage whose objective is the attackers' end of the map: no hold position is shared.
    second = replace(stage, index=1, objective=replace(stage.objective, position=(50.0, 100.0, 0.0), nav_areas=(1,)))
    sim = replace(base, stages=(stage, second))
    params = ScriptedParams(hold_radius=50.0, rotate_seconds=25.0)
    first = _step(0.0, DEFENDERS, 8, 8)
    # One decision step later, far inside the rotation time.
    later = replace(_step(0.1, DEFENDERS, 8, 8), objective_index=np.ones(ROUNDS, dtype=np.int64))

    fn = scripted_defenders(defend_tables(sim, params))
    orders, state = _call(fn, _batched(defend_state(2)), params, first, 0)
    assert set(np.unique(np.asarray(orders.move_area)).tolist()) == {8}
    orders, _ = _call(fn, state, params, later, 1)
    assert set(np.unique(np.asarray(orders.move_area)).tolist()) == {1}

    batch = BatchDefenders(sim, _seeds(), params)
    assert set(np.unique(batch.act_batch(first).move_area).tolist()) == {8}
    assert set(np.unique(batch.act_batch(later).move_area).tolist()) == {1}

    commander = DefendCommander(sim, params, np.random.default_rng(1))
    assert commander.order(_observation(6, 0.0, 8)).goal == HoldArea(8)
    moved = replace(_observation(6, 0.1, 8), objective=ObjectiveState(1, (50.0, 100.0, 0.0), 0.0, False))
    assert commander.order(moved).goal == HoldArea(1)


def zone_pair_map() -> SimMap:
    """`two_route_map` with a second objective area, 9, behind area 8, and sight only within an area."""
    base = two_route_map()
    stage = base.stages[0]
    assert stage.objective is not None
    area = SimArea(
        9,
        (550.0, 100.0, 0.0),
        0,
        ((500.0, 0.0, 0.0), (600.0, 0.0, 0.0), (600.0, 200.0, 0.0), (500.0, 200.0, 0.0)),
        None,
    )
    edges = base.edges + tuple(SimEdge(s, t, 100.0, 100 / 220, "walk") for s, t in ((8, 9), (9, 8)))
    areas = tuple(sorted((*base.areas, area), key=lambda a: a.id))
    objective = replace(stage.objective, position=(550.0, 100.0, 0.0), nav_areas=(8, 9))
    stages = (replace(stage, objective=objective),)
    return with_rays_like_nav(
        SimMap(
            base.map_name,
            base.attacking_team,
            areas,
            edges,
            visibility_matrix([a.id for a in areas], {8: [8], 9: [9]}),
            stages,
        )
    )


def test_attackers_sweep_the_objective_for_a_defender_who_stops_the_capture_out_of_sight() -> None:
    sim = zone_pair_map()
    params = replace(NO_DRAW, hold_radius=1.0, spread=0.0)
    agents = [AgentSpec(ATTACK, ((1,),)) for _ in range(4)] + [AgentSpec(DEFEND, ((9,),)) for _ in range(2)]
    rules = JaxCheckpointRules(sim, SETTINGS)
    batch = JaxBatch(
        sim,
        agents,
        seed=5,
        rounds=2,
        time_limit=240.0,
        hooks=(
            scripted_policies(sim, attackers=ATTACK, defenders=DEFEND, attack=params, defend=params),
            JaxEngagement(["rifle"] * len(agents)),
            rules,
        ),
        ends_on_arrival=False,
    )
    batch.run()
    assert not np.isnan(np.asarray(batch.hook_state[2]["stage_done"])).any()
