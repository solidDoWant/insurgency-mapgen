"""The scripted policies as pure JAX functions.

JAX draws other random numbers than NumPy, so the JAX policies play other rounds than the Python classes
from the same seed. Where no draw changes anything they give the same commands; where draws matter, the
rates they produce match the Python classes' within three standard errors. The rounds in
`tests/fixtures/sim_rounds/jax/` were recorded from the JAX policies and are their determinism reference:
`python -m tests.sim.test_jax_scripted` records them again.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import replace
from pathlib import Path
from typing import Any

import jax
import numpy as np
import pytest

from mapgen.analyze.output import dumps
from mapgen.sim.checkpoint import CheckpointRules
from mapgen.sim.core import AgentSpec, Batch
from mapgen.sim.drive import PolicyDriver
from mapgen.sim.engagement import Engagement
from mapgen.sim.jaxscripted import (
    JaxScriptedAttackerFactory,
    JaxScriptedDefenderFactory,
    attack_state,
    attack_tables,
    defend_state,
    defend_tables,
    jax_params,
    round_keys,
    scripted_attackers,
    scripted_defenders,
)
from mapgen.sim.map import SimArea, SimEdge, SimMap, SimObjective, SimStage, SimZone, visibility_matrix
from mapgen.sim.policy import STANCES, TeamCommands, TeamPolicy, TeamStep, team_observations
from mapgen.sim.routes import RouteBook
from mapgen.sim.scripted import (
    BatchAttackers,
    BatchDefenders,
    ScriptedAttackerFactory,
    ScriptedDefenderFactory,
    ScriptedParams,
    stage_routes,
)
from tests.sim.support import OPEN_AIR, with_rays_like_nav
from tests.sim.test_policy_levels import MAPS, PARAMS, SETTINGS, SIDE
from tests.sim.test_scripted import ATTACK, DEFEND, _area, two_route_map

RECORDED = Path(__file__).parents[1] / "fixtures" / "sim_rounds" / "jax"
# Waits that end between two decision steps: on a step, float64 and float32 times can round either way.
NO_DRAW = ScriptedParams(spread=0.0, reaction=0.35, calm_seconds=3.05, spacing_seconds=2.05, rotate_seconds=5.0)
ROUNDS = 2000


class _Digest:
    """Wraps a factory's batch form and hashes every command its policies give, in call order."""

    def __init__(self, inner: Any, digest: Any) -> None:
        self.inner, self.digest = inner, digest

    def __call__(self, *args: Any) -> Any:
        raise NotImplementedError

    def batch(self, *args: Any) -> TeamPolicy:
        policy, digest = self.inner.batch(*args), self.digest

        class _Recording:
            def act_batch(self, step: TeamStep) -> TeamCommands:
                commands: TeamCommands = policy.act_batch(step)
                for array in (commands.move_area, commands.stance, commands.aim_agent, commands.fire):
                    digest.update(np.ascontiguousarray(array, dtype=np.int64).tobytes())
                return commands

        return _Recording()


def _play(sim: SimMap, attack: Any, defend: Any, *, rounds: int = 12, limit: float = 240.0, first: int = 0) -> Any:
    """Six against six on a map: the batch, the rules and the SHA-256 of every command given."""
    stage = sim.stages[0]
    assert stage.attacker_spawn is not None
    assert stage.defender_spawn is not None
    a_areas, d_areas = stage.attacker_spawn.nav_areas, stage.defender_spawn.nav_areas
    agents = [AgentSpec(ATTACK, ((a_areas[i % len(a_areas)],),)) for i in range(SIDE)] + [
        AgentSpec(DEFEND, ((d_areas[i % len(d_areas)],),)) for i in range(SIDE)
    ]
    rules = CheckpointRules(sim, SETTINGS)
    digest = hashlib.sha256()
    factories: dict[int, Any] = {ATTACK: _Digest(attack, digest), DEFEND: _Digest(defend, digest)}
    batch = Batch(
        sim,
        agents,
        seed=11,
        rounds=rounds,
        first_round=first,
        time_limit=limit,
        hooks=(PolicyDriver(sim, factories, rules), Engagement(["rifle"] * (2 * SIDE)), rules),
        ends_on_arrival=False,
        mesh=OPEN_AIR,
    )
    batch.run()
    return batch, rules, digest.hexdigest()


def _rounds_bytes(batch: Batch, rules: CheckpointRules) -> bytes:
    done = [[None if np.isnan(t) else float(t) for t in row] for row in rules.stage_done]
    return dumps({"batch": batch.document(), "outcome": rules.outcome.tolist(), "stage_done": done})


def play_jax(name: str) -> tuple[bytes, str]:
    batch, rules, digest = _play(MAPS[name](), JaxScriptedAttackerFactory(PARAMS), JaxScriptedDefenderFactory(PARAMS))
    return _rounds_bytes(batch, rules), digest


@pytest.mark.parametrize("aggression", [0.0, 1.0])
@pytest.mark.parametrize("name", sorted(MAPS))
def test_with_no_draw_that_matters_the_jax_policies_give_the_python_commands(name: str, aggression: float) -> None:
    sim = MAPS[name]()
    params = replace(NO_DRAW, aggression=aggression)
    # One hold position per stage, so a defender's pick of one is no draw.
    holds = defend_tables(sim, replace(params, hold_radius=1.0)).counts
    assert set(np.asarray(holds).tolist()) == {1}
    params = replace(params, hold_radius=1.0)
    python = _play(sim, ScriptedAttackerFactory(params), ScriptedDefenderFactory(params), rounds=2, limit=60.0)
    port = _play(sim, JaxScriptedAttackerFactory(params), JaxScriptedDefenderFactory(params), rounds=2, limit=60.0)
    assert _rounds_bytes(*port[:2]) == _rounds_bytes(*python[:2])
    assert port[2] == python[2]


@pytest.mark.parametrize("name", sorted(MAPS))
def test_the_jax_policies_play_their_recorded_rounds_and_repeat_their_bytes(name: str) -> None:
    # The recording is an earlier run of the same seed, so matching it is the run-twice check too.
    first = play_jax(name)
    assert first[0] == (RECORDED / f"{name}.json").read_bytes()
    assert first[1] == json.loads((RECORDED / f"{name}.commands.json").read_bytes())["batch"]


def test_a_round_plays_the_same_in_a_batch_of_one_and_of_a_thousand() -> None:
    sim = MAPS["open_two_routes"]()
    whole, _, _ = _play(
        sim, JaxScriptedAttackerFactory(PARAMS), JaxScriptedDefenderFactory(PARAMS), rounds=32, limit=8.0
    )
    rounds = whole.document()["rounds"]
    assert isinstance(rounds, list)
    for r in (0, 17, 31):
        alone, _, _ = _play(
            sim, JaxScriptedAttackerFactory(PARAMS), JaxScriptedDefenderFactory(PARAMS), rounds=1, limit=8.0, first=r
        )
        single = alone.document()["rounds"]
        assert isinstance(single, list)
        assert dumps(single[0]) == dumps(rounds[r])
        assert alone.positions[0].tobytes() == whole.positions[r].tobytes()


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
    _, state = _call(fn, _batched(attack_state(6, 1, 1)), params, step, 0)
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
    state = _batched(attack_state(6, 1, 1))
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


def _record() -> None:
    RECORDED.mkdir(parents=True, exist_ok=True)
    for name in sorted(MAPS):
        rounds, digest = play_jax(name)
        (RECORDED / f"{name}.json").write_bytes(rounds)
        (RECORDED / f"{name}.commands.json").write_bytes(dumps({"batch": digest}))


if __name__ == "__main__":
    _record()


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
    rules = CheckpointRules(sim, SETTINGS)
    factories: dict[int, Any] = {ATTACK: JaxScriptedAttackerFactory(params), DEFEND: JaxScriptedDefenderFactory(params)}
    batch = Batch(
        sim,
        agents,
        seed=3,
        rounds=2,
        time_limit=240.0,
        hooks=(PolicyDriver(sim, factories, rules), Engagement(["rifle"] * len(agents)), rules),
        ends_on_arrival=False,
        mesh=OPEN_AIR,
    )
    batch.run()
    # The hidden defenders are found in every round: the attackers take the stage, or they walk into the
    # defenders' area and the fight there kills them all. Without a sweep they stand at area 8 alive.
    taken = ~np.isnan(rules.stage_done[:, 0])
    fought_out = ~batch.alive[:, :4].any(axis=1)
    assert (taken | fought_out).all()
    assert taken.any()


def _sweep_map() -> SimMap:
    """A spawn area 1 and a zone of five areas: 1 - 10 - 11 - 12 - 13 in a line 100 units a step, and 14 off
    10 at 150. Each area sees only itself, so a bot sees the zone area it stands in and no other."""
    areas = [_area(1, 0, 0), _area(10, 100, 0), _area(11, 200, 0), _area(12, 300, 0), _area(13, 400, 0)]
    areas.append(_area(14, 100, 100))
    links = [(1, 10, 100.0), (10, 11, 100.0), (11, 12, 100.0), (12, 13, 100.0), (10, 14, 150.0)]
    edges = tuple(SimEdge(s, t, d, d / 220, "walk") for a, b, d in links for s, t in ((a, b), (b, a)))
    ids = sorted(a.id for a in areas)
    stage = SimStage(
        0,
        SimObjective("capture_zone", (250.0, 50.0, 0.0), (10, 11, 12, 13, 14)),
        SimZone("a", ATTACK, ((50.0, 50.0, 0.0),), (1,)),
        SimZone("d", DEFEND, ((450.0, 50.0, 0.0),), (13,)),
    )
    return SimMap("sweep", ATTACK, tuple(areas), edges, visibility_matrix(ids, {}), (stage,))


def _sweep_moves(stands: list[tuple[float, tuple[int, ...]]]) -> list[list[int]]:
    """The move orders of the scripted attackers on `_sweep_map`, one call a (time, area of each bot) entry;
    the bots arrive at the zone at once and never see an enemy."""
    sim = _sweep_map()
    players = tuple(range(len(stands[0][1])))
    params = replace(NO_DRAW, group_size=1)
    tables = attack_tables(sim, RouteBook(params))
    assert np.asarray(tables.waypoints)[0, 0, int(tables.lengths[0, 0]) - 1] == 10
    fn = scripted_attackers(tables)
    state = _batched(attack_state(len(players), 1, int(tables.zone.shape[1])))
    moves = []
    for number, (time, areas) in enumerate(stands):
        step = _step(time, players, len(players) + 1, 1)
        step = replace(step, nav_area=np.tile(np.array(areas, dtype=np.int64), (ROUNDS, 1)))
        orders, state = _call(fn, state, params, step, number)
        moves.append(np.asarray(orders.move_area)[0].tolist())
    return moves


def test_sweeping_attackers_each_take_the_nearest_unseen_zone_area_and_never_the_same_one() -> None:
    # Both bots wait at the route's end, area 10. After the sweep delay the first takes 11 (100 away), and
    # the second, kept off 11, takes 14 (150 away) over 12 (200 away).
    moves = _sweep_moves([(0.0, (1, 1)), (0.5, (10, 10)), (5.0, (10, 10)), (10.5, (10, 10))])
    assert moves == [[10, 10], [10, 10], [10, 10], [11, 14]]


def test_a_sweeping_attacker_moves_on_when_its_area_is_seen_and_rechecks_the_oldest_seen_area_last() -> None:
    # One bot stands in the zone areas in turn: 10 (the route's end), 14, 11, 12, 13. Each area it has
    # seen is no longer picked while an unseen one is left; once all five are seen it goes back to 10, the
    # area seen longest ago, not to 12, the nearest.
    stands = [(0.0, (1,)), (0.5, (10,)), (10.5, (10,)), (11.0, (14,)), (11.5, (11,)), (12.0, (12,)), (12.5, (13,))]
    moves = _sweep_moves([*stands, (13.0, (13,))])
    assert [m[0] for m in moves] == [10, 10, 11, 11, 12, 13, 10, 10]
