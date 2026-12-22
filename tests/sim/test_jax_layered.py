"""The layered level-0 and level-1 skills as JAX functions: the reaction delay, the game speed and the turn
rate hold on them as on the Python classes, and the layered policy plays inside the JAX core's loop."""

from __future__ import annotations

import functools
from itertools import pairwise
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.analyze.output import dumps
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.jaxbatch import JaxBatch, JaxCheckpointRules, JaxEngagement, agent_squared_distances
from mapgen.sim.jaxlayered import layered_policies
from mapgen.sim.jaxmotor import (
    PEEK,
    PIE_CORNER,
    STRAFE_SHOOT,
    IntentArrays,
    MotorState,
    idle_intents,
    motor_state,
    motor_step,
)
from mapgen.sim.jaxskills import (
    FALL_BACK,
    FOLLOW_ROUTE,
    HOLD_ANGLE,
    MOVE_TO,
    SkillState,
    jax_skill_params,
    no_goals,
    skill_state,
    skills,
)
from mapgen.sim.limits import MAX_CROUCH_SPEED, MAX_SPEED, MIN_REACTION, RUN_SPEED, TURN_RATE
from mapgen.sim.motorconstants import CORNER_RADIUS, PEEK_OFFSET
from mapgen.sim.policy import TeamObservations
from mapgen.sim.screen import load_sim_map
from mapgen.sim.settings import ROUND_SERVER
from mapgen.sim.skill_params import SkillParams
from tests.sim.support import on_motor

# One worker runs the module, so the plays its tests cache are made once.
pytestmark = pytest.mark.xdist_group("jax_layered")

DT = 1 / 16
_motor_step = jax.jit(motor_step, static_argnames="dt")
KEY = jax.random.key(5)


def _intent(**fields: Any) -> IntentArrays:
    one = jax.tree_util.tree_map(lambda x: x[0], idle_intents(1))
    values = {k: jnp.asarray(v, getattr(one, k).dtype) for k, v in fields.items()}
    result: IntentArrays = one._replace(**values)
    return result


def _run(
    state: MotorState,
    intent: IntentArrays,
    seconds: float,
    start: float = 0.0,
    agents: dict[int, tuple[float, ...]] | None = None,
) -> tuple[MotorState, list[MotorState]]:
    table = np.zeros((10, 3), np.float32)
    present = np.zeros(10, bool)
    for i, p in (agents or {}).items():
        table[i], present[i] = p, True
    walk_to = jnp.asarray([1e5, 0.0, 0.0], jnp.float32)
    poses = []
    for k in range(round(seconds / DT)):
        key = jax.random.fold_in(KEY, k)
        state = _motor_step(state, intent, start + k * DT, DT, table, present, walk_to, intent.move_to >= 0, key)
        poses.append(state)
    return state, poses


def test_aim_never_reaches_a_target_before_the_reaction_delay_on_the_jax_motor() -> None:
    state = motor_state((0.0, 0.0, 0.0))
    appears = 1.0
    state, _ = _run(state, _intent(), appears)
    _, poses = _run(state, _intent(aim_at=7), 1.0, start=appears, agents={7: (0.0, 500.0, 0.0)})
    cutoff = round(MIN_REACTION / DT)
    assert all(float(p.yaw) == 0.0 for p in poses[: cutoff - 1])
    assert abs(float(poses[-1].yaw) - 90.0) < 10.0


def test_aim_turns_no_faster_than_the_turn_rate_on_the_jax_motor() -> None:
    _, poses = _run(motor_state((0.0, 0.0, 0.0)), _intent(aim_at=7), 1.0, agents={7: (0.0, 500.0, 0.0)})
    yaws = [float(p.yaw) for p in poses]
    assert max(b - a for a, b in pairwise(yaws)) <= TURN_RATE * DT + 1e-4
    assert max(yaws) > 45.0  # it does turn, in more than one step


@pytest.mark.parametrize(("crouch", "cap"), [(False, MAX_SPEED), (True, MAX_CROUCH_SPEED)])
def test_the_jax_motor_never_moves_faster_than_the_game_speed(crouch: bool, cap: float) -> None:
    intent = _intent(move_to=1, crouch=crouch, speed=1e9)
    final, poses = _run(motor_state((0.0, 0.0, 0.0)), intent, 2.0)
    assert float(final.position[0]) == pytest.approx(cap * DT * len(poses), rel=1e-5)


@pytest.mark.parametrize("kind", [PIE_CORNER, PEEK, STRAFE_SHOOT])
def test_the_jax_primitives_stay_within_the_game_speed(kind: int) -> None:
    intent = _intent(speed=1e9, primitive=kind, primitive_point=(200.0, 0.0, 0.0))
    _, poses = _run(motor_state((0.0, 0.0, 0.0)), intent, 3.0)
    path = [np.zeros(3), *(np.asarray(p.position) for p in poses)]
    assert max(np.linalg.norm(b - a) for a, b in pairwise(path)) <= RUN_SPEED * DT + 1e-3


def test_the_jax_peek_steps_out_holds_and_comes_back() -> None:
    intent = _intent(primitive=PEEK, primitive_point=(500.0, 0.0, 0.0))
    _, poses = _run(motor_state((0.0, 0.0, 0.0)), intent, 3.0)
    lateral = [abs(float(p.position[1])) for p in poses]
    assert max(lateral) == pytest.approx(PEEK_OFFSET, abs=1e-3)
    assert lateral[-1] == pytest.approx(0.0, abs=1e-3)


def test_the_jax_pie_corner_ends_on_the_arc_around_the_corner() -> None:
    corner = (0.0, 100.0, 0.0)
    final, _ = _run(motor_state((0.0, 0.0, 0.0)), _intent(primitive=PIE_CORNER, primitive_point=corner), 3.0)
    assert float(np.linalg.norm(np.asarray(final.position) - np.asarray(corner))) == pytest.approx(
        CORNER_RADIUS, abs=1e-3
    )


AGENTS = 10
PLAYERS = (1, 2)


def _obs(time: float, enemy: int | None, seen_by: tuple[int, ...] = (0,), area: int = 1) -> TeamObservations:
    enemies = np.zeros((len(PLAYERS), AGENTS), bool)
    positions = np.zeros((AGENTS, 3), np.float32)
    if enemy is not None:
        positions[enemy] = (300.0, 50.0, 0.0)
        for row in seen_by:
            enemies[row, enemy] = True
    return TeamObservations(
        time=jnp.float32(time),
        players=jnp.asarray(PLAYERS, jnp.int32),
        active=jnp.bool_(True),
        alive=jnp.ones(len(PLAYERS), jnp.bool_),
        positions=jnp.asarray(positions),
        nav_area=jnp.full(len(PLAYERS), area, jnp.int32),
        enemies=jnp.asarray(enemies),
        squared_distance=agent_squared_distances(jnp.asarray(positions))[jnp.asarray(PLAYERS)],
        objective_index=jnp.int32(0),
        counterattack=jnp.bool_(False),
    )


def _play_skills(  # noqa: PLR0917
    kind: int,
    params: SkillParams,
    steps: int,
    enemy_from: float | None,
    seen_by: tuple[int, ...] = (0,),
    override: dict[str, float] | None = None,
) -> list[tuple[IntentArrays, SkillState]]:
    goals = no_goals(len(PLAYERS), 4)._replace(
        kind=jnp.full(len(PLAYERS), kind, jnp.int32),
        area=jnp.full(len(PLAYERS), 1, jnp.int32),
        point=jnp.asarray([[500.0, 0.0, 0.0]] * len(PLAYERS), jnp.float32),
    )
    state = skill_state(len(PLAYERS), AGENTS, 4)
    p = jax_skill_params(params)._replace(**(override or {}))
    out = []
    for k in range(steps):
        t = round(k * 0.1, 6)
        seen = enemy_from is not None and t >= enemy_from
        intents, state = skills(_obs(t, 9 if seen else None, seen_by), goals, state, p, jax.random.fold_in(KEY, k))
        out.append((intents, state))
    return out


def test_a_jax_bot_fires_no_sooner_than_the_reaction_time_whatever_its_parameter() -> None:
    appears = 2.0
    played = _play_skills(HOLD_ANGLE, SkillParams(), 40, appears, override={"reaction": 0.0})
    fired = [round(k * 0.1, 6) for k, (i, _) in enumerate(played) if bool(i.fire[0])]
    assert fired
    assert fired[0] >= appears + MIN_REACTION - 1e-3


@pytest.mark.parametrize("kind", [MOVE_TO, FALL_BACK], ids=["move", "fall_back"])
def test_a_walking_jax_bot_shoots_at_the_enemy_it_sees_and_keeps_walking(kind: int) -> None:
    played = [i for i, _ in _play_skills(kind, SkillParams(), 10, 0.0)]
    assert not bool(played[0].fire[0])  # not before the reaction time
    assert bool(played[-1].fire[0])
    assert int(played[-1].aim_at[0]) == 9
    assert {int(i.move_to[0]) for i in played} == {1}
    # Player 1 sees nothing and shoots at nothing.
    assert not any(bool(i.fire[1]) for i in played)


def test_a_jax_skill_never_asks_for_more_than_the_game_speed() -> None:
    ((intents, _),) = _play_skills(MOVE_TO, SkillParams(), 1, None, override={"speed": 1e6})
    assert float(intents.speed[0]) == RUN_SPEED


def test_a_teammate_hears_of_a_sighting_only_after_the_share_delay() -> None:
    played = _play_skills(HOLD_ANGLE, SkillParams(), 12, 0.0)
    # Player 1 sees nothing: it looks at the enemy's known point only once the team has known it.
    looks = [bool(i.has_aim_point[1]) and float(i.aim_point[1][0]) == 300.0 for i, _ in played]
    first = looks.index(True) * 0.1
    assert 0.4 < first <= 0.6


def test_a_jax_hold_peeks_every_peek_period_and_crouches_between() -> None:
    played = _play_skills(HOLD_ANGLE, SkillParams(peek_period=2.0), 40, None)
    kinds = [int(i.primitive[0]) for i, _ in played]
    assert kinds[0] == 0
    assert PEEK in kinds[15:]
    assert bool(played[0][0].crouch[0])


def test_a_route_waits_for_its_departure_then_walks_to_the_first_waypoint() -> None:
    goals = no_goals(1, 3)._replace(
        kind=jnp.asarray([FOLLOW_ROUTE], jnp.int32),
        waypoints=jnp.asarray([[1, 2, 3]], jnp.int32),
        count=jnp.asarray([3], jnp.int32),
        depart_at=jnp.asarray([1.0], jnp.float32),
    )
    obs = TeamObservations(
        time=jnp.float32(0.0),
        players=jnp.asarray([1], jnp.int32),
        active=jnp.bool_(True),
        alive=jnp.ones(1, jnp.bool_),
        positions=jnp.zeros((AGENTS, 3), jnp.float32),
        nav_area=jnp.asarray([1], jnp.int32),
        enemies=jnp.zeros((1, AGENTS), jnp.bool_),
        squared_distance=jnp.zeros((1, AGENTS), jnp.float32),
        objective_index=jnp.int32(0),
        counterattack=jnp.bool_(False),
    )
    params = jax_skill_params(SkillParams())
    state = skill_state(1, AGENTS, 3)
    early, state = skills(obs, goals, state, params, KEY)
    assert int(early.move_to[0]) == 1
    assert float(early.speed[0]) != float(early.speed[0])  # still: no speed asked
    late, _ = skills(obs._replace(time=jnp.float32(1.0)), goals, state, params, KEY)
    assert int(late.move_to[0]) == 2  # waypoint 1 is reached, on to the next one


BSP = Path(__file__).parents[1] / "fixtures" / "fixture_checkpoint" / "fixture_checkpoint.bsp"
SIDE = 4
ROUNDS = 2


def _play(rounds: int, first_round: int = 0, *, defenders_hit: bool = True) -> tuple[JaxBatch, JaxCheckpointRules]:
    sim = load_sim_map(BSP)
    assert sim.attacking_team is not None
    attackers = sim.attacking_team
    defenders = next(t for t in (2, 3) if t != attackers)
    stage = sim.stages[0]
    assert stage.attacker_spawn is not None
    assert stage.defender_spawn is not None
    agents = [AgentSpec(attackers, ((stage.attacker_spawn.nav_areas[0],),)) for _ in range(SIDE)] + [
        AgentSpec(defenders, ((stage.defender_spawn.nav_areas[0],),)) for _ in range(SIDE)
    ]
    rules = JaxCheckpointRules(sim, ROUND_SERVER)
    hooks = (
        on_motor(
            layered_policies(sim, attackers=attackers, defenders=defenders, agents=len(agents)), (attackers, defenders)
        ),
        JaxEngagement(["rifle"] * len(agents), rate_scales=[1.0] * SIDE + [float(defenders_hit)] * SIDE),
        rules,
    )
    batch = JaxBatch(
        sim,
        agents,
        seed=3,
        rounds=rounds,
        first_round=first_round,
        time_limit=90.0,
        hooks=hooks,
        ends_on_arrival=False,
    )
    batch.run()
    return batch, rules


def _round_bytes(batch: JaxBatch, rules: JaxCheckpointRules, r: int) -> bytes:
    played = batch.document()["rounds"]
    ruled = rules.document(batch)["rounds"]
    assert isinstance(played, list)
    assert isinstance(ruled, list)
    return dumps({"round": played[r], "rules": ruled[r], "positions": batch.positions[r].tolist()})


@functools.cache
def _played(rounds: int, first_round: int = 0) -> tuple[JaxBatch, JaxCheckpointRules]:
    return _play(rounds, first_round)


@functools.cache
def _bytes(rounds: int, first_round: int = 0) -> tuple[bytes, ...]:
    batch, rules = _played(rounds, first_round)
    return tuple(_round_bytes(batch, rules, r) for r in range(rounds))


def test_the_jax_layered_policy_captures_the_first_objective_inside_the_core_loop() -> None:
    # Nobody comes back before a capture, so a lost fight would end the round first: the defenders' rounds hit nobody.
    batch, rules = _play(ROUNDS, defenders_hit=False)
    rounds = rules.document(batch)["rounds"]
    assert isinstance(rounds, list)
    assert all(played["stages_done"][0] is not None for played in rounds)


def test_the_jax_layered_policy_gives_the_same_bytes_run_twice_and_in_any_batch_size() -> None:
    whole = _bytes(ROUNDS)
    batch, rules = _play(ROUNDS)
    assert tuple(_round_bytes(batch, rules, r) for r in range(ROUNDS)) == whole
    assert _bytes(1, ROUNDS - 1) == (whole[ROUNDS - 1],)
    assert len(set(whole)) > 1
