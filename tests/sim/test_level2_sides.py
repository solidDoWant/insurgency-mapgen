"""The level-2 environment with the learner on either side, per-group credit and mid-round starts."""

from __future__ import annotations

import functools
from dataclasses import replace
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim.features import CurriculumStage, Features
from mapgen.sim.level2env import (
    LEVEL2_STAGES,
    MAX_GROUPS,
    CommanderObs,
    Level2Config,
    Level2Env,
    Level2EnvError,
    Orders,
    RoundState,
    StepReward,
    no_orders,
    saved_scripted_round,
    scripted_commander,
    start_time,
)
from mapgen.sim.level2memory import MEMBER_SCORES
from mapgen.sim.map import SimMap
from mapgen.sim.ordercontract import GOAL_HOLD, GOAL_TAKE
from mapgen.sim.screen import load_sim_map
from tests.sim.level2_score import scores_of

BSP = Path(__file__).parents[1] / "fixtures" / "fixture_checkpoint" / "fixture_checkpoint.bsp"
BASE = Level2Config(stage=LEVEL2_STAGES[1], attackers=3, defenders=3, rounds=2)
ATTACK = replace(BASE, learner="attack", opponent_commanded=True)
DEFEND = replace(BASE, learner="defend")


@functools.cache
def _sim() -> SimMap:
    return load_sim_map(BSP)


def _holder(env: Level2Env) -> Any:
    """A commander that holds every bot on the first area of the objective's zone."""
    zone = int(np.asarray(env.tables.zone)[0, 0])

    def policy(obs: CommanderObs) -> Orders:
        rounds, players = obs.alive.shape
        base = no_orders(players)
        one = base._replace(area=jnp.full(players, zone, jnp.int32), goal_kind=jnp.full(players, GOAL_HOLD, jnp.int32))
        orders: Orders = jax.tree.map(lambda x: jnp.broadcast_to(x, (rounds, *x.shape)), one)
        return orders

    return policy


def _run(config: Level2Config, seed: int, seconds: float) -> tuple[Level2Env, np.ndarray[Any, Any]]:
    """Play the scripted attack commander against a holding defense; the rewards, attack side, per step."""
    env = Level2Env(_sim(), config, seed)
    attack, defend = scripted_commander(env.sim_map, config.scripted, env.tables), _holder(env)
    rewards = []
    while not env.done and env.time < seconds - 1e-6:
        step = env.step(attack, defend) if config.learner == "attack" else env.step(defend, attack)
        rewards.append(np.asarray(step.attack))
    return env, np.asarray(rewards)


def _bytes(env: Level2Env) -> bytes:
    return env.batch.positions.tobytes() + repr(env.outcomes()).encode()


def test_the_learner_on_defend_gets_the_attackers_reward_with_the_opposite_sign() -> None:
    env = Level2Env(_sim(), DEFEND, 3)
    attack, defend = scripted_commander(env.sim_map, DEFEND.scripted, env.tables), _holder(env)
    seen = np.zeros(2)
    for _ in range(40):
        reward = env.step(defend, attack)
        assert isinstance(reward, StepReward)
        assert (reward.of("defend") == -reward.of("attack")).all()
        seen += np.abs(reward.of("defend"))
    assert seen.sum() > 0  # something happened, so the check above was not about zeros


def test_the_side_input_changes_nothing_else() -> None:
    a, rewards_a = _run(ATTACK, 3, 40.0)
    d, rewards_d = _run(DEFEND, 3, 40.0)
    assert _bytes(a) == _bytes(d)
    assert np.array_equal(rewards_a, rewards_d)
    assert (np.asarray(a.observation("attack").side) == 0).all()
    assert (np.asarray(d.observation("defend").side) == 1).all()


def test_a_scripted_side_has_no_commander_to_give_orders_to() -> None:
    env = Level2Env(_sim(), BASE, 1)
    with pytest.raises(Level2EnvError):
        env.observation("defend")


def test_a_bots_kills_are_the_enemies_its_gunfire_took() -> None:
    # Without respawns every death stays, so the deaths of one side count the other side's kills exactly.
    final = CurriculumStage("final", Features(respawns=False, counterattacks=False, objectives="capture", stages=1))
    config = replace(ATTACK, stage=final)
    env = Level2Env(_sim(), config, 3)
    attack, defend = scripted_commander(env.sim_map, config.scripted, env.tables), _holder(env)
    kills = np.zeros((2, 6))
    lost = np.zeros((2, 6))
    for _ in range(80):
        env.step(attack, defend)
        credit = env.member_credit()
        kills += credit.kills
        lost += credit.lost
    attackers = env.batch.team == env.attack_team
    # Nothing but gunfire kills here, so every life lost on one side is a kill of exactly one agent on the other.
    assert (kills[:, attackers].sum(axis=1) == lost[:, ~attackers].sum(axis=1)).all()
    assert (kills[:, ~attackers].sum(axis=1) == lost[:, attackers].sum(axis=1)).all()
    assert kills.sum() > 0


def test_a_groups_credit_counts_only_its_own_members() -> None:
    env = Level2Env(_sim(), ATTACK, 3)
    env.set_orders(_orders_in_groups([0, 1, 1]))
    life = ATTACK.reward.life
    env._credit[:] = 0.0
    env._credit[0, :, :3] = [[2, 1, 0], [0, 0, 0]]  # kills of attackers 0, 1, 2 in round 0
    env._credit[1, 0, 2] = 1  # attacker 2 is lost
    credit = env.group_credit()
    assert credit.shape == (2, MAX_GROUPS)
    assert credit[0, 0] == pytest.approx(life * 2)
    assert credit[0, 1] == pytest.approx(life * (1 - 1))
    assert (credit[0, 2:] == 0).all()
    assert (credit[1] == 0).all()
    # An enemy's kills are nobody's credit on this side.
    env._credit[:] = 0.0
    env._credit[0, :, 3:] = 5
    assert (env.group_credit() == 0).all()


def test_an_objective_credits_each_group_that_had_a_member_in_its_zone_once() -> None:
    env = Level2Env(_sim(), ATTACK, 3)
    env.set_orders(_orders_in_groups([0, 1, 1]))
    zones = env.rules.zones()
    inside = int(np.flatnonzero(zones[0])[0])
    outside = int(np.flatnonzero(~zones[0])[0])
    # Attackers 1 and 2 (group 1) stand in the zone when the objective falls; attacker 0 does not.
    env.batch.state["area_index"][:] = [outside, inside, inside, outside, outside, outside]

    def the_objective_falls(core: dict[str, Any], _: Any) -> None:
        core["stages_done"][0] += 1
        core["stage"][0] += 1

    score = scores_of(env, the_objective_falls)
    env._credit[:] = np.stack([score[f"score.{name}"] for name in MEMBER_SCORES])
    credit = env.group_credit()
    assert credit[0, 1] == pytest.approx(ATTACK.reward.objective)
    assert credit[0, 0] == 0.0
    assert (credit[1] == 0).all()
    assert (env.member_credit().objectives[0, 3:] == 0).all()
    assert (score["score.stage_tick"] == [env.batch.tick + 1, 0]).all()


def test_team_spirit_blends_the_team_reward_with_the_groups_own_credit() -> None:
    env = Level2Env(_sim(), ATTACK, 3)
    env.set_orders(_orders_in_groups([0, 1, 1]))
    env._reward[:] = 0.0
    env._reward[0] = [0.5, 0.0]
    env._reward[1] = -env._reward[0]
    env._credit[:] = 0.0
    env._credit[0, 0, 0] = 4  # group 0 took four lives in round 0
    life = ATTACK.reward.life
    for tau in (0.0, 0.2, 1.0):
        got = env.spirit_credit(tau)
        assert got[0, 0] == pytest.approx(tau * 0.5 + (1 - tau) * 4 * life)
        assert got[0, 1] == pytest.approx(tau * 0.5)
        assert got[1, 0] == 0.0


def _orders_in_groups(groups: list[int]) -> Orders:
    base = no_orders(3)
    one = base._replace(group=jnp.asarray(groups, jnp.int32), goal_kind=jnp.full(3, GOAL_TAKE, jnp.int32))
    orders: Orders = jax.tree.map(lambda x: jnp.broadcast_to(x, (2, *x.shape)), one)
    return orders


def _saved(seed: int, at: float) -> RoundState:
    return saved_scripted_round(_sim(), BASE, seed, at, [_sim().map_name])


def test_a_run_from_a_saved_state_equals_the_run_that_saved_it_from_that_step_on() -> None:
    config = ATTACK
    env = Level2Env(_sim(), config, 3)
    attack, defend = scripted_commander(env.sim_map, config.scripted, env.tables), _holder(env)
    for _ in range(12):
        env.step(attack, defend)
    saved = RoundState.from_bytes(env.save().to_bytes())
    resumed = Level2Env.from_state(_sim(), config, saved)
    assert resumed.time == env.time
    for _ in range(30):
        a, b = env.step(attack, defend), resumed.step(attack, defend)
        assert np.array_equal(a.attack, b.attack)
        assert np.array_equal(env.member_credit().kills, resumed.member_credit().kills)
    assert _bytes(env) == _bytes(resumed)
    assert env.save().to_bytes() == resumed.save().to_bytes()


# The save times are early in the round: the bots fire real rounds, and this seed's round is over by 8 seconds.
def test_a_saved_state_is_the_same_bytes_every_time() -> None:
    first, second = _saved(5, 1.0), _saved(5, 1.0)
    assert first.to_bytes() == second.to_bytes()
    assert RoundState.from_bytes(first.to_bytes()).to_bytes() == first.to_bytes()
    assert _saved(5, 3.0).to_bytes() != first.to_bytes()


def test_a_start_from_scripted_rounds_plays_on_from_that_time() -> None:
    # Early enough that both rounds are still played.
    saved = _saved(5, 1.0)
    env = Level2Env.from_state(_sim(), BASE, saved)
    started = env.time
    assert started == pytest.approx(1.0, abs=1.0)
    assert started > 0.0
    env.play(scripted_commander(env.sim_map, BASE.scripted, env.tables), seconds=5.0)
    assert env.time > started


def test_a_saved_state_only_loads_into_the_environment_that_saved_it() -> None:
    saved = _saved(5, 4.0)
    with pytest.raises(Level2EnvError):
        Level2Env(_sim(), BASE, 6).load(saved)


def test_no_state_is_saved_from_a_map_outside_the_training_maps() -> None:
    with pytest.raises(Level2EnvError):
        saved_scripted_round(_sim(), BASE, 1, 3.0, ["some_other_map"])


def test_a_cut_short_saved_state_is_refused() -> None:
    data = _saved(5, 3.0).to_bytes()
    with pytest.raises(Level2EnvError):
        RoundState.from_bytes(data[:-1])
    with pytest.raises(Level2EnvError):
        RoundState.from_bytes(b"nonsense")


def test_the_start_time_is_a_whole_second_inside_the_limit_for_a_seed() -> None:
    times = {start_time(seed, 300.0) for seed in range(50)}
    assert all(1.0 <= t < 300.0 and t == int(t) for t in times)
    assert len(times) > 10
    assert start_time(7, 300.0) == start_time(7, 300.0)
