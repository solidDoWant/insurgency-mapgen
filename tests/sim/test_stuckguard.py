"""The simulator's scripted stuck recovery plays the plugin's rule (`StuckGuard`) tick for tick."""

from __future__ import annotations

import functools
import math
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.build import puppet_level0 as plugin
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.constants import TICK
from mapgen.sim.jaxbatch import JaxBatch, JaxPolicies, JaxTeam, next_power_of_two
from mapgen.sim.jaxmotor import command, idle_intents
from mapgen.sim.level0hook import Level0Hook
from mapgen.sim.level1env import LEARNER_TEAM, OPPONENT_TEAM
from mapgen.sim.stuckguard import RECOVER_TICKS, STUCK_TICKS, guard_state, guard_step, recovery_direction
from tests.sim import test_step_together as together


def _sequence() -> list[tuple[float, float]]:
    """(wished, read speed) per tick: free, blocked long enough to recover twice with a gap between, a short block
    that clears, walking again, a wish of zero and a blocked stretch again."""
    free, blocked = (170.0, 170.0), (170.0, 0.0)
    return (
        [free] * 3
        + [blocked] * 30
        + [free] * 2
        + [blocked] * (STUCK_TICKS - 1)
        + [free] * 2
        + [(0.0, 0.0)] * 15
        + [(170.0, 19.0)] * 25
        + [(170.0, 20.0)] * 15
    )


def _plugin_run(sequence: list[tuple[float, float]]) -> list[tuple[bool, int]]:
    guard = plugin.StuckGuard()
    out = []
    for k, (wished, read) in enumerate(sequence):
        recovery = guard.tick(k * TICK, wished, read)
        out.append((False, 0) if recovery is None else (recovery.jump, recovery.side))
    return out


def _sim_run(sequence: list[tuple[float, float]]) -> list[tuple[bool, int]]:
    state, out = guard_state(1), []
    for k, (wished, read) in enumerate(sequence):
        state, jump, side = guard_step(
            state, jnp.int32(k), jnp.asarray([wished], jnp.float32), jnp.asarray([read], jnp.float32)
        )
        out.append((bool(jump[0]), int(side[0])))
    return out


def test_the_stuck_start_jump_side_and_end_follow_the_plugins_guard() -> None:
    sequence = _sequence()
    assert _sim_run(sequence) == _plugin_run(sequence)


def test_the_guard_recovers_after_the_stuck_time_for_the_recovery_time_and_changes_side() -> None:
    run = _sim_run(_sequence())
    jumps = [k for k, (jump, _) in enumerate(run) if jump]
    first = 3 + STUCK_TICKS
    # The block counts again from the tick the recovery ends; a read speed at the limit is not stuck.
    second = first + RECOVER_TICKS + STUCK_TICKS
    third = 3 + 30 + 2 + (STUCK_TICKS - 1) + 2 + 15 + STUCK_TICKS
    assert jumps == [first, second, third]
    assert [run[k][1] for k in jumps] == [1, -1, 1]
    assert [side != 0 for _, side in run[jumps[0] : jumps[0] + RECOVER_TICKS + 1]] == [True] * RECOVER_TICKS + [False]
    assert pytest.approx(plugin.STUCK_SECONDS) == STUCK_TICKS * TICK
    assert pytest.approx(plugin.RECOVER_SECONDS) == RECOVER_TICKS * TICK


@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize("angle", [0.0, 0.7, 2.0, -2.5])
def test_the_recovery_move_is_the_plugins_half_ahead_half_aside(angle: float, side: int) -> None:
    dx, dy = math.cos(angle), math.sin(angle)
    got = np.asarray(recovery_direction(jnp.float32(dx), jnp.float32(dy), jnp.int32(side)))
    assert got == pytest.approx(plugin.recovery_direction(dx, dy, side), abs=1e-6)


def test_a_bot_with_no_wished_move_is_never_stuck() -> None:
    assert not any(jump or side for jump, side in _sim_run([(0.0, 0.0)] * 40))


def _head_on() -> np.ndarray[Any, Any]:
    """The x distance between a scripted bot of each team that walk the lane of the fixture toward each other, per
    tick. Each team has two bots, so each bot meets one enemy on the way."""

    ids = (1, 2, 3, 5, 9, 10)
    sim = together._region(ids)
    ordered = sorted(sim.areas, key=lambda a: a.id)

    def walker(target: int, obs: Any, state: Any, params: Any, key: Any) -> Any:
        players = obs.alive.shape[0]
        return command(idle_intents(players)._replace(move_to=jnp.full(players, target, jnp.int32))), state

    teams = {
        LEARNER_TEAM: JaxTeam(functools.partial(walker, 3), jnp.zeros, together._PARAMS),
        OPPONENT_TEAM: JaxTeam(functools.partial(walker, 2), jnp.zeros, together._PARAMS),
    }
    policies = JaxPolicies(sim, teams, [a.id for a in ordered])
    hook = Level0Hook(policies, LEARNER_TEAM, None, (), scripted_teams=(LEARNER_TEAM, OPPONENT_TEAM), latency=0)
    every = [a.id for a in sim.areas]
    agents = [AgentSpec(LEARNER_TEAM, tuple((i,) for i in every)) for _ in range(2)]
    agents += [AgentSpec(OPPONENT_TEAM, tuple((i,) for i in every)) for _ in range(2)]
    batch = JaxBatch(
        sim, agents, seed=7, rounds=1, time_limit=40.0, hooks=(hook,), ends_on_arrival=False, bucket=next_power_of_two
    )
    batch.place(np.ones((1, 4), bool), np.asarray([[2, 2, 3, 3]]))
    gaps = []
    for _ in range(300):
        batch.step()
        x = np.asarray(batch.positions)[0, :, 0]
        gaps.append(x[2] - x[0])
    return np.asarray(gaps)


def test_two_scripted_bots_walking_head_on_pass_each_other() -> None:
    gaps = _head_on()
    assert gaps[0] > 0
    assert gaps.min() < 0, "the bots stayed hull to hull"
