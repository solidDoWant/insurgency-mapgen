"""A scripted bot holds its fire until it has reacted: the motor turns its view and draws its aim error first."""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.jaxbatch import JaxBatch, JaxPolicies, JaxTeam, next_power_of_two
from mapgen.sim.jaxmotor import command, idle_intents
from mapgen.sim.level0hook import Level0Hook
from mapgen.sim.level1env import LEARNER_TEAM, OPPONENT_TEAM
from mapgen.sim.settings import Level0Knobs
from tests.sim import test_step_together as together

QUICK, SLOW = 0.15, 0.375
TICKS = 9


def _fires(obs: Any, state: Any, params: Any, key: Any) -> Any:
    """Aim at the other bot and hold the trigger, from the first tick on."""
    other = 1 - jnp.asarray(obs.players, jnp.int32)
    intents = idle_intents(obs.alive.shape[0])
    return command(intents._replace(aim_at=other, fire=jnp.ones(other.shape, jnp.bool_))), state


@pytest.mark.parametrize("quick", [0, 1])
def test_no_round_leaves_before_the_bot_has_turned_to_its_target(quick: int) -> None:
    ids = (1, 2, 5, 9)
    sim = together._region(ids)
    team = JaxTeam(_fires, jnp.zeros, together._PARAMS)
    knobs = [Level0Knobs(reaction_time=QUICK if i == quick else SLOW) for i in range(2)]
    hook = Level0Hook(
        JaxPolicies(sim, {LEARNER_TEAM: team, OPPONENT_TEAM: team}, list(ids)),
        LEARNER_TEAM,
        None,
        (),
        scripted_teams=(LEARNER_TEAM, OPPONENT_TEAM),
        latency=0,
        knobs=knobs,
    )
    agents = [AgentSpec(t, tuple((i,) for i in ids)) for t in (LEARNER_TEAM, OPPONENT_TEAM)]
    batch = JaxBatch(
        sim, agents, seed=7, rounds=1, time_limit=40.0, hooks=(hook,), ends_on_arrival=False, bucket=next_power_of_two
    )
    batch.place(np.ones((1, 2), bool), np.asarray([[2, 1]]))
    held, views = [], []
    for _ in range(TICKS):
        batch.step()
        held.append(np.asarray(batch.state["fire_hold"])[0].copy())
        views.append(np.asarray(batch.state["view"])[0].copy())
    # Each bot starts with its view straight at the other one, without an error: a round by that view cannot miss.
    turned = (np.asarray(views) != views[0]).any(axis=-1)
    assert turned.any(axis=0).all(), "a bot never turned"
    np.testing.assert_array_equal(np.asarray(held), ~turned)
    first = turned.argmax(axis=0)
    assert first[quick] < first[1 - quick]
