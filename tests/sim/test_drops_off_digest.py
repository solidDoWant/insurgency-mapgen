"""With the drops switch off, the engine and the level-1 environment play as if there were no drops: what only drops
read changes nothing. The same change with the switch on does."""

from __future__ import annotations

import functools
from dataclasses import replace
from typing import Any

import jax
import numpy as np

from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.curriculum import LEVEL1
from mapgen.sim.guns import Gun
from mapgen.sim.jaxbatch import JaxBatch, JaxEngagement
from mapgen.sim.level1env import Action, Level1Config, Level1Env, Observation
from tests.sim.jax_support import ATTACK, DEFEND, corridor_map
from tests.sim.test_level1env import _goto, _region_map, _tables

RIFLE = Gun(cycle=0.08, magazine=30, spares=3, chamber=True, tactical=2.0, empty=3.0, rack=0.0)

# How a run was played: where everyone ended, who is hurt and when the round ended, from the batch's state; the kills
# and the ammunition, from the engagement's.
BATCH_FIELDS = ("positions", "health", "ended_tick")
ENGAGEMENT_FIELDS = ("kills", "gun_clip", "gun_mags")


def _bytes(leaves: list[Any]) -> bytes:
    return b"".join(np.asarray(leaf).tobytes() for leaf in leaves)


@functools.cache
def _engine_run(*, drops: bool, use: bool | None = None) -> tuple[bytes, dict[str, np.ndarray[Any, Any]]]:
    """Two rifles a side in a corridor, shooting until the time limit: how it was played, and the engagement's state.
    `use`: whether everyone presses use all the time (None: the state does not say)."""
    agents = [AgentSpec(ATTACK, ((1, 10),))] * 2 + [AgentSpec(DEFEND, ((10, 1),))] * 2
    engagement = JaxEngagement(["rifle"] * 4, reactions=[0.2] * 4, guns=[RIFLE] * 4, drops=drops)
    batch = JaxBatch(corridor_map(), agents, seed=5, rounds=3, time_limit=20.0, hooks=(engagement,))
    if use is not None:
        batch.state["use_press"] = np.full((3, 4), use)
    batch.run()
    own = {name: np.asarray(value) for name, value in batch.hook_state[0].items()}
    return _bytes([*(batch.state[k] for k in BATCH_FIELDS), *(own[k] for k in ENGAGEMENT_FIELDS)]), own


def test_with_drops_off_pressing_use_changes_nothing_in_the_engine() -> None:
    played, own = _engine_run(drops=False)
    assert _engine_run(drops=False, use=True)[0] == played
    assert _engine_run(drops=False, use=False)[0] == played
    assert not [name for name in own if name.startswith("item_")]
    # Someone died, so a run with drops has something to drop.
    assert own["kills"].any()


def test_with_drops_on_the_engine_plays_another_run() -> None:
    assert _engine_run(drops=True)[0] != _engine_run(drops=False)[0]


@functools.cache
def _level1_run(*, drops: bool, use: bool = False) -> bytes:
    """A second of the level-1 stage with teammates, every learner sent to the farthest area. One learner dies in
    sight of its teammate, so there is something to drop. With `use` everyone presses use at each decision."""
    stage = LEVEL1[1].stage
    config = Level1Config(
        stage=replace(stage, features=replace(stage.features, drops=drops)),
        learners=2,
        opponents_count=2,
        rounds=2,
        episode_seconds=3.0,
        contract=True,
        area_rows=6,
    )
    env = Level1Env(_region_map(), config, 3, explosive_tables=_tables())
    env.step()
    dead = int(env._players[1])
    env.batch.state["alive"][:, dead] = False
    env.batch.state["health"][:, dead] = 0.0
    target = max(a.id for a in env.sim_map.areas)

    def orders(obs: Observation) -> Action:
        if use:
            env.batch.state["use_press"] = np.ones(env.batch.state["alive"].shape, bool)
        return _goto(env, target)

    env.play(orders, seconds=1.0)
    return _bytes([*jax.tree_util.tree_leaves(env.observation()), env.batch.positions])


def test_with_drops_off_pressing_use_changes_nothing_in_the_level1_environment() -> None:
    assert _level1_run(drops=False, use=True) == _level1_run(drops=False)


def test_with_drops_on_the_level1_environment_plays_another_run() -> None:
    assert _level1_run(drops=True) != _level1_run(drops=False)
