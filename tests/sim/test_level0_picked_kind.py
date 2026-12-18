"""The kind of the item a bot's use took reaches level 0 at the next tick, through `Level0Hook`."""

from __future__ import annotations

import functools
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.jaxbatch import JaxBatch, JaxEngagement, JaxPolicies, JaxTeam, next_power_of_two
from mapgen.sim.jaxdrops import FIREARM, GRENADE
from mapgen.sim.jaxmotor import idle_intents
from mapgen.sim.jaxskills import idle_skill_intents, jax_skill_params, skill_state
from mapgen.sim.kits import attacker_weapons, kit_guns
from mapgen.sim.level0hook import Level0Hook
from mapgen.sim.level1env import (
    LEARNER_TEAM,
    OPPONENT_TEAM,
    ROUTE_WIDTH,
    GoalState,
    LearnerState,
    _learners,
    _opponents,
    no_action,
)
from mapgen.sim.skill_params import SkillParams
from tests.sim.test_step_together import _region

LEARNERS, OPPONENTS = 1, 1

IDS = (1, 2, 5, 9, 10)
_PARAMS = jax_skill_params(SkillParams())


def _recording_level0(carry: Any, own: Any, order: Any) -> tuple[Any, Any]:
    """Looks straight down and keeps the `picked_kind` it was given (-1 when it is None) as its carry."""
    intents = idle_intents(1)
    intents = jax.tree.map(lambda leaf: leaf[0], intents)
    intents = intents._replace(view_change=jnp.stack([jnp.float32(0.0), jnp.clip(-90.0 - own.view[1], -5.0, 5.0)]))
    kind = jnp.int32(-2) if own.picked_kind is None else jnp.asarray(own.picked_kind, jnp.int32)
    return intents, kind


_LEVEL0 = _recording_level0


def _batch(*, drops: bool) -> tuple[JaxBatch, Level0Hook]:
    sim = _region(IDS)
    ordered = sorted(sim.areas, key=lambda a: a.id)
    size = next_power_of_two(len(ordered))
    lookup = np.full(size, np.iinfo(np.int32).max, np.int32)
    lookup[: len(ordered)] = [a.id for a in ordered]
    centers = np.zeros((size, 3), np.float32)
    centers[: len(ordered)] = [a.center for a in ordered]
    learners = functools.partial(_learners, (jnp.asarray(lookup), jnp.asarray(centers), None))

    def init(players: int) -> LearnerState:
        goals = GoalState(*no_action(players))
        return LearnerState(goals, skill_state(players, LEARNERS + OPPONENTS, ROUTE_WIDTH), idle_skill_intents(players))

    teams = {
        LEARNER_TEAM: JaxTeam(learners, init, _PARAMS),
        OPPONENT_TEAM: JaxTeam(
            functools.partial(_opponents, False), lambda p: skill_state(p, LEARNERS + OPPONENTS, 1), _PARAMS
        ),
    }
    policies = JaxPolicies(sim, teams, [a.id for a in ordered], fire_perception=True)
    hook = Level0Hook(policies, LEARNER_TEAM, _LEVEL0, jnp.int32(-1), latency=1)
    every = [a.id for a in sim.areas]
    agents = [
        AgentSpec(t, tuple((i,) for i in every)) for t in (LEARNER_TEAM,) * LEARNERS + (OPPONENT_TEAM,) * OPPONENTS
    ]
    guns = kit_guns(attacker_weapons(len(agents)))
    engagement = JaxEngagement(
        ["rifle"] * len(agents), reactions=[0.1] * len(agents), rate_scales=[0.0] * len(agents), guns=guns, drops=drops
    )
    batch = JaxBatch(
        sim,
        agents,
        seed=7,
        rounds=1,
        time_limit=30.0,
        hooks=(hook, engagement),
        ends_on_arrival=False,
        bucket=next_power_of_two,
    )
    return batch, hook


def _carried(batch: JaxBatch, hook: Level0Hook) -> np.ndarray:
    own = batch.hook_state[0]
    tree = jax.tree_util.tree_unflatten(hook._tree, [own[n] for n in hook._names])
    carried: np.ndarray = np.asarray(tree["carry"])[0]
    return carried


def _put_item_at_feet(batch: JaxBatch, kind: int) -> None:
    own = batch.hook_state[1]
    bot = np.asarray(batch.state["positions"])[0, 0]
    for name, value in (("kind", kind), ("gun", 0), ("rounds", 5), ("count", 1)):
        own["item_" + name] = np.asarray(own["item_" + name]).copy()
        own["item_" + name][0, 0] = value
    own["item_pos"] = np.asarray(own["item_pos"]).copy()
    own["item_pos"][0, 0] = bot
    own["item_area"] = np.asarray(own["item_area"]).copy()
    own["item_area"][0, 0] = np.asarray(batch.state["area_index"])[0, 0]


def _play(batch: JaxBatch, hook: Level0Hook, ticks: int, *, press: bool) -> list[int]:
    seen = []
    for _ in range(ticks):
        if "use_press" in batch.state:
            batch.state["use_press"][0, 0] = press
        batch.step()
        seen.append(int(_carried(batch, hook)[0]))
    return seen


def test_the_kind_of_the_item_taken_reaches_level_0_at_the_next_tick() -> None:
    for kind in (FIREARM, GRENADE):
        batch, hook = _batch(drops=True)
        # Settle the view, then lay the item at the bot's feet.
        _play(batch, hook, 40, press=False)
        _put_item_at_feet(batch, kind)
        pressed = _play(batch, hook, 1, press=True)
        # The tick that takes the item shows it at the next tick; a tick with no pickup shows none.
        assert pressed == [-1]
        assert _play(batch, hook, 1, press=False) == [kind]
        assert _play(batch, hook, 1, press=False) == [-1]


def test_a_tick_without_a_use_press_gives_no_kind() -> None:
    batch, hook = _batch(drops=True)
    _play(batch, hook, 40, press=False)
    _put_item_at_feet(batch, FIREARM)
    assert set(_play(batch, hook, 3, press=False)) == {-1}


def test_without_drops_level_0_gets_no_picked_kind() -> None:
    batch, hook = _batch(drops=False)
    assert set(_play(batch, hook, 5, press=False)) == {-2}
    assert "picked_kind" not in batch.state
