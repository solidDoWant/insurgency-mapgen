"""Batches stepped together on a game axis tick by tick do not touch each other: each gives what it gives alone."""

from __future__ import annotations

import functools
from dataclasses import replace
from typing import Any

import jax.numpy as jnp
import numpy as np

from mapgen.geometry.collision import CollisionMesh
from mapgen.sim import explosives
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.explosive_use import ExplosiveCommand, ExplosiveFeatures
from mapgen.sim.explosives import ExplosiveTables
from mapgen.sim.jaxbatch import JaxBatch, JaxEngagement, JaxPolicies, JaxTeam, next_power_of_two, step_together
from mapgen.sim.jaxexplosives import JaxExplosives
from mapgen.sim.jaxsightmemory import JaxSightMemory
from mapgen.sim.jaxskills import MOVE_TO, idle_skill_intents, jax_skill_params, skill_state
from mapgen.sim.kits import attacker_weapons, kit_guns
from mapgen.sim.level0hook import Level0Hook, frozen_level0, level0_carry, scripted_level0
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
from mapgen.sim.map import SimMap
from mapgen.sim.regionmap import region_sim_map
from mapgen.sim.regions import Region
from mapgen.sim.skill_params import SkillParams
from tests.sim.test_level1env import _source

LEARNERS, OPPONENTS, ROUNDS = 2, 2, 2
# One object for every batch, so their trace keys match: a policy, a level 0 or a carry built per batch would not.
_SHOOTING = functools.partial(_opponents, True)
_LEVEL0 = frozen_level0(scripted_level0, ())
_CARRY = level0_carry()
_PARAMS = jax_skill_params(SkillParams())
_FRAG = ExplosiveFeatures(frag=True, smoke=True, fire=True)


def _region(ids: tuple[int, ...]) -> SimMap:
    n = len(ids)
    region = Region("fixture", ids[0], ids, np.zeros((n, 3), np.float32), ((),) * n, np.eye(n, dtype=np.bool_))
    # Without the links the export infers: with them, the larger region's edges fall in the next bucket.
    source = _source()
    return region_sim_map(replace(source, edges=tuple(e for e in source.edges if not e.inferred)), region)


@functools.cache
def _tables(ids: tuple[int, ...]) -> ExplosiveTables:
    return explosives.build_tables(_region(ids), CollisionMesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=int)))


def _learner_init(target: int, players: int) -> LearnerState:
    """Every learner's goal is to move to the area `target`."""
    goals = GoalState(*no_action(players))._replace(
        kind=jnp.full(players, MOVE_TO, jnp.int32), area=jnp.full(players, target, jnp.int32)
    )
    return LearnerState(goals, skill_state(players, LEARNERS + OPPONENTS, ROUTE_WIDTH), idle_skill_intents(players))


def _opponent_init(players: int) -> Any:
    return skill_state(players, LEARNERS + OPPONENTS, 1)


def _batch(ids: tuple[int, ...], target: int, time_limit: float, level0: Any = _LEVEL0) -> JaxBatch:
    """Level-1 style teams on the areas `ids` of the fixture: learners sent to the area `target` and played by a
    scripted level 0, shooting opponents, guns, grenades thrown at the nearest enemy and the sight memory. Batches
    with the same `level0` object share their trace keys."""
    sim = _region(ids)
    ordered = sorted(sim.areas, key=lambda a: a.id)
    size = next_power_of_two(len(ordered))
    # Padded to the bucket with ids past every real one, so the sorted lookup never lands on them.
    lookup = np.full(size, np.iinfo(np.int32).max, np.int32)
    lookup[: len(ordered)] = [a.id for a in ordered]
    centers = np.zeros((size, 3), np.float32)
    centers[: len(ordered)] = [a.center for a in ordered]
    learners = functools.partial(_learners, (jnp.asarray(lookup), jnp.asarray(centers), None))
    teams = {
        LEARNER_TEAM: JaxTeam(learners, functools.partial(_learner_init, target), _PARAMS),
        OPPONENT_TEAM: JaxTeam(_SHOOTING, _opponent_init, _PARAMS),
    }
    policies = JaxPolicies(sim, teams, [a.id for a in ordered], fire_perception=True)
    plugged = Level0Hook(policies, LEARNER_TEAM, level0, _CARRY, latency=1)
    every = [a.id for a in sim.areas]
    agents = [AgentSpec(LEARNER_TEAM, tuple((i,) for i in every)) for _ in range(LEARNERS)]
    agents += [AgentSpec(OPPONENT_TEAM, tuple((i,) for i in every)) for _ in range(OPPONENTS)]
    weapons = attacker_weapons(len(agents))
    throws = [ExplosiveCommand(r, 3 + r, 0, "frag", -1) for r in range(ROUNDS)]
    throws += [ExplosiveCommand(r, 5, LEARNERS, "smoke", -1) for r in range(ROUNDS)]
    hooks = (
        plugged,
        JaxExplosives(_tables(ids), [{"frag": 1, "smoke": 1}] * len(agents), throws, features=_FRAG),
        JaxEngagement(["rifle"] * len(agents), guns=kit_guns(weapons), team_kill_credit=True, count_rounds=True),
        JaxSightMemory(),
    )
    return JaxBatch(
        sim,
        agents,
        seed=7,
        rounds=ROUNDS,
        time_limit=time_limit,
        hooks=hooks,
        ends_on_arrival=False,
        bucket=next_power_of_two,
    )


# How far a decimal of two programs may be apart, for each unit of its size (and of 1 for a smaller one). A batch alone
# and two batches together are two compiled programs, and those may round the last digit of a 32-bit number (6e-8 of it)
# differently. The largest difference seen in 70 ticks is 6e-7.
ROUNDING = 2e-6


def _arrays(batch: JaxBatch) -> dict[str, np.ndarray]:
    """Every array of the core state and of each hook state, by name, the sight and the tick."""
    out = {f"core.{name}": np.asarray(value) for name, value in batch.state.items()}
    for i, own in enumerate(batch.hook_state):
        out |= {f"hook{i}.{name}": np.asarray(value) for name, value in own.items()}
    return {**out, "sight": np.asarray(batch.sight), "tick": np.asarray(batch.tick)}


def _bytes(batch: JaxBatch) -> dict[str, bytes]:
    return {name: value.tobytes() for name, value in _arrays(batch).items()}


def _assert_same_but_for_rounding(one: JaxBatch, other: JaxBatch) -> None:
    """Whole numbers, flags and missing values are the same, and decimals are but for `ROUNDING`."""
    left, right = _arrays(one), _arrays(other)
    assert left.keys() == right.keys()
    for name, a in left.items():
        b = right[name]
        if not np.issubdtype(a.dtype, np.floating):
            assert a.tobytes() == b.tobytes(), name
            continue
        assert np.array_equal(np.isfinite(a), np.isfinite(b)), name
        assert np.array_equal(a[~np.isfinite(a)], b[~np.isfinite(b)], equal_nan=True), name
        a, b = a[np.isfinite(a)], b[np.isfinite(b)]  # noqa: PLW2901
        assert (np.abs(a - b) <= ROUNDING * np.maximum(np.abs(a), 1.0)).all(), name


# Two regions of the fixture whose areas (5 and 6) and edges (12 and 14) fall in the same buckets, the learners of
# the larger one sent to the area the smaller lacks; and time limits so the smaller one finishes first.
SMALL, LARGE = (1, 2, 5, 9, 10), (1, 2, 3, 5, 9, 10)
SMALL_TARGET, LARGE_TARGET = 10, 3
SHORT, LONG = 1.2, 2.0


def test_batches_stepped_together_match_each_batch_stepped_alone() -> None:
    # Each batch stepped alone has a level 0 of its own, so no two share a kept program: a value one program
    # took from the first batch it was traced on shows as a difference.
    alone = [
        _batch(SMALL, SMALL_TARGET, SHORT, frozen_level0(scripted_level0, ())),
        _batch(LARGE, LARGE_TARGET, LONG, frozen_level0(scripted_level0, ())),
    ]
    together = [_batch(SMALL, SMALL_TARGET, SHORT), _batch(LARGE, LARGE_TARGET, LONG)]
    # The same program with a copy of itself as the other batch: what the other batch is changes no bit.
    paired = [[_batch(SMALL, SMALL_TARGET, SHORT) for _ in "ab"], [_batch(LARGE, LARGE_TARGET, LONG) for _ in "ab"]]
    assert [len(b.sim_map.areas) for b in together] == [len(SMALL), len(LARGE)]
    assert together[0]._vis.shape == together[1]._vis.shape
    ticks = 0
    while not all(b.finished for b in together):
        for b in alone:
            b.step()
        step_together(together)
        for pair in paired:
            step_together(pair)
        ticks += 1
        for i, (a, t) in enumerate(zip(alone, together, strict=True)):
            _assert_same_but_for_rounding(a, t)
            assert _bytes(t) == _bytes(paired[i][i])
    # The short batch finished first and stayed as it was while the long one played on.
    assert together[0].tick < together[1].tick == ticks
    # The ticks played something: a grenade or a smoke cloud went off.
    assert any(np.asarray(v).any() for k, v in together[1].hook_state[1].items() if "blast" in k or "smoke" in k)
