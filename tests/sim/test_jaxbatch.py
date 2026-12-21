"""The JAX simulator core against the NumPy core, in distribution, on the checkpoint fixture map."""

from __future__ import annotations

import dataclasses
import statistics
from pathlib import Path
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.analyze.output import dumps
from mapgen.cli import build_parser
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.checkpoint import CheckpointRules
from mapgen.sim.core import Batch
from mapgen.sim.engagement import DEFAULT_PARAMS as ENGAGEMENT_PARAMS
from mapgen.sim.engagement import Engagement
from mapgen.sim.jaxbatch import (
    DeviceState,
    JaxBatch,
    JaxCheckpointRules,
    JaxEngagement,
    _InputsMemo,
    clear_loop_cache,
    loop_traces,
)
from mapgen.sim.jaxcache import drain_compiles
from mapgen.sim.jaxscripted import scripted_policies
from mapgen.sim.map import SimMap
from mapgen.sim.routes import DEFAULT_PARAMS as SCRIPTED_PARAMS
from mapgen.sim.routes import ScriptedParams
from mapgen.sim.screen import load_sim_map
from mapgen.sim.settings import ROUND_SERVER, EngagementParams, GameSettings
from tests.sim.jax_support import ATTACK, DEFEND, corridor_map, count_host_copies, state_bytes

BSP = Path(__file__).parents[1] / "fixtures" / "fixture_checkpoint" / "fixture_checkpoint.bsp"
ROUNDS = 400
TIME_LIMIT = 120.0
# About a third of the rounds take the objective, so with 400 rounds each the standard error of the
# difference of the two means is about 0.033 objectives; the times per objective spread by a few
# seconds, about 0.4 seconds for the difference. Both tolerances allow about 3 standard errors.
OBJECTIVES_TOLERANCE = 0.1
SECONDS_TOLERANCE = 1.5


def _agents(sim: SimMap) -> list[AgentSpec]:
    stage = sim.stages[0]
    assert sim.attacking_team is not None
    assert stage.attacker_spawn is not None
    assert stage.defender_spawn is not None
    assert stage.objective is not None
    attack = (stage.attacker_spawn.nav_areas[0], stage.objective.nav_areas[0])
    defend = (stage.defender_spawn.nav_areas[0],)
    defending_team = next(t for t in (2, 3) if t != sim.attacking_team)
    return [AgentSpec(sim.attacking_team, (attack,)) for _ in range(3)] + [
        AgentSpec(defending_team, (defend,)) for _ in range(3)
    ]


def _objectives_and_times(backend: str, seed: int) -> tuple[float, float]:
    sim = load_sim_map(BSP)
    weapons = ["rifle"] * 6
    if backend == "jax":
        jax_rules = JaxCheckpointRules(sim, ROUND_SERVER)
        rules: CheckpointRules | JaxCheckpointRules = jax_rules
        batch: Batch | JaxBatch = JaxBatch(
            sim,
            _agents(sim),
            seed=seed,
            rounds=ROUNDS,
            time_limit=TIME_LIMIT,
            hooks=(JaxEngagement(weapons), jax_rules),
            ends_on_arrival=False,
        )
    else:
        rules = CheckpointRules(sim, ROUND_SERVER)
        # Both cores see through the ray matrix alone, so the comparison is about the rest of the core.
        batch = Batch(
            sim,
            _agents(sim),
            seed=seed,
            rounds=ROUNDS,
            time_limit=TIME_LIMIT,
            hooks=(Engagement(weapons), rules),
            ends_on_arrival=False,
            refine_sight=lambda _map, _positions, _areas, candidates: candidates,
        )
    batch.run()
    rounds = rules.document(batch)["rounds"]  # type: ignore[arg-type]
    assert isinstance(rounds, list)
    done = [t for r in rounds for t in r["stages_done"] if t is not None]
    return len(done) / len(rounds), statistics.fmean(done)


def test_the_jax_core_agrees_with_the_numpy_core_on_objectives_and_time_per_objective() -> None:
    reference_objectives, reference_seconds = _objectives_and_times("numpy", seed=11)
    objectives, seconds = _objectives_and_times("jax", seed=12)
    # The rounds must both take objectives and fail to, or agreeing would mean little.
    assert 0.1 < reference_objectives < 0.9
    assert abs(objectives - reference_objectives) < OBJECTIVES_TOLERANCE
    assert abs(seconds - reference_seconds) < SECONDS_TOLERANCE


def test_the_bench_command_plays_on_the_jax_core_by_default() -> None:
    arguments = build_parser().parse_args(["sim", "bench", "some_map.json"])
    assert arguments.backend == "jax"


# A time limit no other test uses, so the first play of the vectors below compiles its own loop.
_UNSHARED_LIMIT = 61.7


def _corridor_batch(
    attack: ScriptedParams, engagement: EngagementParams, settings: GameSettings = ROUND_SERVER
) -> tuple[JaxBatch, JaxCheckpointRules]:
    sim = corridor_map()
    agents = [AgentSpec(ATTACK, ((1,),))] * 3 + [AgentSpec(DEFEND, ((10,),))] * 3
    rules = JaxCheckpointRules(sim, settings)
    hooks = (
        scripted_policies(sim, attackers=ATTACK, defenders=DEFEND, attack=attack),
        JaxEngagement(["rifle"] * len(agents), engagement),
        rules,
    )
    batch = JaxBatch(sim, agents, seed=11, rounds=4, time_limit=_UNSHARED_LIMIT, hooks=hooks, ends_on_arrival=False)
    return batch, rules


def _play_corridor(
    attack: ScriptedParams, engagement: EngagementParams, settings: GameSettings = ROUND_SERVER
) -> bytes:
    batch, rules = _corridor_batch(attack, engagement, settings)
    batch.run()
    state = b"".join(batch.state[name].tobytes() for name in sorted(batch.state))
    return dumps({"batch": batch.document(), "rules": rules.document(batch)}) + state


def test_two_parameter_vectors_share_one_compiled_loop_and_each_plays_as_a_fresh_run() -> None:
    first = (SCRIPTED_PARAMS, ENGAGEMENT_PARAMS)
    second = (
        dataclasses.replace(SCRIPTED_PARAMS, aggression=0.1, spread=0.6, reaction=0.9, spacing_seconds=2.5),
        dataclasses.replace(ENGAGEMENT_PARAMS, reaction_time=1.2),
    )
    clear_loop_cache()
    before = loop_traces()
    shared = [_play_corridor(*first), _play_corridor(*second)]
    assert loop_traces() - before == 1
    # The first play compiled from an empty cache, so it already is a fresh run; replay only the second.
    clear_loop_cache()
    assert shared[1] == _play_corridor(*second)
    assert shared[0] != shared[1]


def test_batches_with_other_game_settings_share_one_compiled_loop_and_each_plays_as_a_fresh_run() -> None:
    other = dataclasses.replace(
        ROUND_SERVER,
        capture_time=9.5,
        speedup_rate=0.4,
        speedup_max=2,
        counterattack_chance=0.25,
        wave_dpr_attackers=0.3,
        wave_dpr_defenders_finale=0.7,
        wave_count_attackers=7,
        wave_count_defenders=13,
    )
    args = (SCRIPTED_PARAMS, ENGAGEMENT_PARAMS)
    clear_loop_cache()
    before = loop_traces()
    shared = [_play_corridor(*args, ROUND_SERVER), _play_corridor(*args, other)]
    assert loop_traces() - before == 1
    clear_loop_cache()
    assert shared[1] == _play_corridor(*args, other)
    assert shared[0] != shared[1]


def test_stepping_a_batch_with_other_game_settings_compiles_nothing() -> None:
    args = (SCRIPTED_PARAMS, ENGAGEMENT_PARAMS)
    other = dataclasses.replace(ROUND_SERVER, capture_time=9.5, speedup_rate=0.4, wave_count_defenders=13)
    first, _ = _corridor_batch(*args, ROUND_SERVER)
    for _ in range(3):
        first.step()
    drain_compiles()
    second, _ = _corridor_batch(*args, other)
    for _ in range(3):
        second.step()
    assert drain_compiles() == {}


def test_a_step_leaves_the_state_on_the_device(monkeypatch: pytest.MonkeyPatch) -> None:
    batch, _ = _corridor_batch(SCRIPTED_PARAMS, ENGAGEMENT_PARAMS)
    batch.step()
    assert isinstance(batch.state, DeviceState)
    copied = count_host_copies(monkeypatch)
    batch.step()
    # Only whether each round is over leaves the device: a step asks it before it plays.
    assert copied == [state_bytes({"round_over": batch.state.raw("round_over")})]
    # Reading an entry copies that entry alone.
    del copied[:]
    positions = batch.state["positions"]
    assert copied == [positions.nbytes]
    assert "route_edges" in batch.state.on_device()


def test_a_host_change_to_the_state_reaches_the_next_step() -> None:
    batch, _ = _corridor_batch(SCRIPTED_PARAMS, ENGAGEMENT_PARAMS)
    batch.step()
    # The tick an agent first saw an enemy is kept once set; a host write to it in place stays.
    batch.state["seen_tick"][0, 0] = 1234
    batch.step()
    assert batch.state["seen_tick"][0, 0] == 1234


def test_stepping_one_tick_at_a_time_ends_in_the_state_of_the_whole_batch_loop() -> None:
    stepped, _ = _corridor_batch(SCRIPTED_PARAMS, ENGAGEMENT_PARAMS)
    looped, _ = _corridor_batch(SCRIPTED_PARAMS, ENGAGEMENT_PARAMS)
    while not stepped.finished:
        stepped.step()
    looped.run()
    assert stepped.tick == looped.tick
    for name in looped.state:
        assert stepped.state[name].dtype == looped.state[name].dtype
        np.testing.assert_allclose(stepped.state[name], looped.state[name], rtol=1e-6, atol=1e-4)


class _Owner:
    def __init__(self) -> None:
        self.weights = jnp.zeros(3)
        self.tick = 0
        self.note: Any = "a"


def test_input_scan_is_kept_while_only_other_attributes_change() -> None:
    owner = _Owner()
    memo = _InputsMemo([owner])
    memo.refresh()
    scanned = memo.inputs
    owner.tick = 1
    owner.note = "b"
    memo.refresh()
    assert memo.inputs is scanned


def test_input_scan_is_redone_when_an_input_is_replaced_or_appears() -> None:
    owner = _Owner()
    memo = _InputsMemo([owner])
    memo.refresh()
    scanned = memo.inputs
    owner.weights = jnp.ones(5)
    memo.refresh()
    assert memo.inputs is not scanned
    assert memo.inputs[0]["weights"].shape == (5,)
    scanned = memo.inputs
    owner.note = jnp.zeros(2)  # a former non-input becomes a device array
    memo.refresh()
    assert memo.inputs is not scanned
    assert sorted(memo.inputs[0]) == ["note", "weights"]
