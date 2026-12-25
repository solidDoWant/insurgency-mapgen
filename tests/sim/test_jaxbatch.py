"""The JAX simulator core: compiled loops, device state and stepping."""

from __future__ import annotations

import dataclasses
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.analyze.output import dumps
from mapgen.cli import build_parser
from mapgen.sim import jaxbatch
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.engagement import DEFAULT_PARAMS as ENGAGEMENT_PARAMS
from mapgen.sim.jaxbatch import (
    DeviceState,
    JaxBatch,
    JaxCheckpointRules,
    JaxEngagement,
    _InputsMemo,
    _StepKey,
    clear_loop_cache,
    loop_traces,
)
from mapgen.sim.jaxcache import drain_compiles
from mapgen.sim.jaxscripted import scripted_policies
from mapgen.sim.routes import DEFAULT_PARAMS as SCRIPTED_PARAMS
from mapgen.sim.routes import ScriptedParams
from mapgen.sim.settings import ROUND_SERVER, EngagementParams, GameSettings, TrainingWaves
from tests.sim.jax_support import ATTACK, DEFEND, corridor_map, count_host_copies, state_bytes


def test_the_bench_command_plays_on_the_jax_core_by_default() -> None:
    arguments = build_parser().parse_args(["sim", "bench", "some_map.json"])
    assert arguments.backend == "jax"


# A time limit no other test uses, so the first play of the vectors below compiles its own loop.
_UNSHARED_LIMIT = 61.7


def _corridor_batch(
    attack: ScriptedParams,
    engagement: EngagementParams,
    settings: GameSettings = ROUND_SERVER,
    waves: TrainingWaves | None = None,
) -> tuple[JaxBatch, JaxCheckpointRules]:
    sim = corridor_map()
    agents = [AgentSpec(ATTACK, ((1,),))] * 3 + [AgentSpec(DEFEND, ((10,),))] * 3
    rules = JaxCheckpointRules(sim, settings, waves=waves)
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
        capture_respawns=False,
    )
    args = (SCRIPTED_PARAMS, ENGAGEMENT_PARAMS)
    clear_loop_cache()
    before = loop_traces()
    shared = [_play_corridor(*args, ROUND_SERVER), _play_corridor(*args, other)]
    assert loop_traces() - before == 1
    clear_loop_cache()
    assert shared[1] == _play_corridor(*args, other)
    assert shared[0] != shared[1]


@pytest.mark.parametrize(
    "waves", [(None, None), (TrainingWaves(), TrainingWaves(7, 13, 3, wave_dpr_defenders_finale=0.7))]
)
def test_stepping_a_batch_with_other_game_settings_compiles_nothing(waves: tuple[Any, Any]) -> None:
    args = (SCRIPTED_PARAMS, ENGAGEMENT_PARAMS)
    other = dataclasses.replace(ROUND_SERVER, capture_time=9.5, speedup_rate=0.4)
    first, _ = _corridor_batch(*args, ROUND_SERVER, waves[0])
    for _ in range(3):
        first.step()
    drain_compiles()
    second, _ = _corridor_batch(*args, other, waves[1])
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


def test_the_key_of_a_step_stays_one_object_until_a_shape_a_type_or_the_inputs_change() -> None:
    keys, inputs = _StepKey("step", "sense"), ("inputs",)
    zeros = jnp.zeros((2, 3), jnp.float32)
    first = keys(inputs, ({"a": zeros, "b": np.zeros(2, np.int32)}, 1.0))
    assert keys(inputs, ({"a": zeros + 1, "b": np.ones(2, np.int32)}, 2.0)) is first
    others = [
        ({"a": jnp.zeros((3, 2), jnp.float32), "b": np.zeros(2, np.int32)}, 1.0),
        ({"a": jnp.zeros((2, 3), jnp.int32), "b": np.zeros(2, np.int32)}, 1.0),
        ({"a": zeros, "b": np.zeros(3, np.int32)}, 1.0),
        ({"a": zeros, "c": np.zeros(2, np.int32)}, 1.0),
        ({"a": zeros, "b": np.zeros(2, np.int32)}, jnp.asarray(1.0)),
    ]
    for args in others:
        assert keys(inputs, args) != first
    # On the device the type of an array is the program's own.
    whole, real = (keys(inputs, ({"a": zeros, "b": jnp.zeros(2, dtype)}, 1.0)) for dtype in (jnp.int32, jnp.float32))
    assert whole != real
    # A compiled function reads an array of 64 bits on the host as one of 32, so both play one program.
    assert keys(inputs, ({"a": zeros, "b": np.zeros(2, np.int64)}, 1.0)) == first
    # Another batch with equal inputs gets an equal key, so it finds the step the first one kept.
    again = _StepKey("step", "sense")(
        ("inputs",), ({"a": np.zeros((2, 3), np.float32), "b": np.zeros(2, np.int32)}, 1.0)
    )
    assert again == first
    assert hash(again) == hash(first)
    assert keys(("other",), ({"a": zeros, "b": np.zeros(2, np.int32)}, 1.0)) != first
    assert _StepKey("step", "finish")(inputs, ({"a": zeros, "b": np.zeros(2, np.int32)}, 1.0)) != first


def test_a_part_of_a_run_forgets_its_own_programs_and_no_earlier_ones() -> None:
    before = jaxbatch._shared_step("before")
    with jaxbatch.own_programs():
        assert jaxbatch._shared_step("before") is before
        jaxbatch._shared_step("inside")
    assert "inside" not in jaxbatch._steps
    assert jaxbatch._shared_step("before") is before
    del jaxbatch._steps["before"]
