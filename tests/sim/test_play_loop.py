"""The `play` batch loop keeps its work on the device, its size does not grow with the agents, and the scripted
policies play the same rounds as before their walks became next-hop lookups."""

from __future__ import annotations

import functools
import hashlib
import re

import numpy as np
import pytest

from mapgen.sim import play
from mapgen.sim.jaxbatch import JaxBatch, JaxPolicies, clear_loop_cache
from mapgen.sim.workload import objective_scenario
from tests.sim.jax_support import corridor_map

# The ops that leave the device in a loop: host transfers, and custom calls (a Python callback is one). Only op
# names match: the text also holds source names and stack frames.
HOST_WORK = re.compile(
    r"\b(?:infeed|outfeed|send|send-done|recv|recv-done|custom-call)\(|stablehlo\.(?:infeed|outfeed|send|recv|custom_call)\b"
)

# The SHA-256 of what the walks decide in `play` on the corridor map (2 against 2, seed 5, 4 rounds of 60 s):
# the per-round arrays and two rounds' per-tick records named below. The walks were checked against walks written
# out edge by edge with the same random draws; the pin keeps the bytes from changing unnoticed since.
ROUND_ARRAYS = ("outcome", "ended_at", "stage_done", "alive_at_end", "positions_at_end")
RECORD_ARRAYS = ("stage", "progress", "alive", "positions", "aim")
PLAYED_SHA256 = "11c65649bb4df4cef52b6de8e4fa70ff636d4c7647801033799b680b1d4aa005"


@functools.cache
def _loop_text(agents: int) -> tuple[str, str]:
    scenario = objective_scenario(corridor_map(), agents, agents, time_limit=30.0)
    run = play._Play(scenario, seed=5, rounds=2, first_round=0)
    return run.batch.loop_text()


def test_the_play_loop_has_no_host_transfer_or_callback() -> None:
    lowered, compiled = _loop_text(2)
    assert HOST_WORK.findall(lowered) == []
    assert HOST_WORK.findall(compiled) == []


def test_the_play_loop_has_the_same_loops_and_ops_for_more_agents() -> None:
    small, small_compiled = _loop_text(2)
    large, large_compiled = _loop_text(4)
    assert len(re.findall(r"stablehlo\.while", small)) == len(re.findall(r"stablehlo\.while", large))
    assert len(re.findall(r"\bwhile\(", small_compiled)) == len(re.findall(r"\bwhile\(", large_compiled))
    assert len(re.findall(r"= stablehlo\.", small)) == len(re.findall(r"= stablehlo\.", large))


def test_the_scripted_policies_add_no_loop_to_the_gpu_play_loop() -> None:
    # A loop inside the tick costs the GPU a device-to-host copy of its condition at every pass. The CPU
    # lowering rolls the random draws into loops, the GPU's does not, so the check reads the GPU's lowering.
    scenario = objective_scenario(corridor_map(), 2, 2, time_limit=30.0)
    batch = play._Play(scenario, seed=5, rounds=2, first_round=0).batch
    with_policies = batch.lowered_loop_text("cuda")
    policies = next(i for i, hook in enumerate(batch.hooks) if isinstance(hook, JaxPolicies))
    batch.hooks = batch.hooks[:policies] + batch.hooks[policies + 1 :]
    batch.hook_state = batch.hook_state[:policies] + batch.hook_state[policies + 1 :]
    without = batch.lowered_loop_text("cuda")
    assert with_policies.count("stablehlo.while") == without.count("stablehlo.while")


def test_the_scripted_policies_play_the_same_bytes_as_full_walks() -> None:
    assert _played_digest() == PLAYED_SHA256


def test_the_scripted_policies_play_the_same_bytes_on_every_run() -> None:
    assert _played_digest() == _played_digest()


def _played_digest() -> str:
    scenario = objective_scenario(corridor_map(), 2, 2, time_limit=60.0)
    _, arrays, records = play.play(scenario, seed=5, rounds=4, record=[0, 3])
    digest = hashlib.sha256()
    for name in ROUND_ARRAYS:
        digest.update(np.ascontiguousarray(arrays[name]).tobytes())
    for r in sorted(records):
        for name in RECORD_ARRAYS:
            digest.update(np.ascontiguousarray(records[r][name]).tobytes())
    return digest.hexdigest()


def _run(monkeypatch: pytest.MonkeyPatch, *, chunked: bool) -> JaxBatch:
    """The corridor batch of the hash above, played without recording by the chunked loop or one tick a pass."""
    monkeypatch.setattr(JaxBatch, "CHUNKED", chunked)
    scenario = objective_scenario(corridor_map(), 2, 2, time_limit=30.0)
    batch = play._Play(scenario, seed=5, rounds=2, first_round=0).batch
    batch.run()
    return batch


@functools.cache
def _unchunked() -> JaxBatch:
    """The reference batch, played one tick a pass; the two chunked-loop tests compare against the same one."""
    with pytest.MonkeyPatch.context() as patch:
        return _run(patch, chunked=False)


def _same_state(a: JaxBatch, b: JaxBatch) -> bool:
    return a.state.keys() == b.state.keys() and all(
        np.asarray(a.state[k]).tobytes() == np.asarray(b.state[k]).tobytes() for k in a.state
    )


def test_the_play_loop_returns_to_the_host_at_most_once_every_sixteen_ticks(monkeypatch: pytest.MonkeyPatch) -> None:
    # A GPU waits for the host at every pass of the outer loop, so the passes, not the ticks, set its pace.
    # The CPU plays one tick a pass, so the check asks for the GPU's chunked loop.
    batch = _run(monkeypatch, chunked=True)
    assert batch.tick == int(batch.state["ended_tick"].max())
    assert 0 < batch.loop_passes <= batch.tick / 16
    assert batch.exact_chunks == 0
    assert _same_state(batch, _unchunked())


def test_the_exact_movement_path_plays_the_same_bytes(monkeypatch: pytest.MonkeyPatch) -> None:
    # With no edge steps outside the movement loop, every chunk in which an agent walks is played again on
    # the exact path; the rounds must not change.
    clear_loop_cache()
    monkeypatch.setattr(JaxBatch, "MOVE_PASSES", 0)
    try:
        batch = _run(monkeypatch, chunked=True)
        assert batch.exact_chunks > 0
        assert batch.tick == int(batch.state["ended_tick"].max())
        assert _same_state(batch, _unchunked())
    finally:
        clear_loop_cache()


def test_the_scripted_policies_add_no_distance_computation_to_the_compiled_play_loop() -> None:
    # The policies aim at the nearest enemy and the engagement model shoots at it: both read the distance
    # between every two agents, so the compiled loop computes it once a tick and the policies add no square root.
    scenario = objective_scenario(corridor_map(), 2, 2, time_limit=30.0)
    batch = play._Play(scenario, seed=5, rounds=2, first_round=0).batch
    roots = re.compile(r"= \S+ sqrt\(")
    with_policies = len(roots.findall(batch.loop_text()[1]))
    policies = next(i for i, hook in enumerate(batch.hooks) if isinstance(hook, JaxPolicies))
    batch.hooks = batch.hooks[:policies] + batch.hooks[policies + 1 :]
    batch.hook_state = batch.hook_state[:policies] + batch.hook_state[policies + 1 :]
    without = len(roots.findall(batch.loop_text()[1]))
    assert without > 0
    assert with_policies == without


def test_the_play_loop_takes_no_square_root_of_the_whole_distance_matrix() -> None:
    # The policies and the engagement model only compare the distances between agents, so the loop keeps
    # them squared and takes the root of the one distance each shooter's hit rate needs.
    scenario = objective_scenario(corridor_map(), 2, 2, time_limit=30.0)
    compiled = play._Play(scenario, seed=5, rounds=2, first_round=0).batch.loop_text()[1]
    roots = re.findall(r"= f32\[([\d,]*)\]\S* sqrt\(", compiled)
    assert roots
    assert "2,4,4" not in roots
