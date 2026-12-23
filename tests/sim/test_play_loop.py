"""The `play` batch loop keeps its work on the device, has no more loops for more agents, and plays the same rounds
on every run of a seed."""

from __future__ import annotations

import functools
import hashlib
import re
from typing import Any

import numpy as np
import pytest

from mapgen.sim import play
from mapgen.sim.jaxbatch import JaxBatch, clear_loop_cache
from mapgen.sim.workload import objective_scenario
from tests.sim.jax_support import corridor_map

# The ops that leave the device in a loop: host transfers, and custom calls (a Python callback is one). Only op
# names match: the text also holds source names and stack frames.
HOST_WORK = re.compile(
    r"\b(?:infeed|outfeed|send|send-done|recv|recv-done|custom-call)\(|stablehlo\.(?:infeed|outfeed|send|recv|custom_call)\b"
)

# What the bots do in `play`: the per-round arrays and the per-tick records that `_played_digest` reads.
ROUND_ARRAYS = ("outcome", "ended_at", "stage_done", "alive_at_end", "positions_at_end")
RECORD_ARRAYS = ("stage", "progress", "alive", "positions", "aim")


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
    # The motor moves one bot after another, as the engine does (`hullfield.players_move`), so more bots add the ops
    # of their own moves. They add no loop, and a bot that joins many adds no more ops than one that joins few. The
    # GPU's lowering is read, since the CPU's rolls the random draws into loops.
    # From 4 agents a side on, the attackers carry a shotgun, so all three play the same rules.
    texts = [_gpu_loop_text(agents) for agents in (4, 6, 8)]
    loops = [text.count("stablehlo.while") for text in texts]
    assert loops[0] > 0
    assert loops == [loops[0]] * 3
    ops = [_ops_of_every_call(text) for text in texts]
    assert ops[2] - ops[1] <= ops[1] - ops[0]


def _ops_of_every_call(text: str) -> int:
    """The ops of the program `text` with each call counted as the function it calls. The lowering shares one function
    between draws and reductions of one shape, so the written ops also grow where two shapes stop being equal (the
    number of agents and a fixed number of the program)."""
    own: dict[str, int] = {}
    calls: dict[str, list[str]] = {}
    name = ""
    for line in text.splitlines():
        if head := re.match(r"\s*func\.func (?:private |public )?@([\w.$-]+)", line):
            name = head[1]
            own[name], calls[name] = 0, []
        elif name:
            own[name] += "= stablehlo." in line
            calls[name] += re.findall(r"\bcall @([\w.$-]+)", line)

    @functools.cache
    def size(function: str) -> int:
        return own[function] + sum(size(callee) for callee in calls[function])

    return size("main")


def _gpu_loop_text(agents: int) -> str:
    scenario = objective_scenario(corridor_map(), agents, agents, time_limit=30.0)
    return play._Play(scenario, seed=5, rounds=2, first_round=0).batch.lowered_loop_text("cuda")


def _without_first_hook(batch: JaxBatch) -> None:
    """Take the first hook, which plays the policies, out of `batch`."""
    batch.hooks = batch.hooks[1:]
    batch.hook_state = batch.hook_state[1:]


def test_the_scripted_policies_add_no_loop_to_the_gpu_play_loop() -> None:
    # A loop inside the tick costs the GPU a device-to-host copy of its condition at every pass. The CPU
    # lowering rolls the random draws into loops, the GPU's does not, so the check reads the GPU's lowering.
    # The policies play through the motor, so the check covers the motor too.
    scenario = objective_scenario(corridor_map(), 2, 2, time_limit=30.0)
    batch = play._Play(scenario, seed=5, rounds=2, first_round=0).batch
    with_policies = batch.lowered_loop_text("cuda")
    _without_first_hook(batch)
    without = batch.lowered_loop_text("cuda")
    assert with_policies.count("stablehlo.while") == without.count("stablehlo.while")


def test_the_scripted_policies_play_the_same_bytes_on_every_run_of_a_seed() -> None:
    first = _played_digest()
    assert _played_digest() == first
    assert _played_digest(seed=6) != first


def _rounded(array: np.ndarray[Any, Any]) -> bytes:
    """The bytes of `array`, a float one rounded to 4 decimals, so the last bits of a compile do not count."""
    return np.ascontiguousarray(np.round(array.astype(np.float64), 4) if array.dtype.kind == "f" else array).tobytes()


def _played_digest(seed: int = 5) -> str:
    """The SHA-256 of what the bots do on the corridor map: 2 against 2, 4 rounds of 60 s, two of them recorded."""
    scenario = objective_scenario(corridor_map(), 2, 2, time_limit=60.0)
    _, arrays, records = play.play(scenario, seed=seed, rounds=4, record=[0, 3])
    digest = hashlib.sha256()
    for name in ROUND_ARRAYS:
        digest.update(_rounded(arrays[name]))
    for r in sorted(records):
        for name in RECORD_ARRAYS:
            digest.update(_rounded(records[r][name]))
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
    run = play._Play(scenario, seed=5, rounds=2, first_round=0)
    batch = run.batch
    # The policies alone, without the motor, whose own steps need roots.
    batch.hooks = (run.policies, *batch.hooks[1:])
    batch.hook_state = [run.policies.setup(batch), *batch.hook_state[1:]]
    roots = re.compile(r"= \S+ sqrt\(")
    with_policies = len(roots.findall(batch.loop_text()[1]))
    _without_first_hook(batch)
    without = len(roots.findall(batch.loop_text()[1]))
    assert without > 0
    assert with_policies == without


def test_the_play_loop_takes_no_square_root_of_the_whole_distance_matrix() -> None:
    # The policies and the engagement model only compare the distances between agents, so the loop keeps
    # them squared and takes the root of the one distance each shooter's hit rate needs. The one root of a whole matrix
    # is how far each agent is off the way a shooter's rounds leave. These guns have no pellets, so no other rule asks
    # how far an agent stands off a line.
    scenario = objective_scenario(corridor_map(), 2, 2, time_limit=30.0)
    compiled = play._Play(scenario, seed=5, rounds=2, first_round=0).batch.loop_text()[1]
    roots = re.findall(r"= f32\[([\d,]*)\]\S* sqrt\(", compiled)
    assert roots
    assert roots.count("2,4,4") <= 1
