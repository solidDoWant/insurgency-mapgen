"""The `play` batch loop keeps its work on the device, its size does not grow with the agents, and the scripted
policies play the same rounds as before their walks became next-hop lookups."""

from __future__ import annotations

import hashlib
import re

import numpy as np

from mapgen.sim import play
from mapgen.sim.workload import objective_scenario
from tests.sim.jax_support import corridor_map

# The ops that leave the device in a loop: host transfers, and custom calls (a Python callback is one). Only op
# names match: the text also holds source names and stack frames.
HOST_WORK = re.compile(
    r"\b(?:infeed|outfeed|send|send-done|recv|recv-done|custom-call)\(|stablehlo\.(?:infeed|outfeed|send|recv|custom_call)\b"
)

# The SHA-256 of `play`'s per-round arrays and two round records on the corridor map (2 against 2, seed 5,
# 4 rounds of 60 s), as the scripted policies played them when every walk was written out edge by edge.
PLAYED_SHA256 = "fe3e1a895ed2d02b7951220360c9c8fc485c2411a43e69fa63c21d1f6d39bf9d"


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


def test_the_scripted_policies_play_the_same_bytes_as_full_walks() -> None:
    scenario = objective_scenario(corridor_map(), 2, 2, time_limit=60.0)
    _, arrays, records = play.play(scenario, seed=5, rounds=4, record=[0, 3])
    digest = hashlib.sha256()
    for name in sorted(arrays):
        digest.update(np.ascontiguousarray(arrays[name]).tobytes())
    for r in sorted(records):
        for name in sorted(records[r]):
            digest.update(np.ascontiguousarray(records[r][name]).tobytes())
    assert digest.hexdigest() == PLAYED_SHA256
