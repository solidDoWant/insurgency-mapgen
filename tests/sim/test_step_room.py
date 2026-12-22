"""How many compiled steps the process keeps (`keep_steps`), and what a kind of batch without room costs."""

from __future__ import annotations

from collections.abc import Hashable, Iterator
from typing import Any

import numpy as np
import pytest

from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.jaxbatch import STEP_ROOM, JaxBatch, State, clear_loop_cache, keep_steps, step_traces
from tests.sim.jax_support import ATTACK, DEFEND, corridor_map

MAP = corridor_map()
# A batch of one hook has four steps: place, sense, the hook, finish.
KINDS = STEP_ROOM // 4 + 4


class _Kind:
    """A hook whose number is a constant of its program, as the rules of an environment are."""

    def __init__(self, kind: int) -> None:
        self.kind = kind

    def trace_key(self) -> Hashable:
        return self.kind

    def setup(self, batch: JaxBatch) -> State:
        return {"sum": np.zeros(batch.alive.shape[0], np.int32)}

    def tick(self, batch: JaxBatch, core: State, own: State, *, sight: Any, key: Any, tick: Any) -> tuple[State, State]:
        del batch, sight, key, tick
        return core, {"sum": own["sum"] + self.kind}


def _play_every_kind() -> int:
    """Steps a new batch of each kind once, in turn; how many steps were traced for it."""
    before = step_traces()
    for kind in range(KINDS):
        agents = [AgentSpec(ATTACK, ((1,),)), AgentSpec(DEFEND, ((10,),))]
        batch = JaxBatch(MAP, agents, seed=1, rounds=1, time_limit=60.0, hooks=(_Kind(kind),), ends_on_arrival=False)
        batch.step()
        assert int(np.asarray(batch.hook_state[0]["sum"])[0]) == kind
    return step_traces() - before


@pytest.fixture(autouse=True)
def _usual_room() -> Iterator[None]:
    clear_loop_cache()
    yield
    keep_steps(STEP_ROOM)
    clear_loop_cache()


def test_with_room_for_every_kind_a_second_pass_traces_nothing() -> None:
    keep_steps(2 * STEP_ROOM)
    assert STEP_ROOM < _play_every_kind() <= 2 * STEP_ROOM
    assert _play_every_kind() == 0


def test_without_that_room_a_second_pass_traces_every_step_again() -> None:
    assert _play_every_kind() == _play_every_kind() > STEP_ROOM


def test_less_room_drops_the_steps_past_it_at_once() -> None:
    keep_steps(2 * STEP_ROOM)
    every = _play_every_kind()
    keep_steps(1)
    assert _play_every_kind() == every
