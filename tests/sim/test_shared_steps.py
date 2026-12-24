"""A compiled step that batches share is right for each of them, also when JAX has dropped its own caches in between: it
is then traced again, and the batch that it was first traced for has changed since."""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterator
from typing import Any

import jax
import numpy as np
import pytest

from mapgen.sim import level2env, level2stage
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.jaxbatch import FramesTogether, JaxBatch, State, _games, clear_loop_cache, step_together, step_traces
from mapgen.sim.level2commanders import play_whole
from tests.sim.jax_support import ATTACK, DEFEND, corridor_map

MAP = corridor_map()
TICKS = 4


@pytest.fixture(autouse=True)
def _own_steps() -> Iterator[None]:
    clear_loop_cache()
    yield
    clear_loop_cache()


class _Led:
    """A memory that counts the ticks of a play while somebody leads, as level 2's commanders do."""

    def __init__(self) -> None:
        self.leading = False

    def trace_key(self) -> Hashable:
        return self.leading

    def setup(self, batch: JaxBatch) -> State:
        return {"asked": np.zeros(batch.alive.shape[0], np.int32)}

    def tick(self, batch: JaxBatch, core: State, own: State, *, sight: Any, key: Any, tick: Any) -> tuple[State, State]:
        del batch, sight, key, tick
        return core, own

    def before(self, batch: JaxBatch, core: State, owns: list[State], *, tick: Any) -> tuple[State, list[State]]:
        del batch, tick
        return core, [{"asked": owns[0]["asked"] + 1}] if self.leading else owns

    def after(self, batch: JaxBatch, core: State, owns: list[State], *, seen: State, tick: Any) -> list[State]:
        del batch, core, seen, tick
        return owns


def _batch() -> JaxBatch:
    agents = [AgentSpec(ATTACK, ((1,),)), AgentSpec(DEFEND, ((10,),))]
    return JaxBatch(MAP, agents, seed=1, rounds=1, time_limit=60.0, hooks=(_Led(),), ends_on_arrival=False)


def _led(batch: JaxBatch) -> _Led:
    hook = batch.hooks[0]
    assert isinstance(hook, _Led)
    return hook


def _alone(batches: list[JaxBatch]) -> None:
    for batch in batches:
        batch.play(TICKS)


def _in_one_loop(batches: list[JaxBatch]) -> None:
    FramesTogether(batches, len(batches)).prepare_play([TICKS] * len(batches))()


def _frames(batches: list[JaxBatch]) -> None:
    for shown in FramesTogether(batches, len(batches)).frames(TICKS):
        assert len(list(shown)) == TICKS


def _ticks(batches: list[JaxBatch]) -> None:
    for _ in range(TICKS):
        step_together(batches)


@pytest.mark.parametrize("play", [_alone, _in_one_loop, _frames, _ticks])
def test_a_later_play_is_led_after_jax_dropped_its_programs(play: Callable[[list[JaxBatch]], None]) -> None:
    asked = []
    for _ in range(2):
        batches, traced = [_batch(), _batch()], step_traces()
        for batch in batches:
            _led(batch).leading = True
            batch.forget_loops()
        play(batches)
        assert step_traces() > traced
        asked.append([int(np.asarray(batch.hook_state[0]["asked"])[0]) for batch in batches])
        for batch in batches:
            _led(batch).leading = False
        # As after the links of a map are built, and where a stage of training ends.
        jax.clear_caches()
    assert asked == [[TICKS] * 2] * 2


def test_the_commanders_of_a_second_level2_play_are_asked_too() -> None:
    config = level2env.Level2Config(
        stage=level2env.LEVEL2_STAGES[0], attackers=1, defenders=1, rounds=1, opponent_commanded=True, time_limit=2.0
    )
    asked = []
    for _ in range(2):
        env = level2env.Level2Env(MAP, config, 3)
        attack = level2env.scripted_commander(env.sim_map, tables=env.tables)
        log = play_whole(env, attack, level2stage.scripted_defend_commander(env.sim_map))
        asked.append(np.asarray(log.asked).tolist())
        jax.clear_caches()
    assert any(asked[0][0])
    assert asked[1] == asked[0]


def test_a_first_tick_with_a_64_bit_state_of_the_host_plays_the_program_of_the_later_ticks() -> None:
    batch = _batch()
    batch.state["health"] = np.asarray(batch.state["health"], np.float64)
    before = step_traces()
    batch.step()
    first = step_traces()
    assert first > before
    # The state now comes from the device, in 32 bits.
    assert np.asarray(batch.state["health"]).dtype == np.float32
    batch.step()
    assert step_traces() == first


def test_groups_of_any_number_of_plays_are_cut_apart_by_one_program() -> None:
    before, ended = _games._cache_size(), []  # ty: ignore[missing-attribute]
    for plays in (2, 3, 4):
        batches = [_batch() for _ in range(plays)]
        ends = FramesTogether(batches, 4).prepare_play([TICKS - k for k in range(plays)])()
        ended.append([int(end) for end in ends])
        assert all(int(np.asarray(batch.hook_state[0]["asked"])[0]) == 0 for batch in batches)
    assert ended == [[TICKS - k for k in range(plays)] for plays in (2, 3, 4)]
    assert _games._cache_size() == before + 1  # ty: ignore[missing-attribute]
