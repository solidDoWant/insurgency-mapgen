"""Over learned lower levels a tick is one call to the device and one transfer, and it gives the bytes of the tick
played hook by hook."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from mapgen.sim import jaxbatch
from mapgen.sim.jaxbatch import JaxBatch
from mapgen.sim.level0tables import map_world
from mapgen.sim.level1pin import Level0Spec
from mapgen.sim.level2env import LEVEL2_STAGES, Level2Env, scripted_commander
from mapgen.sim.level2pin import LowerLevels
from mapgen.sim.level2stage import scripted_defend_commander
from tests.sim.lower_levels import level0_checkpoint, level1_checkpoint
from tests.sim.test_level2_cache import _sim, _tables
from tests.sim.test_level2_frames import CONFIG

SECONDS = 3


@pytest.fixture(scope="module")
def lower(tmp_path_factory: pytest.TempPathFactory) -> LowerLevels:
    root = tmp_path_factory.mktemp("lower")
    level0: Level0Spec = level0_checkpoint(root)
    return LowerLevels(level1=level1_checkpoint(root, level0=level0, sights=True, player_slots=8), level0=level0)


def _env(lower: LowerLevels) -> Level2Env:
    """Both sides commanded over the learned levels, on a map with its walls."""
    sim = map_world(_sim(), _sim().collision_mesh(player_clip=True))
    # The stages of level 1 have every throw but C4.
    stage = LEVEL2_STAGES[-1]
    throws = replace(stage.features.explosives, c4=False)
    stage = replace(stage, features=replace(stage.features, explosives=throws))
    kit = tuple((kind, count) for kind, count in CONFIG.kit if kind != "c4")
    config = replace(CONFIG, stage=stage, kit=kit, opponent_commanded=True, lower=lower, rounds=2)
    env = Level2Env(sim, config, 4, explosive_tables=_tables(), hull_field=sim.hull_field)
    assert env.batch._sight_grid is not None
    return env


def _play(env: Level2Env, seconds: int) -> list[Any]:
    attack, defend = scripted_commander(env.sim_map, tables=env.tables), scripted_defend_commander(env.sim_map)
    return [(*env.step(attack, defend), *env.member_credit()) for _ in range(seconds)]


def _state(env: Level2Env) -> dict[tuple[int, str], Any]:
    """Every entry of the core state (-1) and of each hook's state."""
    states = enumerate((env.batch.state, *env.batch.hook_state), -1)
    return {(i, name): np.array(v) for i, state in states for name, v in jaxbatch.device_tree(state).items()}


def test_a_tick_as_one_program_gives_the_bytes_of_its_hooks_one_by_one(lower: LowerLevels) -> None:
    runs = []
    for one in (True, False):
        env = _env(lower)
        assert env.batch.one_program
        env.batch.one_program = one
        paid = _play(env, SECONDS)
        assert env.level1 is not None
        read = [env.level1.observation(team) for team in np.unique(env.batch.team)]
        runs.append((_state(env), paid, read))
    (got, got_paid, got_read), (want, want_paid, want_read) = runs
    assert got.keys() == want.keys()
    differ = [k for k, v in want.items() if got[k].tobytes() != v.tobytes()]
    assert not differ
    for one_second, other in zip(got_paid, want_paid, strict=True):
        assert all(np.array_equal(a, b) for a, b in zip(one_second, other, strict=True))
    leaves = zip(*(jaxbatch.jax.tree.leaves(r) for r in (got_read, want_read)), strict=True)
    assert all(np.asarray(a).tobytes() == np.asarray(b).tobytes() for a, b in leaves)


def test_what_the_levels_read_of_a_tick_comes_in_one_transfer(
    lower: LowerLevels, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = _env(lower)
    _play(env, 1)
    fetched: list[str] = []
    peek, ticks = jaxbatch.DeviceState.peek, env.batch.tick

    def watched(state: Any, name: str) -> Any:
        if name not in state.views and jaxbatch._held_on_device(state.raw(name)):
            fetched.append(name)
        return peek(state, name)

    monkeypatch.setattr(jaxbatch.DeviceState, "peek", watched)
    calls: list[int] = []
    frames = JaxBatch.frames
    monkeypatch.setattr(JaxBatch, "frames", lambda self, count: calls.append(count) or frames(self, count))
    _play(env, 1)
    assert calls == [1] * (env.batch.tick - ticks)
    assert not sorted(set(fetched))
    # What nobody wrote stays on the device: only the pickups level 1 ordered are written after a tick.
    states: list[Any] = [env.batch.state, *env.batch.hook_state]
    host = {name for state in states for name in state if not jaxbatch._held_on_device(state.raw(name))}
    assert host <= {"pickup.has", "pickup.kind", "pickup.point"}
